# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Benchmark Task T1: high-density multi-UAV antipodal crossing (Section 7.2) and the closed-loop runner.

``N_a in {4, 8, 12, 16}`` quadrotors start on a horizontal circle of radius
20 m (altitude jitter +-0.5 m) and must reach the antipodal point within 1 m,
crossing a central conflict sphere of radius 5 m, under wind W0/W1/W2. An
episode succeeds if every vehicle reaches its goal within ``T_max = 60 s``
without collision; a collision is a separation below ``2 r_v = 0.70 m``.
Makespan is the time at which the last vehicle reaches its goal.

:class:`CrossingRunner` executes the asynchronous loops of Algorithm 1 in
simulated time on one thread, in a deterministic interleaving:

* master cycle every ``1/f_M`` s (default 2 Hz) - uplinks in, downlinks out,
  all through the 35/36-byte codecs;
* clone decision every ``1/f_dec`` s (default 30 Hz); the chunk becomes visible
  to the executor after ``latency`` s, stamped with its decision time, so the
  executor skips the knots that correspond to inference and transport latency;
* executor tick every ``T_c = 10 ms`` (100 Hz) with Stage B and the fallback,
  and the 22-byte safety broadcast of every vehicle (one-tick transport delay,
  optional packet loss).

Chunk sources (``policy``):

* :class:`ExpertChunkPolicy` - privileged expert chunks with a handedness taken
  from the master's downlink mode token (``"master"``), sampled independently
  per vehicle (``"independent"``), or fixed;
* :class:`LearnedChunkPolicy` - the neural clones (:class:`~cma_vpa.models.ClonePolicy`)
  on rendered RGB-D frames, optionally with Stage-A guidance.

Masters: :class:`ModeMaster` (samples one global handedness ``u_g`` per mission
and broadcasts it, the mechanism of Proposition 7(c)) and :class:`LearnedMaster`
(:class:`~cma_vpa.models.MasterPlanner` on decoded uplinks).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

from ..comm.packet import (DN_NEW_EPOCH, DownlinkPacket, PacketError, SequenceFilter, decode_safety_broadcast,
                           encode_safety_broadcast)
from ..safety.degg_flow import ChunkMap, build_stage_a_polytope, committed_knots, shift_reference
from ..safety.executor import (Chunk, Executor, ExecutorConfig, NeighborTable, SafetyBroadcast,
                               neighbor_tables_from_broadcasts)
from ..safety.params import DEFAULT_PARAMS, SafetyParams
from .expert import CrossingExpert, ExpertConfig, primitive_labels
from .quadrotor_sim import QuadrotorTeam, WindConfig
from .render import render_rgbd

__all__ = [
    "CrossingConfig", "AntipodalCrossing", "ExpertChunkPolicy", "LearnedChunkPolicy", "ModeMaster",
    "LearnedMaster", "CrossingRunner", "EpisodeResult", "proprio_state", "normalize_setpoint", "V_SCALE",
    "YAW_RATE_SCALE", "PROPRIO_STD_FLOOR", "proprio_scale", "ReservationGate",
]

V_SCALE = 8.0           # chunk normalization of velocities [m/s] (= v_bar)
YAW_RATE_SCALE = 1.0    # chunk normalization of the yaw rate [rad/s]

#: Lower bounds of the proprioception scales ``sigma_S`` (slots of :func:`proprio_state`): 0.1 for the
#: unit-scaled channels (0.8 m/s for velocities and setpoints) and 0.5 m for the altitude error. The
#: privileged expert barely excites some channels (vertical speed, altitude error, lateral speed of a
#: two-vehicle crossing), so their sample standard deviations are 1e-3 or less; dividing by them turns
#: a centimetre of closed-loop drift into an input of tens of standard deviations.
PROPRIO_STD_FLOOR = (0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1)


@dataclass
class CrossingConfig:
    n_agents: int = 8
    radius: float = 20.0
    altitude: float = 5.0
    z_jitter: float = 0.5
    angle_jitter_deg: float = 0.0
    goal_tol: float = 1.0
    conflict_radius: float = 5.0
    v_h: float = 5.0
    wind: str = "W0"
    T_max: float = 60.0
    r_v: float = 0.35
    image_size: tuple = (128, 160)
    seed: int = 0


def proprio_state(v_heading: Tensor, a_bar: Tensor, dz: Tensor, yaw: Tensor, sigma_bar: Tensor,
                  flags: Tensor) -> Tensor:
    """``S_t in R^13``: heading-frame velocity / v_scale (3), last setpoint (4), altitude error (1),
    sin/cos yaw (2), sigma_bar (1), braking and fallback flags (2)."""
    f = flags.to(torch.int64)
    return torch.cat([v_heading / V_SCALE, a_bar, dz.unsqueeze(-1), torch.sin(yaw).unsqueeze(-1),
                      torch.cos(yaw).unsqueeze(-1), sigma_bar.unsqueeze(-1),
                      ((f & 2) != 0).float().unsqueeze(-1), ((f & 1) != 0).float().unsqueeze(-1)], -1).float()


def proprio_scale(S: Tensor, floor: Optional[Sequence[float]] = PROPRIO_STD_FLOOR) -> Tensor:
    """Frozen proprioception scale ``sigma_S (13,)`` of samples ``S (n, 13)``.

    Sample standard deviation (FP64), bounded below by ``floor`` per channel;
    constant channels (flags, the ``sigma_bar`` slot of expert data) are left
    unscaled (``sigma_S = 1``). ``floor=None`` keeps only a numerical guard of ``1e-3``.
    """
    sd = S.double().std(0)
    lo = torch.full_like(sd, 1e-3) if floor is None else torch.as_tensor(floor, dtype=sd.dtype, device=sd.device)
    return torch.where(sd < 1e-6, torch.ones_like(sd), torch.maximum(sd, lo)).float()


def normalize_setpoint(setpoint: Tensor, yaw: Tensor) -> Tensor:
    """Dispatched setpoint ``(N, 4)`` (world velocity, yaw rate) in chunk coordinates: ``a_bar_t`` of Eq. (14).

    The same map is applied to the executor's last setpoint when expert data
    are recorded and when a trained clone decides, so that ``a_bar`` means the
    same thing in training and in closed loop.
    """
    cm = ChunkMap.from_yaw(yaw, scale=V_SCALE)
    vel = cm.to_normalized(setpoint[:, None, :3].to(torch.float64))[:, 0]
    return torch.cat([vel, setpoint[:, 3:4] / YAW_RATE_SCALE], -1).float().clamp(-1, 1)


class AntipodalCrossing:
    """State, observations and metrics of one T1 episode."""

    def __init__(self, cfg: CrossingConfig = CrossingConfig(), safety: SafetyParams = DEFAULT_PARAMS):
        self.cfg, self.safety = cfg, safety
        self.reset(cfg.seed)

    def reset(self, seed: Optional[int] = None) -> None:
        c = self.cfg
        g = torch.Generator().manual_seed(c.seed if seed is None else seed)
        self.generator = g
        N = c.n_agents
        ang = 2 * math.pi * torch.arange(N, dtype=torch.float64) / N
        ang = ang + math.radians(c.angle_jitter_deg) * (2 * torch.rand(N, generator=g, dtype=torch.float64) - 1)
        z = c.altitude + c.z_jitter * (2 * torch.rand(N, generator=g, dtype=torch.float64) - 1)
        self.start = torch.stack([c.radius * torch.cos(ang), c.radius * torch.sin(ang), z], -1)
        self.goals = torch.stack([-self.start[:, 0], -self.start[:, 1], z], -1)
        d = self.goals - self.start
        self.yaw = torch.atan2(d[:, 1], d[:, 0])                         # heading frozen toward the goal
        self.sim = QuadrotorTeam(self.start, wind=WindConfig.named(c.wind), T_c=self.safety.T_c,
                                 u_inf=self.safety.u_inf, e_a=self.safety.e_a, generator=g)
        self.arrival = torch.full((N,), math.nan, dtype=torch.float64)
        self.d_min = math.inf
        self.collisions = 0
        self.collided_pairs: set = set()

    @property
    def t(self) -> float:
        return self.sim.t

    def chunk_map(self) -> ChunkMap:
        return ChunkMap.from_yaw(self.yaw, scale=V_SCALE)

    def rel_goal_heading(self) -> Tensor:
        d = self.goals - self.sim.p
        c, s = torch.cos(self.yaw), torch.sin(self.yaw)
        return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], -1)

    def v_heading(self) -> Tensor:
        v = self.sim.v
        c, s = torch.cos(self.yaw), torch.sin(self.yaw)
        return torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)

    def render(self, image_size: Optional[tuple] = None, positions: Optional[Tensor] = None) -> Tensor:
        """Front-camera RGB-D frames ``(N, 4, H, W)`` for every vehicle."""
        p = self.sim.p if positions is None else positions
        N = p.shape[0]
        idx = torch.tensor([[j for j in range(N) if j != i] for i in range(N)], dtype=torch.long)
        others = p[idx] if N > 1 else torch.zeros(N, 0, 3, dtype=p.dtype)
        rad = torch.full(others.shape[:2], self.cfg.r_v, dtype=torch.float32)
        return render_rgbd(p, self.yaw, others, rad, self.goals, image_size=image_size or self.cfg.image_size)

    def milestone_frames(self, image_size: Optional[tuple] = None) -> Tensor:
        """One milestone per vehicle: the view from just before its goal, ``(N, 1, 4, H, W)``."""
        approach = self.goals - 2.0 * torch.stack([torch.cos(self.yaw), torch.sin(self.yaw),
                                                   torch.zeros_like(self.yaw)], -1)
        return self.render(image_size, positions=approach).unsqueeze(1)

    def update_metrics(self) -> None:
        p = self.sim.p
        N = p.shape[0]
        if N > 1:
            D = torch.cdist(p, p) + torch.diag(torch.full((N,), math.inf, dtype=p.dtype))
            self.d_min = min(self.d_min, float(D.min()))
            close = (D < 2 * self.cfg.r_v).nonzero().tolist()
            for i, j in close:
                if i < j and (i, j) not in self.collided_pairs:
                    self.collided_pairs.add((i, j))
                    self.collisions += 1
        dist = torch.linalg.vector_norm(self.goals - p, dim=-1)
        new = torch.isnan(self.arrival) & (dist < self.cfg.goal_tol)
        self.arrival = torch.where(new, torch.full_like(self.arrival, self.t), self.arrival)

    @property
    def all_arrived(self) -> bool:
        return not bool(torch.isnan(self.arrival).any())


# ---------------------------------------------------------------------------
# masters
# ---------------------------------------------------------------------------
class ModeMaster:
    """Samples one global handedness per mission and broadcasts it in 36-byte downlinks.

    ``u_g`` is drawn once (``DN_NEW_EPOCH`` set in the first cycle) and kept, so
    that every vehicle receives the same mode token; the plan code is empty and
    the plan validity is zero (the expert clones use only the mode).
    """

    def __init__(self, n_agents: int, generator: Optional[torch.Generator] = None, u_g: Optional[int] = None):
        self.N = n_agents
        self.u_g = int(torch.randint(0, 2, (1,), generator=generator)) if u_g is None else int(u_g)
        self.seq = 0
        self.first = True

    def cycle(self, uplinks: Sequence[bytes], now: float, agent_ids: Sequence[int],
              milestones: Sequence[int]) -> List[bytes]:
        self.seq = (self.seq + 1) % 65536
        status = DN_NEW_EPOCH if self.first else 0
        self.first = False
        return [DownlinkPacket.build(a, self.seq, now, self.u_g % 2, milestones[k], [0] * 24, 0.0, 0.0,
                                     status).pack() for k, a in enumerate(agent_ids)]


class LearnedMaster:
    """:class:`~cma_vpa.models.MasterPlanner` on decoded uplinks (Algorithm 1 MASTERCYCLE)."""

    def __init__(self, planner, rvq, c_tilde: Tensor, z_goal: Tensor, validity_s: float = 1.5,
                 generator: Optional[torch.Generator] = None, resample_every: int = 0):
        self.planner, self.rvq = planner, rvq
        self.c_tilde, self.z_goal = c_tilde, z_goal
        self.validity_s, self.g = validity_s, generator
        self.resample_every = resample_every
        self.n_cycles = 0
        self.u_g: Optional[Tensor] = None
        self.last_plan: Optional[Tensor] = None   # unquantized plans of the last cycle, by agent id
        self.n_present: List[int] = []           # agents heard per cycle
        if hasattr(planner, "reset_mission"):
            planner.reset_mission()              # a planner reused across missions starts with a clean sequence state

    @torch.no_grad()
    def cycle(self, uplinks: Sequence[bytes], now: float, agent_ids: Sequence[int],
              milestones: Sequence[int]) -> List[bytes]:
        dec = self.planner.decode_uplinks(uplinks, agent_ids, self.rvq)
        ref = self.c_tilde                                        # device and dtype of the planner
        self.n_present.append(int(dec["present"].sum()))
        x_hat = dec["x_hat"][None].to(ref)
        sigma, present = dec["sigma"][None].to(ref), dec["present"][None].to(ref.device)
        resample = self.u_g is None or (self.resample_every and self.n_cycles % self.resample_every == 0)
        if resample:
            out = self.planner(x_hat, sigma, present, self.c_tilde[:1], self.z_goal[None], generator=self.g)
            self.u_g = out.u_g
        else:
            out = self.planner(x_hat, sigma, present, self.c_tilde[:1], self.z_goal[None], u_g=self.u_g)
        out.codes = self.rvq.encode(out.plan)
        self.n_cycles += 1
        # unquantized plans by agent id (ablation A8 / H4 sends these instead of the RVQ code)
        ids = torch.as_tensor(list(agent_ids), dtype=torch.long)
        plan = torch.zeros(int(ids.max()) + 1 if ids.numel() else 0, out.plan.shape[-1], dtype=out.plan.dtype)
        plan[ids] = out.plan[0, :ids.numel()].detach().cpu()
        self.last_plan = plan
        return self.planner.downlinks(out, agent_ids, now, torch.as_tensor(milestones), self.validity_s,
                                      status=DN_NEW_EPOCH if resample else 0)


# ---------------------------------------------------------------------------
# chunk sources
# ---------------------------------------------------------------------------
class ExpertChunkPolicy:
    """Privileged expert chunks; the handedness comes from the downlink mode token or is sampled.

    ``mode_source``: ``"master"`` (mode token of the latest valid downlink;
    until one arrives the vehicle uses ``default_h``), ``"independent"`` (each
    vehicle samples its own side once, Proposition 7(b)), or ``"fixed"``.
    """

    def __init__(self, env: AntipodalCrossing, H: int = 32, mode_source: str = "master",
                 default_h: int = 1, expert_cfg: Optional[ExpertConfig] = None,
                 generator: Optional[torch.Generator] = None):
        self.env, self.H = env, H
        N = env.cfg.n_agents
        if mode_source == "independent":
            h = 1 - 2 * torch.randint(0, 2, (N,), generator=generator)
        else:
            h = torch.full((N,), default_h)
        self.h = h.to(torch.float64)
        self.mode_source = mode_source
        if expert_cfg is None:
            ring = max(4.0, 2.5 * N / (2 * math.pi))          # ring spacing of about 2.5 m per vehicle
            expert_cfg = ExpertConfig(v_h=env.cfg.v_h, ring_radius=ring, round_radius=ring + 6.0)
        self.ecfg = expert_cfg
        self.filter = SequenceFilter(16)
        self.sigma_bar = torch.zeros(N)
        self.n_decisions = 0

    def on_downlink(self, msgs: Sequence[bytes], now: float) -> None:
        if self.mode_source != "master":
            return
        for raw in msgs:
            try:
                p = DownlinkPacket.unpack(raw)
            except PacketError:
                continue
            if 0 <= p.agent_id < self.h.shape[0] and self.filter.accept(p.agent_id, p.seq):
                self.h[p.agent_id] = 1.0 if p.mode % 2 == 0 else -1.0

    def uplinks(self, now: float, flags: Tensor) -> List[bytes]:
        return []

    def decide(self, now: float, nbrs: Optional[NeighborTable] = None) -> Dict[str, Tensor]:
        env = self.env
        expert = CrossingExpert(env.goals, self.h, self.ecfg)
        V = expert.plan(env.sim.p, env.sim.v, self.H, env.safety.T_c)          # (N, H, 3) world
        A = torch.zeros(V.shape[0], self.H, 4, dtype=torch.float64)
        A[..., :3] = env.chunk_map().to_normalized(V)
        self.n_decisions += 1
        return {"A": A.clamp(-1, 1), "H_val": torch.full((V.shape[0],), self.H, dtype=torch.long),
                "sigma_bar": self.sigma_bar, "prim": primitive_labels(V[:, 0], env.sim.p, env.goals, env.cfg.v_h)}


class LearnedChunkPolicy:
    """Neural clones on rendered frames (DECIDE), optionally with Stage-A guidance.

    The clones may run on any device; frames, proprioception and goal offsets
    are moved there, and the chunk comes back on the CPU in float64 for the
    executor. ``P_t`` is built on the CPU (sparse rows only) and the ``K``
    projections run in the native kernel when it is available (``backend``).

    ``mode_source`` selects where the master mode tokens ``u_M^i`` come from:

    * ``"master"`` - the downlinks of the master (the default);
    * ``"independent"`` - every clone draws its own token from ``{0, 1}`` once per
      mission and no downlink is used, so the plan is the null plan: independent
      per-agent mode sampling (Proposition 7(b), ablation A7);
    * ``"fixed"`` - all clones keep token 0 and the null plan (a fixed chiral convention).

    ``nu`` overrides the guidance schedule (``[0] * K`` is baseline V0 computed
    through GUIDEDSOLVE; ``stage_a=False`` gives the same chunks without building ``P_t``).
    Per-decision wall times are appended to :attr:`timing` [ms].

    Stage A is built so that the executor accepts its chunk unchanged
    (Proposition 6): ``pin="latency"`` fixes the committed prefix of the chunk
    (knot 0 at ``v^`` and the knots the executor skips while the chunk is in
    flight, :func:`~cma_vpa.safety.degg_flow.committed_knots` with
    :attr:`latency`, which :class:`CrossingRunner` sets); ``shares="heard"``
    keeps the share of every heard neighbour, not only the pairs that Stage B
    would find active at the reference state; neighbours count as heard exactly
    as in Stage B (within ``R_link`` and fresh). ``pin="none"`` with
    ``shares="active"`` reproduces the construction of the first release.
    """

    MODE_SOURCES = ("master", "independent", "fixed")
    PINS = ("latency", "knot0", "none")

    def __init__(self, env: AntipodalCrossing, clone, stage_a: bool = False,
                 generator: Optional[torch.Generator] = None, executor: Optional[Executor] = None,
                 backend: Optional[str] = None, nu: Optional[Sequence[float]] = None,
                 mode_source: str = "master", pin: str = "latency", shares: str = "heard",
                 latency: float = 0.0):
        if mode_source not in self.MODE_SOURCES:
            raise ValueError(f"mode_source must be one of {self.MODE_SOURCES}")
        if pin not in self.PINS:
            raise ValueError(f"pin must be one of {self.PINS}")
        self.env, self.clone, self.stage_a, self.g = env, clone, stage_a, generator
        self.executor = executor
        self.backend, self.nu, self.mode_source = backend, nu, mode_source
        self.pin, self.shares, self.latency = pin, shares, latency
        #: optional ``observer(frames, s_t, rel_goal, now, polytope, guidance_kw)`` called after every
        #: decision with its inputs (latency benchmarks replay them on a batch-one clone)
        self.observer = None
        self.prev_V: Optional[Tensor] = None
        self.prev_stamp = 0.0
        self.lam: Optional[Tensor] = None
        self.n_decisions = 0
        self.timing: Dict[str, list] = {"decide_ms": [], "render_ms": [], "network_ms": [], "build_ms": [],
                                        "qp_ms": [], "qp_clone_ms": []}
        self.stage_a_stats = {"decisions": 0, "guided": 0, "unguided": 0, "native_fallbacks": 0,
                              "native_infeasible": 0, "backend": None}
        if mode_source == "independent" and getattr(clone, "B", 0):
            self.set_independent_modes()

    @property
    def device(self) -> torch.device:
        return self.clone.mu_z.device

    def set_independent_modes(self) -> Tensor:
        """Draw one mode token per clone from ``{0, 1}`` (call after ``clone.reset_mission``)."""
        modes = torch.randint(0, 2, (self.clone.B,), generator=self.g)
        self.clone.u_M = modes.to(self.clone.u_M)
        return modes

    def on_downlink(self, msgs: Sequence[bytes], now: float, plan_override: Optional[Tensor] = None) -> None:
        if self.mode_source == "master":
            self.clone.on_downlink(msgs, now, plan_override=plan_override)

    def uplinks(self, now: float, flags: Tensor) -> List[bytes]:
        return self.clone.uplinks(now, flags)

    def n_pin(self, now: float) -> Optional[int]:
        """Knots of the next chunk that are already committed (``None`` without pins)."""
        if self.pin == "none":
            return None
        if self.pin == "knot0":
            return 1
        latency = 0.0 if self.n_decisions == 0 else self.latency      # the first plan is used at once
        return int(committed_knots(now, latency, self.env.safety.T_c))

    def rebuild_one(self, i: int):
        """``P_t`` of agent ``i`` alone, from the inputs of the last decision (batch-one latency measurements)."""
        p, v, V_ref, p_j, vel, cm, D, heard, n_pin = self._build_inputs
        s = slice(i, i + 1)
        return build_stage_a_polytope(p[s], v[s], V_ref[s], p_j[s], vel[s],
                                      ChunkMap(cm.rotation[s], cm.scale[s], cm.offset[s]), D=D[s], heard=heard[s],
                                      cfg=self.env.safety, dense=False, n_pin=n_pin, shares=self.shares)

    def decide(self, now: float, nbrs: Optional[NeighborTable] = None) -> Dict[str, Tensor]:
        env, clone = self.env, self.clone
        cfg, dev = clone.cfg, self.device
        t0 = time.perf_counter()
        frames = env.render(cfg.image_size).to(dev)
        t1 = time.perf_counter()
        flags = self.executor.flags if self.executor is not None else torch.zeros(env.cfg.n_agents, dtype=torch.uint8)
        if self.executor is not None:
            # a_bar_t is the setpoint the executor dispatched last (Eq. 14), exactly as it is recorded in the data
            clone.set_dispatched(normalize_setpoint(self.executor.last_setpoint, env.yaw).to(dev))
        sb = clone.filter.sigma_bar if clone.filter.sigma_bar is not None else torch.zeros(env.cfg.n_agents)
        s_t = proprio_state(env.v_heading().float(), clone.a_bar.float().cpu(),
                            (env.sim.p[:, 2] - env.goals[:, 2]).float(), env.yaw.float(), sb.float().cpu(), flags)
        poly, build_ms = None, 0.0
        if self.stage_a and nbrs is not None:
            tb = time.perf_counter()
            cm = env.chunk_map()
            V_ref = (shift_reference(self.prev_V, (now - self.prev_stamp) / env.safety.T_c)
                     if self.prev_V is not None else env.sim.v.unsqueeze(1).expand(-1, cfg.horizon, -1).clone())
            age = now - nbrs.stamp
            p_j = nbrs.pos + nbrs.vel * age.unsqueeze(-1)
            D = self.executor.radius.unsqueeze(-1) + nbrs.radius if self.executor is not None else \
                torch.full(nbrs.present.shape, env.safety.D_nominal, dtype=torch.float64)
            # the neighbours Stage B listens to: within R_link and fresh
            timeout = self.executor.config.nbr_timeout if self.executor is not None else math.inf
            dist = torch.linalg.vector_norm(env.sim.p.unsqueeze(1) - p_j, dim=-1)
            heard = nbrs.present & (dist <= env.safety.R_link) & (age <= timeout)
            n_pin = self.n_pin(now)
            poly = build_stage_a_polytope(env.sim.p, env.sim.v, V_ref, p_j, nbrs.vel, cm, D=D,
                                          heard=heard, cfg=env.safety, dense=False, n_pin=n_pin, shares=self.shares)
            self._build_inputs = (env.sim.p.clone(), env.sim.v.clone(), V_ref, p_j, nbrs.vel.clone(), cm, D, heard,
                                  n_pin)
            build_ms = (time.perf_counter() - tb) * 1e3
        kw = {}
        if poly is not None:
            kw = {"backend": self.backend}
            if self.nu is not None:
                kw["nu"] = list(self.nu)
        t2 = time.perf_counter()
        s_t, rel_goal = s_t.to(dev), env.rel_goal_heading().float().to(dev)
        out = clone.decide(frames, s_t, rel_goal, now, polytope=poly, lam0=self.lam, generator=self.g,
                           guidance_kw=kw or None)
        t3 = time.perf_counter()
        qp_ms = 0.0
        if out.guided is not None:
            gd = out.guided
            self.lam = gd.lam
            qp_ms = gd.qp_ms
            st = self.stage_a_stats
            st["decisions"] += 1
            st["guided"] += int(gd.guided.sum())
            st["unguided"] += int((~gd.guided).sum())
            st["native_fallbacks"] += gd.native_fallbacks
            st["native_infeasible"] += gd.native_infeasible
            st["backend"] = gd.backend
            if gd.qp_element_ms is not None:
                self.timing["qp_clone_ms"].extend(gd.qp_element_ms.tolist())
        A = out.chunk.to(device="cpu", dtype=torch.float64)
        self.prev_V = env.chunk_map().to_world(A[..., :3])
        self.prev_stamp = now
        self.n_decisions += 1
        t4 = time.perf_counter()
        tm = self.timing
        tm["render_ms"].append((t1 - t0) * 1e3)
        tm["build_ms"].append(build_ms)
        tm["qp_ms"].append(qp_ms)
        tm["network_ms"].append((t3 - t2) * 1e3 - qp_ms)
        tm["decide_ms"].append((t4 - t0) * 1e3)
        if self.observer is not None:                 # after the timing: an observer's work is not the decision's
            self.observer(frames, s_t, rel_goal, now, poly, kw)      # the inputs the clone saw, on its device
        return {"A": A, "H_val": out.H_val.cpu(), "sigma_bar": out.sigma_bar.to(device="cpu", dtype=torch.float64),
                "prim": out.primitive.cpu()}


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
@dataclass
class EpisodeResult:
    success: bool
    makespan: float
    d_min: float
    collisions: int
    arrival: Tensor
    duration: float
    ticks: int
    interventions: int          # agent-ticks in which Stage B modified the nominal input
    fallback_events: int
    braking_ticks: int
    causes: Dict[str, int]
    n_master_cycles: int
    n_decisions: int
    executor_latency: Dict[str, float]
    wall_time: float
    trajectory: Optional[Tensor] = None
    records: List[dict] = field(default_factory=list)
    stage_a: Optional[dict] = None      # Stage-A counters of a learned policy (guided / unguided / fallbacks)
    timing: Optional[dict] = None       # mean per-decision wall times of a learned policy [ms]


class CrossingRunner:
    """Deterministic simulated-time interleaving of the master, clone and executor loops."""

    def __init__(self, env: AntipodalCrossing, policy, master=None, *, f_master: float = 2.0,
                 f_dec: float = 30.0, latency: float = 0.015, packet_loss: float = 0.0,
                 executor_cfg: Optional[ExecutorConfig] = None, use_packets: bool = True,
                 record_every: int = 0, keep_trajectory_every: int = 0,
                 generator: Optional[torch.Generator] = None, expert_mix: Optional[float] = None,
                 expert_policy: Optional[ExpertChunkPolicy] = None):
        self.env, self.policy, self.master = env, policy, master
        self.f_master, self.f_dec, self.latency = f_master, f_dec, latency
        self.packet_loss, self.use_packets = packet_loss, use_packets
        self.g = generator or torch.Generator().manual_seed(env.cfg.seed + 101)
        self.record_every, self.keep_traj = record_every, keep_trajectory_every
        self.expert_mix, self.expert_policy = expert_mix, expert_policy
        N = env.cfg.n_agents
        # a holding vehicle drifts under gusts; 0.25 m/s keeps such drift from re-triggering sympathetic braking
        ec = executor_cfg or ExecutorConfig(safety=env.safety, v_hold=0.25)
        if hasattr(policy, "clone"):
            ec = ExecutorConfig(**{**ec.__dict__, "H": policy.clone.cfg.horizon})
        self.executor = Executor(N, max(N - 1, 1), ec)
        if hasattr(policy, "executor"):
            policy.executor = self.executor
        if hasattr(policy, "latency"):
            policy.latency = latency                 # Stage A pins the knots that are in flight
        self.ids = list(range(N))
        # last-heard store of safety broadcasts (per sender)
        dt = torch.float64
        self.store = SafetyBroadcast(agent_id=torch.arange(N), seq=torch.zeros(N, dtype=torch.long),
                                     stamp=torch.full((N,), -math.inf, dtype=dt), pos=env.sim.p.clone(),
                                     vel=torch.zeros(N, 3, dtype=dt),
                                     radius=torch.full((N,), env.safety.r_s, dtype=dt),
                                     flags=torch.zeros(N, dtype=torch.uint8))
        self.inflight: List[bytes] = []
        self.pending: List[tuple] = []

    # ------------------------------------------------------------------ safety channel
    def _receive(self, now: float) -> NeighborTable:
        if self.inflight:
            if self.use_packets:
                bc = decode_safety_broadcast(self.inflight, now)
            else:
                bc = self.inflight[0]
            for k, a in enumerate(bc.agent_id.tolist()):
                self.store.pos[a] = bc.pos[k]
                self.store.vel[a] = bc.vel[k]
                self.store.radius[a] = bc.radius[k]
                self.store.flags[a] = bc.flags[k]
                self.store.stamp[a] = bc.stamp[k]
                self.store.seq[a] = bc.seq[k]
        nb = neighbor_tables_from_broadcasts(self.store)
        nb.present = nb.present & torch.isfinite(nb.stamp)
        nb.stamp = torch.where(torch.isfinite(nb.stamp), nb.stamp, torch.full_like(nb.stamp, -1e9))
        return nb

    def _send(self, now: float) -> None:
        bc = self.executor.broadcast(now, self.env.sim.p, self.env.sim.v)
        if self.use_packets:
            pk = encode_safety_broadcast(bc)
            if self.packet_loss > 0:
                keep = torch.rand(len(pk), generator=self.g) >= self.packet_loss
                pk = [p for p, k in zip(pk, keep.tolist()) if k]
            self.inflight = pk
        else:
            self.inflight = [bc.quantized()]

    # ------------------------------------------------------------------ main loop
    def run(self, T_max: Optional[float] = None, stop_when_done: bool = True, settle: float = 0.5) -> EpisodeResult:
        env, ex = self.env, self.executor
        Tc = env.safety.T_c
        T_max = env.cfg.T_max if T_max is None else T_max
        n_ticks = int(round(T_max / Tc))
        next_master, next_dec = 0.0, 0.0
        n_master = n_dec = 0
        interventions = braking_ticks = 0
        causes = {"stage_b": 0, "no_chunk": 0, "stale_odom": 0, "stale_neighbor": 0, "neighbor_braking": 0}
        traj, records = [], []
        done_at = None
        sigma_bar = torch.zeros(env.cfg.n_agents, dtype=torch.float64)
        wall0 = time.perf_counter()
        self._send(0.0)
        n = 0
        for n in range(n_ticks):
            s = n * Tc
            nbrs = self._receive(s)
            # master loop
            if self.master is not None and s + 1e-9 >= next_master:
                ups = self.policy.uplinks(s, ex.flags)
                msgs = self.master.cycle(ups, s, self.ids, [1] * len(self.ids))
                self.policy.on_downlink(msgs, s + 0.005)
                if self.expert_policy is not None and self.expert_policy is not self.policy:
                    self.expert_policy.on_downlink(msgs, s + 0.005)
                n_master += 1
                next_master += 1.0 / self.f_master
            # clone loop: decide now, visible after the latency
            if s + 1e-9 >= next_dec:
                out = self.policy.decide(s, nbrs)
                if self.expert_mix is not None and self.expert_policy is not None:
                    e = self.expert_policy.decide(s, nbrs)
                    use_e = torch.rand(env.cfg.n_agents, generator=self.g) < self.expert_mix
                    out = {**out, "A": torch.where(use_e.view(-1, 1, 1), e["A"], out["A"].to(e["A"]))}
                    if self.record_every:
                        out["expert_A"], out["expert_prim"] = e["A"], e["prim"]
                sigma_bar = out["sigma_bar"].to(torch.float64)
                # the first plan of the mission is available at mission start (no start-up fallback)
                vis = s if n == 0 else s + self.latency
                self.pending.append((vis, s, out["A"], out["H_val"]))
                n_dec += 1
                if self.record_every and n_dec % self.record_every == 0:
                    records.append({"t": s, "p": env.sim.p.clone(), "v": env.sim.v.clone(),
                                    "a_bar": ex.last_setpoint.clone(), "flags": ex.flags.clone(),
                                    "A": out.get("expert_A", out["A"]).clone(),
                                    "prim": out.get("expert_prim", out["prim"]).clone()})
                next_dec += 1.0 / self.f_dec
            while self.pending and self.pending[0][0] <= s + 1e-9:
                _, stamp, A, H_val = self.pending.pop(0)
                cm = env.chunk_map()
                ch = Chunk.from_normalized(A.to(torch.float64), cm, YAW_RATE_SCALE,
                                           torch.full((A.shape[0],), stamp, dtype=torch.float64), H_val)
                ex.publish_chunk(torch.ones(A.shape[0], dtype=torch.bool), ch, s)
            # executor tick
            cmd = ex.tick(s, env.sim.p, env.sim.v, nbrs, sigma_bar=sigma_bar)
            interventions += int(((cmd.intervention > 1e-3) & ~cmd.braking).sum())
            braking_ticks += int(cmd.braking.sum())
            for key, bit in (("stage_b", 1), ("no_chunk", 2), ("stale_odom", 4), ("stale_neighbor", 8),
                             ("neighbor_braking", 16)):
                causes[key] += int(((cmd.cause & bit) != 0).sum())
            env.sim.step(cmd.acceleration, cmd.position)
            env.update_metrics()
            self._send(s + Tc)
            if self.keep_traj and n % self.keep_traj == 0:
                traj.append(env.sim.p.clone())
            if stop_when_done and env.all_arrived:
                done_at = done_at if done_at is not None else s
                if s - done_at >= settle:
                    break
        arrival = env.arrival.clone()
        success = env.all_arrived and env.collisions == 0
        makespan = float(arrival.max()) if env.all_arrived else math.nan
        return EpisodeResult(success=success, makespan=makespan, d_min=env.d_min, collisions=env.collisions,
                             arrival=arrival, duration=(n + 1) * Tc, ticks=n + 1, interventions=interventions,
                             fallback_events=len(ex.events), braking_ticks=braking_ticks, causes=causes,
                             n_master_cycles=n_master, n_decisions=getattr(self.policy, "n_decisions", 0),
                             executor_latency=ex.latency_stats(), wall_time=time.perf_counter() - wall0,
                             trajectory=torch.stack(traj) if traj else None, records=records)


# ---------------------------------------------------------------------------
# baseline R0: serialized reservation of the conflict sphere
# ---------------------------------------------------------------------------
class ReservationGate:
    """Baseline R0 of Section 7.3: one vehicle at a time in the conflict sphere, first come, first served.

    Wraps a chunk policy (for R0 the trained clones with their master, Stage A
    and the executor's Stage B) and changes only the chunks of vehicles that
    wait for the reservation. A vehicle requests it once it is within its
    stopping distance ``v_max^2 / (2 a_ramp)`` plus ``request_margin`` of its
    holding point, so that it can stop there; until it is admitted its chunk is
    replaced by a smooth approach to that point, which lies ``hold_gap`` outside
    the sphere on its inbound ray, offset ``hold_offset`` to its right (in an
    antipodal swap every point of a vehicle's inbound ray is on the outbound path
    of the vehicle that starts opposite, so a holding point on the ray would block
    it). The holder releases the reservation when it leaves the sphere on the far
    side or reaches its goal; requests are served in arrival order.
    """

    def __init__(self, policy, env: AntipodalCrossing, *, hold_gap: float = 1.5, hold_offset: float = 2.5,
                 request_margin: float = 2.0, a_ramp: float = 3.0, k_p: float = 1.0,
                 v_max: Optional[float] = None):
        self.__dict__["policy"] = policy
        self.env = env
        c = env.cfg
        self.v_max = c.v_h if v_max is None else v_max
        self.R = c.conflict_radius
        self.R_hold = self.R + hold_gap
        self.request_radius = self.R_hold + self.v_max ** 2 / (2.0 * a_ramp) + request_margin
        e = env.start[:, :2] / torch.linalg.vector_norm(env.start[:, :2], dim=-1, keepdim=True)  # centre -> start
        right = torch.stack([-e[:, 1], e[:, 0]], -1)          # right-hand side of the inbound heading -e
        self.hold = torch.cat([self.R_hold * e + hold_offset * right, env.start[:, 2:3]], -1)
        N = c.n_agents
        self.state = ["free"] * N                             # free -> queued -> admitted -> done
        self.entered = [False] * N
        self.queue: List[int] = []
        self.holder: Optional[int] = None
        self.a_ramp, self.k_p = a_ramp, k_p
        self.max_inside = 0
        self.admissions: List[tuple] = []                     # (time, agent)
        self.hold_decisions = 0

    # -- the wrapped policy's interface ----------------------------------------
    def __getattr__(self, name):
        return getattr(self.__dict__["policy"], name)

    @property
    def executor(self):
        return self.policy.executor

    @executor.setter
    def executor(self, ex) -> None:
        self.policy.executor = ex

    @property
    def latency(self) -> float:
        return self.policy.latency

    @latency.setter
    def latency(self, value: float) -> None:
        self.policy.latency = value

    def on_downlink(self, msgs: Sequence[bytes], now: float, **kw) -> None:
        self.policy.on_downlink(msgs, now, **kw)

    def uplinks(self, now: float, flags: Tensor) -> List[bytes]:
        return self.policy.uplinks(now, flags)

    # -- reservation ---------------------------------------------------------------
    def update(self, now: float) -> None:
        env = self.env
        r = torch.linalg.vector_norm(env.sim.p[:, :2], dim=-1)
        arrived = ~torch.isnan(env.arrival)
        for i in range(len(self.state)):
            if self.state[i] == "free" and float(r[i]) <= self.request_radius and not bool(arrived[i]):
                self.state[i] = "queued"
                self.queue.append(i)
            elif self.state[i] == "admitted":
                if float(r[i]) < self.R:
                    self.entered[i] = True
                if (self.entered[i] and float(r[i]) > self.R) or bool(arrived[i]):
                    self.state[i] = "done"
                    self.holder = None
        if self.holder is None and self.queue:
            i = self.queue.pop(0)
            self.state[i], self.holder = "admitted", i
            self.admissions.append((now, i))
        self.max_inside = max(self.max_inside, int((r < self.R).sum()))

    def hold_chunk(self, idx: Tensor, H: int) -> Tensor:
        """World-frame chunks ``(n, H, 3)``: from ``v^`` toward the holding point, acceleration-limited."""
        env = self.env
        Tc = env.safety.T_c
        d = self.hold[idx] - env.sim.p[idx]
        dist = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
        v_des = d / dist.clamp(min=1e-9) * torch.clamp(self.k_p * dist, max=self.v_max)
        v0 = env.sim.v[idx]
        dv = (v_des - v0).unsqueeze(1)
        n = torch.linalg.vector_norm(dv, dim=-1, keepdim=True).clamp(min=1e-12)
        k = torch.arange(H, dtype=v0.dtype).view(1, H, 1)
        return v0.unsqueeze(1) + dv / n * torch.minimum(self.a_ramp * k * Tc, n)

    def decide(self, now: float, nbrs: Optional[NeighborTable] = None) -> Dict[str, Tensor]:
        out = self.policy.decide(now, nbrs)
        self.update(now)
        held = torch.tensor([s == "queued" for s in self.state])
        if bool(held.any()):
            idx = held.nonzero(as_tuple=True)[0]
            A = out["A"].clone()
            V = self.hold_chunk(idx, A.shape[1])
            cm = self.env.chunk_map()
            A[idx, :, :3] = ChunkMap(cm.rotation[idx], cm.scale[idx], cm.offset[idx]).to_normalized(V).to(A)
            A[idx, :, 3:] = 0.0
            out = {**out, "A": A.clamp(-1, 1)}
            prev = getattr(self.policy, "prev_V", None)
            if prev is not None:                       # Stage A's next reference is what was executed
                prev[idx] = cm.to_world(out["A"][..., :3].to(prev))[idx]
            self.hold_decisions += int(idx.numel())
        return out
