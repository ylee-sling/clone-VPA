#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Software-in-the-loop demo of CMA-VPA on Task T1 (antipodal crossing) and Task T2 (dual-arm assembly).

Three asynchronous loops run as ``asyncio`` coroutines on a virtual clock
(discrete-event time, so the result does not depend on the speed of the host):

* **master**   at ``f_M``  (default 2 Hz):  uplinks -> MASTERCYCLE -> 36-byte downlinks
  (delivered after the link latency);
* **clone**    at ``f_dec`` (default 30 Hz): DECIDE -> chunk, visible to the executor after
  the inference latency and stamped with its decision time;
* **executor** at ``f_c``  (100 Hz):        safety broadcasts in -> TICK (Stage B, fallback,
  radius admission) -> plant step under zero-order hold -> 22-byte safety broadcasts out.

All messages pass through the bit-exact codecs of Table 1 (CRC-16 checked).
The default chunk source is the privileged expert driven by the **master's mode
token**, which demonstrates the joint-mode mechanism of Proposition 7 at team
scale; ``--mode independent`` lets every vehicle pick its passing side on its
own.

Trained networks. ``--checkpoint <bundle>`` (the ``bundle.pt`` written by
``run_t1_training.py``, or a Stage 3-5 checkpoint) replaces the privileged
expert by the trained master and clones behind the same 36 / 35 / 22-byte packet
bus and the same CBF-DeGG-Flow safety layer. Stage-A guidance is on by default
for trained clones (baseline V1; ``--no-stage-a`` gives V0, ``nu_k = 0``), and
``--mode independent`` gives every clone its own sampled mode token and the null
plan. ``--eval-suite t1`` produces the pre-registered readouts of Section 7.5
from one bundle:

    V1        trained master + clones, K = 2, Stage A + Stage B, sampled joint mode
    V0        the same without flow guidance (nu_k = 0, Stage B only)          -> S1
    IND       independent per-agent modes, null plan                           -> Proposition 7, S3, H2 reference
    R0        V1 behind a serialized reservation of the conflict sphere        -> H3
    V1_FP16   V1 with unquantized (FP16) plans, mode token over the bus        -> H4
    V1_FRESH  V1 with fresh flow noise at every decision                       -> S2

on T1 (N = 8, W1), V1 / V0 / IND on the two-vehicle exact antipodal diagnostic,
V1 / V0 on tighter cells (S1: N = 8 in W2, N = 12 in W1), and an isolated latency
benchmark at batch size one (H1, Table 7). Episodes run in parallel worker processes; the report
(``eval_t1.json``, ``eval_t1.md``) holds SR, CR (all and among episodes in which
Stage B stayed feasible), stall rate, d_min, makespan, Stage-B intervention
(all ticks and active ticks), fallback onsets inside the envelope of Eq. (41),
psi minima, RMS jerk, chunk-switch discontinuities, bus payloads, and a verdict
for every hypothesis.

For Task T2 (``--task t2``) the same three loops run for two Franka Panda arms:
the master broadcasts the **role order** (leader / follower) as mode tokens, the
clones produce chunks of end-effector twists and gripper commands (``d_a = 7``),
and the arm executor applies twist-space Stage B to the sphere-pair shares,
with one 22-byte safety packet per collision sphere at 1 mm resolution.

Examples::

    python run_sitl_demo.py                       # T1: N_a = 8, wind W1, master joint mode
    python run_sitl_demo.py --mode independent    # independent sides (Prop. 7(b) at team scale)
    python run_sitl_demo.py --agents 16 --wind W2 --episodes 5
    python run_sitl_demo.py --checkpoint runs/t1/bundle.pt                      # trained master + clones (V1)
    python run_sitl_demo.py --checkpoint runs/t1/bundle.pt --no-stage-a         # V0
    python run_sitl_demo.py --checkpoint runs/t1/bundle.pt --eval-suite t1 --episodes 20
    python run_sitl_demo.py --task t2                              # T2: red part first
    python run_sitl_demo.py --task t2 --instruction any --occlusion severe --episodes 3
    python run_sitl_demo.py --task t2 --instruction any --mode independent   # roles chosen per arm
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import heapq
import itertools
import json
import math
import os
import statistics
import time
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from cma_vpa.comm import DOWNLINK_SIZE, SAFETY_SIZE, UPLINK_SIZE
from cma_vpa.envs import (YAW_RATE_SCALE, AntipodalCrossing, CrossingConfig, CrossingRunner, ExpertChunkPolicy,
                          LearnedChunkPolicy, LearnedMaster, ModeMaster, ReservationGate)
from cma_vpa.safety import Chunk, ExecutorConfig, native_qp

PRIO_MASTER, PRIO_DELIVERY, PRIO_CLONE, PRIO_EXECUTOR = 0, 1, 2, 3


# ---------------------------------------------------------------------------
# virtual clock for asyncio coroutines
# ---------------------------------------------------------------------------
class VirtualClock:
    """Discrete-event clock: coroutines ``await sleep_until(t)``; callbacks run at their time."""

    def __init__(self):
        self.now = 0.0
        self._heap: list = []
        self._seq = itertools.count()
        self.stopped = False

    def sleep_until(self, t: float, prio: int) -> asyncio.Future:
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, (t, prio, next(self._seq), fut, None))
        return fut

    def call_at(self, t: float, prio: int, fn: Callable[[], None]) -> None:
        heapq.heappush(self._heap, (t, prio, next(self._seq), None, fn))

    async def drive(self, t_end: float) -> None:
        while self._heap and not self.stopped:
            t, _, _, fut, fn = heapq.heappop(self._heap)
            if t > t_end:
                break
            self.now = t
            if fn is not None:
                fn()
            else:
                fut.set_result(None)
                await asyncio.sleep(0)        # let the woken loop run until its next await
        self.stopped = True


def start_loops(clock, *loops) -> list:
    """Start the episode's loops as tasks; a loop that raises stops the clock at once, and its exception is
    raised again by :func:`join_loops` (it would otherwise leave the vehicles hovering until T_max)."""
    def guarded(fn):
        async def run():
            try:
                await fn()
            except asyncio.CancelledError:
                raise
            except BaseException:
                clock.stopped = True
                raise
        return run
    return [asyncio.create_task(guarded(fn)()) for fn in loops]


async def join_loops(tasks: list) -> None:
    for t in tasks:
        t.cancel()
    for res in await asyncio.gather(*tasks, return_exceptions=True):
        if isinstance(res, BaseException) and not isinstance(res, asyncio.CancelledError):
            raise res


# ---------------------------------------------------------------------------
# one episode
# ---------------------------------------------------------------------------
INSTRUCTION = "cross the conflict zone and reach the antipodal point"
_BUNDLES: Dict[tuple, tuple] = {}


def load_networks(path: str, device: str = "auto"):
    """Trained clone and master of a bundle, loaded once per (file, device)."""
    from cma_vpa.training.common import pick_device
    from cma_vpa.training.pipeline import load_bundle

    dev = pick_device(device)
    key = (os.path.abspath(path), str(dev))
    if key not in _BUNDLES:
        _BUNDLES[key] = load_bundle(path, dev)
    return _BUNDLES[key]


def build(args, seed: int):
    env_cfg = dict(n_agents=args.agents, wind=args.wind, v_h=args.v_h, T_max=args.t_max, seed=seed,
                   angle_jitter_deg=args.angle_jitter, z_jitter=args.z_jitter)
    g = torch.Generator().manual_seed(seed + 17)
    if args.policy == "expert":
        env = AntipodalCrossing(CrossingConfig(**env_cfg))
        policy = ExpertChunkPolicy(env, mode_source="fixed" if args.mode == "fixed" else
                                   ("master" if args.mode == "master" else "independent"), generator=g)
        master = ModeMaster(args.agents, g) if args.mode == "master" else None
        H = 32
    else:
        from cma_vpa.models import HashedTextEmbedder

        clone, mstr, _ = load_networks(args.checkpoint, args.device)
        ccfg = clone.cfg
        if ccfg.action_dim != 4:
            raise SystemExit("--task t1 needs a quadrotor checkpoint (d_a = 4)")
        clone.solver.K = args.K or ccfg.K
        dev = clone.mu_z.device
        env = AntipodalCrossing(CrossingConfig(**env_cfg, image_size=ccfg.image_size))
        c_text = HashedTextEmbedder(ccfg.text_dim)(INSTRUCTION).to(dev)
        clone.reset_mission(c_text, milestone_frames=env.milestone_frames(ccfg.image_size).to(dev))
        # the clone is cached across episodes: every per-variant setting is set explicitly here
        clone.noise.N_xi = 1 if getattr(args, "fresh_noise", False) else ccfg.N_xi     # V1_FRESH: redraw each time
        clone.attenuation_in_guidance = not getattr(args, "legacy_attenuation", False)
        policy = LearnedChunkPolicy(env, clone, stage_a=args.stage_a, generator=g, backend=args.stage_a_backend,
                                    mode_source=args.mode, pin=getattr(args, "stage_a_pin", "latency"),
                                    shares=getattr(args, "stage_a_shares", "heard"))
        master = LearnedMaster(mstr, clone.rvq, clone.c_tilde, clone.tracker.active(clone.milestones),
                               generator=g) if args.mode == "master" else None
        H = ccfg.horizon
    if getattr(args, "gate", False):                     # baseline R0: serialized reservation
        policy = ReservationGate(policy, env)
    runner = CrossingRunner(env, policy, master, f_master=args.f_master, f_dec=args.f_dec, latency=args.latency,
                            packet_loss=args.packet_loss, generator=g,
                            executor_cfg=ExecutorConfig(safety=env.safety, H=H, v_hold=0.25))
    return env, policy, master, runner


def _chunk_velocity(vel: torch.Tensor, stamp: torch.Tensor, s: float, T_c: float) -> torch.Tensor:
    """World velocity of chunks ``vel (B, H, 3)`` stamped ``stamp (B,)`` at time ``s`` (linear between knots)."""
    H = vel.shape[1]
    t = torch.clamp((s - stamp) / T_c, 0.0, H - 1.0)
    i0 = torch.floor(t).long()
    i1 = torch.clamp(i0 + 1, max=H - 1)
    w = (t - i0.to(t.dtype)).unsqueeze(-1)
    ar = torch.arange(vel.shape[0])
    return (1 - w) * vel[ar, i0] + w * vel[ar, i1]


async def episode(args, seed: int) -> dict:
    env, policy, master, runner = build(args, seed)
    if getattr(args, "_bench", None) is not None:       # H1 benchmark instrumentation
        args._bench.attach(env, policy, master, runner)
    ex = runner.executor
    clock = VirtualClock()
    Tc = env.safety.T_c
    N = env.cfg.n_agents
    stats = {"interventions": 0, "braking_ticks": 0, "uplinks": 0, "downlinks": 0, "safety_packets": 0,
             "decisions": 0, "master_cycles": 0, "decide_ms": [], "master_ms": [], "agent_ticks": 0,
             "active_ticks": 0, "infeasible_ticks": 0, "max_uplink": 0, "max_downlink": 0,
             "uplink_bytes": 0, "downlink_bytes": 0, "plan_bytes_oob": 0,
             "switch_disc": [], "switch_disc_blend": [], "jerk_ss": 0.0, "jerk_n": 0,
             "psi0_min_pre": math.inf, "psi1_min_pre": math.inf, "onset_events": [], "stall_terminated": False}
    iv_all, iv_active = [], []          # Stage-B intervention ||u* - u^|| of non-braking agent-ticks
    shared = {"nbrs": runner._receive(0.0), "sigma_bar": torch.zeros(N, dtype=torch.float64),
              "done_at": None, "a_prev": None, "free_prev": None, "progress": []}
    runner._send(0.0)
    fp16 = bool(getattr(args, "plan_fp16", False))
    stall_window = float(getattr(args, "stall_window", 0.0) or 0.0)

    def publish(stamp: float, A: torch.Tensor, H_val: torch.Tensor) -> None:
        ch = Chunk.from_normalized(A.to(torch.float64), env.chunk_map(), YAW_RATE_SCALE,
                                   torch.full((A.shape[0],), stamp, dtype=torch.float64), H_val)
        buf = ex.buffer
        old_ok = buf.valid[buf.front, torch.arange(N)] & ~ex.fallback.active
        if bool(old_ok.any()):                         # S2: discontinuity between consecutive chunks
            vel_o, _, st_o, _, _ = buf.slot(buf.front)
            now = clock.now
            d0 = torch.linalg.vector_norm(_chunk_velocity(ch.velocity, ch.stamp, now, Tc)
                                          - _chunk_velocity(vel_o, st_o, now, Tc), dim=-1)
            dmax = d0.clone()
            for m in range(1, int(round(ex.config.T_bl / Tc)) + 1):
                s_m = now + m * Tc
                dmax = torch.maximum(dmax, torch.linalg.vector_norm(
                    _chunk_velocity(ch.velocity, ch.stamp, s_m, Tc) - _chunk_velocity(vel_o, st_o, s_m, Tc), dim=-1))
            stats["switch_disc"].extend(d0[old_ok].tolist())
            stats["switch_disc_blend"].extend(dmax[old_ok].tolist())
        ex.publish_chunk(torch.ones(A.shape[0], dtype=torch.bool), ch, clock.now)

    async def master_loop():
        if master is None:
            return
        k = 0
        while not clock.stopped:
            await clock.sleep_until(k / args.f_master, PRIO_MASTER)
            t0 = time.perf_counter()
            ups = policy.uplinks(clock.now, ex.flags)
            msgs = master.cycle(ups, clock.now, runner.ids, [1] * len(runner.ids))
            stats["master_ms"].append((time.perf_counter() - t0) * 1e3)
            stats["uplinks"] += len(ups)
            stats["downlinks"] += len(msgs)
            stats["uplink_bytes"] += sum(map(len, ups))
            stats["downlink_bytes"] += sum(map(len, msgs))
            stats["max_uplink"] = max([stats["max_uplink"], *map(len, ups)])
            stats["max_downlink"] = max([stats["max_downlink"], *map(len, msgs)])
            stats["master_cycles"] += 1
            t_rx = clock.now + args.link_latency
            if fp16 and getattr(master, "last_plan", None) is not None:
                # H4 / ablation A8: the plan vector in FP16 out of band; mode token and milestone in the packet
                plan = master.last_plan.half().float()
                stats["plan_bytes_oob"] = max(stats["plan_bytes_oob"], 2 * plan.shape[-1])
                clock.call_at(t_rx, PRIO_DELIVERY,
                              lambda m=msgs, t=t_rx, pl=plan: policy.on_downlink(m, t, plan_override=pl))
            else:
                clock.call_at(t_rx, PRIO_DELIVERY, lambda m=msgs, t=t_rx: policy.on_downlink(m, t))
            k += 1

    async def clone_loop():
        k = 0
        while not clock.stopped:
            await clock.sleep_until(k / args.f_dec, PRIO_CLONE)
            t0 = time.perf_counter()
            out = policy.decide(clock.now, shared["nbrs"])
            stats["decide_ms"].append((time.perf_counter() - t0) * 1e3)
            shared["sigma_bar"] = out["sigma_bar"].to(torch.float64)
            stamp = clock.now
            if k == 0:
                publish(stamp, out["A"], out["H_val"])        # the mission starts with a plan
            else:
                clock.call_at(stamp + args.latency, PRIO_DELIVERY,
                              lambda s=stamp, A=out["A"], h=out["H_val"]: publish(s, A, h))
            stats["decisions"] += 1
            k += 1

    def remaining() -> float:
        d = torch.linalg.vector_norm(env.goals - env.sim.p, dim=-1)
        return float(torch.where(torch.isnan(env.arrival), d, torch.zeros_like(d)).sum())

    async def executor_loop():
        n = 0
        while not clock.stopped:
            await clock.sleep_until(n * Tc, PRIO_EXECUTOR)
            s = n * Tc
            nbrs = runner._receive(s)
            shared["nbrs"] = nbrs
            n_events = len(ex.events)
            cmd = ex.tick(s, env.sim.p, env.sim.v, nbrs, sigma_bar=shared["sigma_bar"], keep_shares=True)
            free = ~cmd.braking
            stats["interventions"] += int(((cmd.intervention > 1e-3) & free).sum())
            stats["braking_ticks"] += int(cmd.braking.sum())
            stats["agent_ticks"] += int(cmd.braking.numel())
            stats["infeasible_ticks"] += int((~cmd.stage_b_ok).sum())
            on = free & (cmd.n_active > 0)
            stats["active_ticks"] += int(on.sum())
            iv_all.append(cmd.intervention[free])
            if bool(on.any()):
                iv_active.append(cmd.intervention[on])
            # H2: barrier values of the heard pairs before the first fallback, and at every onset
            S = cmd.shares
            heard = S.active | S.inactive_I1 | S.inactive_I2 | S.far
            if len(ex.events) > n_events:
                for e in ex.events[n_events:]:
                    i = e.agent
                    h_i = heard[i]
                    stats["onset_events"].append({
                        "agent": i, "time": round(e.time, 3), "cause": e.cause, "certified": bool(e.certified),
                        "margin": e.min_margin if math.isfinite(e.min_margin) else None,
                        "psi0": float(S.psi0[i][h_i].min()) if bool(h_i.any()) else None,
                        "psi1": float(S.psi1[i][h_i].min()) if bool(h_i.any()) else None})
            if not ex.events and bool(heard.any()):
                stats["psi0_min_pre"] = min(stats["psi0_min_pre"], float(S.psi0[heard].min()))
                stats["psi1_min_pre"] = min(stats["psi1_min_pre"], float(S.psi1[heard].min()))
            # S2: jerk of the executed acceleration between consecutive free ticks
            if shared["a_prev"] is not None:
                both = free & shared["free_prev"]
                if bool(both.any()):
                    j = torch.linalg.vector_norm(cmd.acceleration - shared["a_prev"], dim=-1)[both] / Tc
                    stats["jerk_ss"] += float((j * j).sum())
                    stats["jerk_n"] += int(both.sum())
            shared["a_prev"], shared["free_prev"] = cmd.acceleration.clone(), free.clone()
            env.sim.step(cmd.acceleration, cmd.position)
            env.update_metrics()
            runner._send(s + Tc)
            stats["safety_packets"] += N
            if env.all_arrived:
                shared["done_at"] = shared["done_at"] if shared["done_at"] is not None else s
                if s - shared["done_at"] >= 0.5:
                    clock.stopped = True
            elif stall_window > 0 and n % 100 == 0:
                # no net progress over the window: a deadlock or an oscillatory standoff (S3)
                shared["progress"].append((s, remaining()))
                old = [r for t, r in shared["progress"] if t <= s - stall_window]
                if old and old[-1] - shared["progress"][-1][1] < 0.5:
                    stats["stall_terminated"] = True
                    clock.stopped = True
            n += 1

    wall = time.perf_counter()
    tasks = start_loops(clock, master_loop, clone_loop, executor_loop)
    await asyncio.sleep(0)                    # every loop registers its first wake-up
    await clock.drive(args.t_max)
    await join_loops(tasks)                   # a loop that died raises here instead of ending as a quiet stall
    causes = {}
    for e in ex.events:
        causes[e.cause] = causes.get(e.cause, 0) + 1
    out = {
        "seed": seed, "success": env.all_arrived and env.collisions == 0,
        "makespan": float(env.arrival.max()) if env.all_arrived else math.nan,
        "arrived": int((~torch.isnan(env.arrival)).sum()), "d_min": env.d_min, "collisions": env.collisions,
        "fallbacks": len(ex.events), "fallback_certified": sum(e.certified for e in ex.events),
        "fallback_causes": causes, "sim_time": clock.now, "wall": time.perf_counter() - wall,
        "tick_ms": ex.latency_stats(), **stats,
        "_iv": torch.cat(iv_all) if iv_all else torch.zeros(0, dtype=torch.float64),
        "_iv_active": torch.cat(iv_active) if iv_active else torch.zeros(0, dtype=torch.float64),
    }
    for k in ("psi0_min_pre", "psi1_min_pre"):
        out[k] = None if not math.isfinite(out[k]) else out[k]
    if master is not None and getattr(master, "u_g", None) is not None:
        out["u_g"] = int(master.u_g[0]) if torch.is_tensor(master.u_g) else int(master.u_g)
    if isinstance(policy, ReservationGate):
        out["gate_max_inside"] = policy.max_inside
        out["gate_admissions"] = [a for _, a in policy.admissions]
    if hasattr(policy, "timing"):                      # trained clones: decision-time split and Stage-A counters
        out["timing"] = policy.timing
        out["stage_a"] = dict(policy.stage_a_stats)
        out["modes"] = policy.clone.u_M.tolist()
        out["heard_per_cycle"] = list(getattr(master, "n_present", []))
    return out


# ---------------------------------------------------------------------------
# Task T2: dual-arm assembly
# ---------------------------------------------------------------------------
def build_t2(args, seed: int):
    from cma_vpa.envs import (AssemblyConfig, AssemblyModeMaster, AssemblyRunner, DualArmAssemblyEnv,
                              ExpertAssemblyPolicy, LearnedAssemblyMaster, LearnedAssemblyPolicy)

    g = torch.Generator().manual_seed(seed + 17)
    if args.policy == "expert":
        env = DualArmAssemblyEnv(AssemblyConfig(instruction=args.instruction, occlusion=args.occlusion, seed=seed))
        policy = ExpertAssemblyPolicy(env, mode_source="master" if args.mode == "master" else "independent",
                                      generator=g)
        master = AssemblyModeMaster(env, g) if args.mode == "master" else None
    else:
        clone, mstr, _ = load_networks(args.checkpoint, args.device)
        ccfg = clone.cfg
        if ccfg.action_dim != 7:
            raise SystemExit("--task t2 --policy learned needs an arm checkpoint (CloneConfig.arm(), d_a = 7)")
        clone.solver.K = args.K or ccfg.K            # the clone is cached across episodes: set every setting here
        clone.attenuation_in_guidance = True
        env = DualArmAssemblyEnv(AssemblyConfig(instruction=args.instruction, occlusion=args.occlusion, seed=seed,
                                                image_size=ccfg.image_size))
        policy = LearnedAssemblyPolicy(env, clone, g, stage_a=bool(args.stage_a), backend=args.stage_a_backend,
                                       mode_source=args.mode, pin=getattr(args, "stage_a_pin", "latency"),
                                       shares=getattr(args, "stage_a_shares", "heard"))
        master = LearnedAssemblyMaster(mstr, clone.rvq, clone.c_tilde, clone.tracker.active(clone.milestones), 1,
                                       generator=g) if args.mode == "master" else None
    runner = AssemblyRunner(env, policy, master, f_master=args.f_master, f_dec=args.f_dec, latency=args.latency,
                            packet_loss=args.packet_loss, stage_b=not args.no_stage_b, generator=g)
    return env, policy, master, runner


async def episode_t2(args, seed: int) -> dict:
    env, policy, master, runner = build_t2(args, seed)
    ex = runner.executor
    clock = VirtualClock()
    Tc = env.T_c
    stats = {"active_ticks": 0, "infeasible": 0, "braking_ticks": 0, "arm_ticks": 0, "downlinks": 0, "uplinks": 0,
             "safety_packets": 0, "decisions": 0, "master_cycles": 0, "decide_ms": [], "master_ms": [],
             "uplink_bytes": 0, "downlink_bytes": 0, "max_uplink": 0, "max_downlink": 0, "plan_bytes_oob": 0}
    iv_all, iv_active = [], []      # sphere-level Stage-B intervention ||J_c (u* - u^)|| of non-braking arm-ticks
    shared = {"nbrs": runner._receive(0.0)}
    runner._send(0.0)
    flat = runner._flat
    fp16 = bool(getattr(args, "plan_fp16", False))
    learned_master = bool(getattr(master, "uses_uplinks", False))

    async def master_loop():
        if master is None:
            return
        k = 0
        while not clock.stopped:
            await clock.sleep_until(k / args.f_master, PRIO_MASTER)
            t0 = time.perf_counter()
            if learned_master:
                ups = policy.uplinks(clock.now, ex.flags)
                msgs = master.cycle(clock.now, ups)
                stats["uplinks"] += len(ups)
                stats["uplink_bytes"] += sum(map(len, ups))
                stats["max_uplink"] = max([stats["max_uplink"], *map(len, ups)])
            else:
                msgs = master.cycle(clock.now)
            stats["master_ms"].append((time.perf_counter() - t0) * 1e3)
            sent = [m for per_env in msgs for m in per_env]
            stats["downlinks"] += len(sent)
            stats["downlink_bytes"] += sum(map(len, sent))
            stats["max_downlink"] = max([stats["max_downlink"], *map(len, sent)])
            stats["master_cycles"] += 1
            t_rx = clock.now + args.link_latency
            if fp16 and getattr(master, "last_plan", None) is not None:
                # the plan vector in FP16 out of band; the role token stays in the 36-byte downlink
                plan = master.last_plan.half().float()
                stats["plan_bytes_oob"] = max(stats["plan_bytes_oob"], 2 * plan.shape[-1])
                clock.call_at(t_rx, PRIO_DELIVERY,
                              lambda m=msgs, t=t_rx, pl=plan: policy.on_downlink(m, t, plan_override=pl))
            else:
                clock.call_at(t_rx, PRIO_DELIVERY, lambda m=msgs, t=t_rx: policy.on_downlink(m, t))
            k += 1

    async def clone_loop():
        k = 0
        while not clock.stopped:
            await clock.sleep_until(k / args.f_dec, PRIO_CLONE)
            t0 = time.perf_counter()
            out = policy.decide(clock.now, shared["nbrs"])
            stats["decide_ms"].append((time.perf_counter() - t0) * 1e3)
            stamp = clock.now
            if k == 0:
                runner._publish(stamp, out["A"], out["H_val"])
            else:
                clock.call_at(stamp + args.latency, PRIO_DELIVERY,
                              lambda s=stamp, A=out["A"], h=out["H_val"]: runner._publish(s, A, h))
            stats["decisions"] += 1
            k += 1

    async def executor_loop():
        n = 0
        while not clock.stopped:
            await clock.sleep_until(n * Tc, PRIO_EXECUTOR)
            s = n * Tc
            sim = env.sim
            nbr = runner._receive(s)
            shared["nbrs"] = nbr
            cmd = ex.tick(s, flat(sim.p), flat(sim.R), flat(sim.v), flat(sim.w), nbr)
            twist = cmd.twist if not args.no_stage_b else torch.cat([flat(sim.v), flat(sim.w)], -1) + Tc * cmd.u_hat
            _, _, term, trunc, _ = env.step(env.to_action(twist.view(-1, 2, 6), cmd.gripper.view(-1, 2)))
            free = ~cmd.braking
            on = free & (cmd.n_active > 0)
            stats["active_ticks"] += int(on.sum())
            stats["infeasible"] += int((~cmd.stage_b_ok).sum())
            stats["braking_ticks"] += int(cmd.braking.sum())
            stats["arm_ticks"] += int(cmd.braking.numel())
            iv_all.append(cmd.sphere_intervention[free])
            if bool(on.any()):
                iv_active.append(cmd.sphere_intervention[on])
            runner._send(s + Tc)
            stats["safety_packets"] += sum(len(p) for p in runner.inflight)
            if bool((term | trunc).all()):
                clock.stopped = True
            n += 1

    wall = time.perf_counter()
    tasks = start_loops(clock, master_loop, clone_loop, executor_loop)
    await asyncio.sleep(0)
    await clock.drive(min(float(args.t_max), env.cfg.max_episode_steps * Tc))     # T2 episodes end at 40 s
    await join_loops(tasks)
    ev = env.evaluate()
    iv = torch.cat(iv_all) if iv_all else torch.zeros(0, dtype=torch.float64)
    iv_on = torch.cat(iv_active) if iv_active else torch.zeros(0, dtype=torch.float64)
    ticks = max(1, round(clock.now / Tc) + 1)
    out = {"seed": seed, "instruction": args.instruction, "occlusion": args.occlusion,
           "success": bool(ev["success"][0]), "fail": bool(ev["fail"][0]),
           "assembly_time": float(env.success_time[0]), "collision": bool(env.collided[0]),
           "n_placed": int(env.n_placed[0]), "first_placed": int(env.first_placed[0]),
           "min_clearance": float(env.min_clearance[0]), "min_proximal": float(env.min_proximal_clearance[0]),
           "intervention_p95": float(iv.quantile(0.95)) if iv.numel() else 0.0,
           "infeasible_pct": 100.0 * stats["infeasible"] / (2 * ticks), "fallbacks": len(ex.events),
           "sim_time": clock.now, "wall": time.perf_counter() - wall, "tick_ms": ex.latency_stats(),
           "roles": master.u_g.tolist() if master is not None and getattr(master, "u_g", None) is not None else None,
           **stats, "_iv": iv, "_iv_active": iv_on}
    if hasattr(policy, "timing"):                      # trained clones: decision-time split and Stage-A counters
        out["timing"] = policy.timing
        out["stage_a"] = dict(policy.stage_a_stats)
        out["modes"] = policy.clone.u_M.tolist()
    if master is not None and getattr(master, "u_g", None) is not None:
        out["u_g"] = int(master.u_g.reshape(-1)[0])
    return out


def report_t2(args, results: List[dict]) -> None:
    for r in results:
        t = f"{r['assembly_time']:.2f} s" if math.isfinite(r["assembly_time"]) else \
            f"n/a ({r['n_placed']}/2 placed{', wrong order' if r['fail'] else ''})"
        print(f"\nepisode seed {r['seed']}: {'SUCCESS' if r['success'] else 'FAILURE'}")
        print(f"  assembly time             {t}")
        print(f"  collision (arm-arm)       {r['collision']}")
        print(f"  min sphere clearance      {r['min_clearance']:.3f} m (end effectors), "
              f"{r['min_proximal']:.3f} m (proximal links)")
        print(f"  Stage-B intervention p95  {r['intervention_p95']:.2f} m/s^2 over {r['active_ticks']} active arm-ticks")
        print(f"  infeasible ticks          {r['infeasible_pct']:.3f} %; fallback onsets {r['fallbacks']}; "
              f"braking {r['braking_ticks']} arm-ticks")
        print(f"  loops                     {r['master_cycles']} master cycles, {r['decisions']} clone decisions in "
              f"{r['sim_time']:.2f} s simulated ({r['wall']:.1f} s wall)")
        if r["tick_ms"]:
            print(f"  executor tick (2 arms)    p50 {r['tick_ms']['p50']:.2f} ms, p99 {r['tick_ms']['p99']:.2f} ms")
        if r["decide_ms"]:
            print(f"  clone decision (2 arms)   median {statistics.median(r['decide_ms']):.2f} ms")
        sim = max(r["sim_time"], 1e-9)
        print(f"  traffic                   downlink {r['downlinks'] * DOWNLINK_SIZE / sim:.0f} B/s, safety channel "
              f"{r['safety_packets'] * SAFETY_SIZE / sim:.0f} B/s (one packet per sphere)")
    if len(results) > 1:
        ok = [r for r in results if r["success"]]
        line = f"\nsummary over {len(results)} episodes: success {len(ok)}/{len(results)}"
        if ok:
            line += f", assembly time mean {statistics.mean(r['assembly_time'] for r in ok):.2f} s"
        line += f", collisions {sum(r['collision'] for r in results)}, fallbacks {sum(r['fallbacks'] for r in results)}"
        print(line)


# ---------------------------------------------------------------------------
# trained-network evaluation suite (Section 7: V1, V0 and the independent-mode ablation)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Task T1 evaluation suite (Section 7.3 - 7.5)
# ---------------------------------------------------------------------------
#: variant -> (description, settings applied on top of the cell)
T1_VARIANTS: Dict[str, tuple] = {
    "V1": ("trained master + clones, K = 2, Stage A (nu = 0.5, 1) + Stage B, sampled joint mode",
           {"mode": "master", "stage_a": True}),
    "V0": ("the same without flow guidance (nu_k = 0): Stage B only", {"mode": "master", "stage_a": False}),
    "IND": ("trained clones, independent per-agent mode tokens, null plan (Proposition 7)",
            {"mode": "independent", "stage_a": True}),
    "R0": ("V1 behind a serialized reservation of the 5 m conflict sphere, first come, first served",
           {"mode": "master", "stage_a": True, "gate": True}),
    "V1_FP16": ("V1 with unquantized plans: the plan vector in FP16 out of band, mode token and milestone in the "
                "36-byte downlink", {"mode": "master", "stage_a": True, "plan_fp16": True}),
    "V1_FRESH": ("V1 with fresh flow noise at every decision (no noise persistence)",
                 {"mode": "master", "stage_a": True, "fresh_noise": True}),
    "V1_LEGACY": ("V1 with the Stage A of the first release: knot 0 free, only the shares Stage B finds active at "
                  "the reference, attenuation after the projection",
                  {"mode": "master", "stage_a": True, "stage_a_pin": "none", "stage_a_shares": "active",
                   "legacy_attenuation": True}),
    "EXP": ("privileged expert with the master's mode token (reference, not a trained network)",
            {"mode": "master", "policy": "expert"}),
}
#: cells where the barrier is challenged harder than in T1 (N=8, W1), for S1. The speed limit v_h is not one
#: of their factors: it sets the expert's cruise speed (and the stopping distance of R0), while trained clones
#: fly at the speed they learned, so a larger v_h does not tighten a cell for them.
TIGHT_CELLS = {"n8w2": ("T1 N=8 W2", {"agents": 8, "wind": "W2", "v_h": 5.0}),
               "n12w1": ("T1 N=12 W1 (zero-shot team size)", {"agents": 12, "wind": "W1", "v_h": 5.0})}


def tight_cells(spec: str) -> List[str]:
    """Keys of ``--tight-cells``: a comma-separated subset of :data:`TIGHT_CELLS`, or ``none``."""
    keys = [k.strip() for k in (spec or "").split(",") if k.strip() and k.strip() != "none"]
    bad = [k for k in keys if k not in TIGHT_CELLS]
    if bad:
        raise SystemExit(f"--tight-cells: unknown cell(s) {bad}; choose from {sorted(TIGHT_CELLS)} or none")
    return keys


def suite_plan(args) -> List[dict]:
    """The cells, their variants and episode counts of ``--eval-suite t1``."""
    E = args.episodes
    jit = {"angle_jitter": args.angle_jitter, "z_jitter": args.z_jitter}
    main = ["V1", "V0", "IND", "V1_FP16", "V1_FRESH"]
    if args.legacy_row:
        main.append("V1_LEGACY")
    if args.with_expert:
        main.append("EXP")
    plan = [{"key": "main", "label": "T1 N=8 W1", "cfg": {"agents": 8, "wind": "W1", "v_h": 5.0, **jit},
             "variants": {v: E for v in main}}]
    plan[0]["variants"]["R0"] = args.episodes_r0 if args.episodes_r0 is not None else max(4, E // 4)
    n_d = args.episodes_diag if args.episodes_diag is not None else max(4, E // 2)
    plan.append({"key": "diag", "label": f"N=2 exact antipodal {args.diag_wind}",
                 "cfg": {"agents": 2, "wind": args.diag_wind, "v_h": 5.0, "angle_jitter": 0.0, "z_jitter": 0.0},
                 "variants": {v: n_d for v in ("V1", "V0", "IND")}})
    n_t = args.episodes_tight if args.episodes_tight is not None else max(4, E // 4)
    for key in tight_cells(args.tight_cells):
        label, cfg = TIGHT_CELLS[key]
        plan.append({"key": f"tight:{key}", "label": label, "cfg": {**cfg, **jit},
                     "variants": {v: n_t for v in ("V1", "V0")}})
    return plan


def _plain(v):
    """``v`` with every tensor, at any depth, as a Python number or list."""
    if torch.is_tensor(v):
        return v.item() if v.dim() == 0 else v.tolist()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_plain(x) for x in v)
    return v


def _portable(r: dict) -> dict:
    """An episode result without tensors: NumPy arrays for the per-tick series (keys with a leading underscore),
    Python numbers and lists elsewhere, so that it crosses a process pool without shared-memory handles."""
    import numpy as np

    return {k: (v.detach().cpu().numpy().astype(np.float64) if k.startswith("_") and torch.is_tensor(v)
                else _plain(v)) for k, v in r.items()}


def _suite_init(checkpoint: str, device: str, threads: int) -> None:
    torch.set_num_threads(max(1, threads))
    if checkpoint:
        load_networks(checkpoint, device)          # once per worker process


def _suite_job(job: dict) -> dict:
    a = argparse.Namespace(**job["args"])
    run = episode_t2 if job["args"].get("task") == "t2" else episode
    return _portable(asyncio.run(run(a, job["seed"])))


def _hms(seconds: float) -> str:
    s = int(round(max(0.0, seconds)))
    m, s = divmod(s, 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


def run_suite_jobs(jobs: List[dict], workers: int, checkpoint: str, device: str) -> List[dict]:
    """Episodes of the suite, in job order, in ``workers`` spawned processes (or here for ``workers <= 1``)."""
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    import multiprocessing as mp

    n = len(jobs)
    results: List[Optional[dict]] = [None] * n
    t0, t_last, step = time.perf_counter(), time.perf_counter(), max(1, math.ceil(n / 10))
    nxt = [step]

    def progress(done: int, force: bool = False) -> None:
        nonlocal t_last
        now = time.perf_counter()
        if not (force or done >= nxt[0] or now - t_last >= 60.0):
            return
        while nxt[0] <= done:
            nxt[0] += step
        t_last = now
        wall = now - t0
        eta = wall / done * (n - done) if done else math.nan
        print(f"[eval] {done}/{n} episodes ({100 * done / n:.0f}%), {_hms(wall)} elapsed"
              + (f", ETA {_hms(eta)}" if done else ""), flush=True)

    if workers <= 1:
        _suite_init(checkpoint, device, torch.get_num_threads())
        for i, job in enumerate(jobs):
            results[i] = _suite_job(job)
            progress(i + 1)
        return results
    # longest expected episodes first, so that no long episode starts last (results stay in job order)
    order = sorted(range(n), key=lambda i: -jobs[i].get("cost", 1.0))
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_suite_init,
                             initargs=(checkpoint, device, 1))
    try:
        pending = {ex.submit(_suite_job, jobs[i]): i for i in order}
        done = 0
        while pending:
            finished, _ = wait(pending, timeout=max(0.05, 60.0 - (time.perf_counter() - t_last)),
                               return_when=FIRST_COMPLETED)
            for fut in finished:
                results[pending.pop(fut)] = fut.result()
                done += 1
            progress(done, force=not finished)
    except BaseException:
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return results


def _cat(results: List[dict], key: str):
    import numpy as np

    arrs = [np.asarray(r[key], dtype=np.float64) for r in results]
    return np.concatenate(arrs) if arrs else np.zeros(0)


def summarize_t1(results: List[dict], n_agents: int) -> dict:
    """Aggregate episodes of one (cell, variant) into the metrics of Section 7.4."""
    from cma_vpa.evaluation import clopper_pearson_upper, quantile, wilson_interval

    n = len(results)
    ok = [r for r in results if r["success"]]
    iv, iv_on = _cat(results, "_iv"), _cat(results, "_iv_active")
    ticks = sum(r["agent_ticks"] for r in results)
    feas = [r for r in results if r["infeasible_ticks"] == 0]
    onsets = [e for r in results for e in r["onset_events"]]
    coll = sum(r["collisions"] > 0 for r in results)
    succ = sum(r["success"] for r in results)
    mk = [r["makespan"] for r in ok]
    pre0 = [r["psi0_min_pre"] for r in results if r["psi0_min_pre"] is not None]
    pre1 = [r["psi1_min_pre"] for r in results if r["psi1_min_pre"] is not None]
    jn = sum(r["jerk_n"] for r in results)
    disc = [x for r in results for x in r["switch_disc"]]
    disc_b = [x for r in results for x in r["switch_disc_blend"]]
    cycles = sum(r["uplinks"] for r in results), sum(r["downlinks"] for r in results)
    row = {
        "episodes": n, "seeds": [r["seed"] for r in results],
        "SR": succ / n, "SR_wilson95": wilson_interval(succ, n),
        "CR": coll / n, "CR_ucb95": clopper_pearson_upper(coll, n),
        "episodes_stage_b_feasible": len(feas),
        "CR_feasible": (sum(r["collisions"] > 0 for r in feas) / len(feas)) if feas else math.nan,
        "stall_rate": sum((r["collisions"] == 0) and (r["arrived"] < n_agents) for r in results) / n,
        "stall_terminated": sum(bool(r["stall_terminated"]) for r in results),
        "arrived_fraction": sum(r["arrived"] for r in results) / (n * n_agents),
        "d_min_min": min(r["d_min"] for r in results), "d_min_mean": sum(r["d_min"] for r in results) / n,
        "makespan_mean": sum(mk) / len(mk) if mk else math.nan,
        "makespan_sd": statistics.stdev(mk) if len(mk) > 1 else math.nan,
        "stage_b_intervention_mean": float(iv.mean()) if iv.size else math.nan,
        "stage_b_intervention_p95": quantile(iv, 0.95),
        "stage_b_active_ticks": int(sum(r["active_ticks"] for r in results)),
        "stage_b_active_fraction": sum(r["active_ticks"] for r in results) / max(1, ticks),
        "stage_b_intervention_active_median": quantile(iv_on, 0.5) if iv_on.size else math.nan,
        "stage_b_intervention_active_mean": float(iv_on.mean()) if iv_on.size else math.nan,
        "stage_b_intervention_active_p95": quantile(iv_on, 0.95) if iv_on.size else math.nan,
        "stage_b_infeasible_fraction": sum(r["infeasible_ticks"] for r in results) / max(1, ticks),
        "fallback_rate": sum(r["braking_ticks"] for r in results) / max(1, ticks),
        "fallback_onsets": len(onsets),
        "fallback_in_envelope_fraction": (sum(e["certified"] for e in onsets) / len(onsets)) if onsets else math.nan,
        "onset_psi0_min": min((e["psi0"] for e in onsets if e["psi0"] is not None), default=None),
        "onset_psi1_min": min((e["psi1"] for e in onsets if e["psi1"] is not None), default=None),
        "psi0_min_before_fallback": min(pre0) if pre0 else None,
        "psi1_min_before_fallback": min(pre1) if pre1 else None,
        "rms_jerk": math.sqrt(sum(r["jerk_ss"] for r in results) / jn) if jn else math.nan,
        "switch_disc_median": quantile(disc, 0.5), "switch_disc_p95": quantile(disc, 0.95),
        "switch_disc_blend_median": quantile(disc_b, 0.5), "switch_disc_blend_p95": quantile(disc_b, 0.95),
        "max_uplink_bytes": max(r["max_uplink"] for r in results),
        "max_downlink_bytes": max(r["max_downlink"] for r in results),
        "mean_uplink_bytes": sum(r["uplink_bytes"] for r in results) / cycles[0] if cycles[0] else math.nan,
        "mean_downlink_bytes": sum(r["downlink_bytes"] for r in results) / cycles[1] if cycles[1] else math.nan,
        "plan_bytes_out_of_band": max(r["plan_bytes_oob"] for r in results),
        "executor_tick_ms_p99": max((r["tick_ms"].get("p99", math.nan) for r in results if r["tick_ms"]),
                                    default=math.nan),
    }
    row["collision_episodes"] = [
        {"seed": r["seed"], "d_min": r["d_min"], "stage_b_infeasible_ticks": r["infeasible_ticks"],
         "fallback_onsets": len(r["onset_events"]),
         "onsets_outside_eq41": sum(not e["certified"] for e in r["onset_events"]),
         "first_onset": r["onset_events"][0] if r["onset_events"] else None}
        for r in results if r["collisions"] > 0]
    if any("gate_max_inside" in r for r in results):
        row["gate_max_inside"] = max(r.get("gate_max_inside", 0) for r in results)
    tm = [r["timing"] for r in results if "timing" in r]
    if tm:
        cat = {k: [v for t in tm for v in t[k]] for k in tm[0]}
        tdec = [a + b + c for a, b, c in zip(cat["network_ms"], cat["build_ms"], cat["qp_ms"])]
        sa = [r["stage_a"] for r in results]
        proj = sum(s["guided"] + s["unguided"] for s in sa)
        row.update({
            "T_dec_ms_p50": quantile(tdec, 0.5), "T_dec_ms_p95": quantile(tdec, 0.95),
            "stage_a_qp_ms_p50": quantile(cat["qp_ms"], 0.5), "stage_a_qp_ms_p95": quantile(cat["qp_ms"], 0.95),
            "stage_a_backend": next((s["backend"] for s in sa if s["backend"]), None),
            "stage_a_unguided_fraction": (sum(s["unguided"] for s in sa) / proj) if proj else math.nan,
            "stage_a_native_fallbacks": sum(s["native_fallbacks"] for s in sa),
        })
    return row


# ---------------------------------------------------------------------------
# H1: isolated latency benchmark (Table 7)
# ---------------------------------------------------------------------------
class _ModuleTimer:
    """Wall time of the four networks of DECIDE (encoder, selector, predictor, solver field), synchronized."""

    NAMES = ("t_E", "t_h", "t_P", "t_v")

    def __init__(self, clone, sync: Callable[[], None]):
        self.sync, self.events, self._t0, self.handles = sync, [], {}, []
        for name, mod in zip(self.NAMES, (clone.encoder, clone.selector, clone.predictor, clone.field)):
            self.handles.append(mod.register_forward_pre_hook(self._pre(name)))
            self.handles.append(mod.register_forward_hook(self._post(name)))

    def _pre(self, name):
        def hook(module, inputs):
            self.sync()
            self._t0[name] = time.perf_counter()
        return hook

    def _post(self, name):
        def hook(module, inputs, output):
            self.sync()
            self.events.append((name, (time.perf_counter() - self._t0[name]) * 1e3))
        return hook

    def take(self) -> Dict[str, float]:
        out = {k: 0.0 for k in self.NAMES}
        for k, v in self.events:
            out[k] += v
        self.events = []
        return out

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


class H1Bench:
    """Instruments one V1 episode: team decisions, batch-one shadow decisions of agent 0, and Stage B of agent 0.

    The shadow clone is a copy of the trained clone with a mission of one agent; at
    every decision it replays agent 0's inputs (frame, proprioception, goal offset
    and its own ``P_t``), so ``T_dec`` is measured at batch size one on realistic
    inputs, as Hypothesis H1 states it. Stage B is timed for agent 0 alone on one
    CPU thread (each vehicle runs its own executor).
    """

    def __init__(self, clone):
        import copy as _copy

        self.dev = clone.mu_z.device
        self.sync = (lambda: torch.cuda.synchronize(self.dev)) if self.dev.type == "cuda" else (lambda: None)
        self.shadow = _copy.deepcopy(clone)
        self.team_timer = _ModuleTimer(clone, self.sync)
        self.single_timer = _ModuleTimer(self.shadow, self.sync)
        self.rec = {"team": [], "single": [], "stage_b": [], "stage_b_shares": [], "stage_b_qp": [],
                    "stage_b_active": [], "exec_tick": []}
        self.g = torch.Generator().manual_seed(4242)

    def attach(self, env, policy, master, runner) -> None:
        from cma_vpa.models import HashedTextEmbedder
        from cma_vpa.safety.margins import reciprocal_shares
        from cma_vpa.safety.qp_solvers import solve_stage_b_qp

        clone, shadow = policy.clone, self.shadow
        cfg = clone.cfg
        shadow.reset_mission(HashedTextEmbedder(cfg.text_dim)(INSTRUCTION).to(self.dev),
                             milestone_frames=env.milestone_frames(cfg.image_size)[:1].to(self.dev))
        shadow.solver.K = clone.solver.K
        shadow.noise.N_xi = clone.noise.N_xi
        shadow.attenuation_in_guidance = clone.attenuation_in_guidance
        rec, sync, timer = self.rec, self.sync, self.team_timer
        decide = policy.decide

        def team_decide(now, nbrs=None):
            timer.take()
            out = decide(now, nbrs)
            mods, tm = timer.take(), policy.timing
            rec["team"].append({**mods, "t_PiA": tm["qp_ms"][-1], "build": tm["build_ms"][-1],
                                "render": tm["render_ms"][-1], "decide": tm["decide_ms"][-1]})
            return out

        policy.decide = team_decide

        def observer(frames, s_t, rel_goal, now, poly, kw):
            shadow.set_dispatched(clone.a_bar[:1])
            sub, build_ms = None, 0.0
            if poly is not None:
                tb = time.perf_counter()
                sub = policy.rebuild_one(0) if hasattr(policy, "rebuild_one") else poly.take(torch.tensor([0]))
                build_ms = (time.perf_counter() - tb) * 1e3
            self.single_timer.take()
            sync()
            t0 = time.perf_counter()
            out = shadow.decide(frames[:1].to(self.dev), s_t[:1].to(self.dev), rel_goal[:1].to(self.dev), now,
                                polytope=sub, generator=self.g, guidance_kw=kw or None)
            sync()
            wall = (time.perf_counter() - t0) * 1e3
            mods = self.single_timer.take()
            qp = out.guided.qp_ms if out.guided is not None else 0.0
            rec["single"].append({**mods, "t_PiA": qp, "build": build_ms, "decide": wall + build_ms})

        policy.observer = observer
        ex = runner.executor
        project = ex._project
        self.stage_b_backend = ex.stage_b_backend
        native = self.stage_b_backend == "native"
        tbuf = np.zeros(2)

        def timed_project(dp_hat, dv_hat, D, heard, u_hat):
            # agent 0 alone, as its own executor would: the shares of Eq. (27), then the projection of Eq. (34)
            if native:
                t0 = time.perf_counter()
                _, r1 = native_qp.stage_b(dp_hat[:1], dv_hat[:1], D[:1], heard[:1], u_hat[:1], ex.lam[:1], ex.cfg,
                                          max_sweeps=ex.config.max_sweeps, timing=tbuf)
                dt = (time.perf_counter() - t0) * 1e3
                rec["stage_b"].append(dt)
                rec["stage_b_shares"].append(float(tbuf[0]) * 1e3)      # inside the kernel
                rec["stage_b_qp"].append(float(tbuf[1]) * 1e3)
                if int(r1.n_active[0]) > 0:
                    rec["stage_b_active"].append(dt)
                return project(dp_hat, dv_hat, D, heard, u_hat)
            t0 = time.perf_counter()
            S1 = reciprocal_shares(dp_hat[:1], dv_hat[:1], D[:1], ex.cfg, heard=heard[:1])
            t1 = time.perf_counter()
            r1 = solve_stage_b_qp(u_hat[:1], S1.g, S1.zeta, S1.active, ex.cfg.u_inf, lam0=ex.lam[:1],
                                  max_sweeps=ex.config.max_sweeps)
            t2 = time.perf_counter()
            rec["stage_b"].append((t2 - t0) * 1e3)
            rec["stage_b_shares"].append((t1 - t0) * 1e3)
            rec["stage_b_qp"].append((t2 - t1) * 1e3)
            if int(r1.n_active[0]) > 0:
                rec["stage_b_active"].append((t2 - t0) * 1e3)
            return project(dp_hat, dv_hat, D, heard, u_hat)

        ex._project = timed_project
        self._executor = ex

    def finish_episode(self) -> None:
        self.rec["exec_tick"].extend(self._executor.tick_ms)

    def report(self, K: int, batch: int) -> dict:
        from cma_vpa.evaluation import summary_quantiles

        def block(rows: List[dict]) -> dict:
            tdec = [r["t_E"] + r["t_h"] + r["t_P"] + r["t_v"] + r["t_PiA"] for r in rows]
            return {"T_dec": summary_quantiles(tdec),
                    "t_E": summary_quantiles([r["t_E"] for r in rows]),
                    "t_h_plus_t_P": summary_quantiles([r["t_h"] + r["t_P"] for r in rows]),
                    "K_t_v": summary_quantiles([r["t_v"] for r in rows]),
                    "K_t_PiA": summary_quantiles([r["t_PiA"] for r in rows]),
                    "P_t_build": summary_quantiles([r["build"] for r in rows]),
                    "T_dec_plus_build": summary_quantiles([t + r["build"] for t, r in zip(tdec, rows)]),
                    "decide_wall": summary_quantiles([r["decide"] for r in rows])}

        r = self.rec
        return {"device": str(self.dev), "K": K, "team_batch": batch, "decisions": len(r["single"]),
                "stage_b_backend": getattr(self, "stage_b_backend", "torch"),
                "single_clone": block(r["single"]), "team": block(r["team"]),
                "stage_b_per_agent_ms": summary_quantiles(r["stage_b"]),
                "stage_b_shares_ms": summary_quantiles(r["stage_b_shares"]),
                "stage_b_qp_ms": summary_quantiles(r["stage_b_qp"]),
                "stage_b_per_agent_active_ms": summary_quantiles(r["stage_b_active"]),
                "executor_tick_team_ms": summary_quantiles(r["exec_tick"]),
                "torch_threads": torch.get_num_threads()}

    def close(self) -> None:
        self.team_timer.remove()
        self.single_timer.remove()


def benchmark_h1(args, cell_cfg: dict, episodes: int, min_decisions: int = 0) -> dict:
    """V1 episodes of ``cell_cfg`` alone, instrumented by :class:`H1Bench` (one CPU thread): at least
    ``episodes`` of them, more until ``min_decisions`` batch-one decisions are recorded (at most
    ``max(episodes, 8)`` in all), so that the 99th-percentile bounds of H1 are decided."""
    clone, _, _ = load_networks(args.checkpoint, args.device)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                       # H1 states t_Pi^B on one CPU core
    bench = H1Bench(clone)
    a = copy.copy(args)
    for k, v in {"policy": "learned", **cell_cfg, **T1_VARIANTS["V1"][1], "_bench": bench, "stall_window": 0.0}.items():
        setattr(a, k, v)
    try:
        k = 0
        while k < episodes or (len(bench.rec["single"]) < min_decisions and k < max(episodes, 8)):
            asyncio.run(episode(a, args.seed + 1000 + k))
            bench.finish_episode()
            k += 1
            if not bench.rec["single"] or not bench.rec["team"]:
                raise RuntimeError("H1 benchmark: an episode ran without a recorded decision")
        rep = bench.report(clone.solver.K, cell_cfg["agents"])
        rep["episodes"] = k
        return rep
    finally:
        bench.close()
        torch.set_num_threads(threads)


# ---------------------------------------------------------------------------
# hypotheses
# ---------------------------------------------------------------------------
def _verdict(ok: Optional[bool], why: str = "n/a") -> str:
    return why if ok is None else ("pass" if ok else "FAIL")


#: episodes needed for a one-sided 95% Clopper-Pearson bound of 0.1% with no collision (Section 7.6)
CR_EPISODES_NEEDED = math.ceil(math.log(0.05) / math.log(1.0 - 0.001))
#: samples needed for a distribution-free one-sided 95% bound of a 99th percentile
P99_SAMPLES_NEEDED = math.ceil(math.log(0.05) / math.log(0.99))


def hypotheses_t1(by: Dict[tuple, dict], raw: Dict[tuple, List[dict]], h1: Optional[dict], plan: List[dict]) -> dict:
    """Readouts of H1-H4 and S1-S3 (Section 7.5) from the suite's cells.

    A verdict is ``pass``, ``FAIL``, or a reason it cannot be given: ``underpowered``
    when the sample is too small for the pre-registered bound to be decided at all
    (H1 needs 299 samples for a p99 bound, H2 about 3,000 collision-free episodes),
    ``n/a`` when the cell gives no evidence either way.
    """
    from cma_vpa.evaluation import paired_bootstrap_reduction

    out: Dict[str, dict] = {}
    labels = {c["key"]: c["label"] for c in plan}
    get = lambda cell, v: by.get((labels.get(cell), v))      # noqa: E731
    under_p99 = f"underpowered (needs {P99_SAMPLES_NEEDED} samples)"
    # -- H1 ------------------------------------------------------------------
    if h1:
        sc, sb = h1["single_clone"]["T_dec"], h1["stage_b_per_agent_ms"]
        ok1 = None if math.isnan(sc["p99_ucb95"]) else sc["p99_ucb95"] <= 15.0
        ok2 = None if math.isnan(sb["p99_ucb95"]) else sb["p99_ucb95"] <= 1.0
        out["H1"] = {"T_dec_single_p99_ucb95_ms": sc["p99_ucb95"], "T_dec_target_ms": 15.0,
                     "T_dec": _verdict(ok1, under_p99),
                     "t_PiB_p99_ucb95_ms": sb["p99_ucb95"], "t_PiB_target_ms": 1.0, "t_PiB": _verdict(ok2, under_p99),
                     "t_PiB_qp_only_p99_ucb95_ms": h1["stage_b_qp_ms"]["p99_ucb95"],
                     "stage_b_backend": h1.get("stage_b_backend", "torch"),
                     "note": f"measured on {h1['device']} with {h1['decisions']} batch-one decisions and "
                             f"{sb['n']} Stage-B ticks of one vehicle on one CPU thread, "
                             + ("Stage B in the native C kernel (the total includes the Python call; the split is "
                                "timed inside the kernel)" if h1.get("stage_b_backend") == "native" else
                                "Stage B in PyTorch eager mode")
                             + "; the hypothesis is stated for the Jetson Orin Nano (TensorRT FP16, Stage B on one "
                               "core)"}
    # -- H2 ------------------------------------------------------------------
    tight = [c["key"] for c in plan if c["key"].startswith("tight:")]
    h2 = {}
    for cell in ["main", *tight]:
        r = get(cell, "V1")
        if r:
            n = r["episodes"]
            ucb_ok = True if r["CR_ucb95"] <= 0.001 else (None if n < CR_EPISODES_NEEDED else False)
            h2[labels[cell]] = {
                "CR_feasible": r["CR_feasible"], "episodes_stage_b_feasible": r["episodes_stage_b_feasible"],
                "CR_all": r["CR"], "CR_all_ucb95": r["CR_ucb95"], "episodes": n,
                "zero_collisions_when_feasible": _verdict(
                    r["CR_feasible"] == 0 if r["episodes_stage_b_feasible"] else None, "n/a (no feasible episode)"),
                "ucb_at_most_0.1pct": _verdict(ucb_ok, f"underpowered (needs {CR_EPISODES_NEEDED:,} episodes)"),
                "fallback_onsets": r["fallback_onsets"], "onsets_inside_eq41": r["fallback_in_envelope_fraction"],
                "psi0_min_before_fallback": r["psi0_min_before_fallback"],
                "psi1_min_before_fallback": r["psi1_min_before_fallback"],
                "collision_episodes": r["collision_episodes"]}
    ind = get("main", "IND")
    if ind:
        h2["IND (reference)"] = {"CR_all": ind["CR"], "CR_feasible": ind["CR_feasible"],
                                 "episodes_stage_b_feasible": ind["episodes_stage_b_feasible"],
                                 "episodes": ind["episodes"], "fallback_onsets": ind["fallback_onsets"],
                                 "onsets_inside_eq41": ind["fallback_in_envelope_fraction"],
                                 "onset_psi0_min": ind["onset_psi0_min"], "onset_psi1_min": ind["onset_psi1_min"],
                                 "collision_episodes": ind["collision_episodes"]}
    out["H2"] = h2
    # -- H3 ------------------------------------------------------------------
    v1, r0 = get("main", "V1"), get("main", "R0")
    if v1 and r0:
        rv = {e["seed"]: e for e in raw[(labels["main"], "V1")]}
        rr = {e["seed"]: e for e in raw[(labels["main"], "R0")]}
        pairs = [(rv[s]["makespan"], rr[s]["makespan"]) for s in sorted(rr) if s in rv
                 and rv[s]["success"] and rr[s]["success"]]
        bs = paired_bootstrap_reduction([a for a, _ in pairs], [b for _, b in pairs])
        ok = None if bs["reduction"] is None else (bs["ratio"] <= 0.6 and bs["lower_one_sided"] >= 0.4
                                                   and v1["SR"] >= r0["SR"] - 0.05)
        out["H3"] = {"pairs": bs["n"], "makespan_V1_mean": v1["makespan_mean"], "makespan_R0_mean": r0["makespan_mean"],
                     "ratio_V1_over_R0": bs["ratio"], "ratio_ci95": [bs["ratio_ci_low"], bs["ratio_ci_high"]],
                     "reduction": bs["reduction"], "reduction_ci95": [bs["ci_low"], bs["ci_high"]],
                     "reduction_lower95_one_sided": bs["lower_one_sided"], "SR_V1": v1["SR"], "SR_R0": r0["SR"],
                     "R0_max_inside_sphere": r0.get("gate_max_inside"),
                     "verdict": _verdict(ok, "n/a (no seed on which both succeeded)")}
    # -- H4 ------------------------------------------------------------------
    learned = [(k, r) for k, r in by.items() if k[1] != "EXP"]
    up = max((r["max_uplink_bytes"] for _, r in learned), default=0)
    down = max((r["max_downlink_bytes"] for _, r in learned), default=0)
    fp = get("main", "V1_FP16")
    out["H4"] = {"max_uplink_bytes": up, "max_downlink_bytes": down, "uplink_limit": 35, "downlink_limit": 36,
                 "bus_limit": 40, "payload": _verdict(up <= 35 and down <= 36 and max(up, down) <= 40),
                 "mean_uplink_bytes": v1["mean_uplink_bytes"] if v1 else None,
                 "mean_downlink_bytes": v1["mean_downlink_bytes"] if v1 else None}
    if v1 and fp:
        d = v1["SR"] - fp["SR"]
        out["H4"].update({"SR_V1_quantized": v1["SR"], "SR_V1_FP16": fp["SR"], "SR_delta_pp": 100 * d,
                          "within_3pp": _verdict(abs(d) <= 0.03 + 1e-12),
                          "fp16_plan_bytes_out_of_band": fp["plan_bytes_out_of_band"]})
    # -- S1 ------------------------------------------------------------------
    s1 = {}
    for cell in ["main", *tight]:
        a, b = get(cell, "V1"), get(cell, "V0")
        if a and b:
            ma, mb = a["stage_b_intervention_active_median"], b["stage_b_intervention_active_median"]
            note = None
            if b["stage_b_active_ticks"] == 0:
                red, note = None, "Stage B was never active under V0: the cell does not challenge the barrier"
            elif a["stage_b_active_ticks"] == 0:
                red, note = 1.0, "Stage B was never active under V1: the intervention is zero on every tick"
            else:
                red = 1.0 - ma / mb if mb > 0 else None
            ea, eb = a["stage_b_intervention_mean"], b["stage_b_intervention_mean"]
            s1[labels[cell]] = {"V1_active_ticks": a["stage_b_active_ticks"], "V0_active_ticks": b["stage_b_active_ticks"],
                                "V1_active_fraction": a["stage_b_active_fraction"], "V0_active_fraction": b["stage_b_active_fraction"],
                                "V1_active_median": ma, "V0_active_median": mb,
                                "V1_all_mean": ea, "V0_all_mean": eb,
                                "V1_all_p95": a["stage_b_intervention_p95"], "V0_all_p95": b["stage_b_intervention_p95"],
                                "median_reduction": red,
                                "mean_reduction": (1.0 - ea / eb) if eb > 0 else None,
                                "verdict": _verdict(None if red is None else red >= 0.5), "note": note}
    out["S1"] = s1
    # -- S2 ------------------------------------------------------------------
    fr = get("main", "V1_FRESH")
    if v1 and fr:
        out["S2"] = {"switch_disc_median_V1": v1["switch_disc_median"], "switch_disc_median_FRESH": fr["switch_disc_median"],
                     "switch_disc_blend_median_V1": v1["switch_disc_blend_median"],
                     "switch_disc_blend_median_FRESH": fr["switch_disc_blend_median"],
                     "rms_jerk_V1": v1["rms_jerk"], "rms_jerk_FRESH": fr["rms_jerk"],
                     "SR_V1": v1["SR"], "SR_FRESH": fr["SR"],
                     "verdict": _verdict(v1["switch_disc_blend_median"] < fr["switch_disc_blend_median"]
                                         and v1["SR"] >= fr["SR"]),
                     "note": "judged on the blending window: Stage A pins the committed prefix, so the velocity at "
                             "the switch instant differs only by the interpolation between the 100 Hz tick grid and "
                             "the decision grid, and the effect of the noise shows after it"}
    # -- S3 ------------------------------------------------------------------
    s3 = {}
    for cell in ("main", "diag"):
        a, b = get(cell, "V1"), get(cell, "IND")
        if a and b:
            if a["stall_rate"] == 0 and b["stall_rate"] == 0:
                ok, why = None, "n/a (no standoff in either variant)"
            else:
                ok, why = a["stall_rate"] < b["stall_rate"], "n/a"
            s3[labels[cell]] = {"stall_V1": a["stall_rate"], "stall_IND": b["stall_rate"], "SR_V1": a["SR"],
                                "SR_IND": b["SR"], "verdict": _verdict(ok, why)}
    out["S3"] = s3
    return out


def _f(v, fmt: str = "{:.2f}") -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v)


def markdown_t1(report: dict) -> str:
    """The evaluation report as Markdown: results per cell, hypotheses, latency budget."""
    b = report["bundle"]
    lines = ["# CMA-VPA trained-network evaluation, Task T1", "",
             f"Checkpoint `{report['checkpoint']}` (stage {b.get('stage')}, profile {b.get('profile')}, "
             f"clone parameters {b.get('table3_total'):,}); device {report['device']}; K = {report['K']}; "
             f"T_max = {report['t_max']:g} s; seeds start at {report['seed']} and are identical across the variants of "
             f"a cell; {report['workers']} worker process(es), {_hms(report['wall_s'])} in all.",
             f"Stage A: {report['stage_a']}.", ""]
    hdr = ("| Cell | Variant | n | SR | CR | CR (Stage B feasible) | Stall | d_min min / mean [m] | Makespan [s] | "
           "Stage-B intervention mean / p95 [m/s^2] | Active ticks | Active median [m/s^2] | Fallback onsets "
           "(in Eq. 41) | RMS jerk [m/s^3] | Switch disc. median [m/s] |")
    lines += [hdr, "|" + "---|" * 15]
    for r in report["results"]:
        lines.append(
            f"| {r['cell']} | {r['variant']} | {r['episodes']} | {_f(100 * r['SR'], '{:.0f}')}% | "
            f"{_f(100 * r['CR'], '{:.0f}')}% | {_f(100 * r['CR_feasible'], '{:.0f}')}% ({r['episodes_stage_b_feasible']}) | "
            f"{_f(100 * r['stall_rate'], '{:.0f}')}% | {_f(r['d_min_min'])} / {_f(r['d_min_mean'])} | "
            f"{_f(r['makespan_mean'])} | {_f(r['stage_b_intervention_mean'], '{:.3f}')} / "
            f"{_f(r['stage_b_intervention_p95'], '{:.3f}')} | {r['stage_b_active_ticks']} "
            f"({_f(100 * r['stage_b_active_fraction'], '{:.2f}')}%) | {_f(r['stage_b_intervention_active_median'], '{:.3f}')} | "
            f"{r['fallback_onsets']} ({_f(100 * r['fallback_in_envelope_fraction'], '{:.0f}')}%) | "
            f"{_f(r['rms_jerk'], '{:.0f}')} | {_f(r['switch_disc_median'], '{:.3f}')} |")
    lines += ["", "Variants:"] + [f"- **{k}**: {d}" for k, d in report["variants"].items()]
    H = report["hypotheses"]
    lines += ["", "## Hypotheses (Section 7.5)", ""]
    if "H1" in H:
        h, lat = H["H1"], report.get("h1") or {}
        lines.append(f"- **H1 (latency)**: single-clone T_dec p99 UCB95 {_f(h['T_dec_single_p99_ucb95_ms'])} ms "
                     f"(target 15 ms): {h['T_dec']}; Stage-B t_Pi^B p99 UCB95 {_f(h['t_PiB_p99_ucb95_ms'], '{:.3f}')} ms "
                     f"(target 1 ms; shares of Eq. (27) and the projection of Eq. (34)): {h['t_PiB']}, of which the "
                     f"projection alone {_f(h['t_PiB_qp_only_p99_ucb95_ms'], '{:.3f}')} ms. Note: {h['note']}.")
    def collisions_md(h: dict) -> str:
        parts = []
        for c in h.get("collision_episodes", []):
            o = c["first_onset"]
            first = (f"first fallback onset at {o['time']:.2f} s ({o['cause']}, "
                     f"{'inside' if o['certified'] else 'outside'} Eq. (41), psi_0 {_f(o['psi0'])}, psi_1 "
                     f"{_f(o['psi1'])})") if o else "no fallback before the collision"
            parts.append(f"seed {c['seed']}: d_min {c['d_min']:.2f} m, {c['stage_b_infeasible_ticks']} Stage-B-infeasible "
                         f"agent-ticks, {c['fallback_onsets']} onsets ({c['onsets_outside_eq41']} outside Eq. (41)), "
                         f"{first}")
        return (" Collision episodes: " + "; ".join(parts) + ".") if parts else ""

    for cell, h in H.get("H2", {}).items():
        if cell == "IND (reference)":
            lines.append(f"- **H2, IND reference**: CR {_f(100 * h['CR_all'], '{:.0f}')}% over {h['episodes']} episodes, "
                         f"among the {h['episodes_stage_b_feasible']} Stage-B-feasible episodes "
                         f"{_f(100 * h['CR_feasible'], '{:.0f}')}%; {h['fallback_onsets']} fallback onsets, "
                         f"{_f(100 * h['onsets_inside_eq41'], '{:.0f}')}% inside Eq. (41); min psi_0 / psi_1 at onset "
                         f"{_f(h['onset_psi0_min'])} / {_f(h['onset_psi1_min'])}." + collisions_md(h))
        else:
            lines.append(f"- **H2 ({cell})**: CR among Stage-B-feasible episodes {_f(100 * h['CR_feasible'], '{:.0f}')}% "
                         f"({h['episodes_stage_b_feasible']} of {h['episodes']} episodes): "
                         f"{h['zero_collisions_when_feasible']}; CR over all {_f(100 * h['CR_all'], '{:.0f}')}%, one-sided "
                         f"95% Clopper-Pearson bound {_f(100 * h['CR_all_ucb95'], '{:.1f}')}% (target 0.1%): "
                         f"{h['ucb_at_most_0.1pct']}; {h['fallback_onsets']} fallback onsets, "
                         f"{_f(100 * h['onsets_inside_eq41'], '{:.0f}')}% inside Eq. (41); min psi_0 / psi_1 before "
                         f"any fallback {_f(h['psi0_min_before_fallback'])} / {_f(h['psi1_min_before_fallback'])}."
                         + collisions_md(h))
    if "H3" in H:
        h = H["H3"]
        lines.append(f"- **H3 (concurrency)**: makespan V1 / R0 = {_f(h['ratio_V1_over_R0'], '{:.3f}')} "
                     f"(95% CI {_f(h['ratio_ci95'][0], '{:.3f}')}-{_f(h['ratio_ci95'][1], '{:.3f}')}), relative reduction "
                     f"{_f(100 * h['reduction'] if h['reduction'] is not None else None, '{:.1f}')}% with a one-sided 95% "
                     f"lower bound of {_f(100 * h['reduction_lower95_one_sided'] if h['reduction_lower95_one_sided'] is not None else None, '{:.1f}')}% "
                     f"over {h['pairs']} paired seeds (targets: ratio at most 0.6, bound at least 40%, SR within 5 pp); "
                     f"SR {_f(100 * h['SR_V1'], '{:.0f}')}% vs {_f(100 * h['SR_R0'], '{:.0f}')}%; at most "
                     f"{h['R0_max_inside_sphere']} vehicle(s) inside the sphere under R0: {h['verdict']}.")
    if "H4" in H:
        h = H["H4"]
        line = (f"- **H4 (latent bandwidth)**: largest logged uplink {h['max_uplink_bytes']} B / downlink "
                f"{h['max_downlink_bytes']} B (limits 35 / 36 B, bus budget 40 B): {h['payload']}")
        if "SR_delta_pp" in h:
            line += (f"; SR quantized {_f(100 * h['SR_V1_quantized'], '{:.0f}')}% vs FP16 plans "
                     f"{_f(100 * h['SR_V1_FP16'], '{:.0f}')}% ({h['SR_delta_pp']:+.1f} pp, target within 3 pp): "
                     f"{h['within_3pp']} (the FP16 variant moves {h['fp16_plan_bytes_out_of_band']} B of plan per clone "
                     f"and cycle out of band and is not part of the byte check)")
        lines.append(line + ".")
    for cell, h in H.get("S1", {}).items():
        lines.append(f"- **S1 ({cell})**: active Stage-B ticks V1 {h['V1_active_ticks']} "
                     f"({_f(100 * h['V1_active_fraction'], '{:.2f}')}%) vs V0 {h['V0_active_ticks']} "
                     f"({_f(100 * h['V0_active_fraction'], '{:.2f}')}%); median intervention on active ticks "
                     f"{_f(h['V1_active_median'], '{:.3f}')} vs {_f(h['V0_active_median'], '{:.3f}')} m/s^2 "
                     f"(reduction {_f(100 * h['median_reduction'] if h['median_reduction'] is not None else None, '{:.0f}')}%, "
                     f"target at least 50%): {h['verdict']}; all ticks mean / p95 {_f(h['V1_all_mean'], '{:.3f}')} / "
                     f"{_f(h['V1_all_p95'], '{:.3f}')} vs {_f(h['V0_all_mean'], '{:.3f}')} / {_f(h['V0_all_p95'], '{:.3f}')}"
                     f" (mean reduced by {_f(100 * h['mean_reduction'] if h['mean_reduction'] is not None else None, '{:.0f}')}%)"
                     + (f". {h['note']}" if h.get("note") else "") + ".")
    if "S2" in H:
        h = H["S2"]
        lines.append(f"- **S2 (noise persistence)**: median velocity discontinuity at chunk switches V1 "
                     f"{_f(h['switch_disc_median_V1'], '{:.3f}')} vs fresh noise {_f(h['switch_disc_median_FRESH'], '{:.3f}')} m/s "
                     f"(at the switch), {_f(h['switch_disc_blend_median_V1'], '{:.3f}')} vs "
                     f"{_f(h['switch_disc_blend_median_FRESH'], '{:.3f}')} m/s (over the blending window); RMS jerk "
                     f"{_f(h['rms_jerk_V1'], '{:.0f}')} vs {_f(h['rms_jerk_FRESH'], '{:.0f}')} m/s^3; SR "
                     f"{_f(100 * h['SR_V1'], '{:.0f}')}% vs {_f(100 * h['SR_FRESH'], '{:.0f}')}%: {h['verdict']} "
                     f"({h['note']}).")
    for cell, h in H.get("S3", {}).items():
        lines.append(f"- **S3 ({cell})**: stall rate, joint mode (V1) {_f(100 * h['stall_V1'], '{:.0f}')}% vs independent "
                     f"modes (IND) {_f(100 * h['stall_IND'], '{:.0f}')}%; SR {_f(100 * h['SR_V1'], '{:.0f}')}% vs "
                     f"{_f(100 * h['SR_IND'], '{:.0f}')}%: {h['verdict']}.")
    lat = report.get("h1")
    if lat:
        lines += ["", f"## Latency budget (Table 7), measured on {lat['device']}, {lat['decisions']} decisions, "
                      f"{lat['torch_threads']} CPU thread", "",
                  "| Term | Single clone p50 / p95 / p99 [ms] | p99 UCB95 [ms] | Team of "
                  f"{lat['team_batch']} p50 / p95 / p99 [ms] |", "|---|---|---|---|"]
        for key, name in (("t_E", "t_E encoder"), ("t_h_plus_t_P", "t_h + t_P selector and ensemble"),
                          ("K_t_v", "K t_v solver evaluations"), ("K_t_PiA", "K t_Pi^A Stage-A projections"),
                          ("T_dec", "**T_dec** (Table 7)"), ("P_t_build", "P_t construction"),
                          ("T_dec_plus_build", "T_dec + P_t construction"), ("decide_wall", "DECIDE wall time")):
            sgl, tm = lat["single_clone"][key], lat["team"][key]
            lines.append(f"| {name} | {_f(sgl['p50'])} / {_f(sgl['p95'])} / {_f(sgl['p99'])} | {_f(sgl['p99_ucb95'])} | "
                         f"{_f(tm['p50'])} / {_f(tm['p95'])} / {_f(tm['p99'])} |")
        et = lat["executor_tick_team_ms"]
        native = lat.get("stage_b_backend") == "native"
        inside = " (inside the C kernel)" if native else ""
        for key, name in (("stage_b_per_agent_ms", f"**t_Pi^B** Stage B, one vehicle per tick "
                                                   f"({'native C kernel' if native else 'PyTorch'})"),
                          ("stage_b_shares_ms", f"  shares of Eq. (27){inside}"),
                          ("stage_b_qp_ms", f"  projection of Eq. (34){inside}"),
                          ("stage_b_per_agent_active_ms", "  t_Pi^B on ticks with an active share")):
            q = lat[key]
            team = (f"executor tick of the team {_f(et['p50'])} / {_f(et['p95'])} / {_f(et['p99'])}"
                    if key == "stage_b_per_agent_ms" else "")
            lines.append(f"| {name} | {_f(q['p50'], '{:.3f}')} / {_f(q['p95'], '{:.3f}')} / {_f(q['p99'], '{:.3f}')} "
                         f"(n = {q['n']}) | {_f(q['p99_ucb95'], '{:.3f}')} | {team} |")
    lines += ["", "Notes:",
              "- SR / CR: fraction of episodes that succeed / contain a collision (separation below 0.70 m). Stall: no "
              "collision, not every vehicle arrived; an episode without net progress for "
              f"{report['stall_window']:g} s is ended as a stall.",
              "- Stage-B intervention ||u* - u^|| over non-braking agent-ticks; active ticks are those with at least "
              "one active share. Fallback onsets in Eq. (41): onsets at which the braking envelope of Proposition 9 held.",
              "- Switch discontinuity: |v_new - v_old| of consecutive chunks at the switch time, and its maximum "
              "over the blending window (JSON: switch_disc_blend_*). RMS jerk of the executed accelerations.",
              "- Verdicts: 'underpowered' when the sample cannot decide the pre-registered bound at all (a p99 bound "
              f"needs {P99_SAMPLES_NEEDED} samples, the 0.1% collision bound {CR_EPISODES_NEEDED:,} episodes); 'n/a' "
              "when the cell gives no evidence either way.",
              "- Episode-level decision times are measured with the workers running in parallel; the latency budget "
              "above comes from the isolated benchmark."]
    return "\n".join(lines) + "\n"


def eval_suite_t1(args) -> dict:
    """Run the cells and variants of :func:`suite_plan`, the H1 benchmark, and write JSON + Markdown."""
    clone, _, meta = load_networks(args.checkpoint, args.device)
    plan = suite_plan(args)
    jobs = []
    base = {k: v for k, v in vars(args).items() if not k.startswith("_")}
    for cell in plan:
        for vname, n in cell["variants"].items():
            settings = {"policy": "learned", **cell["cfg"], **T1_VARIANTS[vname][1]}
            # relative cost of an episode: team size, and the long serialized crossings of R0
            cost = cell["cfg"]["agents"] / 8.0 * {"R0": 3.5, "IND": 1.4, "EXP": 0.2}.get(vname, 1.0)
            for k in range(n):
                jobs.append({"cell": cell["label"], "variant": vname, "seed": args.seed + k,
                             "args": {**base, **settings}, "cost": cost})
    workers = args.workers
    if workers <= 0:
        cpus = os.cpu_count() or 1
        workers = max(1, min(7, cpus - 1)) if clone.mu_z.device.type == "cuda" else max(1, cpus)
    print(f"[eval] {len(jobs)} episodes in {sum(len(c['variants']) for c in plan)} cells x variants on {workers} "
          f"worker process(es):", flush=True)
    for cell in plan:
        print(f"[eval]   {cell['label']}: " + ", ".join(f"{v} x {n}" for v, n in cell["variants"].items()), flush=True)
    t0 = time.perf_counter()
    results = run_suite_jobs(jobs, workers, args.checkpoint, args.device)
    raw: Dict[tuple, List[dict]] = {}
    for job, res in zip(jobs, results):
        raw.setdefault((job["cell"], job["variant"]), []).append(res)
    rows, by = [], {}
    for cell in plan:
        for vname in cell["variants"]:
            res = raw[(cell["label"], vname)]
            row = {"cell": cell["label"], "variant": vname, **summarize_t1(res, cell["cfg"]["agents"]),
                   "per_episode": [{k: v for k, v in r.items() if not k.startswith("_") and k not in
                                    ("timing", "decide_ms", "master_ms", "tick_ms", "heard_per_cycle", "switch_disc",
                                     "switch_disc_blend")} for r in res]}
            rows.append(row)
            by[(cell["label"], vname)] = row
            print(f"  {cell['label']:30s} {vname:9s} SR {100 * row['SR']:5.1f}%  CR {100 * row['CR']:5.1f}%  stall "
                  f"{100 * row['stall_rate']:5.1f}%  d_min {row['d_min_min']:.2f} m  makespan "
                  f"{_f(row['makespan_mean'])} s  active ticks {row['stage_b_active_ticks']}", flush=True)
    h1 = None
    if args.bench_episodes > 0:
        print(f"[eval] H1 latency benchmark: V1 episodes of {plan[0]['label']} alone, at least "
              f"{args.bench_episodes} and until {args.bench_decisions} batch-one decisions",
              flush=True)
        h1 = benchmark_h1(args, plan[0]["cfg"], args.bench_episodes, args.bench_decisions)
    wall = time.perf_counter() - t0
    prof = meta.get("profile") or {}
    report = {"suite": "t1", "checkpoint": os.path.abspath(args.checkpoint), "seed": args.seed,
              "device": str(clone.mu_z.device), "K": args.K or clone.cfg.K, "t_max": args.t_max,
              "f_master": args.f_master, "f_dec": args.f_dec, "latency": args.latency, "workers": workers,
              "wall_s": round(wall, 1), "stall_window": args.stall_window,
              "stage_a": ("committed prefix pinned (knot 0 = v^, latency knots = executed path), shares of every heard "
                          "neighbour, attenuation before the last projection" if args.stage_a_pin != "none" else
                          "first-release construction"),
              "bundle": {"stage": meta.get("stage"), "profile": prof.get("name") if isinstance(prof, dict) else None,
                         "table3_total": meta["budget"]["table3_total"], "tiny": meta["tiny"],
                         "gamma_star": meta["calib"]["gamma_star"], "provenance": meta.get("provenance")},
              "cells": [{k: c[k] for k in ("key", "label", "cfg", "variants")} for c in plan],
              "variants": {v: T1_VARIANTS[v][0] for c in plan for v in c["variants"]},
              "results": rows, "h1": h1}
    report["hypotheses"] = hypotheses_t1(by, raw, h1, plan)
    out_dir = args.eval_out or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "eval_t1")
    os.makedirs(out_dir, exist_ok=True)
    md = markdown_t1(report)
    with open(os.path.join(out_dir, "eval_t1.json"), "w") as f:
        json.dump(report, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(os.path.join(out_dir, "eval_t1.md"), "w") as f:
        f.write(md)
    print("\n" + md)
    print(f"wrote {os.path.join(out_dir, 'eval_t1.json')} and eval_t1.md ({_hms(wall)})")
    if report["hypotheses"]["H4"]["payload"] == "FAIL":
        raise SystemExit("H4 violated: a latent bus message exceeded its payload limit (see the report)")
    return report


# ---------------------------------------------------------------------------
# Task T2 evaluation suite (Table 6)
# ---------------------------------------------------------------------------
T2_VARIANTS: Dict[str, tuple] = {
    "V1": ("trained master + arm clones, K = 2, twist-space Stage A (nu = 0.5, 1) + Stage B, sampled joint mode",
           {"mode": "master", "stage_a": True}),
    "V0": ("the same without flow guidance (nu_k = 0): Stage B only", {"mode": "master", "stage_a": False}),
    "IND": ("trained clones, independent per-arm role tokens, null plan (Proposition 7)",
            {"mode": "independent", "stage_a": True}),
    "V1_FP16": ("V1 with unquantized plans: the plan vector in FP16 out of band, role token in the 36-byte downlink",
                {"mode": "master", "stage_a": True, "plan_fp16": True}),
    "EXP": ("privileged expert with the master's role tokens (reference, not a trained network)",
            {"mode": "master", "policy": "expert"}),
}
T2_OCCLUSION_CELLS = ("none", "moderate", "severe")
T2_ORDERS = ("red_first", "blue_first")


def suite_plan_t2(args) -> List[dict]:
    """The occlusion cells of ``--eval-suite t2`` and their variants (the instructed order alternates by seed)."""
    return [{"key": occ, "label": f"occlusion {occ}", "cfg": {"occlusion": occ},
             "variants": {v: args.episodes for v in T2_VARIANTS}} for occ in T2_OCCLUSION_CELLS]


def summarize_t2(results: List[dict]) -> dict:
    """Aggregate the episodes of one (occlusion, variant) into the readouts of Table 6."""
    from cma_vpa.evaluation import clopper_pearson_upper, quantile, wilson_interval

    n = len(results)
    ok = [r for r in results if r["success"]]
    iv, iv_on = _cat(results, "_iv"), _cat(results, "_iv_active")
    ticks = sum(r["arm_ticks"] for r in results)
    coll = sum(bool(r["collision"]) for r in results)
    at = [r["assembly_time"] for r in ok]
    up, dn = sum(r["uplinks"] for r in results), sum(r["downlinks"] for r in results)
    row = {
        "episodes": n, "seeds": [r["seed"] for r in results],
        "SR": len(ok) / n, "SR_wilson95": wilson_interval(len(ok), n),
        "CR": coll / n, "CR_ucb95": clopper_pearson_upper(coll, n),
        "wrong_order": sum(bool(r["fail"]) for r in results) / n,
        "incomplete": sum((not r["success"]) and (not r["fail"]) for r in results) / n,
        "assembly_time_mean": statistics.mean(at) if at else math.nan,
        "assembly_time_sd": statistics.stdev(at) if len(at) > 1 else math.nan,
        "min_clearance": min(r["min_clearance"] for r in results),
        "min_proximal_clearance": min(r["min_proximal"] for r in results),
        "stage_b_intervention_mean": float(iv.mean()) if iv.size else math.nan,
        "stage_b_intervention_p95": quantile(iv, 0.95) if iv.size else math.nan,
        "stage_b_intervention_active_median": quantile(iv_on, 0.5) if iv_on.size else math.nan,
        "stage_b_active_ticks": int(sum(r["active_ticks"] for r in results)),
        "stage_b_active_fraction": sum(r["active_ticks"] for r in results) / max(1, ticks),
        "stage_b_infeasible_fraction": sum(r["infeasible"] for r in results) / max(1, ticks),
        "fallback_tick_fraction": sum(r["braking_ticks"] for r in results) / max(1, ticks),
        "fallback_onsets": sum(r["fallbacks"] for r in results),
        "max_uplink_bytes": max(r["max_uplink"] for r in results),
        "max_downlink_bytes": max(r["max_downlink"] for r in results),
        "mean_uplink_bytes": sum(r["uplink_bytes"] for r in results) / up if up else math.nan,
        "mean_downlink_bytes": sum(r["downlink_bytes"] for r in results) / dn if dn else math.nan,
        "plan_bytes_out_of_band": max(r["plan_bytes_oob"] for r in results),
        "executor_tick_ms_p99": max((r["tick_ms"].get("p99", math.nan) for r in results if r["tick_ms"]),
                                    default=math.nan),
        "orders": {o: sum(r["instruction"] == o for r in results) for o in T2_ORDERS},
    }
    tm = [r["timing"] for r in results if "timing" in r]
    if tm:
        cat = {k: [v for t in tm for v in t[k]] for k in tm[0]}
        tdec = [a + b + c for a, b, c in zip(cat["network_ms"], cat["build_ms"], cat["qp_ms"])]
        sa = [r["stage_a"] for r in results]
        proj = sum(x["guided"] + x["unguided"] for x in sa)
        row.update({
            "decisions": len(tdec), "T_dec_ms_p50": quantile(tdec, 0.5), "T_dec_ms_p99": quantile(tdec, 0.99),
            "network_ms_p50": quantile(cat["network_ms"], 0.5), "build_ms_p50": quantile(cat["build_ms"], 0.5),
            "stage_a_qp_ms_p50": quantile(cat["qp_ms"], 0.5), "stage_a_qp_ms_p99": quantile(cat["qp_ms"], 0.99),
            "stage_a_qp_clone_ms_p50": quantile(cat["qp_clone_ms"], 0.5) if cat["qp_clone_ms"] else math.nan,
            "stage_a_backend": next((x["backend"] for x in sa if x["backend"]), None),
            "stage_a_unguided_fraction": (sum(x["unguided"] for x in sa) / proj) if proj else math.nan,
            "stage_a_native_fallbacks": sum(x["native_fallbacks"] for x in sa),
        })
    return row


def markdown_t2(report: dict) -> str:
    """Table 6 and the severe-occlusion drop as Markdown."""
    b = report["bundle"]
    lines = [f"# CMA-VPA Task T2 evaluation (Table 6)", "",
             f"Checkpoint `{report['checkpoint']}` (stage {b['stage']}, profile {b['profile']}, "
             f"{b['table3_total']:,} clone parameters{', tiny' if b['tiny'] else ''}); device {report['device']}, "
             f"K = {report['K']}, {report['workers']} worker process(es), {_hms(report['wall_s'])} wall. "
             f"Seeds {report['seed']}..; the instructed order alternates red_first / blue_first by seed, so every "
             f"variant sees the same episodes. Success = both parts placed in the instructed order within 40 s; "
             f"collision = any arm-arm contact (end-effector spheres or proximal links).", "",
             "| occlusion | variant | episodes | SR [95% CI] | CR [UCB95] | wrong order | assembly time [s] | "
             "T_dec p99 [ms] | Stage-B intervention mean / p95 / active median [m/s^2] | infeasible ticks | "
             "fallback ticks (onsets) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in report["results"]:
        lo, hi = r["SR_wilson95"]
        tdec = _f(r.get("T_dec_ms_p99"), "{:.1f}") if "T_dec_ms_p99" in r else "-"
        at = "-" if r["assembly_time_mean"] != r["assembly_time_mean"] else \
            f"{r['assembly_time_mean']:.1f}" + ("" if r["assembly_time_sd"] != r["assembly_time_sd"]
                                                else f" +/- {r['assembly_time_sd']:.1f}")
        lines.append(f"| {r['cell']} | {r['variant']} | {r['episodes']} | {100 * r['SR']:.1f}% "
                     f"[{100 * lo:.1f}, {100 * hi:.1f}] | {100 * r['CR']:.1f}% [{100 * r['CR_ucb95']:.1f}] | "
                     f"{100 * r['wrong_order']:.1f}% | {at} | {tdec} | "
                     f"{_f(r['stage_b_intervention_mean'], '{:.3f}')} / {_f(r['stage_b_intervention_p95'], '{:.3f}')}"
                     f" / {_f(r['stage_b_intervention_active_median'], '{:.3f}')} | "
                     f"{100 * r['stage_b_infeasible_fraction']:.3f}% | {100 * r['fallback_tick_fraction']:.2f}% "
                     f"({r['fallback_onsets']}) |")
    lines += ["", "## Severe-occlusion SR drop", "", "| variant | SR none | SR moderate | SR severe | drop none -> severe [pp] |",
              "|---|---|---|---|---|"]
    for v, d in report["severe_drop"].items():
        lines.append(f"| {v} | {100 * d['none']:.1f}% | {100 * d['moderate']:.1f}% | {100 * d['severe']:.1f}% | "
                     f"{d['drop_pp']:+.1f} |")
    lines += ["", "## Decision time and Stage A (trained variants)", "",
              "| occlusion | variant | decisions | T_dec p50 / p99 [ms] | network p50 | P_t build p50 | Stage-A QP p50 / "
              "p99 (per clone p50) | backend | unguided | native fallbacks |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in report["results"]:
        if "T_dec_ms_p50" not in r:
            continue
        lines.append(f"| {r['cell']} | {r['variant']} | {r['decisions']} | {_f(r['T_dec_ms_p50'], '{:.1f}')} / "
                     f"{_f(r['T_dec_ms_p99'], '{:.1f}')} | {_f(r['network_ms_p50'], '{:.1f}')} | "
                     f"{_f(r['build_ms_p50'], '{:.1f}')} | {_f(r['stage_a_qp_ms_p50'], '{:.1f}')} / "
                     f"{_f(r['stage_a_qp_ms_p99'], '{:.1f}')} ({_f(r['stage_a_qp_clone_ms_p50'], '{:.2f}')}) | "
                     f"{r['stage_a_backend'] or '-'} | {_f(100 * r['stage_a_unguided_fraction'], '{:.2f}')}% | "
                     f"{r['stage_a_native_fallbacks']} |")
    lines += ["", "T_dec = network + P_t construction + Stage-A projections for both arms of a team in one batch, "
                  "measured inside the suite (worker processes share the device; rendering is the simulator's and is "
                  "not counted). Stage-B intervention: sphere-level ||J_c (u* - u^)|| over non-braking arm-ticks; "
                  "the active median is over the arm-ticks with an active share.", "",
              "## Bus payloads", "",
              "| occlusion | variant | max uplink [B] | max downlink [B] | FP16 plan out of band [B] |", "|---|---|---|---|---|"]
    for r in report["results"]:
        lines.append(f"| {r['cell']} | {r['variant']} | {r['max_uplink_bytes']} | {r['max_downlink_bytes']} | "
                     f"{r['plan_bytes_out_of_band']} |")
    lines += ["", "## Variants", ""] + [f"* **{k}**: {v}" for k, v in report["variants"].items()]
    return "\n".join(lines) + "\n"


def eval_suite_t2(args) -> dict:
    """Table 6: the variants of :data:`T2_VARIANTS` at each occlusion level; writes ``eval_t2.json`` and ``eval_t2.md``."""
    clone, _, meta = load_networks(args.checkpoint, args.device)
    if clone.cfg.action_dim != 7:
        raise SystemExit("--eval-suite t2 needs an arm checkpoint (run_t2_training.py, d_a = 7)")
    plan = suite_plan_t2(args)
    base = {k: v for k, v in vars(args).items() if not k.startswith("_")}
    jobs = []
    for cell in plan:
        for vname, n in cell["variants"].items():
            settings = {"task": "t2", "policy": "learned", **cell["cfg"], **T2_VARIANTS[vname][1]}
            cost = {"EXP": 0.3, "IND": 1.6}.get(vname, 1.0)
            for k in range(n):
                jobs.append({"cell": cell["label"], "variant": vname, "seed": args.seed + k, "cost": cost,
                             "args": {**base, **settings, "instruction": T2_ORDERS[k % 2]}})
    workers = args.workers
    if workers <= 0:
        cpus = os.cpu_count() or 1
        workers = max(1, min(7, cpus - 1)) if clone.mu_z.device.type == "cuda" else max(1, cpus)
    print(f"[eval] {len(jobs)} T2 episodes in {sum(len(c['variants']) for c in plan)} cells x variants on {workers} "
          f"worker process(es)", flush=True)
    t0 = time.perf_counter()
    results = run_suite_jobs(jobs, workers, args.checkpoint, args.device)
    raw: Dict[tuple, List[dict]] = {}
    for job, res in zip(jobs, results):
        raw.setdefault((job["cell"], job["variant"]), []).append(res)
    rows = []
    for cell in plan:
        for vname in cell["variants"]:
            res = raw[(cell["label"], vname)]
            row = {"cell": cell["key"], "variant": vname, **summarize_t2(res),
                   "per_episode": [{k: v for k, v in r.items() if not k.startswith("_") and k not in
                                    ("timing", "decide_ms", "master_ms", "tick_ms")} for r in res]}
            rows.append(row)
            print(f"  {cell['label']:20s} {vname:8s} SR {100 * row['SR']:5.1f}%  CR {100 * row['CR']:5.1f}%  "
                  f"wrong order {100 * row['wrong_order']:5.1f}%  assembly {_f(row['assembly_time_mean'])} s  "
                  f"T_dec p99 {_f(row.get('T_dec_ms_p99'), '{:.1f}')} ms", flush=True)
    by = {(r["cell"], r["variant"]): r for r in rows}
    drop = {v: {occ: by[(occ, v)]["SR"] for occ in T2_OCCLUSION_CELLS} for v in T2_VARIANTS}
    for v, d in drop.items():
        d["drop_pp"] = 100.0 * (d["none"] - d["severe"])
    wall = time.perf_counter() - t0
    prof = meta.get("profile") or {}
    report = {"suite": "t2", "checkpoint": os.path.abspath(args.checkpoint), "seed": args.seed,
              "device": str(clone.mu_z.device), "K": args.K or clone.cfg.K, "f_master": args.f_master,
              "f_dec": args.f_dec, "latency": args.latency, "workers": workers, "wall_s": round(wall, 1),
              "stage_a": "twist space (Remark 1): knot 0 = current twist, latency knots = executed path, shares of "
                         "every heard sphere pair, attenuation before the last projection",
              "bundle": {"stage": meta.get("stage"), "profile": prof.get("name") if isinstance(prof, dict) else None,
                         "table3_total": meta["budget"]["table3_total"], "tiny": meta["tiny"],
                         "gamma_star": meta["calib"]["gamma_star"], "provenance": meta.get("provenance")},
              "cells": [{k: c[k] for k in ("key", "label", "cfg", "variants")} for c in plan],
              "variants": {v: T2_VARIANTS[v][0] for v in T2_VARIANTS}, "results": rows, "severe_drop": drop}
    out_dir = args.eval_out or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "eval_t2")
    os.makedirs(out_dir, exist_ok=True)
    md = markdown_t2(report)
    with open(os.path.join(out_dir, "eval_t2.json"), "w") as f:
        json.dump(report, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(os.path.join(out_dir, "eval_t2.md"), "w") as f:
        f.write(md)
    print("\n" + md)
    print(f"wrote {os.path.join(out_dir, 'eval_t2.json')} and eval_t2.md ({_hms(wall)})")
    bad = [r for r in rows if r["max_uplink_bytes"] > 35 or r["max_downlink_bytes"] > 36]
    if bad:
        raise SystemExit("a latent bus message exceeded its payload limit (see the report)")
    return report


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _fmt_causes(c: dict) -> str:
    names = {1: "stage-B", 2: "no-chunk", 4: "stale-odom", 8: "stale-nbr", 16: "nbr-braking"}
    out = []
    for code, n in sorted(c.items()):
        tags = "+".join(v for b, v in names.items() if code & b) or str(code)
        out.append(f"{tags}:{n}")
    return ", ".join(out) or "-"


def build_parser() -> argparse.ArgumentParser:
    """The command line of the demo and of the evaluation suite."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", choices=["t1", "t2"], default="t1")
    ap.add_argument("--instruction", choices=["red_first", "blue_first", "any"], default="red_first",
                    help="T2 assembly order")
    ap.add_argument("--occlusion", choices=["none", "moderate", "severe"], default="none", help="T2 occluders")
    ap.add_argument("--no-stage-b", action="store_true", help="T2: execute the nominal chunks without the barrier")
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--wind", choices=["W0", "W1", "W2"], default="W1")
    ap.add_argument("--v-h", type=float, default=5.0, help="horizontal speed limit [m/s]")
    ap.add_argument("--mode", choices=["master", "independent", "fixed"], default="master")
    ap.add_argument("--policy", choices=["expert", "learned"], default=None,
                    help="chunk source (default: learned if --checkpoint is given, else expert)")
    ap.add_argument("--checkpoint", default=None,
                    help="bundle.pt of run_t1_training.py (or a Stage 3-5 checkpoint): trained master and clones")
    ap.add_argument("--stage-a", action=argparse.BooleanOptionalAction, default=None,
                    help="Stage-A flow-time guidance of trained clones (default on = V1; --no-stage-a = V0)")
    ap.add_argument("--stage-a-backend", choices=["auto", "native", "torch"], default=None,
                    help="projection backend of Stage A (default auto: native C kernel if available)")
    ap.add_argument("--stage-a-pin", choices=["latency", "knot0", "none"], default="latency",
                    help="Stage A keeps the committed prefix of the chunk: knot 0 at v^ and the knots in flight "
                         "(latency, default), knot 0 only, or none (first release)")
    ap.add_argument("--stage-a-shares", choices=["heard", "active"], default="heard",
                    help="shares in P_t: every heard neighbour (default) or only those Stage B finds active at the "
                         "reference (first release)")
    ap.add_argument("--K", type=int, default=0, help="Euler steps of the flow solver (0: the checkpoint's K)")
    ap.add_argument("--device", default="auto", help="device of the trained networks")
    ap.add_argument("--eval-suite", choices=["t1", "t2"], default=None,
                    help="t1: pre-registered T1 readouts (H1-H4, S1-S3): V1, V0, IND, R0, V1_FP16, V1_FRESH on T1 "
                         "(N=8, W1), V1 / V0 / IND on the N=2 antipodal diagnostic, V1 / V0 on tighter cells, and an "
                         "isolated latency benchmark; t2 (with --task t2): Table 6, V1 / V0 / IND / V1_FP16 / EXP at "
                         "occlusion none / moderate / severe; both write JSON + Markdown")
    ap.add_argument("--workers", type=int, default=0,
                    help="suite worker processes (0: auto, min(6, CPUs - 1) on a GPU host, CPUs otherwise)")
    ap.add_argument("--episodes-r0", type=int, default=None, help="suite: R0 episodes (default max(4, episodes / 4))")
    ap.add_argument("--episodes-diag", type=int, default=None,
                    help="suite: N=2 diagnostic episodes per variant (default max(4, episodes / 2))")
    ap.add_argument("--episodes-tight", type=int, default=None,
                    help="suite: episodes per variant of each tighter cell (default max(4, episodes / 4))")
    ap.add_argument("--tight-cells", default="n8w2,n12w1",
                    help="suite: comma-separated cells where the barrier is challenged harder (S1): n8w2 "
                         "(N=8, W2), n12w1 (N=12, W1, zero-shot team size), or none")
    ap.add_argument("--bench-episodes", type=int, default=2,
                    help="suite: V1 episodes of the isolated H1 latency benchmark, at least (0 = skip)")
    ap.add_argument("--bench-decisions", type=int, default=400,
                    help="suite: the benchmark adds episodes (up to 8) until this many batch-one decisions are "
                         "recorded; a one-sided 95%% bound of a 99th percentile needs 299")
    ap.add_argument("--legacy-row", action="store_true",
                    help="suite: add V1_LEGACY, the Stage A of the first release, as an audit reference")
    ap.add_argument("--stall-window", type=float, default=None,
                    help="end an episode as a stall after this many seconds without net progress "
                         "(default 10 in the suite, off otherwise; 0 = off)")
    ap.add_argument("--eval-out", default=None,
                    help="directory of the suite report (default <checkpoint dir>/eval_t1 or eval_t2)")
    ap.add_argument("--diag-wind", choices=["W0", "W1", "W2"], default="W0", help="wind of the N=2 diagnostic")
    ap.add_argument("--with-expert", action="store_true", help="add the privileged expert as a reference row")
    ap.add_argument("--z-jitter", type=float, default=0.5, help="start-altitude jitter [m]")
    ap.add_argument("--f-master", type=float, default=2.0)
    ap.add_argument("--f-dec", type=float, default=30.0)
    ap.add_argument("--latency", type=float, default=0.015, help="clone inference + transport latency [s]")
    ap.add_argument("--link-latency", type=float, default=0.01, help="downlink latency [s]")
    ap.add_argument("--packet-loss", type=float, default=0.0, help="safety-broadcast loss probability")
    ap.add_argument("--angle-jitter", type=float, default=0.0, help="start-angle jitter [deg] (0 = symmetric)")
    ap.add_argument("--t-max", type=float, default=60.0)
    ap.add_argument("--episodes", type=int, default=None,
                    help="episodes (default 1; per main cell and variant: 20 for --eval-suite t1, 12 for t2)")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: Optional[List[str]] = None) -> List[dict]:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.policy is None:
        args.policy = "learned" if args.checkpoint else "expert"
    if args.policy == "learned" and not args.checkpoint:
        ap.error("--policy learned needs --checkpoint")
    if args.stage_a is None:
        args.stage_a = args.policy == "learned"
    if args.eval_suite == "t2":
        if not args.checkpoint or args.task != "t2":
            ap.error("--eval-suite t2 needs --checkpoint and --task t2")
        args.episodes = args.episodes or 12
        print(f"CMA-VPA trained-network evaluation suite T2 (Table 6): {args.episodes} episodes per occlusion level "
              f"and variant, checkpoint {args.checkpoint}")
        return eval_suite_t2(args)
    if args.eval_suite:
        if not args.checkpoint or args.task != "t1":
            ap.error("--eval-suite t1 needs --checkpoint and --task t1")
        args.episodes = args.episodes or 20
        args.stall_window = 10.0 if args.stall_window is None else args.stall_window
        print(f"CMA-VPA trained-network evaluation suite T1: {args.episodes} episodes per main cell, checkpoint "
              f"{args.checkpoint}")
        return eval_suite_t1(args)
    args.episodes = args.episodes or 1
    args.stall_window = args.stall_window or 0.0
    if args.task == "t2":
        if args.mode == "fixed":
            ap.error("--task t2 supports --mode master or independent")
        print(f"CMA-VPA SITL demo, Task T2: two Panda arms, instruction '{args.instruction}', occlusion "
              f"{args.occlusion}, policy {args.policy}, mode {args.mode}{', NO Stage B' if args.no_stage_b else ''}; "
              f"loops master {args.f_master:g} Hz / clone {args.f_dec:g} Hz / executor 100 Hz")
        results = [asyncio.run(episode_t2(args, args.seed + k)) for k in range(args.episodes)]
        report_t2(args, results)
        return results

    what = args.policy if args.policy == "expert" else \
        f"trained networks ({os.path.basename(args.checkpoint)}, {'V1, Stage A on' if args.stage_a else 'V0, nu = 0'})"
    print(f"CMA-VPA SITL demo: N_a = {args.agents}, wind {args.wind}, policy {what}, mode {args.mode}; "
          f"loops master {args.f_master:g} Hz / clone {args.f_dec:g} Hz / executor 100 Hz")
    results = []
    for k in range(args.episodes):
        r = asyncio.run(episode(args, args.seed + k))
        results.append(r)
        ms = f"{r['makespan']:.2f} s" if math.isfinite(r["makespan"]) else f"n/a ({r['arrived']}/{args.agents} arrived)"
        print(f"\nepisode seed {r['seed']}: {'SUCCESS' if r['success'] else 'FAILURE'}")
        print(f"  makespan                  {ms}")
        print(f"  minimum separation d_min  {r['d_min']:.3f} m   (collision threshold 0.70 m, D = 1.20 m)")
        print(f"  collisions                {r['collisions']}")
        print(f"  Stage-B interventions     {r['interventions']} agent-ticks")
        print(f"  fallback onsets           {r['fallbacks']} (Prop. 9 certified {r['fallback_certified']}; "
              f"causes {_fmt_causes(r['fallback_causes'])}); braking {r['braking_ticks']} agent-ticks")
        print(f"  loops                     {r['master_cycles']} master cycles, {r['decisions']} clone decisions, "
              f"{round(r['sim_time'] / 0.01) + 1} executor ticks in {r['sim_time']:.2f} s simulated "
              f"({r['wall']:.1f} s wall)")
        if r["tick_ms"]:
            print(f"  executor tick (team)      p50 {r['tick_ms']['p50']:.2f} ms, p99 {r['tick_ms']['p99']:.2f} ms")
        if r["decide_ms"]:
            print(f"  clone decision (team)     median {statistics.median(r['decide_ms']):.2f} ms")
        if "timing" in r:
            tm, sa = r["timing"], r["stage_a"]
            med = lambda k: statistics.median(tm[k]) if tm[k] else 0.0  # noqa: E731
            print(f"  T_dec split (team)        network {med('network_ms'):.2f} ms, P_t build {med('build_ms'):.2f} ms, "
                  f"Stage-A QP {med('qp_ms'):.2f} ms"
                  + (f" ({med('qp_clone_ms'):.3f} ms per clone, {sa['backend']})" if tm["qp_clone_ms"] else "")
                  + f"; rendering {med('render_ms'):.2f} ms (simulator)")
            if sa["decisions"]:
                print(f"  Stage A                   {sa['guided']} guided, {sa['unguided']} unguided (empty P_t) "
                      f"clone decisions; {sa['native_fallbacks']} PyTorch fallbacks")
            print(f"  modes                     u_g = {r.get('u_g', '-')}, u_M = {r['modes']}")
        sim = max(r["sim_time"], 1e-9)
        bus = (r["uplinks"] * UPLINK_SIZE + r["downlinks"] * DOWNLINK_SIZE) / sim
        print(f"  traffic                   latent bus {bus:.0f} B/s, safety channel "
              f"{r['safety_packets'] * SAFETY_SIZE / sim:.0f} B/s")
    if len(results) > 1:
        succ = sum(r["success"] for r in results)
        mk = [r["makespan"] for r in results if math.isfinite(r["makespan"])]
        line = f"\nsummary over {len(results)} episodes: success {succ}/{len(results)}"
        if mk:
            line += f", makespan mean {statistics.mean(mk):.2f} s"
        line += (f", min d_min {min(r['d_min'] for r in results):.3f} m, collisions "
                 f"{sum(r['collisions'] for r in results)}, fallbacks {sum(r['fallbacks'] for r in results)}")
        print(line)
    return results


if __name__ == "__main__":
    main()
