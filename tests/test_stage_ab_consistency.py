# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Consistency of Stage A (flow-time guidance) with Stage B (executor), Proposition 6.

Stage B projects ``u^ = clip((v_nom_{n+1} - v^) / T_c)``; Proposition 6 says it
leaves ``u^`` unchanged when the frozen data of Stage A equal the current data and
the vehicle tracks the chunk. These tests check the construction that makes this
true: the committed prefix of the chunk is pinned to the executed trajectory
(knot 0 at ``v^``), Stage A keeps the share of every heard neighbour, and the
velocity attenuation enters before the last projection.
"""

from __future__ import annotations

import math
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cma_vpa.safety.degg_flow as DF  # noqa: E402
from cma_vpa.envs import AntipodalCrossing, CrossingConfig, CrossingRunner  # noqa: E402
from cma_vpa.safety import native_qp  # noqa: E402
from cma_vpa.safety.executor import Chunk, Executor, ExecutorConfig, NeighborTable  # noqa: E402
from cma_vpa.safety.params import DEFAULT_PARAMS as P  # noqa: E402
from cma_vpa.safety.qp_solvers import hildreth  # noqa: E402

DT = torch.float64
BACKENDS = ["torch"] + (["native"] if native_qp.available() else [])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def encounter(seed: int, N: int = 3):
    """Agent 0 at the origin moving +x; neighbours ahead, closing at ``kappa c_bar(rho)``, ``kappa`` in [0.9, 0.99].

    Every pair starts inside the HOCBF safe set (``psi_1 >= 0``, Theorem 1) and near its boundary, so the
    shares bind; the neighbours lie in a forward cone, so the cone condition of Theorem 3(b) holds.
    """
    g = torch.Generator().manual_seed(seed)
    D = 2 * P.r_s
    p = torch.zeros(N + 1, 3, dtype=DT)
    v = torch.zeros(N + 1, 3, dtype=DT)
    v[0, 0] = 3.0
    for j in range(1, N + 1):
        ang = (torch.rand((), generator=g, dtype=DT) - 0.5) * 1.2
        rho = 3.0 + 3.0 * torch.rand((), generator=g, dtype=DT)
        p[j, :2] = rho * torch.stack([torch.cos(ang), torch.sin(ang)])
        n = (p[0] - p[j]) / rho                                          # unit vector from j to agent 0
        c_bar = math.sqrt(2 * P.a_max * (float(rho) - D) + P.varsigma ** 2) - P.varsigma
        kappa = 0.9 + 0.09 * float(torch.rand((), generator=g, dtype=DT))
        tangent = torch.stack([-n[1], n[0], torch.zeros((), dtype=DT)])
        v[j] = v[0] + kappa * c_bar * n + 0.5 * float(torch.randn((), generator=g, dtype=DT)) * tangent
    return p, v


def straight_chunk(v0: torch.Tensor, H: int, cm: DF.ChunkMap, extra=None) -> torch.Tensor:
    """Nominal chunk ``(1, H, 4)`` at the current velocity (plus an optional constant offset) - aims at the conflict."""
    V = v0.view(1, 1, 3).expand(1, H, 3).clone()
    if extra is not None:
        V = V + extra.view(1, 1, 3)
    a = cm.to_normalized(V)
    return torch.cat([a, torch.zeros(1, H, 1, dtype=DT)], -1)


def exact_flow(target: torch.Tensor):
    """A velocity field whose endpoint estimate is ``target`` at every flow time."""
    def field(a, tau):
        return (target.to(a) - a) / (1.0 - tau)
    return field


def polytope_for(p, v, H, cm, *, n_pin, shares, V_ref=None):
    nb_p, nb_v = p[1:].unsqueeze(0), v[1:].unsqueeze(0)
    V_ref = DF.constant_velocity_reference(v[:1], H) if V_ref is None else V_ref
    return DF.build_stage_a_polytope(p[:1], v[:1], V_ref, nb_p, nb_v, cm, D=2 * P.r_s, cfg=P,
                                     n_pin=n_pin, shares=shares)


def stage_b_first_tick(p, v, A, cm, H):
    """Publish ``A`` for agent 0 at its decision time and run one executor tick; returns the command."""
    N = p.shape[0] - 1
    ex = Executor(1, N, ExecutorConfig(safety=P, H=H))
    ch = Chunk.from_normalized(A.to(DT), cm, 1.0, torch.zeros(1, dtype=DT), torch.full((1,), H, dtype=torch.long))
    ex.publish_chunk(torch.ones(1, dtype=torch.bool), ch, 0.0)
    nb = NeighborTable(pos=p[1:].unsqueeze(0), vel=v[1:].unsqueeze(0), radius=torch.full((1, N), P.r_s, dtype=DT),
                       flags=torch.zeros(1, N, dtype=torch.uint8), stamp=torch.zeros(1, N, dtype=DT),
                       present=torch.ones(1, N, dtype=torch.bool), ids=torch.arange(1, N + 1).unsqueeze(0))
    return ex.tick(0.0, p[:1], v[:1], nb, keep_shares=True)


# ---------------------------------------------------------------------------
# pinned coordinates
# ---------------------------------------------------------------------------
def test_pin_coordinates_is_the_projection_onto_the_pinned_polyhedron():
    g = torch.Generator().manual_seed(0)
    B, m, n = 4, 12, 8
    G = torch.randn(B, m, n, generator=g, dtype=DT)
    G[:, :3, 4:] = 0.0                                      # rows 0..2 touch only coordinates 0..3
    x0 = torch.randn(B, n, generator=g, dtype=DT)
    h = (G @ x0.unsqueeze(-1)).squeeze(-1) + torch.rand(B, m, generator=g, dtype=DT)   # x0 is interior
    poly = DF.Polyhedron(G=G, h=h)
    fixed = torch.zeros(B, n, dtype=torch.bool)
    fixed[:, :4] = True
    value = x0 + 0.1 * torch.randn(B, n, generator=g, dtype=DT)
    pinned = DF.pin_coordinates(poly, fixed, value)
    assert not bool(pinned.row_mask[:, :3].any())           # rows without a free coordinate are masked
    y = 3.0 * torch.randn(B, n, generator=g, dtype=DT)
    got = pinned.apply_fixed(hildreth(y, pinned.dense(), pinned.h, row_mask=pinned.row_mask, polish=True).x)
    # reference: the reduced problem in the free coordinates only
    Gf, Gp = G[:, 3:, 4:], G[:, 3:, :4]
    hf = h[:, 3:] - (Gp @ value[:, :4].unsqueeze(-1)).squeeze(-1)
    ref = hildreth(y[:, 4:], Gf, hf, polish=True).x
    assert torch.allclose(got[:, :4], value[:, :4], atol=0, rtol=0)
    assert torch.allclose(got[:, 4:], ref, atol=1e-8)
    assert bool(pinned.contains(got).all())
    bad = got.clone()
    bad[:, 0] += 1e-3
    assert not bool(pinned.contains(bad).any())             # pinned coordinates are part of membership
    sub = pinned.take(torch.tensor([2]))
    assert torch.allclose(sub.apply_fixed(hildreth(y[2:3], sub.dense(), sub.h, row_mask=sub.row_mask,
                                                   polish=True).x), got[2:3], atol=1e-10)


@pytest.mark.parametrize("t, latency, expected", [(0.0, 0.0, 1), (0.04, 0.0, 1), (0.0, 0.015, 3),
                                                  (1 / 30, 0.015, 3), (2 / 30, 0.015, 4), (0.1, 0.015, 3)])
def test_committed_knots(t, latency, expected):
    assert int(DF.committed_knots(t, latency, 0.01)) == expected


def test_committed_knots_cover_the_executed_path_until_the_switch():
    g = torch.Generator().manual_seed(1)
    Tc = 0.01
    for _ in range(200):
        t = float(torch.rand((), generator=g)) * 3.0
        L = float(torch.rand((), generator=g)) * 0.05
        n = int(DF.committed_knots(t, L, Tc))
        s_sw = math.ceil((t + L) / Tc - 1e-9) * Tc              # first executor tick that sees the chunk
        assert (n - 1) * Tc >= s_sw - t - 1e-9                  # the vehicle's state at the switch is pinned
        assert (n - 2) * Tc < s_sw - t + 1e-9                   # and nothing beyond the knot after it


@pytest.mark.parametrize("backend", BACKENDS)
def test_stage_a_keeps_the_committed_prefix_and_lemma_17c(backend):
    H = 32
    p, v = encounter(3)
    cm = DF.ChunkMap.from_yaw(torch.zeros(1, dtype=DT), scale=8.0)
    V_prev = (v[:1] + torch.linspace(0, 1, H, dtype=DT).view(1, H, 1) * torch.tensor([0.0, 0.8, 0.0],
                                                                                         dtype=DT)).clone()
    for n_pin in (1, 3, 5):
        poly = polytope_for(p, v, H, cm, n_pin=n_pin, shares="heard", V_ref=V_prev)
        A_nom = straight_chunk(v[0], H, cm, extra=torch.tensor([1.5, 0.0, 0.0], dtype=DT))
        out = DF.guided_solve(exact_flow(A_nom), torch.zeros_like(A_nom), poly, 2, backend=backend)
        V = cm.to_world(out.A[..., :3])
        assert torch.allclose(V[0, 0], v[0], atol=1e-12)                       # knot 0 = v^
        assert torch.allclose(V[0, 1:n_pin], V_prev[0, 1:n_pin], atol=1e-12)   # in-flight knots = executed path
        assert bool(out.terminal_feasible.all()) and bool(out.terminal_exact.all())   # Lemma 17(c)


@pytest.mark.parametrize("backend", BACKENDS)
def test_attenuation_enters_before_the_last_projection(backend):
    H = 32
    p, v = encounter(5)
    cm = DF.ChunkMap.from_yaw(torch.zeros(1, dtype=DT), scale=8.0)
    poly = polytope_for(p, v, H, cm, n_pin=1, shares="heard")
    A_nom = straight_chunk(v[0], H, cm)
    alpha = torch.tensor([0.9], dtype=DT)
    out = DF.guided_solve(exact_flow(A_nom), torch.zeros_like(A_nom), poly, 2, backend=backend, final_scale=alpha)
    assert bool(out.terminal_feasible.all())                 # the published chunk itself lies in P_t
    assert torch.allclose(cm.to_world(out.A[..., :3])[0, 0], v[0], atol=1e-12)
    # without guidance the scale is exactly the post-hoc attenuation of the unguided chunk
    plain = DF.guided_solve(exact_flow(A_nom), torch.zeros_like(A_nom), poly, 2, nu=[0.0, 0.0], backend=backend,
                            final_scale=alpha)
    expect = A_nom.clone()
    expect[..., :3] *= 0.9
    assert torch.allclose(plain.A, expect.clamp(-1, 1), atol=1e-12)


# ---------------------------------------------------------------------------
# Proposition 6
# ---------------------------------------------------------------------------
def guided_cases(backend, n_pin, shares, seeds=range(40)):
    """(intervention at the first tick, |V_0 - v^|) of every encounter whose ``P_t`` Stage A could project onto.

    An empty ``P_t`` (Stage A returns the unguided chunk) is outside the premise of Proposition 6.
    """
    H = 32
    cm = DF.ChunkMap.from_yaw(torch.zeros(1, dtype=DT), scale=8.0)
    out_cases = []
    for seed in seeds:
        p, v = encounter(seed, N=2)
        A_nom = straight_chunk(v[0], H, cm, extra=torch.tensor([2.0, 0.0, 0.0], dtype=DT))   # speeds into them
        poly = polytope_for(p, v, H, cm, n_pin=n_pin, shares=shares)
        out = DF.guided_solve(exact_flow(A_nom), torch.zeros_like(A_nom), poly, 2, backend=backend)
        if not bool(out.guided[0]):
            continue
        assert bool(out.terminal_exact.all())
        cmd = stage_b_first_tick(p, v, out.A, cm, H)
        assert bool((cmd.shares.psi1[0] >= 0).all())               # the encounter starts in C^HO
        if int(cmd.n_active[0]) == 0:
            continue
        assert bool(cmd.stage_b_ok.all())
        V = cm.to_world(out.A[..., :3])[0]
        assert torch.allclose(cmd.u_hat[0], torch.clamp((V[1] - v[0]) / P.T_c, -P.u_inf, P.u_inf), atol=1e-9)
        out_cases.append((float(cmd.intervention[0]), float((V[0] - v[0]).norm())))
    return out_cases


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shares", ["heard", "active"])
def test_proposition_6_stage_a_chunk_passes_stage_b_unchanged_at_knot_0(backend, shares):
    """Matching data, binding shares: the executor's first tick on a Stage-A chunk needs no Stage-B correction."""
    cases = guided_cases(backend, n_pin=1, shares=shares)
    assert len(cases) >= 10                                     # guided encounters with active Stage-B shares
    assert max(iv for iv, _ in cases) <= 1e-6
    assert max(jump for _, jump in cases) <= 1e-12             # knot 0 is v^


def test_proposition_6_fails_without_the_pinned_knot():
    """The first release left knot 0 free: the projection moved it, and Stage B undid the step."""
    cases = guided_cases("torch", n_pin=None, shares="active")
    assert len(cases) >= 10
    bad = [iv for iv, jump in cases if iv > 1.0]
    assert len(bad) >= len(cases) // 2 and all(jump > 1e-3 for iv, jump in cases if iv > 1e-6)


# ---------------------------------------------------------------------------
# closed loop
# ---------------------------------------------------------------------------
class RampPolicy:
    """Deterministic nominal: a smooth ramp from ``v^`` toward the goal, projected by Stage A."""

    def __init__(self, env, pin, shares, K=2):
        self.env, self.pin, self.shares, self.K = env, pin, shares, K
        self.executor, self.latency, self.prev_V, self.prev_stamp, self.lam, self.n_decisions = None, 0.0, None, 0.0, None, 0

    def uplinks(self, now, flags):
        return []

    def on_downlink(self, msgs, now, **kw):
        pass

    def decide(self, now, nbrs=None):
        env, H, Tc = self.env, 32, self.env.safety.T_c
        d = env.goals - env.sim.p
        dist = d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        v_des = d / dist * torch.clamp(dist / 1.5, max=1.0) * env.cfg.v_h
        dv = (v_des - env.sim.v).unsqueeze(1)
        nv = dv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        k = torch.arange(H, dtype=DT).view(1, H, 1)
        V_nom = env.sim.v.unsqueeze(1) + dv / nv * torch.minimum(3.0 * k * Tc, nv)
        cm = env.chunk_map()
        A_nom = torch.cat([cm.to_normalized(V_nom), torch.zeros(V_nom.shape[0], H, 1, dtype=DT)], -1)
        V_ref = (DF.shift_reference(self.prev_V, (now - self.prev_stamp) / Tc) if self.prev_V is not None
                 else env.sim.v.unsqueeze(1).expand(-1, H, -1).clone())
        age = now - nbrs.stamp
        p_j = nbrs.pos + nbrs.vel * age.unsqueeze(-1)
        heard = nbrs.present & ((env.sim.p.unsqueeze(1) - p_j).norm(dim=-1) <= env.safety.R_link) & (age <= 0.05)
        n_pin = None if self.pin == "none" else int(DF.committed_knots(now, 0.0 if self.n_decisions == 0
                                                                        else self.latency, Tc))
        poly = DF.build_stage_a_polytope(env.sim.p, env.sim.v, V_ref, p_j, nbrs.vel, cm,
                                         D=self.executor.radius.unsqueeze(-1) + nbrs.radius, heard=heard,
                                         cfg=env.safety, dense=False, n_pin=n_pin, shares=self.shares)
        out = DF.guided_solve(exact_flow(A_nom), torch.zeros_like(A_nom), poly, self.K, lam0=self.lam)
        self.lam = out.lam
        self.prev_V, self.prev_stamp = cm.to_world(out.A[..., :3]), now
        self.n_decisions += 1
        B = A_nom.shape[0]
        return {"A": out.A, "H_val": torch.full((B,), H, dtype=torch.long), "sigma_bar": torch.zeros(B, dtype=DT),
                "prim": torch.zeros(B, dtype=torch.long)}


def closed_loop(pin, shares):
    env = AntipodalCrossing(CrossingConfig(n_agents=4, wind="W0", seed=1, T_max=5.5, angle_jitter_deg=4.0))
    pol = RampPolicy(env, pin, shares)
    runner = CrossingRunner(env, pol, None, f_dec=30.0, latency=0.015)
    ex, iv = runner.executor, []
    tick = ex.tick

    def spy(*a, **k):
        cmd = tick(*a, **k)
        iv.append(cmd.intervention[~cmd.braking])
        return cmd

    ex.tick = spy
    res = runner.run(stop_when_done=False)
    return torch.cat(iv), res


def test_closed_loop_stage_b_accepts_the_consistent_stage_a_chunks():
    """Converging vehicles with a goal-seeking nominal: Stage B never corrects the consistent Stage-A chunks."""
    iv, res = closed_loop("latency", "heard")
    assert res.collisions == 0 and res.fallback_events == 0
    assert float(iv.max()) <= 1e-6
    legacy, res0 = closed_loop("none", "active")                # the construction of the first release
    assert float(legacy.max()) > 1.0
