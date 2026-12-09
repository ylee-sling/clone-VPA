# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Twist-space Stage A for arms (Task T2) and its consistency with the arm executor's Stage B (Proposition 6)."""

from __future__ import annotations

import math

import pytest
import torch

from cma_vpa.safety import native_qp
from cma_vpa.safety.arm_barrier import (PANDA_SPHERES, ArmExecutor, ArmExecutorConfig, ArmLimits, SphereTable,
                                        arm_safety_params)
from cma_vpa.safety.arm_stage_a import (TwistChunkMap, build_arm_stage_a_polytope, exp_so3, propagate_tcp)
from cma_vpa.safety.degg_flow import guided_solve
from cma_vpa.safety.margins import reciprocal_shares

DT = torch.float64
BACKENDS = ["torch"] + (["native"] if native_qp.available() else [])
LIM = ArmLimits()
CFG = arm_safety_params(LIM, PANDA_SPHERES)
R_DOWN = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=DT)
H = 16


def rz(a: float) -> torch.Tensor:
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=DT)


def encounter(seed: int):
    """Arm 0's hand moving toward the other arm's hand, which closes on the nearest sphere pair at
    ``kappa c_bar(rho)``, ``kappa`` in [0.5, 0.8]; ``None`` if some pair starts outside the HOCBF safe set.

    Faster encounters are mostly infeasible for Stage A at a first decision: the shares along a
    reference that does not brake ask for the same twist rate at every knot, which the twist box
    cannot accumulate; Stage B and the fallback handle those.
    """
    g = torch.Generator().manual_seed(seed)
    o = PANDA_SPHERES.offset_tensor(DT)
    r = PANDA_SPHERES.safety_radius_tensor(DT)
    R0 = exp_so3(0.15 * torch.randn(3, generator=g, dtype=DT)) @ R_DOWN
    p0 = torch.tensor([0.0, -0.10, 0.20], dtype=DT)
    v0 = torch.tensor([0.0, 0.22, 0.0], dtype=DT) + 0.05 * torch.randn(3, generator=g, dtype=DT)
    w0 = 0.25 * torch.randn(3, generator=g, dtype=DT)
    xi0 = torch.cat([v0, w0]).clamp(-LIM.twist_bound(DT), LIM.twist_bound(DT))
    R1 = rz(math.pi) @ exp_so3(0.15 * torch.randn(3, generator=g, dtype=DT)) @ R_DOWN
    gap = 0.30 + 0.12 * float(torch.rand((), generator=g, dtype=DT))
    p1 = p0 + torch.tensor([0.04 * float(torch.randn((), generator=g)), gap, 0.03 * float(torch.randn((), generator=g))],
                           dtype=DT)
    c0 = p0 + (R0 @ o.T).T
    c1 = p1 + (R1 @ o.T).T
    cd0 = xi0[:3] + torch.cross(xi0[3:].expand(5, 3), c0 - p0, dim=-1)
    d = torch.cdist(c0, c1) - (r.view(-1, 1) + r.view(1, -1))
    s, l = divmod(int(d.argmin()), 5)
    dp = c0[s] - c1[l]
    rho = float(dp.norm())
    D = float(r[s] + r[l])
    if rho <= D + 0.02:
        return None
    n = dp / rho
    c_bar = math.sqrt(2 * CFG.a_max * (rho - D) + CFG.varsigma ** 2) - CFG.varsigma
    kappa = 0.5 + 0.3 * float(torch.rand((), generator=g, dtype=DT))
    t = torch.linalg.cross(n, torch.tensor([0.0, 0.0, 1.0], dtype=DT))
    v1 = cd0[s] + kappa * c_bar * n + 0.05 * float(torch.randn((), generator=g)) * t
    nbr_vel = v1.expand(5, 3).clone()
    # every pair inside the safe set at the start (psi_1 >= 0)
    S = reciprocal_shares((c0.unsqueeze(1) - c1.unsqueeze(0)), (cd0.unsqueeze(1) - nbr_vel.unsqueeze(0)),
                          r.view(-1, 1) + r.view(1, -1), CFG, e_p=0.0, e_v=0.0)
    if not bool((S.psi1 >= 0).all()):
        return None
    return dict(p=p0, R=R0, xi=xi0, nbr_pos=c1, nbr_vel=nbr_vel, nbr_radius=r.clone(), R_base=rz(math.pi / 2))


def polytope_for(e, *, n_pin, shares, Xi_ref=None):
    cm = TwistChunkMap.from_base(e["R_base"].unsqueeze(0), LIM)
    Xi_ref = e["xi"].view(1, 1, 6).expand(1, H, 6).clone() if Xi_ref is None else Xi_ref
    poly = build_arm_stage_a_polytope(e["p"].unsqueeze(0), e["R"].unsqueeze(0), e["xi"].unsqueeze(0), Xi_ref,
                                      e["nbr_pos"].unsqueeze(0), e["nbr_vel"].unsqueeze(0),
                                      e["nbr_radius"].unsqueeze(0), cm, n_pin=n_pin, shares=shares, cfg=CFG,
                                      limits=LIM)
    return poly, cm


def exact_flow(target):
    def field(a, tau):
        return (target.to(a) - a) / (1.0 - tau)
    return field


def stage_b_first_tick(e, A, cm):
    """Publish the normalized chunk ``A (1, H, 7)`` at the decision time and run one arm-executor tick."""
    ex = ArmExecutor(1, 5, ArmExecutorConfig(limits=LIM, spheres=PANDA_SPHERES, safety=CFG, H=H))
    xi = cm.to_world(A[..., :6])
    ex.publish_chunk(torch.ones(1, dtype=torch.bool), xi, A[..., 6], torch.zeros(1, dtype=DT),
                     torch.full((1,), H, dtype=torch.long), 0.0)
    tbl = SphereTable(pos=e["nbr_pos"].unsqueeze(0), vel=e["nbr_vel"].unsqueeze(0),
                      radius=e["nbr_radius"].unsqueeze(0), flags=torch.zeros(1, 5, dtype=torch.uint8),
                      stamp=torch.zeros(1, 5, dtype=DT), present=torch.ones(1, 5, dtype=torch.bool))
    return ex.tick(0.0, e["p"].unsqueeze(0), e["R"].unsqueeze(0), e["xi"][:3].unsqueeze(0), e["xi"][3:].unsqueeze(0),
                   tbl, keep_shares=True)


def nominal_chunk(e, cm, seed):
    """Constant twist that keeps closing on the other hand, plus noise: the shares bind."""
    g = torch.Generator().manual_seed(seed)
    xi = e["xi"].view(1, 1, 6).expand(1, H, 6).clone()
    xi[..., 1] = xi[..., 1] + 0.10 + 0.02 * torch.randn(1, H, generator=g, dtype=DT)
    a = cm.to_normalized(xi).clamp(-1, 1)
    return torch.cat([a, torch.ones(1, H, 1, dtype=DT)], -1)


@pytest.fixture(scope="module")
def cases():
    """Encounters whose projection succeeds and where Stage B has at least one active share at the first tick."""
    out = []
    for seed in range(48):
        e = encounter(seed)
        if e is None:
            continue
        poly, cm = polytope_for(e, n_pin=1, shares="heard")
        target = nominal_chunk(e, cm, seed)
        res = guided_solve(exact_flow(target), torch.zeros_like(target), poly, 2, n_channels=6, backend="torch")
        if not bool(res.guided.all()):
            continue
        cmd = stage_b_first_tick(e, res.A, cm)
        if int(cmd.n_active[0]) > 0:
            out.append((seed, e))
    assert len(out) >= 16, len(out)
    return out


# ---------------------------------------------------------------------------
# geometry and layout
# ---------------------------------------------------------------------------
def test_twist_chunk_map_matches_the_environment():
    from cma_vpa.envs import AssemblyConfig, DualArmAssemblyEnv

    env = DualArmAssemblyEnv(AssemblyConfig(seed=0))
    g = torch.Generator().manual_seed(0)
    a = 2 * torch.rand(1, 2, 7, generator=g, dtype=DT) - 1
    world = env.to_world_twist(a)                                                    # (1, 2, 6)
    cm = TwistChunkMap.from_base(env.base_R.to(DT), env.cfg.limits)
    assert torch.allclose(cm.to_world(a[0].unsqueeze(1))[:, 0], world[0], atol=1e-12)
    assert torch.allclose(cm.to_normalized(world[0].unsqueeze(1))[:, 0], a[0, :, :6], atol=1e-12)


def test_propagation_integrates_the_rigid_motion():
    g = torch.Generator().manual_seed(3)
    Xi = (0.3 * torch.randn(2, 1, 6, generator=g, dtype=DT)).expand(2, 50, 6)      # constant twists
    R0 = exp_so3(torch.randn(2, 3, generator=g, dtype=DT))
    P, R = propagate_tcp(torch.zeros(2, 3, dtype=DT), R0, Xi, 0.01)
    t = 0.01 * 49
    assert torch.allclose(R[:, -1], exp_so3(t * Xi[:, 0, 3:]) @ R0, atol=1e-12)
    assert torch.allclose(P[:, -1], t * Xi[:, 0, :3], atol=1e-12)
    assert torch.allclose(R[:, -1] @ R[:, -1].transpose(-1, -2), torch.eye(3, dtype=DT).expand(2, 3, 3), atol=1e-12)


def test_polytope_rows_are_the_shares_and_boxes_of_stage_b(cases):
    e = cases[0][1]
    poly, cm = polytope_for(e, n_pin=None, shares="heard")
    assert poly.pairs == (5, 5) and poly.H == H and poly.rows().n == 6 * H
    nS = (H - 1) * 25
    assert poly.layout["share"] == (0, nS) and poly.h.shape[1] == nS + (H - 1) * 12 + H * 12 + H * 12
    # the knot-0 share rows are Stage B's rows at the current state, pulled back through the chunk map
    sh = poly.shares
    G = poly.dense()[0]
    for p_ in range(25):
        if not bool(poly.row_mask[0, p_]):
            continue
        s, l = divmod(p_, 5)
        r = e["R"] @ PANDA_SPHERES.offset_tensor(DT)[s]
        g_ = 2.0 * (e["p"] + r - e["nbr_pos"][l])
        row = torch.cat([g_, torch.linalg.cross(r, g_)]) @ cm.M[0]
        assert torch.allclose(G[p_, :6], row, atol=1e-10) and torch.allclose(G[p_, 6:12], -row, atol=1e-10)
        zeta = 0.5 * (sh.beta[0, 0, s, l] + sh.eps[0, 0, s, l])
        assert torch.allclose(poly.h[0, p_], -CFG.T_c * zeta, rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_pinned_knot_and_terminal_exactness(backend, cases):
    for seed, e in cases[:6]:
        poly, cm = polytope_for(e, n_pin=3, shares="heard",
                                Xi_ref=e["xi"].view(1, 1, 6).expand(1, H, 6) + 0.01 * torch.arange(H, dtype=DT).view(1, H, 1))
        target = nominal_chunk(e, cm, seed)
        res = guided_solve(exact_flow(target), torch.zeros_like(target), poly, 2, n_channels=6, backend=backend)
        assert bool(res.terminal_feasible.all()) and bool(res.terminal_exact.all())     # Lemma 17(c)
        xi = cm.to_world(res.A[..., :6])
        assert torch.allclose(xi[0, 0], e["xi"], atol=1e-12)                           # knot 0 = current twist
        ref = e["xi"] + 0.01 * torch.arange(H, dtype=DT).view(H, 1)
        assert torch.allclose(xi[0, 1:3], ref[1:3], atol=1e-12)                        # the committed prefix
        assert torch.equal(res.A[..., 6], target[..., 6])                             # gripper passes through


# ---------------------------------------------------------------------------
# Proposition 6
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("backend", BACKENDS)
def test_proposition_6_stage_a_chunk_passes_arm_stage_b_unchanged(backend, cases):
    worst = 0.0
    for seed, e in cases:
        poly, cm = polytope_for(e, n_pin=1, shares="heard")
        target = nominal_chunk(e, cm, seed)
        res = guided_solve(exact_flow(target), torch.zeros_like(target), poly, 2, n_channels=6, backend=backend)
        cmd = stage_b_first_tick(e, res.A, cm)
        assert int(cmd.n_active[0]) > 0 and bool(cmd.stage_b_ok[0])
        worst = max(worst, float((cmd.u_star - cmd.u_hat).abs().max()))
    assert worst <= 1e-6, worst


def test_the_unpinned_construction_does_not_pass_unchanged(cases):
    """Knot 0 free and only the reference-active shares: Stage B has to correct the first tick."""
    big = 0
    for seed, e in cases:
        poly, cm = polytope_for(e, n_pin=None, shares="active")
        target = nominal_chunk(e, cm, seed)
        res = guided_solve(exact_flow(target), torch.zeros_like(target), poly, 2, n_channels=6, backend="torch")
        cmd = stage_b_first_tick(e, res.A, cm)
        big += float((cmd.u_star - cmd.u_hat).abs().max()) > 1e-3
    assert big >= len(cases) // 2, (big, len(cases))
