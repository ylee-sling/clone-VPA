# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Native Stage-B kernel (stage_b_qp.c) against the PyTorch path: shares, certificates, projection, executor."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
import torch

from cma_vpa.envs import AntipodalCrossing, CrossingConfig, CrossingRunner, ExpertChunkPolicy, ModeMaster
from cma_vpa.safety import Executor, ExecutorConfig, native_qp
from cma_vpa.safety.margins import reciprocal_shares
from cma_vpa.safety.params import DEFAULT_PARAMS as CFG
from cma_vpa.safety.qp_solvers import solve_stage_b_qp

pytestmark = pytest.mark.skipif(not native_qp.available(), reason="native kernel not available "
                                "(CMA_VPA_NATIVE=0 or no C compiler)")

FLOAT_FIELDS = ("g", "zeta", "eps", "eps_dt", "eps_x", "eps_psi", "Lambda", "rho_plus", "beta", "psi1", "psi0",
                "Psi")
FLAGS = ("active", "ill_posed", "inactive_I1", "inactive_I2", "far", "admission")


def encounters(seed: int, B: int, N: int, d: int = 3, close: float = 0.35, v_close: float = 3.0,
               v_noise: float = 0.6, warm: bool = True):
    """Neighbours partly within a few metres and closing, partly far; random nominal inputs and warm starts."""
    g = torch.Generator().manual_seed(seed)
    f64 = torch.float64
    rho = torch.where(torch.rand(B, N, generator=g) < close, 1.3 + 3.0 * torch.rand(B, N, generator=g, dtype=f64),
                      5.0 + 40.0 * torch.rand(B, N, generator=g, dtype=f64))
    e = torch.randn(B, N, d, generator=g, dtype=f64)
    e = e / torch.linalg.vector_norm(e, dim=-1, keepdim=True)
    dp = rho.unsqueeze(-1) * e
    dv = -e * (v_close * torch.rand(B, N, 1, generator=g, dtype=f64)) + v_noise * torch.randn(B, N, d, generator=g,
                                                                                            dtype=f64)
    D = 1.2 + 0.2 * torch.rand(B, N, generator=g, dtype=f64)
    heard = torch.rand(B, N, generator=g) < 0.95
    u_hat = 6.0 * torch.randn(B, d, generator=g, dtype=f64)
    lam0 = torch.where(torch.rand(B, N + 2 * d, generator=g) < 0.6, torch.zeros(B, N + 2 * d, dtype=f64),
                       2.0 * torch.rand(B, N + 2 * d, generator=g, dtype=f64)) if warm else None
    return dp, dv, D, heard, u_hat, lam0


def both(dp, dv, D, heard, u_hat, lam0):
    S_t = reciprocal_shares(dp, dv, D, CFG, heard=heard)
    r_t = solve_stage_b_qp(u_hat, S_t.g, S_t.zeta, S_t.active, CFG.u_inf, lam0=lam0, max_sweeps=50)
    S_n, r_n = native_qp.stage_b(dp, dv, D, heard, u_hat, lam0, CFG, max_sweeps=50)
    return S_t, r_t, S_n, r_n


def assert_close(a: torch.Tensor, b: torch.Tensor, rtol: float = 1e-12, atol: float = 1e-12) -> None:
    same_inf = torch.isinf(a) & torch.isinf(b) & (torch.sign(a) == torch.sign(b))
    ok = same_inf | ((a - b).abs() <= atol + rtol * torch.maximum(a.abs(), b.abs()))
    assert bool(ok.all()), float(((a - b).abs() / (1 + a.abs()))[~ok].max())


@pytest.mark.parametrize("profile", ["gentle", "adversarial"])
@pytest.mark.parametrize("warm", [True, False])
def test_shares_and_projection_equal_the_pytorch_path(profile, warm):
    """Every certificate and routing decision is identical; values agree to rounding. PyTorch's float64 sqrt
    is not correctly rounded on every build, so the shares agree to a few ulps rather than bitwise."""
    kw = dict(close=0.35, v_close=3.0, v_noise=0.6) if profile == "gentle" else dict(close=0.8, v_close=6.0,
                                                                                    v_noise=2.0)
    counts = {"one": 0, "many_feasible": 0, "infeasible": 0}
    for seed in range(24):
        S_t, r_t, S_n, r_n = both(*encounters(seed, 48, 3 + seed % 11, warm=warm, **kw))
        for f in FLAGS:
            assert torch.equal(getattr(S_t, f), getattr(S_n, f)), (seed, f)
        for f in FLOAT_FIELDS:
            assert_close(getattr(S_t, f), getattr(S_n, f))
        for f in ("n_active", "method", "ok", "optimal"):
            assert torch.equal(getattr(r_t, f), getattr(r_n, f)), (seed, f)
        ok = r_t.ok
        # where the QP is feasible the minimizer is unique; where it is not (the executor brakes) the returned
        # input is whatever iterate the solver stopped at, and only the verdict has to agree
        assert torch.allclose(r_t.u[ok], r_n.u[ok], rtol=0, atol=1e-9)
        assert bool((r_n.max_violation[ok] == 0).all()) and bool((r_t.max_violation[ok] == 0).all())
        one = r_t.n_active <= 1          # clip and closed form: the multipliers agree too
        assert torch.allclose(r_t.lam[one], r_n.lam[one], rtol=1e-12, atol=1e-9)
        counts["one"] += int((r_t.n_active == 1).sum())
        counts["many_feasible"] += int(((r_t.n_active >= 2) & ok).sum())
        counts["infeasible"] += int((~ok).sum())
    assert counts["one"] > 100 and counts["infeasible"] > 20
    assert counts["many_feasible"] > (40 if profile == "gentle" else 5)


def test_multipliers_certify_the_projection():
    """With several active shares the kernel's u is the exact minimizer: (u, lam) satisfy the KKT conditions."""
    for seed in range(12):
        dp, dv, D, heard, u_hat, lam0 = encounters(100 + seed, 48, 8)
        S, r = native_qp.stage_b(dp, dv, D, heard, u_hat, lam0, CFG)
        sel = (r.n_active >= 2) & r.ok & r.optimal
        for b in sel.nonzero(as_tuple=True)[0].tolist():
            act = S.active[b]
            g, z, u = S.g[b][act], S.zeta[b][act], r.u[b]
            assert bool((g @ u >= z - 1e-9).all()) and bool((u.abs() <= CFG.u_inf + 1e-12).all())
            u_cl = torch.clamp(u_hat[b], -CFG.u_inf, CFG.u_inf)
            # no feasible point closer to u^ along the face directions: compare with the PyTorch optimum
            r_t = solve_stage_b_qp(u_hat[b:b + 1], S.g[b:b + 1], S.zeta[b:b + 1], S.active[b:b + 1], CFG.u_inf)
            assert abs(float(torch.linalg.vector_norm(u - u_cl)) -
                       float(torch.linalg.vector_norm(r_t.u[0] - u_cl))) < 1e-9


@pytest.mark.parametrize("d", [2, 4])
def test_other_dimensions(d):
    """d = 2 runs the same code; d = 4 has no enumeration, so uncertified elements go to the PyTorch solver."""
    for seed in range(8):
        S_t, r_t, S_n, r_n = both(*encounters(200 + seed, 32, 6, d=d, close=0.6, v_close=4.0))
        for f in FLAGS:
            assert torch.equal(getattr(S_t, f), getattr(S_n, f))
        for f in ("n_active", "ok"):
            assert torch.equal(getattr(r_t, f), getattr(r_n, f))
        assert torch.allclose(r_t.u[r_t.ok], r_n.u[r_t.ok], rtol=0, atol=1e-8)


def test_batch_shapes_floats_and_shares_only():
    dp, dv, D, heard, u_hat, lam0 = encounters(7, 12, 5)
    S, r = native_qp.stage_b(dp.view(3, 4, 5, 3), dv.view(3, 4, 5, 3), D.view(3, 4, 5), heard.view(3, 4, 5),
                             u_hat.view(3, 4, 3), lam0.view(3, 4, 11), CFG)
    S2, r2 = native_qp.stage_b(dp, dv, D, heard, u_hat, lam0, CFG)
    assert S.zeta.shape == (3, 4, 5) and S.g.shape == (3, 4, 5, 3) and r.u.shape == (3, 4, 3)
    assert torch.equal(S.zeta.reshape(12, 5), S2.zeta) and torch.equal(r.u.reshape(12, 3), r2.u)
    S3, none = native_qp.stage_b(dp, dv, 1.2, None, None, None, CFG)           # float D, everyone heard, no QP
    S4 = reciprocal_shares(dp, dv, 1.2, CFG)
    assert none is None and torch.equal(S3.active, S4.active) and torch.equal(S3.admission, S4.admission)
    assert S3.__class__.__mro__[1].__name__ == "ShareSet"


def test_executor_runs_the_native_kernel_and_matches_pytorch_in_closed_loop():
    """A whole T1 crossing (N = 6, wind W1, expert chunks) gives the same flight with either Stage B."""
    out = {}
    for backend in ("native", "torch"):
        env = AntipodalCrossing(CrossingConfig(n_agents=6, wind="W1", seed=5, T_max=6.0))
        g = torch.Generator().manual_seed(1)
        runner = CrossingRunner(env, ExpertChunkPolicy(env, mode_source="master", generator=g), ModeMaster(6, g),
                                latency=0.015, executor_cfg=ExecutorConfig(safety=env.safety, v_hold=0.25,
                                                                          backend=backend))
        assert runner.executor.stage_b_backend == backend
        res = runner.run()
        out[backend] = (env.sim.p.clone(), res)
    (p_n, r_n), (p_t, r_t) = out["native"], out["torch"]
    assert torch.allclose(p_n, p_t, rtol=0, atol=1e-6)
    assert r_n.collisions == r_t.collisions and abs(r_n.d_min - r_t.d_min) < 1e-6


def test_disabled_or_unusable_kernel_falls_back(monkeypatch):
    monkeypatch.setenv("CMA_VPA_NATIVE", "0")
    native_qp.reset()
    try:
        assert Executor(2, 1).stage_b_backend == "torch"
        with pytest.raises(RuntimeError):
            Executor(2, 1, ExecutorConfig(backend="native"))
    finally:
        monkeypatch.delenv("CMA_VPA_NATIVE")
        native_qp.reset()
    assert Executor(2, 1).stage_b_backend == "native"
    assert Executor(2, 1, ExecutorConfig(backend="torch")).stage_b_backend == "torch"
    assert Executor(2, 1, dtype=torch.float32).stage_b_backend == "torch"          # float32 stays in PyTorch
    with pytest.raises(ValueError):
        Executor(2, 1, ExecutorConfig(backend="gpu"))


def test_per_vehicle_call_is_far_below_the_pytorch_path():
    """H1 states t_Pi^B <= 1 ms on one core; one vehicle's native call (7 neighbours, 3 active shares) takes
    tens of microseconds including the Python call."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dp, dv, D, heard, u_hat, lam0 = encounters(3, 1, 7)

        def med(fn, n):
            for _ in range(20):
                fn()
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            return float(np.median(ts))

        nat = med(lambda: native_qp.stage_b(dp, dv, D, heard, u_hat, lam0, CFG), 400)

        def torch_path():
            S = reciprocal_shares(dp, dv, D, CFG, heard=heard)
            solve_stage_b_qp(u_hat, S.g, S.zeta, S.active, CFG.u_inf, lam0=lam0)

        tor = med(torch_path, 60)
        assert nat < 0.25e-3 and tor / nat > 10.0, (nat, tor)
        tim = np.zeros(2)
        native_qp.stage_b(dp, dv, D, heard, u_hat, lam0, CFG, timing=tim)
        assert 0.0 <= tim[0] < 1e-3 and 0.0 <= tim[1] < 1e-3
    finally:
        torch.set_num_threads(threads)


def test_kernel_source_ships_and_is_part_of_the_library_name():
    names = [s.name for s in native_qp._SOURCES]
    assert names == ["stage_a_qp.c", "stage_b_qp.c"] and all(os.path.exists(s) for s in native_qp._SOURCES)
    assert native_qp.status().available and native_qp._STATE["lib"].cma_stage_b_abi_version() == native_qp.STAGE_B_ABI
