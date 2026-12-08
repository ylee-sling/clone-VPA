# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Native (C) Stage-A projection: equivalence with the PyTorch solver, Lemma 17(c), fallback, speed.

The native kernel and the PyTorch solver run the same algorithm (Hildreth
sweeps at the intermediate Euler steps, the exact KKT-certified projection at
the last one), so the tests compare them directly:

* Hildreth iterates agree to rounding (row order, warm start, masks, diagonal weight);
* the exact projection agrees with brute force and with the PyTorch polish;
* ``GUIDEDSOLVE`` on Stage-A polytopes returns the same chunk, and the chunk lies in ``P_t``;
* empty polyhedra are reported, and uncertified elements are re-solved by PyTorch;
* without a compiler (or with ``CMA_VPA_NATIVE=0``) everything falls back to PyTorch;
* the native path is faster (``python tests/test_native_qp.py`` prints the measured times).

Tests that need the compiled kernel are skipped when it cannot be built.
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cma_vpa.safety import degg_flow as DF  # noqa: E402
from cma_vpa.safety import native_qp as NQ  # noqa: E402
from cma_vpa.safety import qp_solvers as Q  # noqa: E402
from cma_vpa.safety.params import DEFAULT_PARAMS  # noqa: E402
from test_safety import brute_force_qp  # noqa: E402

F64 = torch.float64
needs_native = pytest.mark.skipif(not NQ.available(), reason=f"native kernel unavailable: {NQ.status().reason}")


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def random_polyhedra(B: int, n: int, m: int, seed: int, slack: float = 0.2):
    g = gen(seed)
    G = torch.randn(B, m, n, generator=g, dtype=F64)
    x0 = 0.3 * torch.randn(B, n, generator=g, dtype=F64)
    h = (G @ x0.unsqueeze(-1)).squeeze(-1) + slack * torch.rand(B, m, generator=g, dtype=F64)
    y = 2.0 * torch.randn(B, n, generator=g, dtype=F64)
    return G, h, y, g


def ring_encounter(N: int, radius: float, seed: int, speed: float = 5.0, dense: bool = True, H: int = 32):
    """``N`` vehicles on a ring flying at the centre: the Stage-A polytope of every vehicle and its chunk map."""
    g = gen(seed)
    ang = 2 * math.pi * torch.arange(N, dtype=F64) / N + 0.05 * torch.randn(N, generator=g, dtype=F64)
    p = torch.stack([radius * torch.cos(ang), radius * torch.sin(ang),
                     5.0 + 0.3 * torch.randn(N, generator=g, dtype=F64)], -1)
    v = -speed * torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
    idx = torch.tensor([[j for j in range(N) if j != i] for i in range(N)], dtype=torch.long)
    cmap = DF.ChunkMap.from_yaw(ang + math.pi, scale=8.0)
    poly = DF.build_stage_a_polytope(p, v, DF.constant_velocity_reference(v, H), p[idx], v[idx], cmap, dense=dense)
    target = torch.cat([cmap.to_normalized(v.unsqueeze(1).expand(N, H, 3)), torch.zeros(N, H, 1, dtype=F64)], -1)
    return poly, target


def flow_to(target: torch.Tensor):
    """The exact conditional field of the linear path towards ``target`` (endpoint estimate = target)."""
    return lambda A, tau: (target - A) / (1.0 - tau)


def in_polytope(poly: DF.Polyhedron, A: torch.Tensor, rel: float = 1e-6) -> bool:
    x = A[..., :3].reshape(A.shape[0], -1)
    h_abs = poly.h.abs() if poly.row_mask is None else torch.where(poly.row_mask, poly.h.abs(), torch.zeros_like(poly.h))
    return bool((poly.residual(x) <= rel * (1.0 + h_abs)).all())


# ===========================================================================
# build, status, sparse rows
# ===========================================================================
def test_status_reports_a_reason():
    st = NQ.status()
    assert isinstance(st.available, bool) and st.reason
    if st.available:
        assert st.abi == NQ.ABI and os.path.exists(st.library)


def test_sparse_rows_roundtrip_matvec_and_order():
    G, h, y, g = random_polyhedra(3, 7, 9, 1)
    G[:, 2, :4] = 0.0
    G[:, 5] = 0.0                                             # an empty row
    rows = NQ.SparseRows.from_dense(G, groups=[(0, 3), (1, 2), (4, 5, 6, 7, 8)])
    assert torch.equal(rows.to_dense(), G)
    assert torch.allclose(rows.matvec(y), (G @ y.unsqueeze(-1)).squeeze(-1), atol=1e-14)
    assert rows.order.tolist() == [0, 3, 1, 2, 4, 5, 6, 7, 8]
    assert all(np.all(np.diff(rows.indices[a:b]) > 0) for a, b in zip(rows.indptr[:-1], rows.indptr[1:]))
    with pytest.raises(ValueError):
        NQ.order_from_groups([(0, 1), (1, 2)], 3)
    sub = rows.take(torch.tensor([2, 0]))
    assert torch.equal(sub.to_dense(), G[[2, 0]])


@pytest.mark.parametrize("N", [1, 3, 7])
def test_stage_a_sparse_rows_equal_the_dense_matrix(N):
    poly, _ = ring_encounter(N + 1, 6.0, 10 + N)
    lean, _ = ring_encounter(N + 1, 6.0, 10 + N, dense=False)
    assert lean.G is None and poly.G is not None
    assert max(np.diff(poly.sparse.indptr)) <= 6              # Section 6: at most six nonzeros per row
    assert torch.allclose(poly.sparse.to_dense(), poly.G, rtol=1e-13, atol=1e-13)
    assert torch.equal(lean.h, poly.h) and torch.equal(lean.row_mask, poly.row_mask)
    x = torch.rand(N + 1, 96, generator=gen(3), dtype=F64) * 2 - 1
    assert torch.allclose(lean.residual(x), poly.residual(x), atol=1e-12)
    assert torch.allclose(lean.dense(), poly.G, rtol=1e-13, atol=1e-13)
    assert sorted(poly.sparse.order.tolist()) == list(range(poly.h.shape[1]))
    assert poly.sparse.order.tolist() == [r for grp in poly.groups for r in grp]


# ===========================================================================
# Hildreth sweeps: same iterates as the PyTorch solver
# ===========================================================================
@needs_native
@pytest.mark.parametrize("sweeps", [1, 5, 40])
def test_native_hildreth_matches_pytorch_iterates(sweeps):
    G, h, y, g = random_polyhedra(20, 10, 24, 20 + sweeps)
    mask = torch.rand(20, 24, generator=g) > 0.2
    w_inv = 0.5 + torch.rand(20, 10, generator=g, dtype=F64)
    lam0 = torch.rand(20, 24, generator=g, dtype=F64) - 0.3      # negative entries are clipped
    groups = [tuple(range(0, 24, 2)), tuple(range(1, 24, 2))]    # order only (rows of a group interact here)
    order = NQ.order_from_groups(groups, 24)
    rows = NQ.SparseRows.from_dense(G, groups)
    nr = NQ.project(rows, y, h, row_mask=mask, W_inv=w_inv, lam0=lam0, max_sweeps=sweeps)
    ref = Q.hildreth(y, G[:, order], h[:, order], row_mask=mask[:, order], W_inv=w_inv, lam0=lam0[:, order],
                     max_sweeps=sweeps)
    assert torch.allclose(nr.x, ref.x, atol=1e-12)
    assert torch.allclose(nr.lam[:, order], ref.lam, atol=1e-12)
    assert torch.equal(nr.feasible, ref.feasible)
    assert bool((nr.lam[~mask] == 0).all())


@needs_native
def test_native_hildreth_on_stage_a_groups_and_convergence_stop():
    poly, target = ring_encounter(6, 5.0, 31)
    y = (target[..., :3] + 0.01 * torch.randn(target[..., :3].shape, generator=gen(32), dtype=F64)).reshape(6, -1)
    for sweeps in (1, 5):
        nr = NQ.project(poly.rows(), y, poly.h, row_mask=poly.row_mask, max_sweeps=sweeps)
        ref = Q.hildreth(y, poly.G, poly.h, row_mask=poly.row_mask, groups=poly.groups, max_sweeps=sweeps)
        assert torch.allclose(nr.x, ref.x, atol=1e-12) and torch.allclose(nr.lam, ref.lam, atol=1e-10)
    # a feasible point is a fixed point: both solvers stop after the first sweep
    G, h, _, _ = random_polyhedra(4, 6, 8, 33)
    x_in = torch.zeros(4, 6, dtype=F64)
    h_in = h.abs() + 1.0
    nr = NQ.project(NQ.SparseRows.from_dense(G), x_in, h_in, max_sweeps=50)
    ref = Q.hildreth(x_in, G, h_in, max_sweeps=50)
    assert int(nr.sweeps.max()) == ref.sweeps == 1 and bool(nr.converged.all()) and torch.equal(nr.x, x_in)


# ===========================================================================
# exact projection: KKT certificate, brute force, PyTorch polish
# ===========================================================================
@needs_native
def test_native_exact_matches_brute_force_with_weight_and_mask():
    B, n, m = 40, 4, 7
    G, h, y, g = random_polyhedra(B, n, m, 41)
    w = 0.5 + torch.rand(B, n, generator=g, dtype=F64)
    mask = torch.ones(B, m, dtype=torch.bool)
    mask[::3, 0] = False
    nr = NQ.project(NQ.SparseRows.from_dense(G), y, h, row_mask=mask, W_inv=1.0 / w, exact=True)
    assert bool(nr.exact.all()) and bool(nr.feasible.all())
    for b in range(B):
        keep = mask[b].numpy()
        x = brute_force_qp(y[b].numpy(), G[b].numpy()[keep], h[b].numpy()[keep], np.diag(1.0 / w[b].numpy()))
        assert np.allclose(nr.x[b].numpy(), x, atol=1e-8)
    # KKT: stationarity x = y - W^-1 G^T lam, lam >= 0, complementary slackness
    lam = nr.lam
    assert bool((lam >= 0).all()) and bool((lam[~mask] == 0).all())
    assert torch.allclose(nr.x, y - (1.0 / w) * (G.transpose(1, 2) @ lam.unsqueeze(-1)).squeeze(-1), atol=1e-12)
    slack = h - (G @ nr.x.unsqueeze(-1)).squeeze(-1)
    assert float((lam * slack).abs().max()) <= 1e-9


@needs_native
def test_native_exact_matches_pytorch_polish_on_dense_polyhedra():
    G, h, y, _ = random_polyhedra(120, 12, 30, 42)
    nr = NQ.project(NQ.SparseRows.from_dense(G), y, h, exact=True)
    ref = Q.hildreth(y, G, h, max_sweeps=200, polish=True)
    assert bool(nr.exact.all()) and bool(ref.exact.all())
    assert torch.allclose(nr.x, ref.x, atol=1e-9)
    # degenerate rows: duplicates and a feasible start (the projection is the point itself)
    G2 = torch.cat([G, G[:, :5]], 1)
    h2 = torch.cat([h, h[:, :5]], 1)
    nr2 = NQ.project(NQ.SparseRows.from_dense(G2), y, h2, exact=True)
    assert bool(nr2.exact.all()) and torch.allclose(nr2.x, ref.x, atol=1e-9)
    inside = NQ.project(NQ.SparseRows.from_dense(G), torch.zeros_like(y), h.abs() + 1.0, exact=True)
    assert bool(inside.exact.all()) and float(inside.x.abs().max()) == 0.0 and float(inside.lam.abs().max()) == 0.0


@needs_native
def test_native_reports_empty_polyhedra():
    G, h, y, _ = random_polyhedra(6, 8, 10, 43)
    Gi = torch.cat([G, -G], 1)                     # a . x <= h  and  a . x >= h + 0.5
    hi = torch.cat([h, -h - 0.5], 1)
    nr = NQ.project(NQ.SparseRows.from_dense(Gi), y, hi, exact=True)
    assert bool(nr.infeasible.all()) and not bool(nr.exact.any()) and not bool(nr.feasible.any())
    poly = DF.Polyhedron(G=Gi, h=hi)
    xi = torch.randn(6, 2, 4, generator=gen(44), dtype=F64)
    vf = lambda A, tau: -A  # noqa: E731
    rn = DF.guided_solve(vf, xi, poly, 2, n_channels=4, clip=False, backend="native")
    rt = DF.guided_solve(vf, xi, poly, 2, n_channels=4, clip=False, backend="torch")
    assert not bool(rn.guided.any()) and not bool(rt.guided.any())
    assert rn.native_infeasible == 6 and rn.native_fallbacks == 0


# ===========================================================================
# GUIDEDSOLVE on Stage-A polytopes: primal equivalence and Lemma 17(c)
# ===========================================================================
@needs_native
@pytest.mark.parametrize("K,N,radius,noise", [(2, 8, 7.0, 0.0), (2, 8, 7.0, 0.02), (3, 4, 7.0, 0.05), (2, 2, 6.0, 0.3)])
def test_guided_solve_native_equals_pytorch_and_lands_in_P_t(K, N, radius, noise):
    poly, target = ring_encounter(N, radius, 50 + N)
    lean, _ = ring_encounter(N, radius, 50 + N, dense=False)
    assert int(poly.row_mask[:, :poly.layout["share"][1]].sum(-1).min()) >= 20  # shares are active for every clone
    g = gen(60 + N)
    tgt = (target + noise * torch.randn(target.shape, generator=g, dtype=F64)).clamp(-1, 1)
    xi = torch.randn(target.shape, generator=g, dtype=F64)
    rt = DF.guided_solve(flow_to(tgt), xi, poly, K, backend="torch")
    rn = DF.guided_solve(flow_to(tgt), xi, lean, K, backend="native")
    assert rn.backend == "native" and rt.backend == "torch"
    assert bool(rn.guided.all()) and bool(rt.guided.all())
    assert float(rn.intervention[-1].min()) > 0.1                              # the projection is not trivial
    assert torch.allclose(rn.A, rt.A, atol=1e-9)                               # primal solution
    assert torch.allclose(rn.intervention, rt.intervention, atol=1e-8)
    assert bool(rn.terminal_exact.all()) and bool(rn.terminal_feasible.all())  # Lemma 17(c)
    assert in_polytope(poly, rn.A) and float(rn.A.abs().max()) <= 1.0
    assert rn.native_fallbacks == 0 and rn.qp_element_ms.shape == (N,)
    # the next decision, warm-started with each backend's own multipliers
    xi2 = xi + 0.05 * torch.randn(xi.shape, generator=g, dtype=F64)
    rt2 = DF.guided_solve(flow_to(tgt), xi2, poly, K, lam0=rt.lam, backend="torch")
    rn2 = DF.guided_solve(flow_to(tgt), xi2, lean, K, lam0=rn.lam, backend="native")
    assert in_polytope(poly, rn2.A) and bool(rn2.terminal_exact.all())
    assert torch.allclose(rn2.A, rt2.A, atol=1e-6)


@needs_native
def test_backends_agree_when_some_P_t_are_empty():
    """Four vehicles closing head-on from 6 m: two polytopes are empty, and both backends say which."""
    poly, target = ring_encounter(4, 6.0, 54)
    xi = torch.randn(target.shape, generator=gen(1), dtype=F64)
    rt = DF.guided_solve(flow_to(target), xi, poly, 2, backend="torch")
    rn = DF.guided_solve(flow_to(target), xi, poly, 2, backend="native")
    assert torch.equal(rn.guided, rt.guided) and 0 < int(rn.guided.sum()) < 4
    assert rn.native_infeasible == int((~rn.guided).sum()) and rn.native_fallbacks == 0
    ok = rn.guided
    assert torch.allclose(rn.A[ok], rt.A[ok], atol=1e-9)
    assert torch.equal(rn.terminal_exact, rt.terminal_exact)
    x = rn.A[..., :3].reshape(4, -1)
    assert bool((poly.residual(x)[ok] <= 1e-6 * (1 + poly.h.abs()[ok])).all())


@needs_native
def test_guided_solve_native_on_generic_polyhedra_and_weights():
    g = gen(70)
    B, H, da = 30, 4, 3
    n, m = H * da, 30
    G = torch.randn(B, m, n, generator=g, dtype=F64)
    h = (G @ (0.3 * torch.randn(B, n, 1, generator=g, dtype=F64))).squeeze(-1) + 0.2 * torch.rand(B, m, generator=g, dtype=F64)
    W1 = torch.randn(n, n, generator=g, dtype=F64) * 0.4
    vf = lambda A, tau: torch.tanh(A.reshape(B, n) @ W1 + tau).reshape(B, H, da)  # noqa: E731
    xi = torch.randn(B, H, da, generator=g, dtype=F64)
    for w_inv in (None, 0.5 + torch.rand(B, n, generator=g, dtype=F64)):
        poly = DF.Polyhedron(G=G, h=h, W_inv=w_inv)
        rn = DF.guided_solve(vf, xi, poly, 3, n_channels=da, clip=False, backend="native")
        rt = DF.guided_solve(vf, xi, poly, 3, n_channels=da, clip=False, backend="torch")
        assert torch.allclose(rn.A, rt.A, atol=1e-9) and bool(rn.terminal_exact.all())
        assert float((poly.residual(rn.A.reshape(B, n)) / (1 + h.abs())).max()) <= 1e-6


@needs_native
def test_float32_polytopes_run_in_the_native_kernel():
    poly, target = ring_encounter(4, 7.0, 54)
    p32 = DF.StageAPolytope(G=poly.G.float(), h=poly.h.float(), row_mask=poly.row_mask, groups=poly.groups,
                            layout=poly.layout, H=poly.H, N=poly.N)
    xi = torch.randn(target.shape, generator=gen(81)).float()
    r = DF.guided_solve(flow_to(target.float()), xi, p32, 2, backend="native")
    assert r.A.dtype == torch.float32 and bool(r.guided.all()) and bool(r.terminal_feasible.all())
    assert in_polytope(poly, r.A.double(), rel=1e-4)


# ===========================================================================
# fallback paths
# ===========================================================================
@needs_native
def test_uncertified_elements_are_resolved_by_pytorch(monkeypatch):
    poly, target = ring_encounter(6, 7.0, 56)
    xi = torch.randn(target.shape, generator=gen(91), dtype=F64)
    real = NQ.project

    def uncertain(rows, y, h, **kw):                      # the kernel "fails" to certify elements 1 and 4
        r = real(rows, y, h, **kw)
        if kw.get("exact"):
            r.status[[1, 4]] = NQ.ST_UNCERTIFIED
            r.x[[1, 4]] = float("nan")
        return r

    ref = DF.guided_solve(flow_to(target), xi, poly, 2, backend="torch")
    monkeypatch.setattr(NQ, "project", uncertain)
    r = DF.guided_solve(flow_to(target), xi, poly, 2, backend="native")
    assert r.native_fallbacks == 2 and bool(r.terminal_exact.all()) and bool(torch.isfinite(r.A).all())
    assert torch.allclose(r.A, ref.A, atol=1e-9)


def test_backend_resolution_and_disable_switch(monkeypatch):
    poly, target = ring_encounter(2, 6.0, 52)
    xi = torch.randn(target.shape, generator=gen(96), dtype=F64)
    assert DF.resolve_backend("torch", poly) == "torch"
    with pytest.raises(ValueError):
        DF.resolve_backend("fortran", poly)
    dense_w = DF.Polyhedron(G=poly.G, h=poly.h, W_inv=torch.eye(96, dtype=F64).expand(2, 96, 96))
    assert DF.resolve_backend("auto", dense_w) == "torch"         # dense weights stay in PyTorch
    assert DF.resolve_backend("auto", poly, compile=True) == "torch"
    monkeypatch.setenv("CMA_VPA_NATIVE", "0")
    assert not NQ.available() and "disabled" in NQ.status().reason
    assert DF.resolve_backend(None, poly) == "torch"
    with pytest.raises(RuntimeError):
        DF.resolve_backend("native", poly)
    with pytest.raises(RuntimeError):
        NQ.project(poly.rows(), xi[..., :3].reshape(2, -1), poly.h)
    r = DF.guided_solve(flow_to(target), xi, poly, 2)
    assert r.backend == "torch" and bool(r.terminal_exact.all()) and in_polytope(poly, r.A)
    monkeypatch.setenv("CMA_VPA_STAGE_A", "torch")
    monkeypatch.delenv("CMA_VPA_NATIVE")
    assert DF.resolve_backend(None, poly) == "torch"


def test_missing_compiler_falls_back_to_pytorch(monkeypatch, tmp_path):
    """No compiler and an empty cache: the backend reports why and GUIDEDSOLVE still works (lean polytope included)."""
    monkeypatch.setenv("CMA_VPA_NATIVE_CACHE", str(tmp_path / "empty"))
    monkeypatch.setattr(NQ, "_find_compiler", lambda: None)
    monkeypatch.delenv("CMA_VPA_NATIVE", raising=False)
    NQ.reset()
    try:
        assert not NQ.available() and "compiler" in NQ.status().reason
        lean, target = ring_encounter(2, 6.0, 52, dense=False)
        xi = torch.randn(target.shape, generator=gen(98), dtype=F64)
        r = DF.guided_solve(flow_to(target), xi, lean, 2)
        assert r.backend == "torch" and lean.G is not None           # densified on demand
        assert bool(r.terminal_exact.all()) and in_polytope(lean, r.A)
    finally:
        monkeypatch.undo()
        NQ.reset()


def test_broken_compiler_is_reported_not_raised(monkeypatch, tmp_path):
    monkeypatch.setenv("CMA_VPA_NATIVE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("CMA_VPA_CFLAGS", "--definitely-not-a-flag")
    monkeypatch.delenv("CMA_VPA_NATIVE", raising=False)
    NQ.reset()
    try:
        st = NQ.status()
        if NQ._find_compiler() is not None:
            assert not st.available and "failed" in st.reason
        else:
            assert not st.available
    finally:
        monkeypatch.undo()
        NQ.reset()


# ===========================================================================
# speed
# ===========================================================================
def measure_speed(decisions: int = 12, N: int = 8, K: int = 2):
    poly, target = ring_encounter(N, 7.0, 58, dense=False)      # about 60 active share rows per clone
    dense, _ = ring_encounter(N, 7.0, 58)
    out = {"native": [], "native_clone": [], "torch": []}
    for d in range(decisions):
        g = gen(200 + d)
        tgt = (target + 0.02 * torch.randn(target.shape, generator=g, dtype=F64)).clamp(-1, 1)
        xi = torch.randn(target.shape, generator=g, dtype=F64)
        r = DF.guided_solve(flow_to(tgt), xi, poly, K, backend="native")
        assert bool(r.guided.all()) and r.native_fallbacks == 0
        out["native"].append(r.qp_ms)
        out["native_clone"].extend(r.qp_element_ms.tolist())
        if d < 3:
            t = DF.guided_solve(flow_to(tgt), xi, dense, K, backend="torch")
            out["torch"].append(t.qp_ms)
            assert torch.allclose(r.A, t.A, atol=1e-9)
    return {k: float(np.median(v)) for k, v in out.items()} | {"native_clone_max": float(np.max(out["native_clone"]))}


@needs_native
def test_native_stage_a_is_faster_and_under_two_milliseconds_per_clone():
    s = measure_speed()
    # Section 7.5 (H1) budgets the whole decision at 15 ms; the K projections of one clone take well under 2 ms
    assert s["native_clone"] < 2.0, s
    assert s["torch"] / s["native"] > 5.0, s


if __name__ == "__main__":
    print(NQ.status())
    if NQ.available():
        s = measure_speed(decisions=40)
        print(f"GUIDEDSOLVE projections, 8 clones, K = 2 (median):\n"
              f"  native   {s['native']:8.2f} ms per team decision; kernel {s['native_clone']:.3f} ms per clone "
              f"(max {s['native_clone_max']:.3f} ms)\n"
              f"  PyTorch  {s['torch']:8.2f} ms per team decision\n"
              f"  speed-up {s['torch'] / s['native']:.0f}x")
    sys.exit(pytest.main([__file__, "-q"]))
