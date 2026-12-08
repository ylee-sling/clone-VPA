# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Native (C) backend of the Stage-A projection (Section 4.6.4, Algorithm 2).

Stage A projects the posterior-mean endpoint of the flow onto the polyhedron
``P_t`` once per Euler step. ``P_t`` has ``3H = 96`` variables and every row
touches at most two consecutive knots (``<= 6`` nonzeros, Section 6). The eager
PyTorch solver in :mod:`cma_vpa.safety.qp_solvers` spends its time in tensor
dispatch and in dense batched solves of the active-set polish; the C kernel in
``stage_a_qp.c`` uses the sparsity instead:

* Hildreth sweeps in ``O(nnz)`` with the same row order and stopping test as
  :func:`cma_vpa.safety.qp_solvers.hildreth` (the iterates agree to rounding);
* the exact projection of the last Euler step (Lemma 17(c)) by a
  predictor-corrector interior-point iteration whose normal equations are
  banded, followed by an active-set polish that returns a point only together
  with its KKT certificate.

The kernel is compiled on first use with the system C compiler (``cc -O3``) into
a per-user cache and loaded through :mod:`ctypes`; there is no dependency on an
external QP library. If no compiler is found, the build fails, or the backend is
disabled, :func:`available` returns ``False`` and
:func:`cma_vpa.safety.degg_flow.guided_solve` keeps using the PyTorch solver, so
nothing breaks on minimal environments.

Environment variables
---------------------
``CMA_VPA_NATIVE``        ``0`` / ``off`` / ``false`` disables the backend.
``CMA_VPA_CC``            C compiler (default ``$CC``, then ``cc``, ``gcc``, ``clang``).
``CMA_VPA_CFLAGS``        extra compiler flags (e.g. ``-march=native``).
``CMA_VPA_NATIVE_CACHE``  directory of the compiled library
                          (default ``$XDG_CACHE_HOME/cma_vpa/native``).

Command line::

    python -m cma_vpa.safety.native_build --build      # compile and print the status
    python -m cma_vpa.safety.native_build --bench      # time one Stage-A decision against PyTorch
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor

__all__ = [
    "ABI", "ST_FEASIBLE", "ST_EXACT", "ST_CONVERGED", "ST_UNCERTIFIED", "ST_INFEASIBLE",
    "NativeStatus", "NativeResult", "SparseRows", "available", "status", "build", "reset",
    "order_from_groups", "project",
]

ABI = 3
ST_FEASIBLE, ST_EXACT, ST_CONVERGED, ST_UNCERTIFIED, ST_INFEASIBLE = 1, 2, 4, 8, 16

ENV_ENABLE = "CMA_VPA_NATIVE"
ENV_CC = "CMA_VPA_CC"
ENV_CFLAGS = "CMA_VPA_CFLAGS"
ENV_CACHE = "CMA_VPA_NATIVE_CACHE"

_SOURCE = Path(__file__).with_name("stage_a_qp.c")
_BASE_FLAGS = ("-O3", "-std=c99", "-fPIC", "-shared", "-ffp-contract=off")
_LOCK = threading.Lock()
_STATE: Dict[str, object] = {"tried": False, "lib": None, "status": None}


@dataclass
class NativeStatus:
    """Outcome of locating, building and loading the native library."""

    available: bool
    reason: str
    library: Optional[str] = None
    compiler: Optional[str] = None
    abi: Optional[int] = None


# ---------------------------------------------------------------------------
# build and load
# ---------------------------------------------------------------------------
def _disabled() -> bool:
    return os.environ.get(ENV_ENABLE, "1").strip().lower() in ("0", "off", "false", "no")


def _find_compiler() -> Optional[str]:
    for name in (os.environ.get(ENV_CC), os.environ.get("CC"), "cc", "gcc", "clang"):
        if not name:
            continue
        path = shutil.which(name.split()[0])
        if path:
            return path
    return None


def _cache_dirs() -> List[Path]:
    if os.environ.get(ENV_CACHE):
        return [Path(os.environ[ENV_CACHE])]
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return [Path(base) / "cma_vpa" / "native", Path(tempfile.gettempdir()) / f"cma_vpa_native_{uid}"]


def _extra_flags() -> Tuple[str, ...]:
    return tuple(os.environ.get(ENV_CFLAGS, "").split())


def _library_name() -> str:
    """File name keyed by the source, the flags and the platform (a cached build survives without a compiler)."""
    h = hashlib.sha256()
    h.update(_SOURCE.read_bytes())
    for part in (" ".join(_BASE_FLAGS + _extra_flags()), platform.machine(), platform.system(), str(ABI)):
        h.update(b"\0" + part.encode())
    return f"stage_a_qp-{h.hexdigest()[:16]}.so"


def _compile(compiler: str, out: Path) -> Optional[str]:
    """Compile ``stage_a_qp.c`` to ``out`` atomically; returns an error string or ``None``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=out.stem + ".", suffix=".tmp", dir=str(out.parent))
    os.close(fd)
    cmd = [compiler, *_BASE_FLAGS, *_extra_flags(), str(_SOURCE), "-o", tmp, "-lm"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            return f"{' '.join(cmd)} failed: {proc.stderr.strip()[-500:]}"
        os.replace(tmp, out)          # atomic: concurrent builders never see a partial file
        return None
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{compiler}: {exc}"
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _bind(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.cma_qp_abi_version.restype = ctypes.c_int
    lib.cma_qp_abi_version.argtypes = []
    c_int, c_dbl, vp = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
    lib.cma_project_batch.restype = c_int
    lib.cma_project_batch.argtypes = [c_int, c_int, c_int, vp, vp, vp, vp, vp, vp, vp, vp, c_int, c_int,
                                      c_dbl, c_dbl, c_int, vp, vp, vp, vp, vp, vp, vp]
    return lib


def _load(force: bool = False) -> NativeStatus:
    with _LOCK:
        if _STATE["tried"] and not force:
            return _STATE["status"]          # type: ignore[return-value]
        _STATE.update(tried=True, lib=None)
        if not _SOURCE.exists():
            st = NativeStatus(False, f"source file {_SOURCE.name} is missing from the installation")
        else:
            compiler = _find_compiler()
            st = NativeStatus(False, "no C compiler found (set CMA_VPA_CC, or install gcc / clang)")
            name = _library_name()
            errors: List[str] = []
            for d in _cache_dirs():
                path = d / name
                try:
                    if (force or not path.exists()) and compiler is not None:
                        err = _compile(compiler, path)
                        if err:
                            errors.append(err)
                            continue
                    if not path.exists():
                        continue
                    lib = _bind(path)
                    abi = int(lib.cma_qp_abi_version())
                    if abi != ABI:
                        errors.append(f"{path}: ABI {abi}, expected {ABI}")
                        continue
                    _STATE["lib"] = lib
                    st = NativeStatus(True, "ok", str(path), compiler, abi)
                    break
                except OSError as exc:
                    errors.append(f"{path}: {exc}")
            if not st.available and errors:
                st = NativeStatus(False, "; ".join(errors), None, compiler)
        _STATE["status"] = st
        return st


def available() -> bool:
    """``True`` if the native kernel is enabled, built and loaded (builds it on first call)."""
    if _disabled():
        return False
    return _load().available


def status() -> NativeStatus:
    """Why the backend is (not) available, with the library path and the compiler used."""
    if _disabled():
        return NativeStatus(False, f"disabled by {ENV_ENABLE}={os.environ.get(ENV_ENABLE)}")
    return _load()


def build(force: bool = False) -> NativeStatus:
    """Compile (or recompile with ``force``) and load the kernel; returns the resulting status."""
    if _disabled():
        return status()
    return _load(force=force)


def reset() -> None:
    """Forget the loaded library so that the next call re-evaluates the environment (tests)."""
    with _LOCK:
        _STATE.update(tried=False, lib=None, status=None)


# ---------------------------------------------------------------------------
# sparse rows
# ---------------------------------------------------------------------------
def order_from_groups(groups: Optional[Sequence[Union[Sequence[int], Tensor]]], m: int) -> np.ndarray:
    """Row order of a grouped Hildreth sweep: the groups concatenated (``None`` = ``0 .. m-1``)."""
    if groups is None:
        return np.arange(m, dtype=np.int32)
    flat: List[int] = []
    for g in groups:
        flat.extend(int(r) for r in (g.tolist() if isinstance(g, Tensor) else g))
    order = np.asarray(flat, dtype=np.int32)
    if order.shape[0] != m or not np.array_equal(np.sort(order), np.arange(m)):
        raise ValueError("row groups must partition range(m)")
    return order


@dataclass
class SparseRows:
    """Rows ``G`` of a batch of polyhedra that share one sparsity pattern (CSR).

    ``indptr (m + 1)`` and ``indices (nnz)`` (columns ascending within a row)
    describe the pattern, ``values (B, nnz)`` holds the coefficients of every
    batch element (structural zeros are allowed), ``order (m)`` is the row
    order of a Hildreth sweep.
    """

    indptr: np.ndarray
    indices: np.ndarray
    values: Tensor
    n: int
    order: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.indptr = np.ascontiguousarray(self.indptr, dtype=np.int32)
        self.indices = np.ascontiguousarray(self.indices, dtype=np.int32)
        if self.order is not None:
            self.order = np.ascontiguousarray(self.order, dtype=np.int32)
        if self.values.dim() != 2 or self.values.shape[1] != int(self.indptr[-1]):
            raise ValueError("values must have shape (B, nnz)")
        self._row_of: Optional[Tensor] = None
        self._col_of: Optional[Tensor] = None
        self._np_values: Optional[np.ndarray] = None

    @property
    def m(self) -> int:
        return int(self.indptr.shape[0]) - 1

    @property
    def nnz(self) -> int:
        return int(self.indptr[-1])

    @property
    def B(self) -> int:
        return int(self.values.shape[0])

    def _index(self) -> Tuple[Tensor, Tensor]:
        if self._row_of is None:
            counts = np.diff(self.indptr)
            self._row_of = torch.from_numpy(np.repeat(np.arange(self.m), counts).astype(np.int64))
            self._col_of = torch.from_numpy(self.indices.astype(np.int64))
        dev = self.values.device
        return self._row_of.to(dev), self._col_of.to(dev)

    def matvec(self, x: Tensor) -> Tensor:
        """``G x`` for ``x (B, n)``: ``(B, m)``."""
        row, col = self._index()
        prod = self.values.to(x.dtype) * x[:, col]
        return torch.zeros(x.shape[0], self.m, dtype=x.dtype, device=x.device).index_add_(1, row, prod)

    def to_dense(self) -> Tensor:
        """Dense ``G (B, m, n)``."""
        row, col = self._index()
        G = torch.zeros(self.B, self.m, self.n, dtype=self.values.dtype, device=self.values.device)
        G[:, row, col] = self.values
        return G

    def take(self, index: Tensor) -> "SparseRows":
        """Batch subset (same pattern and order)."""
        return SparseRows(self.indptr, self.indices, self.values[index], self.n, self.order)

    def numpy_values(self) -> np.ndarray:
        if self._np_values is None:
            self._np_values = np.ascontiguousarray(self.values.detach().cpu().numpy(), dtype=np.float64)
        return self._np_values

    @staticmethod
    def from_dense(G: Tensor, groups: Optional[Sequence] = None) -> "SparseRows":
        """Pattern = union of the nonzeros over the batch of ``G (B, m, n)`` (or ``(m, n)``)."""
        if G.dim() == 2:
            G = G.unsqueeze(0)
        B, m, n = G.shape
        nz = (G != 0).any(0).cpu()
        rc = nz.nonzero()                                   # row-major: columns ascending within a row
        rows, cols = rc[:, 0], rc[:, 1]
        indptr = np.zeros(m + 1, dtype=np.int32)
        indptr[1:] = np.cumsum(np.bincount(rows.numpy(), minlength=m))
        return SparseRows(indptr, cols.numpy(), G[:, rows.to(G.device), cols.to(G.device)].contiguous(), n,
                          order_from_groups(groups, m))


# ---------------------------------------------------------------------------
# projection
# ---------------------------------------------------------------------------
@dataclass
class NativeResult:
    """Output of :func:`project` (tensors in the dtype of ``y``; ``seconds`` is per element)."""

    x: Tensor
    lam: Tensor
    status: Tensor            # (B,) int32 bit field ST_*
    sweeps: Tensor            # (B,) Hildreth sweeps used
    iters: Tensor             # (B,) interior-point iterations
    max_violation: Tensor     # (B,)
    seconds: Tensor           # (B,) float64 wall time inside the kernel

    @property
    def feasible(self) -> Tensor:
        return (self.status & ST_FEASIBLE) != 0

    @property
    def exact(self) -> Tensor:
        return (self.status & ST_EXACT) != 0

    @property
    def converged(self) -> Tensor:
        return (self.status & ST_CONVERGED) != 0

    @property
    def infeasible(self) -> Tensor:
        return (self.status & ST_INFEASIBLE) != 0


def _f64(t: Tensor, shape: Tuple[int, ...]) -> np.ndarray:
    return np.ascontiguousarray(t.detach().cpu().expand(*shape).numpy(), dtype=np.float64)


def _ptr(a: Optional[np.ndarray]) -> Optional[int]:
    return None if a is None else a.ctypes.data


def project(rows: SparseRows, y: Tensor, h: Tensor, *, row_mask: Optional[Tensor] = None,
            W_inv: Optional[Tensor] = None, lam0: Optional[Tensor] = None, max_sweeps: int = 0,
            exact: bool = False, tol: Optional[float] = None, feas_tol: Optional[float] = None,
            max_ipm_iter: int = 80) -> NativeResult:
    """Batched ``min ||x - y||_W^2  s.t.  G x <= h`` in the native kernel.

    Parameters
    ----------
    rows:
        Sparse ``G`` of the batch (:class:`SparseRows`).
    y, h:
        Points to project ``(B, n)`` and offsets ``(B, m)``.
    row_mask:
        Boolean ``(B, m)``; masked-out rows are ignored.
    W_inv:
        ``None`` (identity) or the diagonal of ``W^-1``, ``(B, n)`` or ``(n,)``.
    lam0:
        Warm-start multipliers ``(B, m)``.
    max_sweeps:
        Hildreth sweeps (Algorithm 2), with the convergence test of
        :func:`cma_vpa.safety.qp_solvers.hildreth`.
    exact:
        Finish with the exact projection. Elements whose ``status`` has
        ``ST_EXACT`` carry a KKT certificate; ``ST_INFEASIBLE`` marks an empty
        polyhedron (Farkas ray); the rest are not certified and keep the
        Hildreth iterate (the caller falls back to the PyTorch solver).
    tol, feas_tol:
        As in :func:`~cma_vpa.safety.qp_solvers.hildreth` (default ``1e3 eps`` and
        ``1e4 eps`` of the dtype of ``y``). All arithmetic is double precision.
    """
    lib = _STATE["lib"] if available() else None
    if lib is None:
        raise RuntimeError(f"native Stage-A kernel unavailable: {status().reason}")
    B, n = y.shape
    m = rows.m
    if rows.n != n or rows.B not in (B, 1):
        raise ValueError(f"rows are (B={rows.B}, m={m}, n={rows.n}) but y is {tuple(y.shape)}")
    eps = torch.finfo(y.dtype).eps
    tol = 1e3 * eps if tol is None else tol
    feas_tol = 1e4 * eps if feas_tol is None else feas_tol
    vals = rows.numpy_values()
    if vals.shape[0] != B:
        vals = np.ascontiguousarray(np.broadcast_to(vals, (B, vals.shape[1])))
    y_np = _f64(y, (B, n))
    h_np = _f64(h, (B, m))
    mask_np = None if row_mask is None else np.ascontiguousarray(
        row_mask.detach().cpu().expand(B, m).numpy(), dtype=np.uint8)
    w_np = None
    if W_inv is not None:
        if W_inv.dim() > 2 or W_inv.shape[-1] != n:
            raise ValueError("the native kernel takes a diagonal W_inv of shape (B, n) or (n,)")
        w_np = _f64(W_inv, (B, n))
    lam = np.zeros((B, m), dtype=np.float64) if lam0 is None else _f64(lam0, (B, m)).copy()
    x = np.empty((B, n), dtype=np.float64)
    st = np.zeros(B, dtype=np.int32)
    sw = np.zeros(B, dtype=np.int32)
    it = np.zeros(B, dtype=np.int32)
    mv = np.zeros(B, dtype=np.float64)
    sec = np.zeros(B, dtype=np.float64)
    order = rows.order
    rc = lib.cma_project_batch(B, m, n, _ptr(rows.indptr), _ptr(rows.indices), _ptr(vals), _ptr(h_np),
                               _ptr(mask_np), _ptr(w_np), _ptr(y_np), _ptr(order), int(max_sweeps),
                               int(bool(exact)), float(tol), float(feas_tol), int(max_ipm_iter), _ptr(lam),
                               _ptr(x), _ptr(st), _ptr(sw), _ptr(it), _ptr(mv), _ptr(sec))
    if rc != 0:
        raise RuntimeError(f"cma_project_batch failed with code {rc}")
    dev, dt = y.device, y.dtype
    return NativeResult(x=torch.from_numpy(x).to(device=dev, dtype=dt), lam=torch.from_numpy(lam).to(device=dev, dtype=dt),
                        status=torch.from_numpy(st).to(dev), sweeps=torch.from_numpy(sw).to(dev),
                        iters=torch.from_numpy(it).to(dev), max_violation=torch.from_numpy(mv).to(device=dev, dtype=dt),
                        seconds=torch.from_numpy(sec))


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def _bench(decisions: int = 20, agents: int = 8, K: int = 2) -> Dict[str, float]:
    """Time ``GUIDEDSOLVE`` on Stage-A polytopes of an 8-vehicle encounter with both backends."""
    import math
    import time

    from .degg_flow import ChunkMap, build_stage_a_polytope, constant_velocity_reference, guided_solve

    g = torch.Generator().manual_seed(0)
    F64 = torch.float64
    ang = 2 * math.pi * torch.arange(agents, dtype=F64) / agents
    p = torch.stack([6.0 * torch.cos(ang), 6.0 * torch.sin(ang), 5.0 + 0.3 * torch.randn(agents, generator=g, dtype=F64)], -1)
    v = -5.0 * torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
    idx = torch.tensor([[j for j in range(agents) if j != i] for i in range(agents)])
    cmap = ChunkMap.from_yaw(ang + math.pi, scale=8.0)
    poly = build_stage_a_polytope(p, v, constant_velocity_reference(v, 32), p[idx], v[idx], cmap)
    target = torch.cat([cmap.to_normalized(v.unsqueeze(1).expand(agents, 32, 3)),
                        torch.zeros(agents, 32, 1, dtype=F64)], -1)
    out: Dict[str, float] = {}
    backends = ["native", "torch"] if available() else ["torch"]
    for name in backends:
        times = []
        for d in range(decisions if name == "native" else max(2, decisions // 10)):
            gd = torch.Generator().manual_seed(100 + d)
            tgt = (target + 0.02 * torch.randn(target.shape, generator=gd, dtype=F64)).clamp(-1, 1)
            xi = torch.randn(target.shape, generator=gd, dtype=F64)
            t0 = time.perf_counter()
            r = guided_solve(lambda A, tau, t=tgt: (t - A) / (1.0 - tau), xi, poly, K, backend=name)
            times.append((time.perf_counter() - t0) * 1e3)
            assert bool(r.terminal_feasible[r.guided].all())
        out[name] = float(np.median(times))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Native Stage-A QP kernel: build, status, benchmark")
    ap.add_argument("--build", action="store_true", help="compile (or recompile with --force) and report")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--bench", action="store_true", help="time GUIDEDSOLVE (8 clones, K = 2) with both backends")
    ap.add_argument("--require", action="store_true", help="exit with status 1 if the backend is unavailable")
    a = ap.parse_args(argv)
    st = build(force=a.force) if a.build else status()
    print(f"native Stage-A kernel: {'available' if st.available else 'UNAVAILABLE'} ({st.reason})")
    if st.library:
        print(f"  library  {st.library}\n  compiler {st.compiler}\n  ABI      {st.abi}")
    if a.bench:
        res = _bench()
        for k, v in res.items():
            print(f"  GUIDEDSOLVE, 8 clones, K = 2, {k:6s}: {v:8.2f} ms per team decision ({v / 8:.3f} ms per clone)")
        if "native" in res:
            print(f"  speed-up {res['torch'] / res['native']:.0f}x")
    return 1 if (a.require and not st.available) else 0


if __name__ == "__main__":
    sys.exit(main())
