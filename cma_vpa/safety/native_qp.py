# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Native (C) backends of the Stage-A projection (Section 4.6.4, Algorithm 2) and of
Stage B (Section 4.6.5, KNOTPROJECT, Eq. 34).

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

Stage B (``stage_b_qp.c``, :func:`stage_b`) computes the reciprocal shares of
Eq. (27) with the margins and certificates of Lemmas 12-15 and the projection
of Eq. (34) (Lemma 18 closed form; Hildreth, polish and active-set enumeration
for several active shares) for every agent of a team in one call. The shares
and the closed form are bitwise identical to
:func:`cma_vpa.safety.margins.reciprocal_shares` and
:func:`cma_vpa.safety.qp_solvers.solve_stage_b_qp`; with several active
shares both return the exact minimizer (equal to rounding).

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
import functools
import hashlib
import math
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
    "ABI", "STAGE_B_ABI", "ST_FEASIBLE", "ST_EXACT", "ST_CONVERGED", "ST_UNCERTIFIED", "ST_INFEASIBLE",
    "NativeStatus", "NativeResult", "SparseRows", "available", "status", "build", "reset",
    "order_from_groups", "project", "stage_b", "stage_b_params",
]

ABI = 3
STAGE_B_ABI = 1
ST_FEASIBLE, ST_EXACT, ST_CONVERGED, ST_UNCERTIFIED, ST_INFEASIBLE = 1, 2, 4, 8, 16

ENV_ENABLE = "CMA_VPA_NATIVE"
ENV_CC = "CMA_VPA_CC"
ENV_CFLAGS = "CMA_VPA_CFLAGS"
ENV_CACHE = "CMA_VPA_NATIVE_CACHE"

_SOURCE = Path(__file__).with_name("stage_a_qp.c")
_SOURCES = (_SOURCE, Path(__file__).with_name("stage_b_qp.c"))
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
    for src in _SOURCES:
        h.update(src.read_bytes())
    for part in (" ".join(_BASE_FLAGS + _extra_flags()), platform.machine(), platform.system(), str(ABI),
                 str(STAGE_B_ABI)):
        h.update(b"\0" + part.encode())
    return f"stage_a_qp-{h.hexdigest()[:16]}.so"


def _compile(compiler: str, out: Path) -> Optional[str]:
    """Compile the kernels (``stage_a_qp.c``, ``stage_b_qp.c``) to ``out`` atomically; returns an error or ``None``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=out.stem + ".", suffix=".tmp", dir=str(out.parent))
    os.close(fd)
    cmd = [compiler, *_BASE_FLAGS, *_extra_flags(), *(str(src) for src in _SOURCES), "-o", tmp, "-lm"]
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
    lib.cma_stage_b_abi_version.restype = c_int
    lib.cma_stage_b_abi_version.argtypes = []
    lib.cma_stage_b.restype = c_int
    lib.cma_stage_b.argtypes = [c_int, c_int, c_int, vp, vp, vp, vp, vp, vp, vp, c_int, c_int, c_int,
                                vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    return lib


def _load(force: bool = False) -> NativeStatus:
    with _LOCK:
        if _STATE["tried"] and not force:
            return _STATE["status"]          # type: ignore[return-value]
        _STATE.update(tried=True, lib=None)
        missing = [src.name for src in _SOURCES if not src.exists()]
        if missing:
            st = NativeStatus(False, f"source file(s) {', '.join(missing)} missing from the installation")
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
                    abi_b = int(lib.cma_stage_b_abi_version())
                    if abi_b != STAGE_B_ABI:
                        errors.append(f"{path}: Stage-B ABI {abi_b}, expected {STAGE_B_ABI}")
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
# ---------------------------------------------------------------------------
# Stage B
# ---------------------------------------------------------------------------
# layout of the kernel's outputs (stage_b_qp.c)
_SB_FIELDS = ("zeta", "eps", "eps_dt", "eps_x", "eps_psi", "Lambda", "rho_plus", "beta", "psi1", "psi0", "Psi")
_SB_FLAGS = ("active", "ill_posed", "inactive_I1", "inactive_I2", "far", "admission")
_SB_MAX_ROWS, _SB_ENUM_MAX_ROWS, _SB_MAX_D = 64, 24, 8


@functools.lru_cache(maxsize=64)
def _stage_b_params_cached(cfg, e_p: float, e_v: float) -> np.ndarray:
    a, s_ = cfg.a_max, cfg.varsigma
    eps = float(torch.finfo(torch.float64).eps)
    A, Tc = cfg.A_bar, cfg.T_c
    Vp_max = cfg.V_max + A * Tc
    # every constant is formed exactly as hocbf._alpha_core / margins.reciprocal_shares form it in Python floats
    prm = np.array([
        a, s_, s_ * s_, -(s_ * s_) / (4.0 * a), eps * s_ * s_, 0.5 * cfg.varsigma ** 2, cfg.lambda_b,
        A, cfg.U_bar, Tc, A * Tc, cfg.V_max, Vp_max, Vp_max * Tc, 2.0 * math.sqrt(cfg.d) * cfg.u_inf,
        cfg.e_a, e_p, e_v, cfg.u_inf, 1e4 * eps, 1e3 * eps,
    ], dtype=np.float64)
    prm.setflags(write=False)
    return prm


def stage_b_params(cfg, e_p: Optional[float] = None, e_v: Optional[float] = None) -> np.ndarray:
    """Constants of the Stage-B kernel for ``cfg`` (``e_p``, ``e_v`` default to the configured bounds)."""
    return _stage_b_params_cached(cfg, float(cfg.e_p if e_p is None else e_p),
                                  float(cfg.e_v if e_v is None else e_v))


_PRM_FAST: Dict[tuple, tuple] = {}


def _params_fast(cfg, e_p: Optional[float], e_v: Optional[float]) -> int:
    """Address of the kernel constants of ``cfg`` (per-tick fast path, keyed by object identity; the entry
    keeps ``cfg`` and the array alive, so neither the id nor the address is reused)."""
    key = (id(cfg), e_p, e_v)
    hit = _PRM_FAST.get(key)
    if hit is None or hit[0] is not cfg:
        prm = stage_b_params(cfg, e_p, e_v)
        hit = (cfg, prm, prm.ctypes.data)
        _PRM_FAST[key] = hit
    return hit[2]


def _f64c(t: Tensor, shape: Tuple[int, ...]) -> Tensor:
    """``t`` as a contiguous float64 CPU tensor of ``shape`` (no copy when it already is one)."""
    if t.dtype is torch.float64 and not t.requires_grad and t.shape == shape and t.is_contiguous():
        return t
    return t.detach().to(device="cpu", dtype=torch.float64).expand(shape).contiguous()


def _share_set_type():
    from .margins import ShareSet

    cls = _STATE.get("share_set_type")
    if cls is None:
        def field(k):
            return functools.cached_property(lambda self: self._pf[k].view(self._pshape))

        def flag(k):
            return functools.cached_property(lambda self: self._pb[k].view(self._pshape))

        ns = {"__doc__": "ShareSet whose fields are views of the native kernel's output buffers.",
              "__init__": _lazy_init, "__repr__": lambda self: f"NativeShareSet(shape={tuple(self._pshape)})",
              "g": functools.cached_property(lambda self: self._g)}
        ns.update({name: field(k) for k, name in enumerate(_SB_FIELDS)})
        ns.update({name: flag(k) for k, name in enumerate(_SB_FLAGS)})
        cls = type("NativeShareSet", (ShareSet,), ns)          # type() names the cached properties
        _STATE["share_set_type"] = cls
    return cls


def _lazy_init(self, g: Tensor, pf: Tensor, pb: Tensor, pshape: Tuple[int, ...]) -> None:
    self._g, self._pf, self._pb, self._pshape = g, pf, pb, pshape


def stage_b(dp_hat: Tensor, dv_hat: Tensor, D, heard: Optional[Tensor] = None, u_hat: Optional[Tensor] = None,
            lam0: Optional[Tensor] = None, cfg=None, *, max_sweeps: int = 50, enum_after: int = 2,
            e_p: Optional[float] = None, e_v: Optional[float] = None,
            timing: Optional[np.ndarray] = None):
    """Stage B in C: the shares of every pair and, with ``u_hat``, the projection of every agent.

    Same arguments and results as :func:`cma_vpa.safety.margins.reciprocal_shares` followed by
    :func:`cma_vpa.safety.qp_solvers.solve_stage_b_qp`: ``dp_hat, dv_hat (..., N, d)``, ``D`` (float or
    ``(..., N)``), ``heard (..., N)``, ``u_hat (..., d)``, ``lam0 (..., N + 2d)``. Returns
    ``(ShareSet, StageBResult)``; the result is ``None`` without ``u_hat``. Tensors must be on the CPU.
    The share set's fields are views of the kernel's buffers, made when first read. ``timing`` (a
    float64 array of two elements) receives the seconds spent inside the kernel in the shares and in
    the projection. Elements the kernel cannot finish exactly (more than three dimensions or more rows
    than the enumeration bound, without a certificate) are re-solved by the PyTorch solver.
    """
    lib = _STATE["lib"]           # once loaded, CMA_VPA_NATIVE is not read again (reset() forgets the library)
    if lib is None:
        if not available():
            raise RuntimeError(f"native Stage-B kernel not available: {status().reason}")
        lib = _STATE["lib"]
    if cfg is None:
        from .params import DEFAULT_PARAMS as cfg
    f64 = torch.float64
    *batch, N, d = dp_hat.shape
    batch = tuple(batch)
    if d > _SB_MAX_D or N + 2 * d > _SB_MAX_ROWS:
        raise ValueError(f"native Stage B supports d <= {_SB_MAX_D} and N + 2d <= {_SB_MAX_ROWS}")
    B = 1
    for k in batch:
        B *= k
    flat = len(batch) == 1
    s3, s2 = torch.Size((B, N, d)), torch.Size((B, N))
    dp = _f64c(dp_hat if flat else dp_hat.reshape(B, N, d), s3)
    dv = _f64c(dv_hat if flat and dv_hat.shape == s3 else dv_hat.expand(*batch, N, d).reshape(B, N, d), s3)
    if isinstance(D, Tensor):
        Dt = _f64c(D if flat and D.shape == s2 else D.expand(*batch, N).reshape(B, N), s2)
    else:
        Dt = torch.full(s2, float(D), dtype=f64)
    if heard is None:
        hd = torch.ones(s2, dtype=torch.uint8)
    else:
        hb = heard if flat and heard.shape == s2 and heard.is_contiguous() else \
            heard.expand(*batch, N).reshape(B, N).contiguous()
        hd = hb.view(torch.uint8) if hb.dtype is torch.bool else hb.to(torch.uint8)
    prm_ptr = _params_fast(cfg, e_p, e_v)
    g = torch.empty(s3, dtype=f64)
    pf = torch.empty(len(_SB_FIELDS), B, N, dtype=f64)
    pb = torch.empty(len(_SB_FLAGS), B, N, dtype=torch.uint8)
    pshape = (*batch, N)
    S = _share_set_type()(g if flat else g.view(*batch, N, d), pf, pb.view(torch.bool), pshape)
    if u_hat is None:
        if lib.cma_stage_b(B, N, d, dp.data_ptr(), dv.data_ptr(), Dt.data_ptr(), hd.data_ptr(), None, None,
                           prm_ptr, int(max_sweeps), int(enum_after), 0, g.data_ptr(), pf.data_ptr(),
                           pb.data_ptr(), None, None, None, None, None, None, None,
                           None if timing is None else timing.ctypes.data) < 0:
            raise ValueError("native Stage B rejected the dimensions")
        return S, None
    L = N + 2 * d
    sd, sl = torch.Size((B, d)), torch.Size((B, L))
    uh = _f64c(u_hat if flat and u_hat.shape == sd else u_hat.expand(*batch, d).reshape(B, d), sd)
    l0 = None if lam0 is None else \
        _f64c(lam0 if flat and lam0.shape == sl else lam0.expand(*batch, L).reshape(B, L), sl)
    u = torch.empty(sd, dtype=f64)
    lam = torch.empty(sl, dtype=f64)
    eb = torch.empty(2, B, dtype=torch.uint8)
    n_act = torch.empty(B, dtype=torch.int64)
    method = torch.empty(B, dtype=torch.int8)
    mv = torch.empty(B, dtype=f64)
    info = torch.empty(2, dtype=torch.int32)
    if lib.cma_stage_b(B, N, d, dp.data_ptr(), dv.data_ptr(), Dt.data_ptr(), hd.data_ptr(), uh.data_ptr(),
                       None if l0 is None else l0.data_ptr(), prm_ptr, int(max_sweeps), int(enum_after), 1,
                       g.data_ptr(), pf.data_ptr(), pb.data_ptr(), u.data_ptr(), lam.data_ptr(), eb.data_ptr(),
                       n_act.data_ptr(), method.data_ptr(), mv.data_ptr(), info.data_ptr(),
                       None if timing is None else timing.ctypes.data) < 0:
        raise ValueError("native Stage B rejected the dimensions")
    ebb = eb.view(torch.bool)
    ok, optimal = ebb[0], ebb[1]
    sweeps, unfinished_n = info.tolist()
    if unfinished_n:
        # what the kernel cannot finish exactly goes to the PyTorch solver (never for T1: d = 3, <= 18 shares)
        from .qp_solvers import solve_stage_b_qp

        unfinished = (n_act >= 2) & ~optimal & ((d > 3) | (n_act + 2 * d > _SB_ENUM_MAX_ROWS))
        sel = unfinished.nonzero(as_tuple=True)[0]
        re = solve_stage_b_qp(uh[sel], g.view(B, N, d)[sel], pf[0][sel], pb[0].view(torch.bool)[sel], cfg.u_inf,
                              lam0=None if l0 is None else l0[sel], max_sweeps=max_sweeps, enum_after=enum_after)
        u[sel], ok[sel], lam[sel], optimal[sel], mv[sel] = re.u, re.ok, re.lam, re.optimal, re.max_violation
        method[sel] = re.method
        sweeps = max(sweeps, re.sweeps)
    if not flat:
        u, ok, lam, n_act = u.view(*batch, d), ok.view(batch), lam.view(*batch, L), n_act.view(batch)
        method, mv, optimal = method.view(batch), mv.view(batch), optimal.view(batch)
    return S, _stage_b_result(u, ok, lam, n_act, method, sweeps, mv, optimal)


def _stage_b_result(*fields):
    cls = _STATE.get("stage_b_result")
    if cls is None:
        from .qp_solvers import StageBResult as cls
        _STATE["stage_b_result"] = cls
    return cls(*fields)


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


def _bench_stage_b(ticks: int = 2000, neighbours: int = 7) -> Dict[str, float]:
    """Median time of one vehicle's Stage-B tick (shares + projection) with both backends, one CPU thread."""
    import time

    from .margins import reciprocal_shares
    from .params import DEFAULT_PARAMS as cfg
    from .qp_solvers import solve_stage_b_qp

    g = torch.Generator().manual_seed(1)
    F64 = torch.float64
    e = torch.randn(1, neighbours, 3, generator=g, dtype=F64)
    e = e / torch.linalg.vector_norm(e, dim=-1, keepdim=True)
    dp = (1.6 + 3.0 * torch.rand(1, neighbours, 1, generator=g, dtype=F64)) * e
    dv = -2.5 * e + 0.5 * torch.randn(1, neighbours, 3, generator=g, dtype=F64)
    D = torch.full((1, neighbours), 1.2, dtype=F64)
    heard = torch.ones(1, neighbours, dtype=torch.bool)
    u_hat = 6.0 * torch.randn(1, 3, generator=g, dtype=F64)
    lam0 = torch.zeros(1, neighbours + 6, dtype=F64)

    def torch_tick():
        S = reciprocal_shares(dp, dv, D, cfg, heard=heard)
        solve_stage_b_qp(u_hat, S.g, S.zeta, S.active, cfg.u_inf, lam0=lam0)

    out: Dict[str, float] = {}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        fns = {"torch": (torch_tick, max(50, ticks // 20))}
        if available():
            fns["native"] = (lambda: stage_b(dp, dv, D, heard, u_hat, lam0, cfg), ticks)
        for name, (fn, n) in fns.items():
            for _ in range(10):
                fn()
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            out[name] = float(np.median(ts)) * 1e3
    finally:
        torch.set_num_threads(threads)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Native Stage-A / Stage-B kernels: build, status, benchmark")
    ap.add_argument("--build", action="store_true", help="compile (or recompile with --force) and report")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--bench", action="store_true", help="time GUIDEDSOLVE (8 clones, K = 2) with both backends")
    ap.add_argument("--require", action="store_true", help="exit with status 1 if the backend is unavailable")
    a = ap.parse_args(argv)
    st = build(force=a.force) if a.build else status()
    print(f"native Stage-A / Stage-B kernels: {'available' if st.available else 'UNAVAILABLE'} ({st.reason})")
    if st.library:
        print(f"  library  {st.library}\n  compiler {st.compiler}\n  ABI      {st.abi}")
    if a.bench:
        res = _bench()
        for k, v in res.items():
            print(f"  GUIDEDSOLVE, 8 clones, K = 2, {k:6s}: {v:8.2f} ms per team decision ({v / 8:.3f} ms per clone)")
        if "native" in res:
            print(f"  speed-up {res['torch'] / res['native']:.0f}x")
        rb = _bench_stage_b()
        for k, v in rb.items():
            print(f"  Stage B, one vehicle, 7 neighbours, {k:6s}: {v:8.3f} ms per tick (one CPU thread)")
        if "native" in rb:
            print(f"  speed-up {rb['torch'] / rb['native']:.0f}x")
    return 1 if (a.require and not st.available) else 0


if __name__ == "__main__":
    sys.exit(main())
