# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Stage A for arms commanded by end-effector twists (Remark 1, Task T2).

An arm chunk has ``d_a = 7`` channels per knot: the normalized base-frame twist
``a = (v / v_axis, w / w_axis)`` and a gripper command. The world twist of knot
``k`` is ``xi_k = M a_k`` with ``M = blockdiag(R_b diag(v_axis), R_b diag(w_axis))``
(:class:`TwistChunkMap`, the map of
:meth:`~cma_vpa.envs.DualArmAssemblyEnv.to_world_twist`). Stage A constrains the
``6H`` twist variables of the chunk; the gripper channel passes through
(Section 4.5), exactly as Stage B leaves it untouched.

``P_t`` is built like the quadrotor polyhedron of
:func:`~cma_vpa.safety.degg_flow.build_stage_a_polytope`, with collision spheres
in place of vehicles:

* **Reference.** The previous chunk's world twists, shifted to the decision
  time (:func:`~cma_vpa.safety.degg_flow.shift_reference`), integrate to TCP
  poses at the knots (trapezoidal positions, ``R_{k+1} = Exp(T_c (w_k + w_{k+1}) / 2) R_k``)
  and to the centers and velocities ``c = p + r``, ``c_dot = v + w x r`` of the
  own spheres (lever ``r = R o``). The neighbour spheres move at constant
  velocity from their latest broadcast.
* **Shares.** For every knot and every heard pair (own sphere, neighbour sphere)
  the reciprocal share of Eq. (27) with the margins of Lemmas 12-14 is evaluated
  by :func:`~cma_vpa.safety.margins.reciprocal_shares` in the sphere-space
  parameters of :func:`~cma_vpa.safety.arm_barrier.arm_safety_params` - the same
  function, parameters, collision distances and heard rule as Stage B of
  :class:`~cma_vpa.safety.arm_barrier.ArmExecutor`. A share ``g . c_ddot >= zeta``
  becomes the twist-rate row ``[g ; r x g] . u >= zeta``
  (:func:`~cma_vpa.safety.arm_barrier.twist_rows`); the centrifugal drift is in
  ``e_a``. With the twist rate ``u_k = (xi_{k+1} - xi_k) / T_c`` of the chunk, the row
  couples knots ``k`` and ``k + 1``.
* **Boxes.** The twist-rate box ``|u_i| <= a_i`` between knots, the twist box
  ``|xi_i| <= xi_bar_i`` at every knot (both per world axis, as in
  :func:`~cma_vpa.safety.arm_barrier.twist_box`) and ``|a| <= 1``.
* **Proposition 6 from the start** (the four lessons of the T1 audit): knot 0 is
  pinned to the current twist and the knots in flight until the chunk switch to
  the executed reference (:func:`~cma_vpa.safety.degg_flow.committed_knots`);
  every heard pair keeps its share (``shares="heard"``) rather than only the
  pairs Stage B finds active at the reference; the heard set is Stage B's; and
  the velocity attenuation enters before the last projection
  (``final_scale`` of :func:`~cma_vpa.safety.degg_flow.guided_solve`).

The rows are stored in one shared CSR pattern (a share or twist-rate row has 12
nonzeros on two consecutive knots), so both the PyTorch solver and the native
Stage-A kernel (whose banded normal equations take the bandwidth from the
pattern) project onto it; :func:`~cma_vpa.safety.degg_flow.guided_solve` runs
with ``n_channels = 6``.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from . import native_qp
from .arm_barrier import PANDA_SPHERES, ArmLimits, SphereSet, arm_safety_params, twist_rows
from .degg_flow import StageAPolytope, pin_coordinates, shift_reference
from .margins import reciprocal_shares
from .native_qp import SparseRows
from .params import SafetyParams

__all__ = ["N_TWIST", "TwistChunkMap", "exp_so3", "propagate_tcp", "arm_stage_a_groups", "arm_stage_a_pattern",
           "ArmStageAPolytope", "build_arm_stage_a_polytope", "shift_reference"]

#: constrained channels of an arm chunk (the twist); channel 6, the gripper, passes through
N_TWIST = 6
_SLOT_AXIS = tuple(range(6)) * 2
_SLOT_SIGN = (1.0,) * 6 + (-1.0,) * 6


@dataclass
class TwistChunkMap:
    """World twists of normalized base-frame twist channels: ``xi = blockdiag(R_b, R_b) (scale * a)``.

    ``rotation (B, 3, 3)`` is the base-to-world rotation of each arm, ``scale (B, 6)``
    the per-axis twist bounds ``(v_axis, v_axis, v_axis, w_axis, w_axis, w_axis)``.
    """

    rotation: Tensor
    scale: Tensor

    @staticmethod
    def from_base(rotation: Tensor, limits: ArmLimits = ArmLimits()) -> "TwistChunkMap":
        sc = limits.twist_bound(rotation.dtype, rotation.device).expand(rotation.shape[0], 6)
        return TwistChunkMap(rotation, sc)

    @property
    def M(self) -> Tensor:
        """Linear map ``(B, 6, 6)``."""
        B = self.rotation.shape[0]
        out = torch.zeros(B, 6, 6, dtype=self.rotation.dtype, device=self.rotation.device)
        out[:, :3, :3] = self.rotation * self.scale[:, None, :3]
        out[:, 3:, 3:] = self.rotation * self.scale[:, None, 3:]
        return out

    def to_world(self, a: Tensor) -> Tensor:
        """World twists ``(B, H, 6)`` of normalized twist channels ``(B, H, 6)``."""
        return torch.einsum("bij,bhj->bhi", self.M, a[..., :6])

    def to_normalized(self, xi: Tensor) -> Tensor:
        """Inverse of :meth:`to_world`."""
        R = self.rotation
        v = torch.einsum("bji,bhj->bhi", R, xi[..., :3])
        w = torch.einsum("bji,bhj->bhi", R, xi[..., 3:6])
        return torch.cat([v, w], -1) / self.scale.unsqueeze(1)


def exp_so3(rv: Tensor) -> Tensor:
    """Rotation matrices ``(..., 3, 3)`` of rotation vectors ``(..., 3)`` (Rodrigues, small-angle safe)."""
    th2 = (rv * rv).sum(-1, keepdim=True).unsqueeze(-1)                 # (..., 1, 1)
    th = torch.sqrt(th2)
    small = th2 < 1e-12
    A = torch.where(small, 1.0 - th2 / 6.0, torch.sin(th) / torch.where(small, torch.ones_like(th), th))
    Bc = torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(th)) / torch.where(small, torch.ones_like(th2), th2))
    z = torch.zeros_like(rv[..., 0])
    K = torch.stack([torch.stack([z, -rv[..., 2], rv[..., 1]], -1),
                     torch.stack([rv[..., 2], z, -rv[..., 0]], -1),
                     torch.stack([-rv[..., 1], rv[..., 0], z], -1)], -2)
    eye = torch.eye(3, dtype=rv.dtype, device=rv.device).expand_as(K)
    return eye + A * K + Bc * (K @ K)


def propagate_tcp(p0: Tensor, R0: Tensor, Xi: Tensor, dt: float) -> Tuple[Tensor, Tensor]:
    """TCP positions ``(B, H, 3)`` and rotations ``(B, H, 3, 3)`` along the piecewise-linear twist ``Xi (B, H, 6)``."""
    v, w = Xi[..., :3], Xi[..., 3:6]
    inc = 0.5 * dt * (v[:, :-1] + v[:, 1:])
    P = torch.cat([p0.unsqueeze(1), p0.unsqueeze(1) + torch.cumsum(inc, 1)], 1)
    Rs = [R0]
    steps = exp_so3(0.5 * dt * (w[:, :-1] + w[:, 1:]))                    # (B, H-1, 3, 3)
    for k in range(Xi.shape[1] - 1):
        Rs.append(steps[:, k] @ Rs[-1])
    return P, torch.stack(Rs, 1)


def arm_stage_a_groups(H: int, P: int, include_chunk_box: bool) -> Tuple[Tuple[int, ...], ...]:
    """Row groups of mutually non-interacting rows (Hildreth vectorization; native sweep order)."""
    nS, nA, nV = (H - 1) * P, (H - 1) * 12, H * 12
    groups: List[Tuple[int, ...]] = []
    for parity in (0, 1):
        ks = range(parity, H - 1, 2)
        for j in range(P):
            groups.append(tuple(k * P + j for k in ks))
        for s in range(12):
            groups.append(tuple(nS + k * 12 + s for k in ks))
    for s in range(12):
        groups.append(tuple(nS + nA + k * 12 + s for k in range(H)))
    if include_chunk_box:
        for s in range(12):
            groups.append(tuple(nS + nA + nV + k * 12 + s for k in range(H)))
    return tuple(g for g in groups if g)


@functools.lru_cache(maxsize=32)
def arm_stage_a_pattern(H: int, P: int, include_chunk_box: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared CSR pattern ``(indptr, indices)`` and sweep order (variables ``6 k + c``).

    Share and twist-rate rows of knot ``k`` occupy columns ``6k .. 6k + 11`` (knots ``k`` and
    ``k + 1``), twist rows ``6k .. 6k + 5`` and chunk-box rows the single column of their axis.
    """
    cols: List[np.ndarray] = []
    two = np.arange(12, dtype=np.int32)
    one = np.arange(6, dtype=np.int32)
    for k in range(H - 1):
        cols.extend([6 * k + two] * P)
    for k in range(H - 1):
        cols.extend([6 * k + two] * 12)
    for k in range(H):
        cols.extend([6 * k + one] * 12)
    if include_chunk_box:
        for k in range(H):
            cols.extend(np.array([6 * k + a], dtype=np.int32) for a in _SLOT_AXIS)
    counts = np.array([c.shape[0] for c in cols], dtype=np.int64)
    indptr = np.zeros(len(cols) + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(counts)
    indices = np.concatenate(cols).astype(np.int32)
    order = native_qp.order_from_groups(arm_stage_a_groups(H, P, include_chunk_box), len(cols))
    return indptr, indices, order


@dataclass
class ArmStageAPolytope(StageAPolytope):
    """``P_t`` of an arm decision. ``N`` counts sphere pairs (own x neighbour); ``twist_map`` is the chunk map."""

    twist_map: Optional[TwistChunkMap] = None
    pairs: Tuple[int, int] = (0, 0)


def build_arm_stage_a_polytope(p_hat: Tensor, R_hat: Tensor, xi_hat: Tensor, Xi_ref: Tensor, nbr_pos: Tensor,
                               nbr_vel: Tensor, nbr_radius: Tensor, chunk_map: TwistChunkMap, *,
                               heard: Optional[Tensor] = None, spheres: SphereSet = PANDA_SPHERES,
                               limits: ArmLimits = ArmLimits(), cfg: Optional[SafetyParams] = None,
                               include_chunk_box: bool = True, n_pin: Optional[Union[int, Tensor]] = None,
                               shares: str = "heard", e_p: Optional[float] = None,
                               e_v: Optional[float] = None) -> ArmStageAPolytope:
    """``P_t = {a : G a <= h}`` on the ``6H`` twist channels of one decision of every arm in the batch.

    Parameters
    ----------
    p_hat, R_hat, xi_hat:
        TCP position ``(B, 3)``, rotation ``(B, 3, 3)`` and world twist ``(B, 6)`` at the decision time.
    Xi_ref:
        World twists of the reference at the knots ``(B, H, 6)`` (shifted previous chunk, or the
        current twist held at the first decision).
    nbr_pos, nbr_vel, nbr_radius:
        Neighbour spheres at the decision time (broadcast extrapolated), ``(B, M, 3)``, ``(B, M, 3)``,
        safety radii ``(B, M)``.
    chunk_map:
        :class:`TwistChunkMap` of the arms.
    heard:
        ``(B, M)`` neighbour spheres Stage B listens to (present, within ``R_link``, fresh).
    spheres, limits, cfg:
        Own collision spheres, per-axis limits, sphere-space parameters (default
        :func:`~cma_vpa.safety.arm_barrier.arm_safety_params` of ``limits``, ``spheres``).
    n_pin:
        Leading knots pinned to the executed path (knot 0 to ``xi_hat``, the others to ``Xi_ref``).
    shares:
        ``"heard"`` (default, Proposition 6): every heard pair with ``g = 2 dp`` and
        ``zeta = (beta + eps) / 2``; ``"active"``: only the pairs Stage B would enforce at the reference.
    """
    dt_, dev = p_hat.dtype, p_hat.device
    B, H = Xi_ref.shape[0], Xi_ref.shape[1]
    cfg = arm_safety_params(limits, spheres) if cfg is None else cfg
    Dt = cfg.T_c
    o = spheres.offset_tensor(dt_, dev)
    r_own = spheres.safety_radius_tensor(dt_, dev)
    S, M = o.shape[0], nbr_pos.shape[1]
    Pn = S * M
    K1 = H - 1
    if heard is None:
        heard = torch.ones(B, M, dtype=torch.bool, device=dev)
    pins = None
    if n_pin is not None:
        pins = torch.as_tensor(n_pin, device=dev).long().expand(B).clamp(0, H)
        if bool((pins > 0).any()):
            Xi_ref = Xi_ref.clone()
            Xi_ref[:, 0] = torch.where((pins > 0).unsqueeze(-1), xi_hat.to(Xi_ref), Xi_ref[:, 0])
        else:
            pins = None

    # -- sphere pairs along the reference (knots 0 .. H-2) ---------------------------------
    P_ref, R_ref = propagate_tcp(p_hat, R_hat, Xi_ref, Dt)
    lever = torch.einsum("bkij,sj->bksi", R_ref[:, :K1], o)                          # (B, K1, S, 3)
    c = P_ref[:, :K1].unsqueeze(2) + lever
    w_k = Xi_ref[:, :K1, 3:].unsqueeze(2).expand_as(lever)
    cd = Xi_ref[:, :K1, :3].unsqueeze(2) + torch.cross(w_k, lever, dim=-1)
    tk = Dt * torch.arange(K1, dtype=dt_, device=dev)
    nb_c = nbr_pos.unsqueeze(1) + tk.view(1, K1, 1, 1) * nbr_vel.unsqueeze(1)        # (B, K1, M, 3)
    dp = c.unsqueeze(3) - nb_c.unsqueeze(2)                                           # (B, K1, S, M, 3)
    dv = cd.unsqueeze(3) - nbr_vel.view(B, 1, 1, M, 3)
    D = (r_own.view(1, 1, S, 1) + nbr_radius.view(B, 1, 1, M)).expand(B, K1, S, M)
    hd = heard.view(B, 1, 1, M).expand(B, K1, S, M)
    Sh = reciprocal_shares(dp, dv, D, cfg, heard=hd, e_p=e_p, e_v=e_v)
    if shares == "active":
        on, g_raw, z_raw = Sh.active, Sh.g, Sh.zeta
    elif shares == "heard":
        on, g_raw, z_raw = hd, 2.0 * dp, 0.5 * (Sh.beta + Sh.eps)
    else:
        raise ValueError(f"shares must be 'active' or 'heard', not {shares!r}")
    rows = twist_rows(g_raw, lever.unsqueeze(3).expand_as(g_raw))                    # (B, K1, S, M, 6)
    acc = limits.accel_bound(dt_, dev)                                                # (6,)
    # Corollary 4 pre-screen: a share no twist rate in the box satisfies is left to Stage B
    share_on = on & torch.isfinite(z_raw) & (z_raw <= (rows.abs() * acc).sum(-1))
    rows = torch.where(share_on.unsqueeze(-1), rows, torch.zeros_like(rows)).reshape(B, K1, Pn, 6)
    zeta = torch.where(share_on, z_raw, torch.zeros_like(z_raw)).reshape(B, K1, Pn)

    # -- sparse rows in normalized chunk coordinates (pull-back through xi = M a) ----------
    Mb = chunk_map.M.to(dt_)
    sign = torch.tensor(_SLOT_SIGN, dtype=dt_, device=dev)
    slot = sign.unsqueeze(-1) * torch.eye(6, dtype=dt_, device=dev)[list(_SLOT_AXIS)]   # (12, 6)
    rM = torch.einsum("bkpl,blc->bkpc", rows, Mb)
    slotM = torch.einsum("sl,blc->bsc", slot, Mb)                                     # (B, 12, 6)
    nS, nA, nV = K1 * Pn, K1 * 12, H * 12
    v_share = torch.cat([rM, -rM], -1).reshape(B, nS * 12)
    v_acc = torch.cat([-slotM, slotM], -1).reshape(B, 1, 144).expand(B, K1, 144).reshape(B, nA * 12)
    v_spd = slotM.reshape(B, 1, 72).expand(B, H, 72).reshape(B, nV * 6)
    axis = list(_SLOT_AXIS)
    h_share = (-Dt * zeta).reshape(B, nS)
    h_acc = (Dt * acc[axis]).view(1, 1, 12).expand(B, K1, 12).reshape(B, nA)
    h_spd = limits.twist_bound(dt_, dev)[axis].view(1, 1, 12).expand(B, H, 12).reshape(B, nV)
    vals, hs = [v_share, v_acc, v_spd], [h_share, h_acc, h_spd]
    if include_chunk_box:
        vals.append(sign.expand(B, H, 12).reshape(B, H * 12))
        hs.append(torch.ones(B, H * 12, dtype=dt_, device=dev))
    indptr, indices, order = arm_stage_a_pattern(H, Pn, include_chunk_box)
    sparse = SparseRows(indptr, indices, torch.cat(vals, 1), N_TWIST * H, order)
    h = torch.cat(hs, 1)
    m = h.shape[1]
    row_mask = torch.ones(B, m, dtype=torch.bool, device=dev)
    row_mask[:, :nS] = share_on.reshape(B, nS)
    layout = {"share": (0, nS), "accel": (nS, nS + nA), "speed": (nS + nA, nS + nA + nV)}
    if include_chunk_box:
        layout["chunk_box"] = (nS + nA + nV, m)
    poly = ArmStageAPolytope(G=None, h=h, row_mask=row_mask, groups=arm_stage_a_groups(H, Pn, include_chunk_box),
                             W_inv=None, sparse=sparse, layout=layout, shares=Sh, chunk_map=None, H=H, N=Pn,
                             twist_map=chunk_map, pairs=(S, M))
    if pins is not None:
        knot_pinned = torch.arange(H, device=dev).unsqueeze(0) < pins.unsqueeze(1)
        fixed = knot_pinned.unsqueeze(-1).expand(B, H, N_TWIST).reshape(B, N_TWIST * H)
        value = chunk_map.to_normalized(Xi_ref).reshape(B, N_TWIST * H).to(dt_)
        poly = pin_coordinates(poly, fixed, value)
    return poly
