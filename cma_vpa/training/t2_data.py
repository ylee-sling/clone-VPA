# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Contiguous shards of Task-T2 trajectories (dual-arm assembly) with the batch interface of ``T1Data``.

The design is that of :mod:`cma_vpa.training.shards`: only states are stored,
in a few contiguous arrays per shard; the 8-channel views of an arm (wrist and
third-person RGB-D) are rendered on the training device when a batch needs
them, by the same pure function the environment renders with
(:func:`cma_vpa.envs.render_arm_views`), so a stored state renders exactly as
the live state did; after Stage 1 the frozen latents are cached once.

Layout. A team is the two arms of one env, so every decision ``t`` of episode
``e`` has two rows, ``row0[e] + 2 t + i`` for arm ``i``; ``agent0[e] + i`` is the
episode-arm. With ``R`` rows, ``EA`` episode-arms and ``E`` episodes::

    row fields      (R, ...)  S (13), rel_goal (3), a_bar (7), A (H x 7) float32; prim int16;
                              p (3), R (3 x 3) float64 (TCP pose: the wrist camera);
                              sph (5 x 3), prox (9 x 3), part (3) float32 (the scene of the views)
    agent fields    (EA, ...) u_M int16 (role: 0 leader, 1 follower), goal_part (3) float32
    episode fields  (E, ...)  T, N (= 2) int32; u_g, text_id, occlusion, n_occ int16; occ (5 x 3),
                              occ_r (5) float32; success uint8; dt float64; row0, agent0 int64

``S`` is :meth:`~cma_vpa.envs.DualArmAssemblyEnv.proprio` with ``sigma_bar = 0``,
``a_bar`` the twist setpoint the executor dispatched last (normalized), ``A`` the
expert chunk (the label; relabelled in DAgger shards), ``part`` the arm's own
part. The milestone view of an arm is the scene of decision 0 (both arms at
home) with both parts in their slots of the instructed order.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from ..envs import AssemblyConfig, render_arm_views
from ..envs.dual_arm_assembly import INSTRUCTIONS, OCCLUSION_LEVELS
from ..models import CloneConfig, HashedTextEmbedder
from .shards import TeamTensors, _Index

__all__ = ["T2_FORMAT", "T2_FORMAT_VERSION", "OCCLUSIONS", "MAX_OCCLUDERS", "T2Episode",
           "episodes_from_assembly_records", "t2_episodes_to_arrays", "t2_arrays_to_episodes", "write_t2_shard",
           "read_t2_shard", "list_t2_shards", "T2Data", "geometry_key"]

T2_FORMAT = "cma-vpa-t2-shard"
T2_FORMAT_VERSION = 1
OCCLUSIONS = tuple(OCCLUSION_LEVELS)          # ("none", "moderate", "severe")
MAX_OCCLUDERS = max(OCCLUSION_LEVELS.values())

ROW_FIELDS = {"S": np.float32, "rel_goal": np.float32, "a_bar": np.float32, "A": np.float32, "prim": np.int16,
              "p": np.float64, "R": np.float64, "sph": np.float32, "prox": np.float32, "part": np.float32}
AGENT_FIELDS = {"u_M": np.int16, "goal_part": np.float32}
EPISODE_FIELDS = {"T": np.int32, "N": np.int32, "u_g": np.int16, "text_id": np.int16, "occlusion": np.int16,
                  "n_occ": np.int16, "occ": np.float32, "occ_r": np.float32, "success": np.uint8, "dt": np.float64,
                  "row0": np.int64, "agent0": np.int64}
_ALL = {**ROW_FIELDS, **AGENT_FIELDS, **EPISODE_FIELDS}


def geometry_key(cfg: AssemblyConfig = AssemblyConfig()) -> Dict[str, object]:
    """The scene constants the views depend on (checked when a shard is loaded)."""
    return {"spheres": [list(cfg.spheres.offsets), list(cfg.spheres.radii)], "proximal_radius": cfg.proximal_radius,
            "part_size": cfg.part_size, "fixture_xy": list(cfg.fixture_xy), "base_y": cfg.base_y}


# ---------------------------------------------------------------------------
# episodes
# ---------------------------------------------------------------------------
@dataclass
class T2Episode:
    """One env of a T2 rollout: per-decision rows of both arms and the episode constants."""

    S: Tensor           # (T, 2, 13)
    rel_goal: Tensor    # (T, 2, 3)
    a_bar: Tensor       # (T, 2, 7)
    A: Tensor           # (T, 2, H, 7)
    prim: Tensor        # (T, 2)
    p: Tensor           # (T, 2, 3) float64
    R: Tensor           # (T, 2, 3, 3) float64
    sph: Tensor         # (T, 2, S, 3)
    prox: Tensor        # (T, 2, P, 3)
    part: Tensor        # (T, 2, 3)
    u_M: Tensor         # (2,)
    goal_part: Tensor   # (2, 3)
    occ: Tensor         # (K, 3)
    occ_r: Tensor       # (K,)
    u_g: int
    text: str
    occlusion: str
    dt: float
    success: bool

    @property
    def T(self) -> int:
        return int(self.S.shape[0])

    @property
    def N(self) -> int:
        return 2


def episodes_from_assembly_records(records: Sequence[dict], env, f_dec: float, u_g: Tensor, u_M: Tensor,
                                   tail_s: float = 0.5) -> List[T2Episode]:
    """Episodes of every env of a recorded :class:`~cma_vpa.envs.AssemblyRunner` run.

    ``u_g (E,)`` and ``u_M (E, 2)`` are the modes the chunks were labelled with (the
    master's broadcast). An env that finished early is cut ``tail_s`` after its
    assembly time (the frozen states after success carry no information).
    """
    if not records:
        return []
    E = env.num_envs
    first = torch.where(env.order < 0, torch.zeros_like(env.order), env.order)
    slot_of = torch.stack([(first != 0).long(), (first != 1).long()], 1)
    goal_part = env.slot_position(slot_of).float()                                   # (E, 2, 3)
    ev = env.evaluate()
    times = torch.tensor([float(r["t"]) for r in records], dtype=torch.float64)
    out = []
    for e in range(E):
        keep = len(records)
        st = float(env.success_time[e])
        if st == st:                                                                 # not NaN
            keep = max(1, int((times <= st + tail_s).sum()))

        def rows(key, dtype=torch.float32):
            return torch.stack([records[k][key][e] for k in range(keep)]).to(dtype)

        real = env.occluder_mask[e]
        n_occ = int(real.sum())
        out.append(T2Episode(S=rows("S"), rel_goal=rows("rel_goal"), a_bar=rows("a_bar"), A=rows("A"),
                             prim=rows("prim", torch.long), p=rows("p", torch.float64), R=rows("R", torch.float64),
                             sph=rows("sph"), prox=rows("prox"), part=rows("part_pos"),
                             u_M=u_M[e].long().clone(), goal_part=goal_part[e].clone(),
                             occ=env.occluders[e][real].float().clone().reshape(n_occ, 3),
                             occ_r=env.occluder_radius[e][real].float().clone().reshape(n_occ),
                             u_g=int(u_g[e]), text=INSTRUCTIONS[env.instructions[e]], occlusion=env.occlusions[e],
                             dt=1.0 / f_dec, success=bool(ev["success"][e])))
    return out


# ---------------------------------------------------------------------------
# episodes <-> arrays <-> shards
# ---------------------------------------------------------------------------
def t2_episodes_to_arrays(eps: Sequence[T2Episode], texts: Optional[List[str]] = None) -> Tuple[Dict[str, np.ndarray], List[str]]:
    if not eps:
        raise ValueError("a shard needs at least one episode")
    texts = list(texts or [])
    if len({int(e.A.shape[2]) for e in eps}) != 1:
        raise ValueError("episodes of one shard must share the chunk length")
    rows = {k: [] for k in ROW_FIELDS}
    agents = {k: [] for k in AGENT_FIELDS}
    epf = {k: [] for k in EPISODE_FIELDS}
    row0 = agent0 = 0
    for e in eps:
        T = e.T
        if e.text not in texts:
            texts.append(e.text)
        for k in ROW_FIELDS:
            v = getattr(e, k)
            rows[k].append(v.reshape(T * 2, *v.shape[2:]).cpu().numpy())
        agents["u_M"].append(e.u_M.cpu().numpy())
        agents["goal_part"].append(e.goal_part.cpu().numpy())
        K = int(e.occ.shape[0])
        occ = np.zeros((MAX_OCCLUDERS, 3), np.float32)
        occ_r = np.zeros(MAX_OCCLUDERS, np.float32)
        occ[:K], occ_r[:K] = e.occ.cpu().numpy(), e.occ_r.cpu().numpy()
        for k, v in (("T", T), ("N", 2), ("u_g", e.u_g), ("text_id", texts.index(e.text)),
                     ("occlusion", OCCLUSIONS.index(e.occlusion)), ("n_occ", K), ("occ", occ), ("occ_r", occ_r),
                     ("success", int(e.success)), ("dt", e.dt), ("row0", row0), ("agent0", agent0)):
            epf[k].append(v)
        row0 += 2 * T
        agent0 += 2
    out = {k: np.ascontiguousarray(np.concatenate(v), dtype=ROW_FIELDS[k]) for k, v in rows.items()}
    out.update({k: np.ascontiguousarray(np.concatenate(v), dtype=AGENT_FIELDS[k]) for k, v in agents.items()})
    out.update({k: np.ascontiguousarray(np.stack(v) if k in ("occ", "occ_r") else np.asarray(v), dtype=EPISODE_FIELDS[k])
                for k, v in epf.items()})
    return out, texts


def t2_arrays_to_episodes(arr: Dict[str, np.ndarray], texts: Sequence[str]) -> List[T2Episode]:
    """Inverse of :func:`t2_episodes_to_arrays` (bit-exact)."""
    eps = []
    for e in range(arr["T"].shape[0]):
        T = int(arr["T"][e])
        r0, a0 = int(arr["row0"][e]), int(arr["agent0"][e])
        sl = slice(r0, r0 + 2 * T)
        K = int(arr["n_occ"][e])

        def rows(k):
            a = np.array(arr[k][sl])
            return torch.from_numpy(a).reshape(T, 2, *a.shape[1:])

        kw = {k: rows(k) for k in ROW_FIELDS}
        kw["prim"] = kw["prim"].long()
        eps.append(T2Episode(**kw, u_M=torch.from_numpy(np.array(arr["u_M"][a0:a0 + 2])).long(),
                             goal_part=torch.from_numpy(np.array(arr["goal_part"][a0:a0 + 2])),
                             occ=torch.from_numpy(np.array(arr["occ"][e][:K])),
                             occ_r=torch.from_numpy(np.array(arr["occ_r"][e][:K])), u_g=int(arr["u_g"][e]),
                             text=texts[int(arr["text_id"][e])], occlusion=OCCLUSIONS[int(arr["occlusion"][e])],
                             dt=float(arr["dt"][e]), success=bool(arr["success"][e])))
    return eps


def write_t2_shard(directory: str, name: str, eps: Sequence[T2Episode], meta: Optional[dict] = None) -> str:
    """``<directory>/<name>.<field>.npy`` and the manifest ``<name>.json`` (written last, atomically)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    arr, texts = t2_episodes_to_arrays(eps)
    for k, a in arr.items():
        tmp = d / f".{name}.{k}.npy.tmp"
        with open(tmp, "wb") as f:
            np.save(f, a)
        os.replace(tmp, d / f"{name}.{k}.npy")
    manifest = {"format": T2_FORMAT, "version": T2_FORMAT_VERSION, "name": name,
                "episodes": int(arr["T"].shape[0]), "rows": int(arr["S"].shape[0]), "agents": int(arr["u_M"].shape[0]),
                "horizon": int(arr["A"].shape[1]), "geometry": geometry_key(),
                "fields": {k: {"dtype": str(a.dtype), "shape": list(a.shape)} for k, a in arr.items()},
                "texts": texts, "bytes": int(sum(a.nbytes for a in arr.values())), "meta": meta or {}}
    tmp = d / f".{name}.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, d / f"{name}.json")
    return str(d / f"{name}.json")


def read_t2_shard(directory: str, name: str, mmap: bool = False) -> Tuple[Dict[str, np.ndarray], dict]:
    d = Path(directory)
    manifest = json.loads((d / f"{name}.json").read_text())
    if manifest.get("format") != T2_FORMAT or manifest.get("version") != T2_FORMAT_VERSION:
        raise ValueError(f"{d / name}: not a T2 shard of format version {T2_FORMAT_VERSION}")
    if manifest.get("geometry") != json.loads(json.dumps(geometry_key())):
        raise ValueError(f"{d / name}: recorded with a different scene geometry than AssemblyConfig()")
    arr = {}
    for k, spec in manifest["fields"].items():
        a = np.load(d / f"{name}.{k}.npy", mmap_mode="r" if mmap else None)
        if list(a.shape) != spec["shape"] or str(a.dtype) != spec["dtype"]:
            raise ValueError(f"{d / name}.{k}.npy does not match its manifest")
        arr[k] = a
    return arr, manifest


def list_t2_shards(directory: str) -> List[str]:
    d = Path(directory)
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("*.json")):
        try:
            if json.loads(f.read_text()).get("format") == T2_FORMAT:
                out.append(f.stem)
        except (OSError, ValueError):
            continue
    return out


# ---------------------------------------------------------------------------
# resident dataset
# ---------------------------------------------------------------------------
class T2Data:
    """All T2 shards of a run on one device, with the batch interface of :class:`~cma_vpa.training.shards.T1Data`."""

    def __init__(self, device: torch.device = torch.device("cpu"), text_dim: int = 512, render_chunk: int = 128):
        self.device, self.text_dim, self.render_chunk = torch.device(device), text_dim, render_chunk
        self.env_cfg = AssemblyConfig()
        self.texts: List[str] = []
        self.t: Dict[str, Tensor] = {}
        self.shard_names: List[str] = []
        self.z: Optional[Tensor] = None
        self.z_target: Optional[Tensor] = None
        self.z_goal: Optional[Tensor] = None
        self._index: Optional[_Index] = None
        self._text_table: Optional[Tensor] = None

    # ------------------------------------------------------------------ construction
    @staticmethod
    def from_directory(directory: str, device: torch.device = torch.device("cpu"), text_dim: int = 512,
                       names: Optional[Sequence[str]] = None, mmap: bool = False) -> "T2Data":
        data = T2Data(device, text_dim)
        for name in (names if names is not None else list_t2_shards(directory)):
            arr, manifest = read_t2_shard(directory, name, mmap=mmap)
            data.add_arrays(arr, manifest["texts"], name)
        return data

    @staticmethod
    def from_episodes(eps: Sequence[T2Episode], device: torch.device = torch.device("cpu"), text_dim: int = 512) -> "T2Data":
        data = T2Data(device, text_dim)
        data.add_episodes(eps)
        return data

    def add_episodes(self, eps: Sequence[T2Episode], name: str = "memory") -> None:
        arr, texts = t2_episodes_to_arrays(eps)
        self.add_arrays(arr, texts, name)

    def add_arrays(self, arr: Dict[str, np.ndarray], texts: Sequence[str], name: str = "shard") -> None:
        if self.t and int(arr["A"].shape[1]) != int(self.t["A"].shape[1]):
            raise ValueError("all shards of a dataset must share the chunk length H")
        remap = []
        for s in texts:
            if s not in self.texts:
                self.texts.append(s)
            remap.append(self.texts.index(s))
        new = {k: torch.from_numpy(np.array(arr[k])).to(self.device) for k in _ALL}
        new["text_id"] = torch.tensor(remap, dtype=torch.int16, device=self.device)[new["text_id"].long()]
        if self.t:
            new["row0"] = new["row0"] + self.n_rows
            new["agent0"] = new["agent0"] + self.n_agents
            self.t = {k: torch.cat([self.t[k], new[k]]) for k in _ALL}
        else:
            self.t = new
        self.shard_names.append(name)
        self._index = None
        self._text_table = None

    # ------------------------------------------------------------------ sizes and indices
    @property
    def n_rows(self) -> int:
        return int(self.t["S"].shape[0]) if self.t else 0

    @property
    def n_agents(self) -> int:
        return int(self.t["u_M"].shape[0]) if self.t else 0

    @property
    def n_episodes(self) -> int:
        return int(self.t["T"].shape[0]) if self.t else 0

    @property
    def horizon(self) -> int:
        return int(self.t["A"].shape[1])

    @property
    def N_max(self) -> int:
        return 2

    @property
    def dt(self) -> float:
        return float(self.t["dt"][0])

    @property
    def nbytes(self) -> int:
        return int(sum(v.numel() * v.element_size() for v in self.t.values()))

    def index(self) -> _Index:
        if self._index is None:
            T = self.t["T"].long()
            E = T.shape[0]
            ep = torch.arange(E, device=self.device)
            snap_ep = torch.repeat_interleave(ep, T)
            first = torch.cumsum(T, 0) - T
            snap_t = torch.arange(int(T.sum()), device=self.device) - first[snap_ep]
            row_ep = torch.repeat_interleave(ep, 2 * T)
            local = torch.arange(self.n_rows, device=self.device) - self.t["row0"][row_ep]
            self._index = _Index(row_ep, local // 2, local % 2, snap_ep, snap_t)
        return self._index

    def to_episodes(self) -> List[T2Episode]:
        return t2_arrays_to_episodes({k: v.cpu().numpy() for k, v in self.t.items()}, self.texts)

    # ------------------------------------------------------------------ sampling
    def _pick(self, mask: Tensor, n: int, generator: Optional[torch.Generator]) -> Tensor:
        pool = mask.nonzero(as_tuple=True)[0]
        if pool.numel() == 0:
            raise ValueError("no sample satisfies the requested future offset")
        return pool[torch.randint(0, pool.numel(), (n,), generator=generator).to(self.device)]

    def sample_rows(self, n: int, future: int = 0, generator: Optional[torch.Generator] = None) -> Tensor:
        ix = self.index()
        return self._pick(ix.row_t + future < self.t["T"].long()[ix.row_ep], n, generator)

    def sample_teams(self, n: int, future: int = 0, generator: Optional[torch.Generator] = None) -> Tuple[Tensor, Tensor]:
        ix = self.index()
        k = self._pick(ix.snap_t + future < self.t["T"].long()[ix.snap_ep], n, generator)
        return ix.snap_ep[k], ix.snap_t[k]

    # ------------------------------------------------------------------ gathering
    def team_rows(self, e: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        rows = self.t["row0"][e].unsqueeze(1) + 2 * t.unsqueeze(1) + torch.arange(2, device=self.device)
        return rows, torch.ones_like(rows, dtype=torch.bool)

    def agent_slots(self, e: Tensor) -> Tuple[Tensor, Tensor]:
        slots = self.t["agent0"][e].unsqueeze(1) + torch.arange(2, device=self.device)
        return slots, torch.ones_like(slots, dtype=torch.bool)

    def text_table(self) -> Tensor:
        if self._text_table is None:
            self._text_table = HashedTextEmbedder(self.text_dim)(self.texts).to(self.device)
        return self._text_table

    def proprio(self, rows: Tensor) -> Tensor:
        """``S_t (B, 13)`` of rows (``sigma_bar = 0``, as at collection)."""
        return self.t["S"][rows]

    def rel_goal(self, rows: Tensor) -> Tensor:
        """Base-frame goal offsets ``(B, 3)``."""
        return self.t["rel_goal"][rows]

    # ------------------------------------------------------------------ rendering (on self.device)
    def _scene(self, first_rows: Tensor, ep: Tensor, parts: Optional[Tensor] = None) -> Tuple[Dict[str, Tensor], Tensor]:
        t = self.t
        r = first_rows.unsqueeze(1) + torch.arange(2, device=self.device)
        f64 = torch.float64
        sc = {"p": t["p"][r], "R": t["R"][r], "sph": t["sph"][r].to(f64), "prox": t["prox"][r].to(f64),
              "parts": (t["part"][r] if parts is None else parts).to(f64), "occ": t["occ"][ep].to(f64),
              "occ_r": t["occ_r"][ep].to(f64)}
        mask = torch.arange(MAX_OCCLUDERS, device=self.device).unsqueeze(0) < t["n_occ"][ep].long().unsqueeze(1)
        return sc, mask

    @torch.no_grad()
    def render(self, rows: Tensor, image_size: Tuple[int, int], shift: int = 0, chunk: Optional[int] = None) -> Tensor:
        """Views ``(B, 8, H, W)`` of the arms of ``rows``, ``shift`` decisions later."""
        ix = self.index()
        chunk = chunk or self.render_chunk
        out = []
        for s in range(0, rows.shape[0], chunk):
            r = rows[s:s + chunk]
            e = ix.row_ep[r]
            first = self.t["row0"][e] + 2 * (ix.row_t[r] + shift)
            sc, mask = self._scene(first, e)
            out.append(render_arm_views(sc, ix.row_i[r], image_size, self.env_cfg, occ_mask=mask).float())
        return torch.cat(out)

    @torch.no_grad()
    def render_milestones(self, agents: Tensor, image_size: Tuple[int, int], chunk: Optional[int] = None) -> Tensor:
        """Milestone views of episode-arms ``agents (B,)``: the start scene with both parts in their slots."""
        chunk = chunk or self.render_chunk
        t = self.t
        ep_of_agent = torch.repeat_interleave(torch.arange(self.n_episodes, device=self.device), 2)
        out = []
        for s in range(0, agents.shape[0], chunk):
            a = agents[s:s + chunk]
            e = ep_of_agent[a]
            pair = t["agent0"][e].unsqueeze(1) + torch.arange(2, device=self.device)
            sc, mask = self._scene(t["row0"][e], e, parts=t["goal_part"][pair])
            out.append(render_arm_views(sc, a - t["agent0"][e], image_size, self.env_cfg, occ_mask=mask).float())
        return torch.cat(out)

    # ------------------------------------------------------------------ frozen latents
    def set_latents(self, z: Optional[Tensor] = None, z_goal: Optional[Tensor] = None,
                    z_target: Optional[Tensor] = None) -> None:
        for name, val, n in (("z", z, self.n_rows), ("z_goal", z_goal, self.n_agents), ("z_target", z_target, self.n_rows)):
            if val is not None:
                if val.shape[0] != n:
                    raise ValueError(f"{name} has {val.shape[0]} rows, expected {n}")
                setattr(self, name, val.to(self.device))

    @torch.no_grad()
    def encode(self, encoder, image_size: Tuple[int, int], rows: Optional[Tensor] = None, batch: int = 512) -> Tensor:
        rows = torch.arange(self.n_rows, device=self.device) if rows is None else rows
        return torch.cat([encoder(self.render(rows[s:s + batch], image_size)).float()
                          for s in range(0, rows.shape[0], batch)])

    @torch.no_grad()
    def encode_milestones(self, encoder, image_size: Tuple[int, int], agents: Optional[Tensor] = None,
                          batch: int = 512) -> Tensor:
        agents = torch.arange(self.n_agents, device=self.device) if agents is None else agents
        return torch.cat([encoder(self.render_milestones(agents[s:s + batch], image_size)).float()
                          for s in range(0, agents.shape[0], batch)])

    # ------------------------------------------------------------------ batches
    def agent_batch(self, rows: Tensor) -> Dict[str, Tensor]:
        return {"prim": self.t["prim"][rows].long(), "a_bar": self.t["a_bar"][rows]}

    def team_batch(self, e: Tensor, t: Tensor, cfg: CloneConfig, future: int = 0) -> TeamTensors:
        """Team tensors of snapshots ``(e, t)`` from the frozen-latent cache (``future > 0``: Stage-3 targets)."""
        if self.z is None or self.z_goal is None:
            raise RuntimeError("frozen latents are not installed (T2Data.set_latents)")
        tt = self.t
        rows, present = self.team_rows(e, t)
        slots, _ = self.agent_slots(e)
        A = tt["A"][rows]
        Hc = min(cfg.horizon, A.shape[2])
        A = A[:, :, :Hc]
        if Hc < cfg.horizon:
            A = torch.cat([A, A[:, :, -1:].expand(-1, -1, cfg.horizon - Hc, -1)], 2)
        out = TeamTensors(rows=rows, present=present, S=tt["S"][rows], rel_goal=tt["rel_goal"][rows],
                          a_bar=tt["a_bar"][rows], A=A, prim=tt["prim"][rows].long(), u_M=tt["u_M"][slots].long(),
                          u_g=tt["u_g"][e].long(), c_text=self.text_table()[tt["text_id"][e].long()],
                          z=self.z[rows], z_goal=self.z_goal[slots])
        if future > 0:
            src = self.z_target if self.z_target is not None else self.z
            out.z_future = src[self.team_rows(e, t + future)[0]]
        return out
