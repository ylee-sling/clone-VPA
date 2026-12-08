# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Contiguous tensor shards of Task-T1 trajectories and vectorized batch assembly.

The reference stage scripts keep a Python list of :class:`~cma_vpa.training.data.Episode`
objects and render every frame of every batch on the CPU, one team snapshot at a
time. That is fine for tests; on a single GPU with a few vCPUs and a block device
with capped IOPS it starves the GPU. This module stores the same information as
a handful of contiguous arrays and assembles batches with index arithmetic:

* **Shards on disk.** A shard is a set of ``.npy`` files (one contiguous array per
  field) plus a JSON manifest - never one file per frame or per episode. The
  arrays can be loaded into RAM or memory-mapped (``mmap=True``), from any
  directory including ``/dev/shm``. A full T1 dataset of a few hundred episodes
  is a few hundred megabytes, because **only states are stored**.

* **Frames on the training device.** Frames are a pure function of the stored
  states (:func:`cma_vpa.envs.render.render_rgbd`), so they are rendered in
  batches on the device that trains (GPU when there is one) at the moment they
  are needed. No image files, no data-loader workers, no disk reads in the
  training loop. Pre-rendering the frames instead would take about 82 KB per
  agent-frame, tens of gigabytes for a T1 dataset.

* **Frozen latents.** Once Stage 1 has frozen ``E_psi``, the latent of every stored
  agent-frame is computed once (:meth:`T1Data.set_latents`) and Stages 2-4 read
  latents instead of re-encoding frames. The values are those the frozen
  encoder produces in FP32, i.e. exactly what the reference scripts recompute
  in every step.

Layout. With ``R = sum_e T_e N_e`` agent-decisions, ``EA = sum_e N_e`` episode-agents
and ``E`` episodes::

    row fields      (R, ...)   p, v (float64), a_bar (float32), flags (uint8), A (float32, H x 4), prim (int16)
    agent fields    (EA, ...)  goals (float64), yaw (float64), u_M (int16)
    episode fields  (E,)       T, N (int32), u_g, text_id (int16), dt, r_v (float64), row0, agent0 (int64)

Row ``row0[e] + t N[e] + i`` is vehicle ``i`` of episode ``e`` at decision ``t``.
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

from ..envs import V_SCALE, proprio_state, render_rgbd
from ..models import CloneConfig, HashedTextEmbedder
from .data import Episode

__all__ = ["FORMAT_VERSION", "ROW_FIELDS", "AGENT_FIELDS", "EPISODE_FIELDS", "episodes_to_arrays",
           "arrays_to_episodes", "write_shard", "read_shard", "list_shards", "T1Data", "TeamTensors"]

FORMAT_VERSION = 1
ROW_FIELDS = {"p": np.float64, "v": np.float64, "a_bar": np.float32, "flags": np.uint8, "A": np.float32,
              "prim": np.int16}
AGENT_FIELDS = {"goals": np.float64, "yaw": np.float64, "u_M": np.int16}
EPISODE_FIELDS = {"T": np.int32, "N": np.int32, "u_g": np.int16, "text_id": np.int16, "dt": np.float64,
                  "r_v": np.float64, "row0": np.int64, "agent0": np.int64}
_ALL = {**ROW_FIELDS, **AGENT_FIELDS, **EPISODE_FIELDS}


# ---------------------------------------------------------------------------
# episodes <-> arrays
# ---------------------------------------------------------------------------
def episodes_to_arrays(eps: Sequence[Episode], texts: Optional[List[str]] = None) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Flatten episodes into the contiguous arrays of one shard; returns ``(arrays, texts)``."""
    if not eps:
        raise ValueError("a shard needs at least one episode")
    texts = list(texts or [])
    H = {int(e.A.shape[2]) for e in eps}
    if len(H) != 1:
        raise ValueError(f"episodes of one shard must share the chunk length, got {sorted(H)}")
    rows = {k: [] for k in ROW_FIELDS}
    agents = {k: [] for k in AGENT_FIELDS}
    epf = {k: [] for k in EPISODE_FIELDS}
    row0 = agent0 = 0
    for e in eps:
        T, N = e.T, e.N
        if e.text not in texts:
            texts.append(e.text)
        rows["p"].append(e.p.reshape(T * N, 3).numpy())
        rows["v"].append(e.v.reshape(T * N, 3).numpy())
        rows["a_bar"].append(e.a_bar.reshape(T * N, -1).numpy())
        rows["flags"].append(e.flags.reshape(T * N).numpy())
        rows["A"].append(e.A.reshape(T * N, *e.A.shape[2:]).numpy())
        rows["prim"].append(e.prim.reshape(T * N).numpy())
        agents["goals"].append(e.goals.numpy())
        agents["yaw"].append(e.yaw.numpy())
        agents["u_M"].append(e.u_M.numpy())
        for k, v in (("T", T), ("N", N), ("u_g", int(e.u_g)), ("text_id", texts.index(e.text)), ("dt", e.dt),
                     ("r_v", e.r_v), ("row0", row0), ("agent0", agent0)):
            epf[k].append(v)
        row0 += T * N
        agent0 += N
    out = {k: np.ascontiguousarray(np.concatenate(v), dtype=ROW_FIELDS[k]) for k, v in rows.items()}
    out.update({k: np.ascontiguousarray(np.concatenate(v), dtype=AGENT_FIELDS[k]) for k, v in agents.items()})
    out.update({k: np.asarray(v, dtype=EPISODE_FIELDS[k]) for k, v in epf.items()})
    return out, texts


def arrays_to_episodes(arr: Dict[str, np.ndarray], texts: Sequence[str]) -> List[Episode]:
    """Inverse of :func:`episodes_to_arrays` (bit-exact)."""
    eps = []
    for e in range(arr["T"].shape[0]):
        T, N = int(arr["T"][e]), int(arr["N"][e])
        r0, a0 = int(arr["row0"][e]), int(arr["agent0"][e])
        sl, al = slice(r0, r0 + T * N), slice(a0, a0 + N)

        def rows(k, *shape):
            return torch.from_numpy(np.array(arr[k][sl])).reshape(T, N, *shape)

        eps.append(Episode(p=rows("p", 3), v=rows("v", 3), a_bar=rows("a_bar", arr["a_bar"].shape[1]),
                           flags=rows("flags"), A=rows("A", *arr["A"].shape[1:]), prim=rows("prim").long(),
                           goals=torch.from_numpy(np.array(arr["goals"][al])),
                           yaw=torch.from_numpy(np.array(arr["yaw"][al])), u_g=int(arr["u_g"][e]),
                           u_M=torch.from_numpy(np.array(arr["u_M"][al])).long(), dt=float(arr["dt"][e]),
                           r_v=float(arr["r_v"][e]), text=texts[int(arr["text_id"][e])]))
    return eps


# ---------------------------------------------------------------------------
# shards on disk
# ---------------------------------------------------------------------------
def write_shard(directory: str, name: str, eps: Sequence[Episode], meta: Optional[dict] = None) -> str:
    """Write ``<directory>/<name>.<field>.npy`` and the manifest ``<name>.json``; returns the manifest path.

    Every array is written to a temporary file and renamed, the manifest last,
    so an interrupted run never leaves a shard that looks complete.
    """
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    arr, texts = episodes_to_arrays(eps)
    for k, a in arr.items():
        tmp = d / f".{name}.{k}.npy.tmp"
        with open(tmp, "wb") as f:
            np.save(f, a)
        os.replace(tmp, d / f"{name}.{k}.npy")
    manifest = {"format": "cma-vpa-t1-shard", "version": FORMAT_VERSION, "name": name,
                "episodes": int(arr["T"].shape[0]), "rows": int(arr["p"].shape[0]),
                "agents": int(arr["yaw"].shape[0]), "horizon": int(arr["A"].shape[1]),
                "fields": {k: {"dtype": str(a.dtype), "shape": list(a.shape)} for k, a in arr.items()},
                "texts": texts, "bytes": int(sum(a.nbytes for a in arr.values())), "meta": meta or {}}
    tmp = d / f".{name}.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, d / f"{name}.json")
    return str(d / f"{name}.json")


def read_shard(directory: str, name: str, mmap: bool = False) -> Tuple[Dict[str, np.ndarray], dict]:
    """Load a shard: arrays in RAM, or memory-mapped read-only with ``mmap=True``."""
    d = Path(directory)
    manifest = json.loads((d / f"{name}.json").read_text())
    if manifest.get("format") != "cma-vpa-t1-shard" or manifest.get("version") != FORMAT_VERSION:
        raise ValueError(f"{d / name}: not a T1 shard of format version {FORMAT_VERSION}")
    arr = {}
    for k, spec in manifest["fields"].items():
        a = np.load(d / f"{name}.{k}.npy", mmap_mode="r" if mmap else None)
        if list(a.shape) != spec["shape"] or str(a.dtype) != spec["dtype"]:
            raise ValueError(f"{d / name}.{k}.npy does not match its manifest")
        arr[k] = a
    return arr, manifest


def list_shards(directory: str) -> List[str]:
    """Names of the complete shards in ``directory`` (sorted)."""
    d = Path(directory)
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("*.json")):
        try:
            if json.loads(f.read_text()).get("format") == "cma-vpa-t1-shard":
                out.append(f.stem)
        except (OSError, ValueError):
            continue
    return out


# ---------------------------------------------------------------------------
# resident dataset with vectorized batches
# ---------------------------------------------------------------------------
class TeamTensors:
    """Padded per-slot tensors ``(B, N_max, ...)`` of a batch of team snapshots.

    Duck-typed like :class:`cma_vpa.training.common.TeamBatch` (so that
    :func:`cma_vpa.training.stage3_master.master_inputs` and
    :class:`cma_vpa.training.stage4_policy.PolicyTrainer` accept it), with the
    frozen latents ``z`` / ``z_goal`` in place of frames. ``frames``,
    ``milestones`` and ``frames_future`` are ``None``; ``z_future`` is set only
    when a future offset was requested (Stage 3 targets).
    """

    frames = None
    frames_future = None
    milestones = None
    z_future = None

    def __init__(self, **kw):
        self.__dict__.update(kw)


@dataclass
class _Index:
    row_ep: Tensor      # (R,) episode of every row
    row_t: Tensor       # (R,) decision index
    row_i: Tensor       # (R,) vehicle index
    snap_ep: Tensor     # (sum T,) episode of every team snapshot
    snap_t: Tensor      # (sum T,)


class T1Data:
    """All shards of a run, resident on one device, with index-arithmetic batch assembly.

    ``device`` is where the tensors live and where frames are rendered; use the
    training device (the whole dataset is small). ``text_dim`` is the width of
    the frozen instruction embedding (:class:`~cma_vpa.models.HashedTextEmbedder`).
    """

    def __init__(self, device: torch.device = torch.device("cpu"), text_dim: int = 512):
        self.device, self.text_dim = torch.device(device), text_dim
        self.texts: List[str] = []
        self.t: Dict[str, Tensor] = {}
        self.shard_names: List[str] = []
        self.z: Optional[Tensor] = None           # (R, d) frozen online latents
        self.z_target: Optional[Tensor] = None    # (R, d) latents of the Stage-3 target encoder
        self.z_goal: Optional[Tensor] = None      # (EA, d) milestone latents
        self._index: Optional[_Index] = None
        self._text_table: Optional[Tensor] = None

    # ------------------------------------------------------------------ construction
    @staticmethod
    def from_directory(directory: str, device: torch.device = torch.device("cpu"), text_dim: int = 512,
                       names: Optional[Sequence[str]] = None, mmap: bool = False) -> "T1Data":
        data = T1Data(device, text_dim)
        for name in (names if names is not None else list_shards(directory)):
            arr, manifest = read_shard(directory, name, mmap=mmap)
            data.add_arrays(arr, manifest["texts"], name)
        return data

    @staticmethod
    def from_episodes(eps: Sequence[Episode], device: torch.device = torch.device("cpu"), text_dim: int = 512) -> "T1Data":
        data = T1Data(device, text_dim)
        data.add_episodes(eps)
        return data

    def add_episodes(self, eps: Sequence[Episode], name: str = "memory") -> None:
        arr, texts = episodes_to_arrays(eps)
        self.add_arrays(arr, texts, name)

    def add_arrays(self, arr: Dict[str, np.ndarray], texts: Sequence[str], name: str = "shard") -> None:
        """Append one shard (latent caches of the rows already present are kept; new rows need encoding)."""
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
        return int(self.t["p"].shape[0]) if self.t else 0

    @property
    def n_agents(self) -> int:
        return int(self.t["yaw"].shape[0]) if self.t else 0

    @property
    def n_episodes(self) -> int:
        return int(self.t["T"].shape[0]) if self.t else 0

    @property
    def horizon(self) -> int:
        return int(self.t["A"].shape[1])

    @property
    def N_max(self) -> int:
        return int(self.t["N"].max())

    @property
    def dt(self) -> float:
        return float(self.t["dt"][0])

    @property
    def nbytes(self) -> int:
        return int(sum(v.numel() * v.element_size() for v in self.t.values()))

    def index(self) -> _Index:
        if self._index is None:
            T, N = self.t["T"].long(), self.t["N"].long()
            E = T.shape[0]
            ep = torch.arange(E, device=self.device)
            snap_ep = torch.repeat_interleave(ep, T)
            first = torch.cumsum(T, 0) - T
            snap_t = torch.arange(int(T.sum()), device=self.device) - first[snap_ep]
            row_ep = torch.repeat_interleave(ep, T * N)
            local = torch.arange(self.n_rows, device=self.device) - self.t["row0"][row_ep]
            self._index = _Index(row_ep, local // N[row_ep], local % N[row_ep], snap_ep, snap_t)
        return self._index

    def to_episodes(self) -> List[Episode]:
        return arrays_to_episodes({k: v.cpu().numpy() for k, v in self.t.items()}, self.texts)

    # ------------------------------------------------------------------ sampling
    def _pick(self, mask: Tensor, n: int, generator: Optional[torch.Generator]) -> Tensor:
        pool = mask.nonzero(as_tuple=True)[0]
        if pool.numel() == 0:
            raise ValueError("no sample satisfies the requested future offset")
        return pool[torch.randint(0, pool.numel(), (n,), generator=generator).to(self.device)]

    def sample_rows(self, n: int, future: int = 0, generator: Optional[torch.Generator] = None) -> Tensor:
        """``n`` agent-decision rows drawn uniformly among those with ``t + future < T`` (CPU generator)."""
        ix = self.index()
        return self._pick(ix.row_t + future < self.t["T"].long()[ix.row_ep], n, generator)

    def sample_teams(self, n: int, future: int = 0, generator: Optional[torch.Generator] = None) -> Tuple[Tensor, Tensor]:
        """``n`` team snapshots ``(episode, t)`` drawn uniformly among those with ``t + future < T``."""
        ix = self.index()
        k = self._pick(ix.snap_t + future < self.t["T"].long()[ix.snap_ep], n, generator)
        return ix.snap_ep[k], ix.snap_t[k]

    # ------------------------------------------------------------------ gathering
    def team_rows(self, e: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        """Row ids ``(B, N_max)`` of the vehicles of snapshots ``(e, t)`` (0 where absent) and ``present``."""
        N = self.t["N"].long()[e]
        j = torch.arange(self.N_max, device=self.device).unsqueeze(0)
        present = j < N.unsqueeze(1)
        rows = self.t["row0"][e].unsqueeze(1) + t.unsqueeze(1) * N.unsqueeze(1) + j
        return torch.where(present, rows, torch.zeros_like(rows)), present

    def agent_slots(self, e: Tensor) -> Tuple[Tensor, Tensor]:
        """Episode-agent ids ``(B, N_max)`` of episodes ``e`` (0 where absent) and ``present``."""
        N = self.t["N"].long()[e]
        j = torch.arange(self.N_max, device=self.device).unsqueeze(0)
        present = j < N.unsqueeze(1)
        return torch.where(present, self.t["agent0"][e].unsqueeze(1) + j, torch.zeros_like(j)), present

    def text_table(self) -> Tensor:
        if self._text_table is None:
            self._text_table = HashedTextEmbedder(self.text_dim)(self.texts).to(self.device)
        return self._text_table

    def _heading(self, vec: Tensor, yaw: Tensor) -> Tensor:
        c, s = torch.cos(yaw), torch.sin(yaw)
        return torch.stack([c * vec[..., 0] + s * vec[..., 1], -s * vec[..., 0] + c * vec[..., 1], vec[..., 2]], -1)

    def proprio(self, rows: Tensor) -> Tensor:
        """``S_t (B, 13)`` of rows (with ``sigma_bar = 0``; see :func:`~cma_vpa.envs.proprio_state`)."""
        ix, t = self.index(), self.t
        a = t["agent0"][ix.row_ep[rows]] + ix.row_i[rows]
        yaw = t["yaw"][a]
        vh = self._heading(t["v"][rows], yaw)
        dz = t["p"][rows][:, 2] - t["goals"][a][:, 2]
        return proprio_state(vh.float(), t["a_bar"][rows], dz.float(), yaw.float(),
                             torch.zeros(rows.shape[0], device=self.device), t["flags"][rows])

    def rel_goal(self, rows: Tensor) -> Tensor:
        """Heading-frame goal offsets ``(B, 3)``."""
        ix, t = self.index(), self.t
        a = t["agent0"][ix.row_ep[rows]] + ix.row_i[rows]
        return self._heading(t["goals"][a] - t["p"][rows], t["yaw"][a]).float()

    # ------------------------------------------------------------------ rendering (on self.device)
    @torch.no_grad()
    def render(self, rows: Tensor, image_size: Tuple[int, int], shift: int = 0, chunk: int = 256) -> Tensor:
        """Front-camera RGB-D frames ``(B, 4, H, W)`` of rows, ``shift`` decisions later.

        Identical to :func:`cma_vpa.training.data.render_frames` (the vehicle's
        own slot is masked instead of being left out).
        """
        ix, t = self.index(), self.t
        out = []
        for s in range(0, rows.shape[0], chunk):
            r = rows[s:s + chunk]
            e, i = ix.row_ep[r], ix.row_i[r]
            team, present = self.team_rows(e, ix.row_t[r] + shift)
            pos = t["p"][team]                                          # (b, N_max, 3)
            own = pos[torch.arange(r.shape[0], device=self.device), i]
            a = t["agent0"][e] + i
            mask = present & (torch.arange(self.N_max, device=self.device).unsqueeze(0) != i.unsqueeze(1))
            rad = t["r_v"][e].float().unsqueeze(1).expand(-1, self.N_max)
            out.append(render_rgbd(own, t["yaw"][a], pos, rad, t["goals"][a], image_size=image_size,
                                   others_mask=mask))
        return torch.cat(out)

    @torch.no_grad()
    def render_milestones(self, agents: Tensor, image_size: Tuple[int, int], chunk: int = 256) -> Tensor:
        """Milestone frames of episode-agents ``agents (B,)``: the view from 2 m before the goal."""
        t = self.t
        ep_of_agent = torch.repeat_interleave(torch.arange(self.n_episodes, device=self.device), t["N"].long())
        heading = torch.stack([torch.cos(t["yaw"]), torch.sin(t["yaw"]), torch.zeros_like(t["yaw"])], -1)
        approach = t["goals"] - 2.0 * heading
        out = []
        for s in range(0, agents.shape[0], chunk):
            a = agents[s:s + chunk]
            e = ep_of_agent[a]
            slots, present = self.agent_slots(e)
            mask = present & (slots != a.unsqueeze(1))
            rad = t["r_v"][e].float().unsqueeze(1).expand(-1, self.N_max)
            out.append(render_rgbd(approach[a], t["yaw"][a], approach[slots], rad, t["goals"][a],
                                   image_size=image_size, others_mask=mask))
        return torch.cat(out)

    # ------------------------------------------------------------------ frozen latents
    def set_latents(self, z: Optional[Tensor] = None, z_goal: Optional[Tensor] = None,
                    z_target: Optional[Tensor] = None) -> None:
        """Install latent caches (rows ``(R, d)``, milestones ``(EA, d)``, target-encoder rows ``(R, d)``)."""
        for name, val, n in (("z", z, self.n_rows), ("z_goal", z_goal, self.n_agents), ("z_target", z_target, self.n_rows)):
            if val is not None:
                if val.shape[0] != n:
                    raise ValueError(f"{name} has {val.shape[0]} rows, expected {n}")
                setattr(self, name, val.to(self.device))

    @torch.no_grad()
    def encode(self, encoder, image_size: Tuple[int, int], rows: Optional[Tensor] = None,
               batch: int = 512) -> Tensor:
        """``E(I)`` of every row (or of ``rows``) in FP32, rendered and encoded in batches."""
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
        """Per-agent tensors of rows for Stage 1 (frames are rendered separately)."""
        t = self.t
        return {"prim": t["prim"][rows].long(), "a_bar": t["a_bar"][rows]}

    def team_batch(self, e: Tensor, t: Tensor, cfg: CloneConfig, future: int = 0) -> TeamTensors:
        """Padded team tensors of snapshots ``(e, t)`` from the frozen-latent cache.

        With ``future > 0`` the target-encoder latents at ``t + future`` are
        attached as ``z_future`` (Stage 3). With ``future = 0`` the batch
        contains nothing from later than ``t``, which is what Stage 4 uses.
        """
        if self.z is None or self.z_goal is None:
            raise RuntimeError("frozen latents are not installed (T1Data.set_latents)")
        tt = self.t
        rows, present = self.team_rows(e, t)
        slots, _ = self.agent_slots(e)
        B, N = rows.shape
        flat = rows.reshape(-1)
        m3 = present.unsqueeze(-1)
        S = torch.where(m3, self.proprio(flat).reshape(B, N, -1), torch.zeros((), device=self.device))
        rg = torch.where(m3, self.rel_goal(flat).reshape(B, N, 3), torch.zeros((), device=self.device))
        A = tt["A"][rows]                                             # (B, N, H_data, 4)
        Hc = min(cfg.horizon, A.shape[2])
        A = A[:, :, :Hc]
        if Hc < cfg.horizon:
            A = torch.cat([A, A[:, :, -1:].expand(-1, -1, cfg.horizon - Hc, -1)], 2)
        out = TeamTensors(
            rows=rows, present=present, S=S, rel_goal=rg,
            a_bar=torch.where(m3, tt["a_bar"][rows], torch.zeros((), device=self.device)),
            A=torch.where(present[..., None, None], A, torch.zeros((), device=self.device)),
            prim=torch.where(present, tt["prim"][rows].long(), torch.zeros_like(rows)),
            u_M=torch.where(present, tt["u_M"][slots].long(), torch.zeros_like(rows)),
            u_g=tt["u_g"][e].long(), c_text=self.text_table()[tt["text_id"][e].long()],
            z=torch.where(m3, self.z[rows], torch.zeros((), device=self.device)),
            z_goal=torch.where(m3, self.z_goal[slots], torch.zeros((), device=self.device)))
        if future > 0:
            src = self.z_target if self.z_target is not None else self.z
            rows_f, _ = self.team_rows(e, t + future)
            out.z_future = torch.where(m3, src[rows_f], torch.zeros((), device=self.device))
        return out
