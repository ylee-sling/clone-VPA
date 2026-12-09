# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""End-to-end training on one GPU: expert collection and Stages 1-5 (Section 4.8), for Task T1 and Task T2.

``run_t1_training.py`` (antipodal crossing) and ``run_t2_training.py``
(dual-arm assembly, :mod:`cma_vpa.training.t2_task`) drive this module; the
stages are shared and the task-specific pieces (profiles, expert collection,
shard format, parameter budget, DAgger rollouts) come from a :class:`TaskSpec`.
One run directory holds everything::

    <out>/config.json            resolved profile, device, precision, software versions
    <out>/metrics.jsonl          one JSON object per log event (stage, step, losses, diagnostics)
    <out>/summary.json           per-stage summary (loss trend, invariants, timings)
    <out>/ckpt/stage{1..5}.pt    stage checkpoints (same keys as the reference stage scripts)
    <out>/ckpt/*_last.pt         periodic in-stage state for --resume
    <out>/cache/                 frozen-latent cache (contiguous .npy)
    <out>/bundle.pt              deployable checkpoint bundle (run_sitl_demo.py --checkpoint)
    <data-dir>/expert.*.npy      expert shard; dagger_XX.*.npy per DAgger iteration

Design for one 24 GB GPU, a few vCPUs and a block device with capped IOPS
---------------------------------------------------------------------------
* **No per-sample I/O.** Trajectories are contiguous state shards
  (:mod:`cma_vpa.training.shards`), resident in RAM / on the GPU; frames are
  rendered in batches on the training device, and after Stage 1 the frozen
  latents are cached once, so Stages 2-4 never touch an image.
* **Mixed precision only where it is safe.** Network forward and backward
  passes of the ViT, the MLPs and the transformers run under ``bfloat16``
  autocast with TF32 matmuls (:class:`Precision.autocast`). Everything whose
  value must not depend on reduced precision runs in true FP32 / FP64
  (:class:`Precision.exact` switches autocast and TF32 off): the VICReg / SIGReg
  statistics (FP64), the RVQ search and updates, the bus projection, the
  standardization statistics ``gamma_bar*``, ``mu_Z``, ``mu_S``, ``sigma_S``, the
  frozen-latent cache, and every QP of the safety layer (CPU, FP64).
* **Invariants of Section 4.8 are checked, not assumed.** Table 3 parameter
  count; Stage-1 batch ``B >= d + 1`` (Lemma 1); the freezing order
  (:func:`assert_frozen`); Stage 3 on decoded quantized uplinks with the EMA
  target encoder; Stage 4 conditioned only on plans of the frozen master from
  quantized uplinks (the batch carries nothing later than ``t``); the barrier
  acts in DAgger rollouts and never in a loss.

Profiles: ``smoke`` (tiny networks, minutes on a CPU, checks wiring and that
losses fall) and ``ncp-l4`` (full networks, tuned for one NVIDIA L4).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..envs import (PROPRIO_STD_FLOOR, AntipodalCrossing, CrossingConfig, CrossingRunner, ExpertChunkPolicy,
                    ModeMaster, proprio_scale)
from ..models import (TABLE3_BUDGET, TABLE3_T2_TOTAL, CloneConfig, EMATarget, MasterConfig, SiameseViTEncoder,
                      analytic_budget, latent_scale, momentum_schedule)
from ..safety import native_qp
from ..safety.executor import ExecutorConfig
from .common import build_clone, build_master, freeze, load_checkpoint, pick_device, save_checkpoint, trainable
from .data import INSTRUCTIONS, Episode, episode_from_records
from .losses import bootstrap_weights, bus_loss, jepa_loss, master_loss, vicreg_covariance, vicreg_variance
from .shards import T1Data, list_shards, write_shard
from .stage3_master import master_inputs
from .stage4_policy import PolicyTrainer
from .stage5_dagger import rollout

__all__ = ["TABLE3_TOTAL", "BUNDLE_FORMAT", "Profile", "PROFILES", "Precision", "MetricLog", "Run", "TaskSpec",
           "task_spec", "TASKS", "check_budget",
           "check_stage1_batch", "check_table3", "assert_frozen", "covariance_spectrum", "collect_grid",
           "collect_expert", "stage1_representation", "build_latent_cache", "stage2_bus", "stage3_master",
           "stage4_policy", "stage5_dagger", "write_bundle", "load_bundle", "run_pipeline", "build_parser", "main"]

TABLE3_TOTAL = 18_669_514
BUNDLE_FORMAT = "cma-vpa-bundle"
BUNDLE_VERSION = 1
STAGES = ("collect", "stage1", "cache", "stage2", "stage3", "stage4", "stage5", "bundle")


# ---------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------
@dataclass
class Profile:
    """Hyper-parameters of one end-to-end run; the defaults are the ``ncp-l4`` preset."""

    name: str = "ncp-l4"
    tiny: bool = False                      # CloneConfig.tiny() and a small master (smoke only)
    # ---- expert data: grid over team size x wind x passing side
    agents: Tuple[int, ...] = (2, 4, 8)
    winds: Tuple[str, ...] = ("W0", "W1", "W2")
    episodes_per_cell: int = 14             # 3 x 3 x 2 cells -> 252 episodes
    cells: Optional[Tuple[Tuple[int, str, int], ...]] = None   # explicit (N, wind, u_g) list instead of the grid
    angle_jitter: Tuple[float, ...] = (0.0, 2.0, 4.0)          # start-angle jitter [deg], cycled over episodes
    t_max: float = 30.0
    f_dec: float = 30.0
    v_h: float = 5.0
    # ---- Stage 1: representation
    s1_steps: int = 20_000
    s1_batch: int = 512                     # agent-frames per step; must be >= d + 1 = 257 (Lemma 1)
    s1_lr: float = 3e-4
    s1_warmup: int = 500
    stride: int = 1                         # prediction stride in decisions (I_{t+1})
    lambda_v: float = 25.0
    lambda_c: float = 1.0
    lambda_s: float = 0.0                   # SIGReg weight (0 disables)
    gamma_v: float = 1.0
    eps_v: float = 1e-4
    ema_start: float = 0.996
    ema_end: float = 1.0
    stats_rows: int = 16_384                # rows for gamma_bar*, mu_Z, mu_S, sigma_S
    cache_batch: int = 1024
    # ---- Stage 2: bus space
    s2_steps: int = 4_000
    s2_batch: int = 4_096
    s2_lr: float = 1e-3
    s2_init_rows: int = 32_768
    kmeans_iters: int = 10
    restart_every: int = 200
    # ---- Stage 3: master
    s3_steps: int = 8_000
    s3_teams: int = 256
    s3_lr: float = 3e-4
    T_M: float = 1.0
    lambda_mode: float = 1.0
    lambda_vc: float = 0.1
    target_encoder: str = "ema"             # "ema": Stage-1 EMA encoder (Section 4.8 (iii)); "online": frozen E_psi
    # ---- Stage 4: clone policy
    s4_steps: int = 30_000
    s4_teams: int = 112                     # team snapshots per step (about 520 agents on the grid above)
    s4_lr: float = 3e-4
    lambda_h: float = 1.0
    plan_dropout: float = 0.1
    # ---- Stage 5: DAgger
    s5_iters: int = 6
    s5_rollouts: int = 18                   # team rollouts per iteration (one per grid cell)
    s5_steps: int = 3_000                   # optimizer steps per iteration on the aggregate
    s5_lr: float = 1e-4
    beta0: float = 0.5
    beta_decay: float = 0.5
    rollout_t_max: float = 25.0
    stage_a: bool = True                    # Stage-A guidance in the rollouts
    # ---- optimization and runtime
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    amp: str = "auto"                       # "auto": bf16 on CUDA, off elsewhere; "bf16"; "off"
    tf32: bool = True
    allow_small_batch: bool = False         # permit B < d + 1 in Stage 1 with a warning (smoke only)
    log_every: int = 100
    ckpt_every: int = 2_000


PROFILES: Dict[str, Profile] = {
    "ncp-l4": Profile(),
    "smoke": Profile(
        name="smoke", tiny=True,
        cells=((2, "W0", 0), (4, "W1", 1), (8, "W2", 0), (2, "W1", 1), (4, "W2", 0), (8, "W0", 1)),
        episodes_per_cell=1, angle_jitter=(0.0, 4.0), t_max=12.0,
        s1_steps=200, s1_batch=64, s1_warmup=10, stats_rows=512, cache_batch=512,
        s2_steps=150, s2_batch=256, s2_init_rows=2048, kmeans_iters=4, restart_every=50,
        s3_steps=150, s3_teams=16,
        s4_steps=300, s4_teams=16,
        s5_iters=2, s5_rollouts=2, s5_steps=80, rollout_t_max=6.0,
        allow_small_batch=True, log_every=25, ckpt_every=10_000),
}


# ---------------------------------------------------------------------------
# precision policy
# ---------------------------------------------------------------------------
class Precision:
    """Where reduced precision is allowed (see the module docstring).

    ``autocast()`` wraps network passes; ``exact()`` is a true FP32 / FP64 island
    (autocast off, TF32 off) for statistics, the RVQ and the bus projection.
    """

    def __init__(self, device: torch.device, amp: str = "auto", tf32: bool = True):
        self.device = torch.device(device)
        cuda = self.device.type == "cuda"
        if amp == "auto":
            amp = "bf16" if cuda else "off"
        if amp not in ("off", "bf16"):
            raise ValueError(f"amp must be auto, bf16 or off, got {amp!r}")
        self.amp, self.tf32 = amp, bool(tf32 and cuda)
        self.device_type = "cuda" if cuda else "cpu"
        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = self.tf32
            torch.backends.cudnn.allow_tf32 = self.tf32

    def autocast(self):
        return torch.autocast(self.device_type, dtype=torch.bfloat16, enabled=self.amp == "bf16")

    @contextlib.contextmanager
    def exact(self):
        with torch.autocast(self.device_type, enabled=False):
            if self.device.type != "cuda":
                yield
                return
            old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            try:
                yield
            finally:
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old

    def describe(self) -> Dict[str, object]:
        return {"device": str(self.device), "autocast": self.amp, "tf32": self.tf32,
                "exact_islands": "VICReg/SIGReg (FP64), RVQ, bus projection, standardization statistics, "
                                 "latent cache, safety QPs (CPU FP64)"}


# ---------------------------------------------------------------------------
# logging and run context
# ---------------------------------------------------------------------------
class MetricLog:
    """Append-only JSON-lines metric log (line buffered: a handful of small writes per minute)."""

    def __init__(self, path: Path, echo: bool = True):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.echo = path, echo
        self._f = open(path, "a", buffering=1)
        self.t0 = time.time()

    def write(self, stage: str, **kv) -> None:
        rec = {"stage": stage, "elapsed_s": round(time.time() - self.t0, 2), **kv}
        self._f.write(json.dumps(rec, default=_jsonable) + "\n")

    def say(self, stage: str, text: str) -> None:
        if self.echo:
            print(f"[{stage}] {text}", flush=True)

    def close(self) -> None:
        self._f.close()


def _jsonable(o):
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)


@dataclass
class Run:
    """Everything a stage needs: profile, directories, device, precision policy, RNG, log."""

    P: Profile
    out: Path
    data_dir: Path
    device: torch.device
    prec: Precision
    log: MetricLog
    seed: int = 0
    resume: bool = False
    workers: int = 1
    backend: Optional[str] = None            # Stage-A projection backend for the rollouts
    task: str = "t1"                         # "t1" (antipodal crossing) or "t2" (dual-arm assembly)

    def __post_init__(self):
        self.g = torch.Generator().manual_seed(self.seed)
        self.summary: Dict[str, dict] = {}
        (self.out / "ckpt").mkdir(parents=True, exist_ok=True)

    def ckpt(self, name: str) -> Path:
        return self.out / "ckpt" / f"{name}.pt"

    def reseed(self, stage: str) -> None:
        """Seed every random stream for ``stage`` from ``(seed, stage)`` alone.

        A stage then draws the same numbers whether the run arrives at it
        directly or resumes at it, so ``--resume`` between stages does not
        change the result.
        """
        k = self.seed * 1_000_003 + 7_919 * (STAGES.index(stage) + 1)
        self.g.manual_seed(k)
        torch.manual_seed(k + 1)
        random.seed(k + 2)
        np.random.seed((k + 3) % (2 ** 32))

    @property
    def spec(self) -> "TaskSpec":
        return task_spec(self.task)

    def clone_config(self) -> CloneConfig:
        return self.spec.clone_config(self.P.tiny)

    def finish(self, stage: str, **info) -> dict:
        self.summary[stage] = info
        (self.out / "summary.json").write_text(json.dumps(self.summary, indent=1, default=_jsonable))
        self.log.write(stage, event="done", **info)
        return info


def lr_at(step: int, total: int, base: float, warmup: int = 0, floor: float = 0.05) -> float:
    """Linear warm-up, then a cosine decay to ``floor * base``."""
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup - 1)
    return base * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0))))


def trend(history: Sequence[dict], key: str = "loss", frac: float = 0.1) -> Dict[str, object]:
    """Mean of the first and of the last ``frac`` of a loss history, and whether it fell."""
    vals = [float(h[key]) for h in history if key in h]
    if not vals:
        return {"first": None, "last": None, "decreased": None}
    k = max(1, int(len(vals) * frac))
    first, last = sum(vals[:k]) / k, sum(vals[-k:]) / k
    return {"first": first, "last": last, "decreased": bool(last < first)}


# ---------------------------------------------------------------------------
# invariants of Section 4.8
# ---------------------------------------------------------------------------
def check_stage1_batch(batch: int, latent_dim: int, allow_small: bool = False) -> bool:
    """Lemma 1: the sample covariance of a batch has rank at most ``B - 1``, so ``rank d`` needs ``B >= d + 1``.

    Raises for a smaller batch unless ``allow_small`` (smoke profile), in which
    case it warns; returns whether the bound holds.
    """
    if batch >= latent_dim + 1:
        return True
    msg = (f"Stage-1 batch B = {batch} is below d + 1 = {latent_dim + 1}: the batch covariance C(Z) cannot have "
           f"rank d = {latent_dim}, so the VICReg non-collapse guarantee of Lemma 1 does not apply")
    if not allow_small:
        raise ValueError(msg + ". Increase --s1-batch (the ncp-l4 preset uses 512).")
    warnings.warn(msg + " (allowed in the smoke profile only).", RuntimeWarning, stacklevel=2)
    return False


def check_table3(clone, tiny: bool = False) -> Dict[str, int]:
    """Parameter budget of the clone; the full configuration must equal Table 3 exactly (18,669,514)."""
    budget = clone.parameter_budget()
    if not tiny:
        for k, n in TABLE3_BUDGET.items():
            if budget[k] != n:
                raise RuntimeError(f"Table 3 violated: {k} has {budget[k]:,} parameters, expected {n:,}")
        total = sum(budget[k] for k in TABLE3_BUDGET)
        if total != TABLE3_TOTAL:
            raise RuntimeError(f"Table 3 violated: {total:,} parameters, expected {TABLE3_TOTAL:,}")
    budget["table3_total"] = sum(budget[k] for k in TABLE3_BUDGET)
    return budget


def check_budget(clone, task: str = "t1", tiny: bool = False) -> Dict[str, int]:
    """Parameter budget of the clone of ``task``.

    T1: :func:`check_table3` (every module and the total equal Table 3 exactly).
    T2: every module equals the closed form of :func:`cma_vpa.models.analytic_budget`
    for :meth:`CloneConfig.arm` (8 input channels, ``d_a = 7``) and the total is
    19,071,949 (the closed form is checked for tiny configurations too).
    """
    if task == "t1":
        return check_table3(clone, tiny)
    budget = clone.parameter_budget()
    closed = analytic_budget(clone.cfg)
    for k in TABLE3_BUDGET:
        if budget[k] != closed[k]:
            raise RuntimeError(f"parameter budget violated: {k} has {budget[k]:,} parameters, the closed form of "
                               f"the configuration gives {closed[k]:,}")
    total = sum(budget[k] for k in TABLE3_BUDGET)
    if not tiny and total != TABLE3_T2_TOTAL:
        raise RuntimeError(f"parameter budget violated: {total:,} parameters, expected {TABLE3_T2_TOTAL:,} for T2")
    budget["table3_total"] = total
    return budget


def assert_frozen(*modules: nn.Module, what: str = "module") -> None:
    """Every parameter of the modules is excluded from optimization and the modules are in eval mode."""
    for m in modules:
        if m.training or any(p.requires_grad for p in m.parameters()):
            raise RuntimeError(f"{what} must be frozen at this stage ({type(m).__name__} is trainable)")


def fingerprint(*modules: nn.Module) -> str:
    """Short digest of the parameters and buffers of modules (to verify that frozen modules did not move)."""
    h = hashlib.sha256()
    for m in modules:
        for k, v in sorted(m.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().to("cpu").contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


@torch.no_grad()
def covariance_spectrum(Z: torch.Tensor, gamma_v: float = 1.0, eps_v: float = 1e-4) -> Dict[str, float]:
    """FP64 diagnostics of a batch of latents: Eq. (8) terms, ``lambda_min(C(Z))`` and the bound of Lemma 1.

    ``lemma1_bound = gamma_v^2 - eps_v - sqrt(d (d - 1) c(Z))`` bounds ``lambda_min`` from below whenever
    ``v(Z) = 0`` (Gershgorin). It is positive, and Lemma 1 certifies rank ``d``, only under the premise
    ``c(Z) < (gamma_v^2 - eps_v)^2 / (d (d - 1))``, reported as ``lemma1_premise``. That threshold is of order
    ``1 / d^2`` and sampling noise alone usually exceeds it, so ``lambda_min`` itself is the quantity to watch.
    """
    Zd = Z.detach().double()
    B, d = Zd.shape
    C = torch.cov(Zd.T)
    eig = torch.linalg.eigvalsh(C)
    v, c = float(vicreg_variance(Zd, gamma_v, eps_v)), float(vicreg_covariance(Zd))
    premise = v == 0.0 and c < (gamma_v ** 2 - eps_v) ** 2 / (d * (d - 1))
    return {"var": v, "cov": c, "lambda_min": float(eig[0]),
            "lambda_max": float(eig[-1]), "std_min": float(torch.sqrt(torch.diagonal(C).min())),
            "lemma1_bound": gamma_v ** 2 - eps_v - math.sqrt(d * (d - 1) * c), "lemma1_premise": bool(premise),
            "rank_possible": bool(B >= d + 1)}


# ---------------------------------------------------------------------------
# Stage 0: expert collection
# ---------------------------------------------------------------------------
def collect_grid(P: Profile, seed: int = 0) -> List[dict]:
    """Balanced job list: every (team size, wind, passing side) cell the same number of times."""
    cells = list(P.cells) if P.cells is not None else [(N, w, u) for N in P.agents for w in P.winds for u in (0, 1)]
    jobs = []
    for rep in range(P.episodes_per_cell):
        for c, (N, wind, u_g) in enumerate(cells):
            k = rep * len(cells) + c
            jobs.append({"n_agents": int(N), "wind": wind, "u_g": int(u_g), "seed": seed * 100_003 + k,
                         "jitter": float(P.angle_jitter[k % len(P.angle_jitter)]),
                         "text": INSTRUCTIONS[k % len(INSTRUCTIONS)]})
    return jobs


def _episode_to_numpy(ep: Episode) -> dict:
    """Fields of ``ep`` with every tensor as a NumPy array (picklable by value, no torch object inside)."""
    return {f.name: (getattr(ep, f.name).detach().cpu().numpy() if torch.is_tensor(getattr(ep, f.name))
                     else getattr(ep, f.name)) for f in fields(Episode)}


def _episode_from_numpy(d: dict) -> Episode:
    return Episode(**{k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in d.items()})


def _collect_one(job: dict) -> dict:
    """One privileged-expert episode behind the real message path and executor (top level: picklable).

    Runs in a collection worker process, so the return value holds only NumPy
    arrays and Python scalars: a ``torch.Tensor`` returned through a process pool
    is shared through one open file descriptor per storage under PyTorch's
    default ``file_descriptor`` strategy, and a few hundred episodes exceed the
    usual limit of 1024 open files (``RuntimeError: received 0 items of
    ancdata``). The global RNGs are seeded from the job, so an episode does not
    depend on which worker runs it or on what that worker ran before.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(job["seed"])
            env = AntipodalCrossing(CrossingConfig(n_agents=job["n_agents"], wind=job["wind"], v_h=job["v_h"],
                                                   T_max=job["t_max"], seed=job["seed"],
                                                   angle_jitter_deg=job["jitter"]))
            g = torch.Generator().manual_seed(job["seed"] * 7919 + 13)
            master = ModeMaster(job["n_agents"], g, u_g=job["u_g"])
            pol = ExpertChunkPolicy(env, H=job["H"], mode_source="master", default_h=1 if job["u_g"] % 2 == 0 else -1)
            runner = CrossingRunner(env, pol, master, f_dec=job["f_dec"], record_every=1, generator=g,
                                    executor_cfg=ExecutorConfig(safety=env.safety, H=job["H"], v_hold=0.25))
            res = runner.run()
            ep = episode_from_records(res.records, env, job["f_dec"], job["text"])
    finally:
        torch.set_num_threads(threads)
    meta = {k: job[k] for k in ("n_agents", "wind", "u_g", "seed", "jitter")}
    meta.update(success=bool(res.success), makespan=float(res.makespan), d_min=float(res.d_min),
                fallbacks=int(res.fallback_events), decisions=0 if ep is None else int(ep.T),
                label_u_g=None if ep is None else int(ep.u_g))
    return {"episode": None if ep is None else _episode_to_numpy(ep), "meta": meta}


def _collect_worker_init() -> None:
    """Initializer of a collection worker process."""
    torch.set_num_threads(1)
    # Safeguard only: the workers return no tensors. Should one cross the pool after all, it travels as a
    # shared-memory file instead of an open file descriptor in the parent.
    if "file_system" in torch.multiprocessing.get_all_sharing_strategies():
        torch.multiprocessing.set_sharing_strategy("file_system")


def _hms(seconds: float) -> str:
    s = int(round(max(0.0, seconds)))
    h, m = divmod(s, 3600)
    m, s = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s" if m else f"{s}s"


class CollectProgress:
    """Progress of the expert collection: a line at every 10 % of the episodes and at least every ``every_s``.

    The timed line also appears when no episode has finished since the last
    one, so a stalled collection shows up in the log. Every line is also a
    ``progress`` event in ``metrics.jsonl``.
    """

    def __init__(self, run: Run, total: int, workers: int, every_s: float = 60.0):
        self.run, self.total, self.workers, self.every_s = run, total, workers, every_s
        self.t0 = self.t_last = time.time()
        self.done = self.ok = self.rows = 0
        self.step = max(1, math.ceil(total / 10))
        self.next_mark = self.step

    def timeout(self) -> float:
        """Seconds until the next timed line is due."""
        return max(0.05, self.every_s - (time.time() - self.t_last))

    def add(self, meta: dict) -> None:
        self.done += 1
        self.ok += bool(meta["success"])
        self.rows += int(meta["decisions"]) * int(meta["n_agents"])

    def maybe_log(self) -> None:
        now = time.time()
        if not (self.done >= self.next_mark or self.done == self.total or now - self.t_last >= self.every_s):
            return
        while self.next_mark <= self.done:
            self.next_mark += self.step
        self.t_last = now
        wall = now - self.t0
        rate = self.done / wall * 60.0 if wall > 0 else 0.0
        eta = wall / self.done * (self.total - self.done) if self.done else None
        if self.done:
            text = (f"{self.done}/{self.total} episodes ({100 * self.done / self.total:.0f}%), {_hms(wall)} elapsed, "
                    f"{rate:.1f} episodes/min, ETA {_hms(eta)} | expert success {self.ok / self.done:.2f}, "
                    f"{self.rows:,} agent-decisions")
        else:
            text = f"0/{self.total} episodes, {_hms(wall)} elapsed, waiting for the first episode"
        self.run.log.say("collect", text)
        self.run.log.write("collect", event="progress", done=self.done, total=self.total, wall_s=round(wall, 1),
                           eta_s=None if eta is None else round(eta, 1), episodes_per_min=round(rate, 2),
                           expert_success=round(self.ok / self.done, 4) if self.done else None,
                           agent_decisions=self.rows, workers=self.workers)


def run_collection_jobs(run: Run, jobs: Sequence[dict], every_s: float = 60.0,
                        fn: Optional[Callable[[dict], dict]] = None) -> List[dict]:
    """Run ``fn`` (default :func:`_collect_one`) on ``jobs``, in job order, in ``run.workers`` spawned processes (or here).

    A job that raises stops the collection with its exception, and a worker
    that dies stops it with ``BrokenProcessPool``; neither leaves the run
    waiting. Results come back in job order whatever the order of completion.
    """
    fn = _collect_one if fn is None else fn
    n = len(jobs)
    workers = min(run.workers, n)
    results: List[Optional[dict]] = [None] * n
    prog = CollectProgress(run, n, workers if workers > 1 else 1, every_s)
    run.log.say("collect", f"{n} expert episodes on " +
                (f"{workers} worker processes" if workers > 1 else "the main process"))
    if workers <= 1:
        for i, job in enumerate(jobs):
            results[i] = fn(job)
            prog.add(results[i]["meta"])
            prog.maybe_log()
        return results
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_collect_worker_init)
    try:
        pending = {ex.submit(fn, job): i for i, job in enumerate(jobs)}
        while pending:
            finished, _ = wait(pending, timeout=prog.timeout(), return_when=FIRST_COMPLETED)
            for fut in finished:
                i = pending.pop(fut)
                results[i] = fut.result()          # re-raises the job's exception or BrokenProcessPool
                prog.add(results[i]["meta"])
            prog.maybe_log()
    except BaseException:
        ex.shutdown(wait=True, cancel_futures=True)        # waits only for the jobs already running
        raise
    ex.shutdown(wait=True)
    return results


def collect_expert(run: Run, H: int) -> dict:
    """Roll out the balanced grid and write the ``expert`` shard (skipped if it exists and ``--resume``)."""
    P = run.P
    if run.resume and "expert" in list_shards(str(run.data_dir)):
        run.log.say("collect", f"reusing the expert shard in {run.data_dir}")
        return run.finish("collect", reused=True)
    jobs = collect_grid(P, run.seed)
    for j in jobs:
        j.update(H=H, t_max=P.t_max, f_dec=P.f_dec, v_h=P.v_h)
    t0 = time.time()
    results = run_collection_jobs(run, jobs)
    eps = [_episode_from_numpy(r["episode"]) for r in results if r["episode"] is not None]
    metas = [r["meta"] for r in results]
    if not eps:
        raise RuntimeError("expert collection produced no episode")
    write_shard(str(run.data_dir), "expert", eps, meta={"jobs": metas, "profile": P.name})
    ok = [m for m in metas if m["label_u_g"] is not None]
    agree = sum(m["label_u_g"] == m["u_g"] for m in ok) / max(1, len(ok))
    sides = [sum(m["u_g"] == u for m in ok) for u in (0, 1)]
    info = {"episodes": len(eps), "rows": int(sum(e.T * e.N for e in eps)), "wall_s": round(time.time() - t0, 1),
            "workers": min(run.workers, len(jobs)),
            "expert_success_rate": sum(m["success"] for m in metas) / len(metas),
            "handedness_label_agreement": agree, "episodes_per_side": sides,
            "team_sizes": sorted({m["n_agents"] for m in metas}), "winds": sorted({m["wind"] for m in metas})}
    run.log.say("collect", f"{info['episodes']} expert episodes, {info['rows']:,} agent-decisions, sides {sides}, "
                           f"expert success {info['expert_success_rate']:.2f}, {info['wall_s']} s")
    return run.finish("collect", **info)


# ---------------------------------------------------------------------------
# Stage 1: representation
# ---------------------------------------------------------------------------
def stage1_representation(run: Run, data: T1Data) -> dict:
    """``E_psi`` and ``P_omega`` by JEPA prediction with an EMA target and VICReg (Section 4.8 (i))."""
    P, dev, prec, g = run.P, run.device, run.prec, run.g
    cfg = run.clone_config()
    lemma1 = check_stage1_batch(P.s1_batch, cfg.latent_dim, P.allow_small_batch)
    clone = build_clone(cfg, device=dev)
    budget = check_budget(clone, run.task, P.tiny)
    params = trainable(clone.encoder, clone.predictor, clone.prim_emb)
    opt = torch.optim.AdamW(params, lr=P.s1_lr, weight_decay=P.weight_decay)
    ema = EMATarget(clone.encoder)
    history: List[dict] = []
    start = 0
    last = run.ckpt("stage1_last")
    if run.resume and last.exists():
        st = load_checkpoint(str(last), dev)
        clone.load_state_dict(st["clone"])
        ema.module.load_state_dict(st["ema_encoder"])
        opt.load_state_dict(st["opt"])
        history, start = st["history"], st["step"]
        run.log.say("stage1", f"resuming at step {start}")
    t0 = time.time()
    for step in range(start, P.s1_steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, P.s1_steps, P.s1_lr, P.s1_warmup)
        rows = data.sample_rows(P.s1_batch, future=P.stride, generator=g)
        frames = data.render(rows, cfg.image_size)
        frames_next = data.render(rows, cfg.image_size, shift=P.stride)
        ab = data.agent_batch(rows)
        with prec.autocast():
            z = clone.encoder(frames)
            heads = clone.predictor.forward_heads(z, clone.prim_emb(ab["prim"]), ab["a_bar"])
            target = ema(frames_next)
        w = bootstrap_weights(heads.shape[0], heads.shape[1], g).to(dev)
        # prediction error in FP32, the variance / covariance (and SIGReg) statistics in FP64
        loss, terms = jepa_loss(heads.float(), target.float(), z.double(), lambda_v=P.lambda_v, lambda_c=P.lambda_c,
                                lambda_s=P.lambda_s, gamma_v=P.gamma_v, eps_v=P.eps_v, head_weights=w)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"stage-1 loss is not finite at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, P.grad_clip)
        opt.step()
        ema.update(clone.encoder, momentum_schedule(step, P.s1_steps, P.ema_start, P.ema_end))
        h = {"step": step, "loss": float(loss.detach()), "pred": float(terms["pred"]), "var": float(terms["var"]),
             "cov": float(terms["cov"])}
        history.append(h)
        if P.log_every and (step % P.log_every == 0 or step == P.s1_steps - 1):
            spec = covariance_spectrum(z.float(), P.gamma_v, P.eps_v)
            rate = (step - start + 1) * P.s1_batch / max(time.time() - t0, 1e-9)
            run.log.write("stage1", **h, lambda_min=spec["lambda_min"], lambda_max=spec["lambda_max"],
                          std_min=spec["std_min"], lemma1_bound=spec["lemma1_bound"], batch=P.s1_batch,
                          lr=opt.param_groups[0]["lr"], frames_per_s=round(rate, 1))
            run.log.say("stage1", f"step {step:6d} loss {h['loss']:.4f} pred {h['pred']:.4f} v(Z) {h['var']:.4f} "
                                  f"c(Z) {h['cov']:.4f} lambda_min(C) {spec['lambda_min']:.3e} ({rate:.0f} frames/s)")
        if P.ckpt_every and step > start and step % P.ckpt_every == 0:
            save_checkpoint(str(last), clone=clone.state_dict(), ema_encoder=ema.module.state_dict(),
                            opt=opt.state_dict(), history=history, step=step + 1)

    # ---- freeze E_psi and P_omega; fix gamma_bar* and the standardization statistics in true FP32
    freeze(clone.encoder, clone.predictor, clone.prim_emb)
    with torch.no_grad(), prec.exact():
        rows = data.sample_rows(min(P.stats_rows, data.n_rows), generator=g)
        Z = data.encode(clone.encoder, cfg.image_size, rows, batch=P.cache_batch)
        S = data.proprio(rows)
        gamma = latent_scale(Z, P.eps_v)
        mu_z, mu_s = Z.double().mean(0).float(), S.double().mean(0).float()
        sd_s = proprio_scale(S, run.spec.proprio_floor)   # floored: channels the expert barely excites are not amplified
        spec = covariance_spectrum(Z, P.gamma_v, P.eps_v)
    clone.calibrate(gamma, mu_z, mu_s, sd_s)
    calib = {"gamma_star": gamma, "mu_z": mu_z.cpu(), "mu_s": mu_s.cpu(), "sd_s": sd_s.cpu()}
    save_checkpoint(str(run.ckpt("stage1")), stage=1, config=asdict(cfg), clone=clone.state_dict(),
                    ema_encoder=ema.module.state_dict(), calib=calib, history=history, profile=asdict(P),
                    budget=budget)
    run.log.say("stage1", f"frozen; gamma_bar* = {gamma:.4f}, lambda_min(C) = {spec['lambda_min']:.3e} on "
                          f"{Z.shape[0]} frames")
    return run.finish("stage1", steps=P.s1_steps, batch=P.s1_batch, lemma1_batch_ok=lemma1, loss=trend(history),
                      gamma_star=gamma, frozen_spectrum=spec, table3_total=budget["table3_total"],
                      wall_s=round(time.time() - t0, 1))


def _load_stage(run: Run, name: str):
    """Clone (frozen), checkpoint dict and config of a finished stage."""
    ck = load_checkpoint(str(run.ckpt(name)), run.device)
    cfg = CloneConfig(**ck["config"])
    clone = build_clone(cfg, ck["clone"], run.device)
    freeze(clone)
    return ck, cfg, clone


def _ema_encoder(cfg: CloneConfig, state: dict, dev: torch.device) -> SiameseViTEncoder:
    enc = SiameseViTEncoder(cfg.image_size, cfg.patch_size, cfg.in_channels, cfg.vit_width, cfg.vit_depth,
                            cfg.vit_heads, latent_dim=cfg.latent_dim).to(dev)
    enc.load_state_dict(state)
    freeze(enc)
    return enc


# ---------------------------------------------------------------------------
# frozen-latent cache
# ---------------------------------------------------------------------------
def build_latent_cache(run: Run, data: T1Data, clone, ema_state: Optional[dict] = None) -> dict:
    """Encode every stored agent-frame once with the frozen encoder (FP32) and keep the latents resident.

    Saved as contiguous ``.npy`` under ``<out>/cache`` with the digest of the
    encoder, so ``--resume`` reloads instead of re-encoding. With
    ``target_encoder = "ema"`` the latents of the Stage-1 EMA encoder are cached
    as well (the Stage-3 targets).
    """
    P, cfg = run.P, clone.cfg
    assert_frozen(clone.encoder, what="E_psi")
    cdir = run.out / "cache"
    cdir.mkdir(parents=True, exist_ok=True)
    key = {"encoder": fingerprint(clone.encoder), "rows": data.n_rows, "agents": data.n_agents,
           "target": P.target_encoder}
    meta = cdir / "cache.json"
    t0 = time.time()
    if run.resume and meta.exists() and json.loads(meta.read_text()) == key:
        z = torch.from_numpy(np.load(cdir / "z.npy"))
        z_goal = torch.from_numpy(np.load(cdir / "z_goal.npy"))
        z_target = torch.from_numpy(np.load(cdir / "z_target.npy")) if (cdir / "z_target.npy").exists() else None
        data.set_latents(z, z_goal, z_target)
        run.log.say("cache", f"reloaded {z.shape[0]:,} latents")
        return run.finish("cache", reused=True, rows=int(z.shape[0]))
    with torch.no_grad(), run.prec.exact():
        z = data.encode(clone.encoder, cfg.image_size, batch=P.cache_batch)
        z_goal = data.encode_milestones(clone.encoder, cfg.image_size, batch=P.cache_batch)
        z_target = None
        if P.target_encoder == "ema":
            if ema_state is None:
                raise ValueError("target_encoder='ema' needs the Stage-1 EMA encoder")
            z_target = data.encode(_ema_encoder(cfg, ema_state, run.device), cfg.image_size, batch=P.cache_batch)
    data.set_latents(z, z_goal, z_target)
    np.save(cdir / "z.npy", z.cpu().numpy())
    np.save(cdir / "z_goal.npy", z_goal.cpu().numpy())
    if z_target is not None:
        np.save(cdir / "z_target.npy", z_target.cpu().numpy())
    elif (cdir / "z_target.npy").exists():
        (cdir / "z_target.npy").unlink()
    meta.write_text(json.dumps(key))
    dt = time.time() - t0
    run.log.say("cache", f"{z.shape[0]:,} agent-frames encoded in {dt:.1f} s "
                         f"({z.shape[0] * (2 if z_target is not None else 1) / max(dt, 1e-9):.0f} frames/s)")
    return run.finish("cache", rows=int(z.shape[0]), milestones=int(z_goal.shape[0]), target=P.target_encoder,
                      megabytes=round(z.numel() * 4 / 2 ** 20 * (2 if z_target is not None else 1), 1),
                      wall_s=round(dt, 1))


@torch.no_grad()
def extend_latent_cache(run: Run, data: T1Data, clone, rows_before: int, agents_before: int) -> None:
    """Encode the rows appended since ``rows_before`` (DAgger shards) and extend the resident cache."""
    cfg = clone.cfg
    dev = data.device
    with run.prec.exact():
        z_new = data.encode(clone.encoder, cfg.image_size, torch.arange(rows_before, data.n_rows, device=dev),
                            batch=run.P.cache_batch)
        zg_new = data.encode_milestones(clone.encoder, cfg.image_size,
                                        torch.arange(agents_before, data.n_agents, device=dev),
                                        batch=run.P.cache_batch)
    data.z_target = None                               # Stage-3 targets are not needed after Stage 3
    data.z = torch.cat([data.z[:rows_before], z_new.to(dev)])
    data.z_goal = torch.cat([data.z_goal[:agents_before], zg_new.to(dev)])


# ---------------------------------------------------------------------------
# Stage 2: bus space
# ---------------------------------------------------------------------------
def stage2_bus(run: Run, data: T1Data) -> dict:
    """``P_bus`` and the 24-stage RVQ codebooks on frozen latents, in true FP32 (Section 4.8 (ii))."""
    P, dev, prec, g = run.P, run.device, run.prec, run.g
    ck, cfg, clone = _load_stage(run, "stage1")
    assert_frozen(clone.encoder, clone.predictor, what="the representation")
    frozen_before = fingerprint(clone.encoder, clone.predictor)
    history: List[dict] = []
    t0 = time.time()
    with prec.exact():
        Zt = clone.standardize_z(data.z.float())                              # (R, d)
        R = Zt.shape[0]

        def batch(n: int) -> torch.Tensor:
            return Zt[torch.randint(0, R, (n,), generator=g).to(dev)]

        with torch.no_grad():                                                 # PCA for P_bus, k-means for Q
            Z0 = batch(min(P.s2_init_rows, max(R, 2)))
            mu = Z0.mean(0)
            _, _, Vh = torch.linalg.svd((Z0 - mu).double(), full_matrices=False)
            k = min(cfg.bus_dim, Vh.shape[0])
            W = torch.zeros(cfg.bus_dim, cfg.latent_dim, device=dev)
            W[:k] = Vh[:k].float()
            clone.bus.proj.weight.copy_(W)
            clone.bus.proj.bias.copy_(-(W @ mu))
            clone.rvq.init_from_data(clone.bus(Z0), iters=P.kmeans_iters, generator=g)
        params = trainable(clone.bus, clone.rvq)
        opt = torch.optim.Adam(params, lr=P.s2_lr)
        for step in range(P.s2_steps):
            z = batch(P.s2_batch)
            loss, terms = bus_loss(z, clone.bus, clone.rvq, 1.0)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"stage-2 loss is not finite at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, P.grad_clip)
            opt.step()
            if P.restart_every and step % P.restart_every == P.restart_every - 1:
                clone.rvq.restart_dead_codes(clone.bus(z).detach(), generator=g)
            h = {"step": step, "loss": float(loss.detach()), "rec": float(terms["rec"]),
                 "codebook": float(terms["codebook"]), "commit": float(terms["commit"])}
            history.append(h)
            if P.log_every and (step % P.log_every == 0 or step == P.s2_steps - 1):
                run.log.write("stage2", **h)
                run.log.say("stage2", f"step {step:6d} loss {h['loss']:.4f} rec {h['rec']:.4f} "
                                      f"codebook {h['codebook']:.4f}")
        freeze(clone.bus)
        clone.rvq.freeze()
        clone.rvq.eval()
        with torch.no_grad():
            z = batch(min(8192, max(R, 2)))
            x = clone.bus(z)
            snr = clone.rvq.snr_db(x)
            rel = float((z - clone.bus.reconstruct(clone.rvq.decode(clone.rvq.encode(x)))).pow(2).sum(-1).mean()
                        / z.pow(2).sum(-1).mean().clamp(min=1e-12))
    if fingerprint(clone.encoder, clone.predictor) != frozen_before:
        raise RuntimeError("Stage 2 modified the frozen representation")
    ck.update(stage=2, clone=clone.state_dict(), bus_metrics={"snr_db": snr, "relative_reconstruction": rel},
              history2=history)
    save_checkpoint(str(run.ckpt("stage2")), **ck)
    run.log.say("stage2", f"frozen; bus SNR {snr:.2f} dB (Prop. 5 Gaussian floor 18.06 dB), relative latent "
                          f"reconstruction {rel:.4f}")
    return run.finish("stage2", steps=P.s2_steps, batch=P.s2_batch, loss=trend(history), snr_db=snr,
                      relative_reconstruction=rel, wall_s=round(time.time() - t0, 1))


# ---------------------------------------------------------------------------
# Stage 3: master
# ---------------------------------------------------------------------------
def stage3_master(run: Run, data: T1Data) -> dict:
    """``J_Omega``, mode heads and plan heads on decoded quantized uplinks (Section 4.8 (iii)).

    Inputs: ``x_hat = RVQ^-1(RVQ(P_bus z_tilde_t))`` of every vehicle of a team
    snapshot. Targets: the bus-space latent at ``t + T_M`` of the target encoder
    (the Stage-1 EMA encoder by default), under stop-gradient. Loss: plan
    regression, mode cross-entropies on the rule-based labels, and
    variance-covariance regularization of the agent features (FP64).
    """
    P, dev, prec, g = run.P, run.device, run.prec, run.g
    ck, cfg, clone = _load_stage(run, "stage2")
    if int(ck.get("stage", 0)) < 2:
        raise RuntimeError("Stage 3 needs the Stage-2 checkpoint (bus projection and RVQ codebooks)")
    clone.rvq.freeze()
    assert_frozen(clone.encoder, clone.predictor, clone.bus, clone.rvq, what="the clone")
    if P.target_encoder == "ema" and data.z_target is None:
        raise RuntimeError("target_encoder='ema' but the EMA-encoder latents are not cached")
    frozen_before = fingerprint(clone.encoder, clone.predictor, clone.bus, clone.rvq)
    master = build_master(cfg, tiny=P.tiny, device=dev)
    master.gamma_star.fill_(float(clone.gamma_star))
    fut = max(1, int(round(P.T_M / data.dt)))
    params = trainable(master, clone.text_proj)
    opt = torch.optim.AdamW(params, lr=P.s3_lr, weight_decay=P.weight_decay)
    history: List[dict] = []
    t0 = time.time()
    for step in range(P.s3_steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, P.s3_steps, P.s3_lr, min(200, P.s3_steps // 10))
        e, t = data.sample_teams(P.s3_teams, future=fut, generator=g)
        tb = data.team_batch(e, t, cfg, future=fut)
        m = tb.present
        with torch.no_grad(), prec.exact():                     # quantized uplinks and targets in true FP32
            inp = master_inputs(clone, tb)
            target = torch.zeros_like(inp["x_hat"])
            target[m] = clone.bus(clone.standardize_z(tb.z_future[m].float()))
        with prec.autocast():
            c_tilde = clone.text_proj(tb.c_text)
            out = master(inp["x_hat"], inp["sigma"], m, c_tilde, inp["z_goal"], u_g=tb.u_g, u_M=tb.u_M)
        out.plan_heads, out.global_logits, out.local_logits = (out.plan_heads.float(), out.global_logits.float(),
                                                               out.local_logits.float())
        out.h = out.h.double()                                  # v(H), c(H) in FP64
        hw = bootstrap_weights(master.cfg.n_ens, m.numel(), g).to(dev).view(master.cfg.n_ens, *m.shape)
        loss, terms = master_loss(out, target, m, tb.u_g, tb.u_M, lambda_mode=P.lambda_mode, lambda_vc=P.lambda_vc,
                                  head_weights=hw)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"stage-3 loss is not finite at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, P.grad_clip)
        opt.step()
        acc_g = float((out.global_logits.argmax(-1) == tb.u_g).float().mean())
        acc_l = float((out.local_logits[m].argmax(-1) == tb.u_M[m]).float().mean())
        h = {"step": step, "loss": float(loss.detach()), "plan": float(terms["plan"]), "ce_g": float(terms["ce_g"]),
             "ce_l": float(terms["ce_l"]), "vc": float(terms["vc"]), "acc_g": acc_g, "acc_l": acc_l}
        history.append(h)
        if P.log_every and (step % P.log_every == 0 or step == P.s3_steps - 1):
            run.log.write("stage3", **h)
            run.log.say("stage3", f"step {step:6d} loss {h['loss']:.4f} plan {h['plan']:.4f} ce_g {h['ce_g']:.3f} "
                                  f"ce_l {h['ce_l']:.3f} acc_g {acc_g:.2f} acc_l {acc_l:.2f}")
    freeze(master, clone.text_proj)
    if fingerprint(clone.encoder, clone.predictor, clone.bus, clone.rvq) != frozen_before:
        raise RuntimeError("Stage 3 modified frozen clone modules")
    n_master = sum(p.numel() for p in master.parameters())
    ck.update(stage=3, clone=clone.state_dict(), master=master.state_dict(), master_config=asdict(master.cfg),
              history3=history, stage3={"target_encoder": P.target_encoder, "T_M": P.T_M, "future_decisions": fut})
    save_checkpoint(str(run.ckpt("stage3")), **ck)
    tail = history[-max(1, len(history) // 10):]
    run.log.say("stage3", f"frozen; master {n_master:,} parameters")
    return run.finish("stage3", steps=P.s3_steps, teams=P.s3_teams, loss=trend(history),
                      plan=trend(history, "plan"), acc_global=sum(h["acc_g"] for h in tail) / len(tail),
                      acc_local=sum(h["acc_l"] for h in tail) / len(tail), master_parameters=n_master,
                      target_encoder=P.target_encoder, future_decisions=fut, wall_s=round(time.time() - t0, 1))


# ---------------------------------------------------------------------------
# Stage 4: clone policy
# ---------------------------------------------------------------------------
class _Args:
    """Hyper-parameters in the attribute layout :class:`PolicyTrainer` expects."""

    def __init__(self, lr, weight_decay, grad_clip, lambda_h, plan_dropout):
        self.lr, self.weight_decay, self.grad_clip = lr, weight_decay, grad_clip
        self.lambda_h, self.plan_dropout = lambda_h, plan_dropout


def _load_master(run: Run, ck: dict, cfg: CloneConfig):
    master = build_master(cfg, ck["master"], MasterConfig(**ck["master_config"]), device=run.device)
    freeze(master)
    return master


def _policy_frozen_set(clone, master) -> Tuple[nn.Module, ...]:
    return (clone.encoder, clone.predictor, clone.prim_emb, clone.bus, clone.rvq, clone.text_proj, master)


def stage4_policy(run: Run, data: T1Data) -> dict:
    """Selector and CFM solver on expert chunks (Section 4.8 (iv)).

    The plan conditioning is produced as at deployment: frozen master on decoded
    quantized uplinks, plan re-quantized with the shared codebooks, plan tokens
    through the bridge; with probability ``plan_dropout`` the null token. The
    batches hold nothing later than ``t`` (:meth:`T1Data.team_batch` with
    ``future = 0``), so no target-encoder view of the future can enter. The
    barrier is not evaluated.
    """
    P, dev, g = run.P, run.device, run.g
    ck, cfg, clone = _load_stage(run, "stage3")
    master = _load_master(run, ck, cfg)
    budget = check_budget(clone, run.task, P.tiny)
    frozen = _policy_frozen_set(clone, master)
    frozen_before = fingerprint(*frozen)
    tr = PolicyTrainer(clone, master, _Args(P.s4_lr, P.weight_decay, P.grad_clip, P.lambda_h, P.plan_dropout), dev, g,
                       precision=run.prec)
    assert_frozen(*frozen, what="everything upstream of the policy")
    start = 0
    last = run.ckpt("stage4_last")
    if run.resume and last.exists():
        st = load_checkpoint(str(last), dev)
        clone.load_state_dict(st["clone"])
        tr.opt.load_state_dict(st["opt"])
        tr.history, start = st["history"], st["step"]
        run.log.say("stage4", f"resuming at step {start}")
    t0 = time.time()
    for step in range(start, P.s4_steps):
        for group in tr.opt.param_groups:
            group["lr"] = lr_at(step, P.s4_steps, P.s4_lr, min(500, P.s4_steps // 10))
        e, t = data.sample_teams(P.s4_teams, generator=g)
        h = tr.step(data.team_batch(e, t, cfg))
        if P.log_every and (step % P.log_every == 0 or step == P.s4_steps - 1):
            run.log.write("stage4", step=step, **h)
            run.log.say("stage4", f"step {step:6d} loss {h['loss']:.4f} cfm {h['cfm']:.4f} ce {h['ce']:.3f} "
                                  f"acc {h['acc']:.2f}")
        if P.ckpt_every and step > start and step % P.ckpt_every == 0:
            save_checkpoint(str(last), clone=clone.state_dict(), opt=tr.opt.state_dict(), history=tr.history,
                            step=step + 1)
    if fingerprint(*frozen) != frozen_before:
        raise RuntimeError("Stage 4 modified frozen modules")
    freeze(clone)
    ck.update(stage=4, clone=clone.state_dict(), history4=tr.history, budget=budget)
    save_checkpoint(str(run.ckpt("stage4")), **ck)
    tail = tr.history[-max(1, len(tr.history) // 10):]
    return run.finish("stage4", steps=P.s4_steps, teams=P.s4_teams, loss=trend(tr.history),
                      cfm=trend(tr.history, "cfm"), primitive_accuracy=sum(h["acc"] for h in tail) / len(tail),
                      plan_dropout=P.plan_dropout, table3_total=budget["table3_total"],
                      wall_s=round(time.time() - t0, 1))


# ---------------------------------------------------------------------------
# Stage 5: DAgger
# ---------------------------------------------------------------------------
def t1_rollouts(run: Run, clone, master, k: int, beta: float, rng: random.Random) -> Tuple[list, List[dict]]:
    """The ``s5_rollouts`` T1 team rollouts of DAgger iteration ``k`` (one per grid cell, cycled)."""
    P = run.P
    cells = list(P.cells) if P.cells is not None else [(N, w, u) for N in P.agents for w in P.winds for u in (0, 1)]
    stats, eps = [], []
    for r in range(P.s5_rollouts):
        N, wind, _ = cells[(k * P.s5_rollouts + r) % len(cells)]
        ep, res = rollout(clone, master, n_agents=N, wind=wind, seed=run.seed * 100_003 + 7_000 + k * 101 + r,
                          beta=beta, T_max=P.rollout_t_max, f_dec=P.f_dec,
                          text=INSTRUCTIONS[rng.randrange(len(INSTRUCTIONS))], stage_a=P.stage_a,
                          backend=run.backend, angle_jitter_deg=P.angle_jitter[r % len(P.angle_jitter)],
                          v_h=P.v_h)
        stats.append({"n_agents": N, "wind": wind, "success": bool(res.success), "d_min": float(res.d_min),
                      "collisions": int(res.collisions), "fallbacks": int(res.fallback_events),
                      "interventions": int(res.interventions), "ticks": int(res.ticks),
                      "stage_a": res.stage_a, "decide_ms": res.timing})
        if ep is not None:
            eps.append(ep)
    return eps, stats


def stage5_dagger(run: Run, data: T1Data) -> dict:
    """Dataset aggregation with privileged relabelling (Section 4.8 (v)).

    Each iteration rolls the team out behind the complete runtime (latent bus,
    safety channel, executor with Stage B and the fallback, Stage-A guidance in
    the native kernel), mixing in expert chunks with probability ``beta_k``; the
    expert relabels every visited state; the relabelled episodes are appended as
    a shard, encoded once, and the Stage-4 objective is optimized on the
    aggregate. The barrier shapes the visited states and never enters the loss.
    """
    P, dev, g = run.P, run.device, run.g
    ck, cfg, clone = _load_stage(run, "stage4")
    master = _load_master(run, ck, cfg)
    frozen = _policy_frozen_set(clone, master)
    frozen_before = fingerprint(*frozen)
    tr = PolicyTrainer(clone, master, _Args(P.s5_lr, P.weight_decay, P.grad_clip, P.lambda_h, P.plan_dropout), dev, g,
                       precision=run.prec)
    spec = run.spec
    rng = random.Random(run.seed + 5)
    log: List[dict] = []
    k0 = 0
    last = run.ckpt("stage5_last")
    if run.resume and last.exists():
        st = load_checkpoint(str(last), dev)
        clone.load_state_dict(st["clone"])
        tr.opt.load_state_dict(st["opt"])
        tr.history, log, k0 = st["history"], st["log"], st["iter"]
        for name in sorted(n for n in spec.list_shards(str(run.data_dir)) if n.startswith("dagger_")):
            if name not in data.shard_names and int(name.split("_")[1]) < k0:
                rb, ab = data.n_rows, data.n_agents
                fresh = spec.data_cls.from_directory(str(run.data_dir), names=[name])
                data.add_episodes(fresh.to_episodes(), name)
                extend_latent_cache(run, data, clone, rb, ab)
        run.log.say("stage5", f"resuming at iteration {k0}")
    t0 = time.time()
    for k in range(k0, P.s5_iters):
        beta = P.beta0 * P.beta_decay ** k
        freeze(clone, master)
        eps, stats = spec.rollouts(run, clone, master, k, beta, rng)
        rows_before, agents_before = data.n_rows, data.n_agents
        if eps:
            name = f"dagger_{k:02d}"
            spec.write_shard(str(run.data_dir), name, eps, meta={"iteration": k, "beta": beta, "rollouts": stats})
            data.add_episodes(eps, name)
            extend_latent_cache(run, data, clone, rows_before, agents_before)
        tr.enable()
        assert_frozen(*frozen, what="everything upstream of the policy")
        # the same fixed batches of the aggregate, with the same noise, before and after the updates
        probe_gen = torch.Generator().manual_seed(run.seed + 900 + k)
        probe = [data.team_batch(*data.sample_teams(P.s4_teams, generator=probe_gen), cfg) for _ in range(4)]
        loss_before = tr.evaluate(probe, seed=run.seed + k)
        n_hist = len(tr.history)
        for step in range(P.s5_steps):
            e, t = data.sample_teams(P.s4_teams, generator=g)
            tr.step(data.team_batch(e, t, cfg))
        loss_after = tr.evaluate(probe, seed=run.seed + k)
        it = tr.history[n_hist:]
        sa = [s_["stage_a"] for s_ in stats if s_.get("stage_a")]
        rec = {"iter": k, "beta": beta, "episodes": data.n_episodes, "rows": data.n_rows,
               "success": sum(s["success"] for s in stats), "rollouts": len(stats),
               "collisions": sum(s["collisions"] for s in stats), "d_min": min(s["d_min"] for s in stats),
               "fallbacks": sum(s["fallbacks"] for s in stats),
               "stage_b_interventions": sum(s["interventions"] for s in stats),
               "stage_a_backend": sa[0]["backend"] if sa else None,
               "stage_a_unguided": sum(s_["unguided"] for s_ in sa),
               "stage_a_native_fallbacks": sum(s_["native_fallbacks"] for s_ in sa),
               "loss": sum(h["loss"] for h in it) / max(1, len(it)), "loss_before": loss_before,
               "loss_after": loss_after, "detail": stats}
        log.append(rec)
        run.log.write("stage5", **rec)
        run.log.say("stage5", f"iter {k} beta {beta:.3f}: success {rec['success']}/{rec['rollouts']}, collisions "
                              f"{rec['collisions']}, d_min {rec['d_min']:.2f} m, fallbacks {rec['fallbacks']}; "
                              f"aggregate {rec['episodes']} episodes; loss on the aggregate {loss_before:.4f} -> "
                              f"{loss_after:.4f}")
        save_checkpoint(str(last), clone=clone.state_dict(), opt=tr.opt.state_dict(), history=tr.history, log=log,
                        iter=k + 1)
    if fingerprint(*frozen) != frozen_before:
        raise RuntimeError("Stage 5 modified frozen modules")
    freeze(clone)
    ck.update(stage=5, clone=clone.state_dict(), dagger_log=log, history5=tr.history)
    save_checkpoint(str(run.ckpt("stage5")), **ck)
    # the aggregate grows between iterations, so the trend is taken within iterations on fixed batches
    first = sum(r["loss_before"] for r in log) / max(1, len(log))
    final = sum(r["loss_after"] for r in log) / max(1, len(log))
    return run.finish("stage5", iterations=P.s5_iters, rollouts_per_iteration=P.s5_rollouts,
                      steps_per_iteration=P.s5_steps, stage_a=P.stage_a,
                      success_by_iteration=[f"{r['success']}/{r['rollouts']}" for r in log],
                      collisions=sum(r["collisions"] for r in log),
                      loss={"first": first, "last": final, "decreased": bool(final < first),
                            "per_iteration": [[r["loss_before"], r["loss_after"]] for r in log]},
                      aggregate_episodes=data.n_episodes, wall_s=round(time.time() - t0, 1))


# ---------------------------------------------------------------------------
# checkpoint bundle
# ---------------------------------------------------------------------------
def _git_commit() -> Optional[str]:
    try:
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def write_bundle(run: Run, stage: str = "stage5") -> dict:
    """Assemble ``<out>/bundle.pt``: everything ``run_sitl_demo.py --checkpoint`` needs, and nothing else."""
    ck = load_checkpoint(str(run.ckpt(stage)), torch.device("cpu"))
    cfg = CloneConfig(**ck["config"])
    clone = build_clone(cfg, ck["clone"])
    budget = check_budget(clone, run.task, run.P.tiny)
    calib = {"gamma_star": float(clone.gamma_star), "mu_z": clone.mu_z.clone(), "mu_s": clone.mu_s.clone(),
             "sd_s": clone.sd_s.clone()}
    if abs(calib["gamma_star"] - float(ck["calib"]["gamma_star"])) > 1e-6 * max(1.0, calib["gamma_star"]):
        raise RuntimeError("gamma_bar* changed after Stage 1")
    bundle = {"format": BUNDLE_FORMAT, "version": BUNDLE_VERSION, "task": run.task, "stage": int(ck["stage"]),
              "config": ck["config"], "clone": ck["clone"], "master": ck["master"],
              "master_config": ck["master_config"], "calib": calib, "budget": budget,
              "bus_metrics": ck.get("bus_metrics"), "profile": asdict(run.P), "summary": run.summary,
              "provenance": {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": _git_commit(),
                             "torch": torch.__version__, "python": platform.python_version(),
                             "device": str(run.device), "precision": run.prec.describe(), "seed": run.seed}}
    path = run.out / "bundle.pt"
    save_checkpoint(str(path), **bundle)
    run.log.say("bundle", f"wrote {path} ({path.stat().st_size / 2 ** 20:.1f} MB, stage {bundle['stage']}, "
                          f"Table 3 total {budget['table3_total']:,})")
    return run.finish("bundle", path=str(path), megabytes=round(path.stat().st_size / 2 ** 20, 1),
                      table3_total=budget["table3_total"], gamma_star=calib["gamma_star"])


def load_bundle(path: str, device: Optional[torch.device] = None):
    """Load a checkpoint bundle (or a Stage 3-5 checkpoint of the reference scripts).

    Returns ``(clone, master, meta)`` in eval mode on ``device``. The clone
    carries ``gamma_bar*`` and the standardization statistics; for the full
    configuration the Table 3 parameter count is verified.
    """
    dev = torch.device("cpu") if device is None else torch.device(device)
    ck = load_checkpoint(path, dev)
    for key in ("config", "clone", "master", "master_config"):
        if key not in ck:
            raise ValueError(f"{path}: not a CMA-VPA bundle or Stage 3-5 checkpoint (missing {key!r})")
    if ck.get("format", BUNDLE_FORMAT) != BUNDLE_FORMAT or int(ck.get("version", BUNDLE_VERSION)) > BUNDLE_VERSION:
        raise ValueError(f"{path}: unsupported bundle format {ck.get('format')!r} version {ck.get('version')}")
    cfg = CloneConfig(**ck["config"])
    clone = build_clone(cfg, ck["clone"], dev).eval()
    master = build_master(cfg, ck["master"], MasterConfig(**ck["master_config"]), device=dev).eval()
    tiny = cfg.latent_dim != CloneConfig().latent_dim or cfg.vit_width != CloneConfig().vit_width
    task = ck.get("task") or ("t2" if cfg.action_dim == 7 else "t1")
    budget = check_budget(clone, task, tiny)
    if not float(clone.gamma_star) > 0:
        raise ValueError(f"{path}: gamma_bar* is not set")
    meta = {"stage": ck.get("stage"), "task": task, "config": cfg, "budget": budget, "tiny": tiny,
            "calib": {"gamma_star": float(clone.gamma_star)}, "profile": ck.get("profile"),
            "provenance": ck.get("provenance"), "summary": ck.get("summary"), "path": path}
    return clone, master, meta


# ---------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------
@dataclass
class TaskSpec:
    """What differs between tasks; the stages themselves are shared."""

    name: str
    title: str
    profile_cls: type
    profiles: Dict[str, Profile]
    data_cls: type
    list_shards: Callable[[str], List[str]]
    write_shard: Callable
    proprio_floor: Sequence[float]
    clone_config: Callable[[bool], CloneConfig]
    collect: Callable[["Run", int], dict]
    rollouts: Callable
    skip_fields: Tuple[str, ...] = ()        # profile fields this task does not use (hidden from the CLI)
    entry: str = "run_t1_training.py"
    eval_command: str = "python run_sitl_demo.py --checkpoint {bundle} --eval-suite t1"


def _t1_spec() -> TaskSpec:
    return TaskSpec(name="t1", title="Task T1 (multi-UAV antipodal crossing)", profile_cls=Profile,
                    profiles=PROFILES, data_cls=T1Data, list_shards=list_shards, write_shard=write_shard,
                    proprio_floor=PROPRIO_STD_FLOOR, clone_config=lambda tiny: CloneConfig.tiny() if tiny else CloneConfig(),
                    collect=collect_expert, rollouts=t1_rollouts)


def _t2_spec() -> TaskSpec:
    from .t2_data import T2Data, list_t2_shards, write_t2_shard
    from .t2_task import (T1_ONLY_FIELDS, T2_PROFILES, T2_PROPRIO_STD_FLOOR, T2Profile, collect_expert_t2,
                          t2_clone_config, t2_rollouts)
    return TaskSpec(name="t2", title="Task T2 (collaborative dual-arm assembly)", profile_cls=T2Profile,
                    profiles=T2_PROFILES, data_cls=T2Data, list_shards=list_t2_shards, write_shard=write_t2_shard,
                    proprio_floor=T2_PROPRIO_STD_FLOOR, clone_config=t2_clone_config, collect=collect_expert_t2,
                    rollouts=t2_rollouts, skip_fields=T1_ONLY_FIELDS, entry="run_t2_training.py",
                    eval_command="python run_sitl_demo.py --task t2 --checkpoint {bundle} --eval-suite t2")


TASKS: Dict[str, Callable[[], TaskSpec]] = {"t1": _t1_spec, "t2": _t2_spec}
_SPECS: Dict[str, TaskSpec] = {}


def task_spec(name: str) -> TaskSpec:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; choose from {sorted(TASKS)}")
    if name not in _SPECS:
        _SPECS[name] = TASKS[name]()
    return _SPECS[name]


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run_pipeline(P: Profile, out: str, *, data_dir: Optional[str] = None, device: str = "auto", seed: int = 0,
                 resume: bool = False, workers: int = 1, stages: Optional[Sequence[str]] = None,
                 backend: Optional[str] = None, echo: bool = True, deterministic: bool = False,
                 task: str = "t1") -> Dict[str, dict]:
    """Collection, Stages 1-5 and the bundle, in order, with stage-level checkpoints; returns the summary.

    Every stage is seeded from ``(seed, stage)``. Multi-threaded and CUDA
    kernels may still sum in a different order from run to run, which changes
    the last bits of a gradient; ``deterministic`` selects PyTorch's
    deterministic algorithms (``warn_only``), with which two runs on the same
    machine give identical checkpoints (checked on CPU).
    """
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")       # required by cuBLAS, read at first use
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    dev = pick_device(device)
    prec = Precision(dev, P.amp, P.tf32)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    log = MetricLog(out_p / "metrics.jsonl", echo=echo)
    run = Run(P=P, out=out_p, data_dir=Path(data_dir) if data_dir else out_p / "data", device=dev, prec=prec,
              log=log, seed=seed, resume=resume, workers=workers, backend=backend, task=task)
    spec = run.spec
    summary_path = out_p / "summary.json"
    if resume and summary_path.exists():
        run.summary = json.loads(summary_path.read_text())
    todo = list(STAGES if not stages else stages)
    for s in todo:
        if s not in STAGES:
            raise ValueError(f"unknown stage {s!r}; choose from {STAGES}")
    nq = native_qp.status()
    config = {"task": task, "profile": asdict(P), "out": str(out_p), "data_dir": str(run.data_dir), "seed": seed,
              "precision": prec.describe(), "deterministic": bool(deterministic), "stages": todo,
              "torch": torch.__version__,
              "cuda": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
              "native_stage_a": {"available": nq.available, "reason": nq.reason}, "git_commit": _git_commit()}
    (out_p / "config.json").write_text(json.dumps(config, indent=1, default=_jsonable))
    log.say("run", f"task {task}, profile {P.name}, device {dev}, autocast {prec.amp}, TF32 {prec.tf32}, native Stage A "
                   f"{'on' if nq.available else 'off (' + nq.reason + ')'}; output {out_p}")
    cfg = run.clone_config()
    t0 = time.time()

    def done(name: str) -> bool:
        return resume and run.ckpt(name).exists()

    if "collect" in todo:
        run.reseed("collect")
        spec.collect(run, cfg.horizon)
    data = spec.data_cls.from_directory(str(run.data_dir), dev, cfg.text_dim, names=["expert"])
    if hasattr(data, "render_chunk"):
        data.render_chunk = int(getattr(P, "render_chunk", data.render_chunk))
    log.say("data", f"{data.n_episodes} episodes, {data.n_rows:,} agent-decisions, {data.nbytes / 2 ** 20:.1f} MB "
                    f"resident on {dev}")
    if "stage1" in todo and not done("stage1"):
        run.reseed("stage1")
        stage1_representation(run, data)
    need_cache = any(s in todo for s in ("cache", "stage2", "stage3", "stage4", "stage5"))
    if need_cache:
        run.reseed("cache")
        ck1, _, clone1 = _load_stage(run, "stage1")
        build_latent_cache(run, data, clone1, ck1.get("ema_encoder"))
        del ck1, clone1
    if "stage2" in todo and not done("stage2"):
        run.reseed("stage2")
        stage2_bus(run, data)
    if "stage3" in todo and not done("stage3"):
        run.reseed("stage3")
        stage3_master(run, data)
    data.z_target = None
    if "stage4" in todo and not done("stage4"):
        run.reseed("stage4")
        stage4_policy(run, data)
    if "stage5" in todo and not done("stage5"):
        run.reseed("stage5")
        stage5_dagger(run, data)
    if "bundle" in todo:
        last = next((s for s in ("stage5", "stage4", "stage3") if run.ckpt(s).exists()), None)
        if last is None:
            raise RuntimeError("no Stage 3-5 checkpoint to bundle")
        write_bundle(run, last)
    run.summary["total"] = {"wall_s": round(time.time() - t0, 1)}
    summary_path.write_text(json.dumps(run.summary, indent=1, default=_jsonable))
    log.close()
    return run.summary


def _field_type(f):
    for t in (bool, int, float, str):
        if isinstance(f.default, t):
            return t
    return None


def build_parser(task: str = "t1") -> argparse.ArgumentParser:
    spec = task_spec(task)
    ap = argparse.ArgumentParser(
        description=f"CMA-VPA {spec.title}: expert collection and Stages 1-5 (Section 4.8) with checkpoints and "
                    f"JSON metrics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--profile", choices=sorted(spec.profiles), default="smoke",
                    help="smoke: tiny networks, minutes on a CPU; ncp-l4: full networks for one NVIDIA L4")
    ap.add_argument("--out", default=f"runs/{task}", help="run directory (checkpoints, metrics, bundle)")
    ap.add_argument("--data-dir", default=None,
                    help=f"shard directory (default <out>/data; e.g. /dev/shm/cma_vpa_{task})")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="skip finished stages and continue unfinished ones")
    ap.add_argument("--stages", nargs="+", default=None, choices=STAGES, help="run only these stages")
    ap.add_argument("--collect-workers", type=int, default=0,
                    help="processes for expert collection (0: min(8, CPU count))")
    ap.add_argument("--stage-a-backend", default=None, choices=["auto", "native", "torch"],
                    help="projection backend of Stage A in the DAgger rollouts")
    ap.add_argument("--deterministic", action="store_true",
                    help="PyTorch deterministic algorithms: identical checkpoints for the same seed on one machine")
    ap.add_argument("--quiet", action="store_true")
    grp = ap.add_argument_group("profile overrides (default: the value of the chosen profile)")
    for f in fields(spec.profile_cls):
        t = _field_type(f)
        if f.name in ("name",) or f.name in spec.skip_fields or t is None:
            continue
        flag = "--" + f.name.replace("_", "-")
        if t is bool:
            grp.add_argument(flag, default=None, action=argparse.BooleanOptionalAction)
        else:
            grp.add_argument(flag, type=t, default=None)
    if task == "t1":
        grp.add_argument("--agents", type=int, nargs="+", default=None, help="team sizes of the collection grid")
        grp.add_argument("--winds", nargs="+", default=None, choices=["W0", "W1", "W2"])
    else:
        grp.add_argument("--orders", nargs="+", default=None, choices=["red_first", "blue_first"],
                         help="instructed assembly orders of the collection grid")
        grp.add_argument("--occlusions", nargs="+", default=None, choices=["none", "moderate", "severe"],
                         help="occlusion levels of the collection grid")
    return ap


def profile_from_args(a: argparse.Namespace, task: str = "t1") -> Profile:
    spec = task_spec(task)
    P = spec.profiles[a.profile]
    over = {}
    for f in fields(spec.profile_cls):
        v = getattr(a, f.name, None)
        if f.name != "name" and v is not None:
            over[f.name] = tuple(v) if isinstance(v, list) else v
    if "agents" in over or "winds" in over:
        over["cells"] = None                      # an explicit grid replaces the smoke cell list
    if "orders" in over or "occlusions" in over:
        over["t2_cells"] = None
    return replace(P, **over)


def main(argv: Optional[Sequence[str]] = None, task: str = "t1") -> Dict[str, dict]:
    a = build_parser(task).parse_args(argv)
    P = profile_from_args(a, task)
    workers = a.collect_workers or min(8, os.cpu_count() or 1)
    summary = run_pipeline(P, a.out, data_dir=a.data_dir, device=a.device, seed=a.seed, resume=a.resume,
                           workers=workers, stages=a.stages, backend=a.stage_a_backend, echo=not a.quiet,
                           deterministic=a.deterministic, task=task)
    if not a.quiet:
        print("\nstage     loss first -> last   fell")
        for s in ("stage1", "stage2", "stage3", "stage4", "stage5"):
            tr_ = summary.get(s, {}).get("loss")
            if tr_ and tr_.get("first") is not None:
                print(f"{s:8s}  {tr_['first']:10.4f} -> {tr_['last']:10.4f}   {'yes' if tr_['decreased'] else 'NO'}")
        if "bundle" in summary:
            print(f"\nbundle: {summary['bundle']['path']}\nevaluate: "
                  + task_spec(task).eval_command.format(bundle=summary["bundle"]["path"]))
    return summary


if __name__ == "__main__":
    main()
