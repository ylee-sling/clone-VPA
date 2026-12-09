# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Task T2 (collaborative dual-arm assembly) in the end-to-end pipeline of :mod:`cma_vpa.training.pipeline`.

The pipeline (``run_t2_training.py``) is the one of Task T1 - the same stage
functions, precision policy, latent cache, checkpoints and invariants - with
the task-specific pieces here:

* **Profiles** (:class:`T2Profile`): the expert grid is instructed order x
  occlusion level, ``{red_first, blue_first} x {none, moderate, severe}``, balanced.
  The instruction alone decides which arm inserts first, so the global mode
  (the order) is a function of ``c_text`` and the local modes (leader / follower)
  of the order and the arm: the task requires context-dependent joint mode
  selection.
* **Expert collection** (:func:`collect_one_t2`): one privileged-expert episode
  per job behind the real message path and the arm executor, in a worker
  process that returns only NumPy arrays (as for T1).
* **DAgger rollouts** (:func:`rollout_t2`): one batched run of several envs (one
  team of two arms each) per iteration, behind the full runtime - trained
  master on quantized uplinks, clones with twist-space Stage A
  (:mod:`cma_vpa.safety.arm_stage_a`), the arm executor's Stage B and braking
  fallback - with expert mixing ``beta`` and privileged relabelling of every
  visited state (roles from the master's downlink tokens).
* **Parameter budget**: the clone is :meth:`CloneConfig.arm`; its per-module
  counts must equal the closed form of :func:`cma_vpa.models.analytic_budget`
  and total 19,071,949 (Table 3 with 8 input channels and ``d_a = 7``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..envs import (AssemblyConfig, AssemblyModeMaster, AssemblyRunner, DualArmAssemblyEnv, ExpertAssemblyPolicy,
                    LearnedAssemblyMaster, LearnedAssemblyPolicy, T2_PROPRIO_STD_FLOOR, order_label, role_labels)
from ..models import CloneConfig
from .pipeline import Profile
from .t2_data import T2Episode, episodes_from_assembly_records

__all__ = ["T2Profile", "T2_PROFILES", "T2_ORDERS", "t2_clone_config", "t2_cells", "collect_grid_t2",
           "collect_one_t2", "t2_episode_to_numpy", "t2_episode_from_numpy", "rollout_t2", "T2_PROPRIO_STD_FLOOR"]

T2_ORDERS = ("red_first", "blue_first")


def t2_clone_config(tiny: bool = False) -> CloneConfig:
    """:meth:`CloneConfig.arm`, or its tiny counterpart (same structure, small widths) for smoke runs."""
    if tiny:
        return CloneConfig.tiny(in_channels=8, action_dim=7, attenuate_channels=6, sigma_slot=11,
                                goal_length_scale=0.5)
    return CloneConfig.arm()


@dataclass
class T2Profile(Profile):
    """Hyper-parameters of a T2 run; the defaults are the ``ncp-l4`` preset.

    The T1 grid fields (``agents``, ``winds``, ``cells``, ``angle_jitter``, ``v_h``) are unused.
    """

    episodes_per_cell: int = 24             # 2 orders x 3 occlusions x 24 = 144 expert episodes
    t_max: float = 40.0                     # the T2 episode limit (4000 control steps)
    s1_steps: int = 12_000                  # each step renders 1024 arm-frames of 8 channels
    s3_teams: int = 512                     # teams of two arms
    s4_teams: int = 256
    s5_iters: int = 4
    s5_rollouts: int = 12                   # envs per iteration, batched in one runner (two per cell)
    s5_steps: int = 2_000
    rollout_t_max: float = 40.0
    orders: Tuple[str, ...] = T2_ORDERS
    occlusions: Tuple[str, ...] = ("none", "moderate", "severe")
    t2_cells: Optional[Tuple[Tuple[str, str], ...]] = None     # explicit (instruction, occlusion) list
    render_chunk: int = 128                                     # rows rendered per batch on the device


T2_PROFILES: Dict[str, "T2Profile"] = {
    "ncp-l4": T2Profile(),
    "smoke": T2Profile(
        name="smoke", tiny=True,
        t2_cells=(("red_first", "none"), ("blue_first", "moderate"), ("red_first", "severe"), ("blue_first", "none")),
        episodes_per_cell=1, t_max=20.0,
        s1_steps=120, s1_batch=64, s1_warmup=10, stats_rows=512, cache_batch=256, render_chunk=64,
        s2_steps=120, s2_batch=256, s2_init_rows=2048, kmeans_iters=4, restart_every=50,
        s3_steps=120, s3_teams=16,
        s4_steps=200, s4_teams=16,
        s5_iters=1, s5_rollouts=2, s5_steps=40, rollout_t_max=3.0,
        allow_small_batch=True, log_every=25, ckpt_every=10_000),
}

#: fields of :class:`~cma_vpa.training.pipeline.Profile` that only the T1 grid uses
T1_ONLY_FIELDS = ("agents", "winds", "cells", "angle_jitter", "v_h")


def t2_cells(P) -> List[Tuple[str, str]]:
    return list(P.t2_cells) if P.t2_cells else [(o, c) for o in P.orders for c in P.occlusions]


# ---------------------------------------------------------------------------
# expert collection
# ---------------------------------------------------------------------------
def collect_grid_t2(P, seed: int = 0) -> List[dict]:
    """Balanced job list: every (instruction, occlusion) cell the same number of times."""
    cells = t2_cells(P)
    jobs = []
    for rep in range(P.episodes_per_cell):
        for c, (instr, occ) in enumerate(cells):
            k = rep * len(cells) + c
            jobs.append({"task": "t2", "instruction": instr, "occlusion": occ, "seed": seed * 100_003 + k})
    return jobs


def t2_episode_to_numpy(ep: T2Episode) -> dict:
    return {f.name: (getattr(ep, f.name).detach().cpu().numpy() if torch.is_tensor(getattr(ep, f.name))
                     else getattr(ep, f.name)) for f in fields(T2Episode)}


def t2_episode_from_numpy(d: dict) -> T2Episode:
    return T2Episode(**{k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in d.items()})


def collect_one_t2(job: dict) -> dict:
    """One privileged-expert T2 episode behind the message path and the arm executor (worker process).

    Returns NumPy arrays and Python scalars only (see
    :func:`cma_vpa.training.pipeline._collect_one`); the global RNG is seeded
    from the job, so an episode does not depend on the worker that runs it.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(job["seed"])
            env = DualArmAssemblyEnv(AssemblyConfig(num_envs=1, instruction=job["instruction"],
                                                    occlusion=job["occlusion"], seed=job["seed"]))
            g = torch.Generator().manual_seed(job["seed"] * 7919 + 13)
            master = AssemblyModeMaster(env, g)
            pol = ExpertAssemblyPolicy(env, H=job["H"], mode_source="master", generator=g)
            runner = AssemblyRunner(env, pol, master, f_dec=job["f_dec"], record=True, generator=g)
            res = runner.run(max_steps=int(round(job["t_max"] / env.T_c)))
            eps = episodes_from_assembly_records(res.records, env, job["f_dec"], master.u_g, role_labels(master.u_g))
    finally:
        torch.set_num_threads(threads)
    ep = eps[0] if eps else None
    label = int(order_label(env.first_placed)[0]) if int(env.first_placed[0]) >= 0 else None
    meta = {k: job[k] for k in ("instruction", "occlusion", "seed")}
    meta.update(n_agents=2, u_g=int(master.u_g[0]), success=bool(res.success[0]),
                assembly_time=float(res.assembly_time[0]), collision=bool(res.collision[0]),
                min_clearance=float(res.min_clearance[0]), fallbacks=int(res.fallback_events),
                decisions=0 if ep is None else int(ep.T), label_u_g=label)
    return {"episode": None if ep is None else t2_episode_to_numpy(ep), "meta": meta}


# ---------------------------------------------------------------------------
# DAgger rollouts
# ---------------------------------------------------------------------------
@torch.no_grad()
def rollout_t2(clone, master, *, cells: Sequence[Tuple[str, str]], seed: int, beta: float, t_max: float,
               f_dec: float = 30.0, stage_a: bool = True, backend: Optional[str] = None,
               latency: float = 0.015) -> Tuple[List[T2Episode], List[dict]]:
    """One batched closed-loop run of ``len(cells)`` envs with expert mixing ``beta``; relabelled episodes and stats.

    Every env is one team (two arms) with its own instruction and occlusion
    level. The trained master runs on the quantized uplinks, the clones decide
    with Stage A (``stage_a``) on ``backend``, the arm executor applies Stage B
    and the braking fallback; at every decision each arm executes the expert
    chunk with probability ``beta``. The expert, which follows the roles of the
    master's downlink tokens, relabels every visited state. The barrier shapes
    the visited states and never enters a loss.
    """
    cfg = clone.cfg
    E = len(cells)
    env = DualArmAssemblyEnv(AssemblyConfig(num_envs=E, seed=seed, image_size=cfg.image_size))
    env.reset(seed=seed, options={"instructions": [c[0] for c in cells], "occlusions": [c[1] for c in cells]})
    g = torch.Generator().manual_seed(seed)
    pol = LearnedAssemblyPolicy(env, clone, g, stage_a=stage_a, backend=backend)
    lm = LearnedAssemblyMaster(master, clone.rvq, clone.c_tilde, clone.tracker.active(clone.milestones), E,
                               generator=g)
    expert = ExpertAssemblyPolicy(env, H=cfg.horizon, mode_source="master")
    runner = AssemblyRunner(env, pol, lm, f_dec=f_dec, latency=latency, record=True, generator=g, expert_mix=beta,
                            expert_policy=expert)
    t0 = time.perf_counter()
    res = runner.run(max_steps=int(round(t_max / env.T_c)))
    wall = time.perf_counter() - t0
    u_g = lm.u_g.detach().cpu().long() if lm.u_g is not None else env.order.clamp(min=0)
    eps = episodes_from_assembly_records(res.records, env, f_dec, u_g, expert.expert.roles.clone())
    timing = {k: (sum(v) / len(v) if v else 0.0) for k, v in pol.timing.items()}
    stats = []
    for e, (instr, occ) in enumerate(cells):
        stats.append({"cell": f"{instr}/{occ}", "n_agents": 2, "success": bool(res.success[e]),
                      "collisions": int(bool(res.collision[e])), "d_min": float(res.min_clearance[e]),
                      "assembly_time": float(res.assembly_time[e]),
                      "fallbacks": int(res.fallbacks_by_env[e]), "interventions": int(res.active_by_env[e]),
                      "infeasible_ticks": int(res.infeasible_by_env[e]), "ticks": int(res.ticks), "u_g": int(u_g[e]),
                      "stage_a": dict(pol.stage_a_stats) if e == 0 else None, "decide_ms": timing if e == 0 else None,
                      "wall_s": round(wall, 1) if e == 0 else None})
    return eps, stats


# ---------------------------------------------------------------------------
# pipeline hooks (TaskSpec of cma_vpa.training.pipeline)
# ---------------------------------------------------------------------------
def collect_expert_t2(run, H: int) -> dict:
    """Roll out the balanced (instruction x occlusion) grid and write the ``expert`` T2 shard."""
    from .pipeline import run_collection_jobs
    from .t2_data import list_t2_shards, write_t2_shard

    P = run.P
    if run.resume and "expert" in list_t2_shards(str(run.data_dir)):
        run.log.say("collect", f"reusing the expert shard in {run.data_dir}")
        return run.finish("collect", reused=True)
    jobs = collect_grid_t2(P, run.seed)
    for j in jobs:
        j.update(H=H, t_max=P.t_max, f_dec=P.f_dec)
    t0 = time.time()
    results = run_collection_jobs(run, jobs, fn=collect_one_t2)
    eps = [t2_episode_from_numpy(r["episode"]) for r in results if r["episode"] is not None]
    metas = [r["meta"] for r in results]
    if not eps:
        raise RuntimeError("expert collection produced no episode")
    write_t2_shard(str(run.data_dir), "expert", eps, meta={"jobs": metas, "profile": P.name})
    ok = [m for m in metas if m["label_u_g"] is not None]
    cells = t2_cells(P)
    info = {"episodes": len(eps), "rows": int(sum(2 * e.T for e in eps)), "wall_s": round(time.time() - t0, 1),
            "workers": min(run.workers, len(jobs)),
            "expert_success_rate": sum(m["success"] for m in metas) / len(metas),
            "expert_collisions": sum(m["collision"] for m in metas),
            "order_label_agreement": sum(m["label_u_g"] == m["u_g"] for m in ok) / max(1, len(ok)),
            "episodes_per_order": {o: sum(m["instruction"] == o for m in metas) for o in sorted({c[0] for c in cells})},
            "episodes_per_occlusion": {c: sum(m["occlusion"] == c for m in metas) for c in sorted({c[1] for c in cells})},
            "mean_assembly_time_s": float(np.nanmean([m["assembly_time"] for m in metas])) if ok else None}
    run.log.say("collect", f"{info['episodes']} expert episodes, {info['rows']:,} arm-decisions, orders "
                           f"{info['episodes_per_order']}, occlusions {info['episodes_per_occlusion']}, expert success "
                           f"{info['expert_success_rate']:.2f}, {info['wall_s']} s")
    return run.finish("collect", **info)


def t2_rollouts(run, clone, master, k: int, beta: float, rng) -> Tuple[List[T2Episode], List[dict]]:
    """DAgger iteration ``k``: one batched run of ``s5_rollouts`` envs over the grid cells (cycled)."""
    P = run.P
    cells = t2_cells(P)
    R = P.s5_rollouts
    batch = [cells[(k * R + r) % len(cells)] for r in range(R)]
    return rollout_t2(clone, master, cells=batch, seed=run.seed * 100_003 + 7_000 + k * 101, beta=beta,
                      t_max=P.rollout_t_max, f_dec=P.f_dec, stage_a=P.stage_a, backend=run.backend)
