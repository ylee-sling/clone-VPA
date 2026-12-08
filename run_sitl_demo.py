#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Software-in-the-loop demo of CMA-VPA on Task T1 (antipodal crossing) and Task T2 (dual-arm assembly).

Three asynchronous loops run as ``asyncio`` coroutines on a virtual clock
(discrete-event time, so the result does not depend on the speed of the host):

* **master**   at ``f_M``  (default 2 Hz):  uplinks -> MASTERCYCLE -> 36-byte downlinks
  (delivered after the link latency);
* **clone**    at ``f_dec`` (default 30 Hz): DECIDE -> chunk, visible to the executor after
  the inference latency and stamped with its decision time;
* **executor** at ``f_c``  (100 Hz):        safety broadcasts in -> TICK (Stage B, fallback,
  radius admission) -> plant step under zero-order hold -> 22-byte safety broadcasts out.

All messages pass through the bit-exact codecs of Table 1 (CRC-16 checked).
The default chunk source is the privileged expert driven by the **master's mode
token**, which demonstrates the joint-mode mechanism of Proposition 7 at team
scale; ``--mode independent`` lets every vehicle pick its passing side on its
own.

Trained networks. ``--checkpoint <bundle>`` (the ``bundle.pt`` written by
``run_t1_training.py``, or a Stage 3-5 checkpoint) replaces the privileged
expert by the trained master and clones behind the same 36 / 35 / 22-byte packet
bus and the same CBF-DeGG-Flow safety layer. Stage-A guidance is on by default
for trained clones (baseline V1; ``--no-stage-a`` gives V0, ``nu_k = 0``), and
``--mode independent`` gives every clone its own sampled mode token and the null
plan. ``--eval-suite t1`` runs the three variants

    V1   trained master + clones, K = 2, Stage A, sampled joint mode
    V0   the same without Stage-A guidance (nu_k = 0, Stage B only)        -> hypothesis S1
    IND  trained clones, independent per-agent modes, null plan            -> Proposition 7, S3

on T1 (N = 8, wind W1) and on the two-vehicle diagnostic with exactly antipodal
starts, and writes ``eval_t1.json`` and ``eval_t1.md`` (SR, CR, d_min, makespan,
decision time split into network and Stage-A QP, Stage-B intervention, fallback rate).

For Task T2 (``--task t2``) the same three loops run for two Franka Panda arms:
the master broadcasts the **role order** (leader / follower) as mode tokens, the
clones produce chunks of end-effector twists and gripper commands (``d_a = 7``),
and the arm executor applies twist-space Stage B to the sphere-pair shares,
with one 22-byte safety packet per collision sphere at 1 mm resolution.

Examples::

    python run_sitl_demo.py                       # T1: N_a = 8, wind W1, master joint mode
    python run_sitl_demo.py --mode independent    # independent sides (Prop. 7(b) at team scale)
    python run_sitl_demo.py --agents 16 --wind W2 --episodes 5
    python run_sitl_demo.py --checkpoint runs/t1/bundle.pt                      # trained master + clones (V1)
    python run_sitl_demo.py --checkpoint runs/t1/bundle.pt --no-stage-a         # V0
    python run_sitl_demo.py --checkpoint runs/t1/bundle.pt --eval-suite t1 --episodes 20
    python run_sitl_demo.py --task t2                              # T2: red part first
    python run_sitl_demo.py --task t2 --instruction any --occlusion severe --episodes 3
    python run_sitl_demo.py --task t2 --instruction any --mode independent   # roles chosen per arm
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import heapq
import itertools
import json
import math
import os
import statistics
import time
from typing import Callable, Dict, List, Optional

import torch

from cma_vpa.comm import DOWNLINK_SIZE, SAFETY_SIZE, UPLINK_SIZE
from cma_vpa.envs import (YAW_RATE_SCALE, AntipodalCrossing, CrossingConfig, CrossingRunner, ExpertChunkPolicy,
                          LearnedChunkPolicy, LearnedMaster, ModeMaster)
from cma_vpa.safety import Chunk, ExecutorConfig

PRIO_MASTER, PRIO_DELIVERY, PRIO_CLONE, PRIO_EXECUTOR = 0, 1, 2, 3


# ---------------------------------------------------------------------------
# virtual clock for asyncio coroutines
# ---------------------------------------------------------------------------
class VirtualClock:
    """Discrete-event clock: coroutines ``await sleep_until(t)``; callbacks run at their time."""

    def __init__(self):
        self.now = 0.0
        self._heap: list = []
        self._seq = itertools.count()
        self.stopped = False

    def sleep_until(self, t: float, prio: int) -> asyncio.Future:
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, (t, prio, next(self._seq), fut, None))
        return fut

    def call_at(self, t: float, prio: int, fn: Callable[[], None]) -> None:
        heapq.heappush(self._heap, (t, prio, next(self._seq), None, fn))

    async def drive(self, t_end: float) -> None:
        while self._heap and not self.stopped:
            t, _, _, fut, fn = heapq.heappop(self._heap)
            if t > t_end:
                break
            self.now = t
            if fn is not None:
                fn()
            else:
                fut.set_result(None)
                await asyncio.sleep(0)        # let the woken loop run until its next await
        self.stopped = True


# ---------------------------------------------------------------------------
# one episode
# ---------------------------------------------------------------------------
INSTRUCTION = "cross the conflict zone and reach the antipodal point"
_BUNDLES: Dict[tuple, tuple] = {}


def load_networks(path: str, device: str = "auto"):
    """Trained clone and master of a bundle, loaded once per (file, device)."""
    from cma_vpa.training.common import pick_device
    from cma_vpa.training.pipeline import load_bundle

    dev = pick_device(device)
    key = (os.path.abspath(path), str(dev))
    if key not in _BUNDLES:
        _BUNDLES[key] = load_bundle(path, dev)
    return _BUNDLES[key]


def build(args, seed: int):
    env_cfg = dict(n_agents=args.agents, wind=args.wind, v_h=args.v_h, T_max=args.t_max, seed=seed,
                   angle_jitter_deg=args.angle_jitter, z_jitter=args.z_jitter)
    g = torch.Generator().manual_seed(seed + 17)
    if args.policy == "expert":
        env = AntipodalCrossing(CrossingConfig(**env_cfg))
        policy = ExpertChunkPolicy(env, mode_source="fixed" if args.mode == "fixed" else
                                   ("master" if args.mode == "master" else "independent"), generator=g)
        master = ModeMaster(args.agents, g) if args.mode == "master" else None
        H = 32
    else:
        from cma_vpa.models import HashedTextEmbedder

        clone, mstr, _ = load_networks(args.checkpoint, args.device)
        ccfg = clone.cfg
        if ccfg.action_dim != 4:
            raise SystemExit("--task t1 needs a quadrotor checkpoint (d_a = 4)")
        clone.solver.K = args.K or ccfg.K
        dev = clone.mu_z.device
        env = AntipodalCrossing(CrossingConfig(**env_cfg, image_size=ccfg.image_size))
        c_text = HashedTextEmbedder(ccfg.text_dim)(INSTRUCTION).to(dev)
        clone.reset_mission(c_text, milestone_frames=env.milestone_frames(ccfg.image_size).to(dev))
        policy = LearnedChunkPolicy(env, clone, stage_a=args.stage_a, generator=g, backend=args.stage_a_backend,
                                    mode_source=args.mode)
        master = LearnedMaster(mstr, clone.rvq, clone.c_tilde, clone.tracker.active(clone.milestones),
                               generator=g) if args.mode == "master" else None
        H = ccfg.horizon
    runner = CrossingRunner(env, policy, master, f_master=args.f_master, f_dec=args.f_dec, latency=args.latency,
                            packet_loss=args.packet_loss, generator=g,
                            executor_cfg=ExecutorConfig(safety=env.safety, H=H, v_hold=0.25))
    return env, policy, master, runner


async def episode(args, seed: int) -> dict:
    env, policy, master, runner = build(args, seed)
    ex = runner.executor
    clock = VirtualClock()
    Tc = env.safety.T_c
    stats = {"interventions": 0, "braking_ticks": 0, "uplinks": 0, "downlinks": 0, "safety_packets": 0,
             "decisions": 0, "master_cycles": 0, "decide_ms": [], "master_ms": [], "agent_ticks": 0,
             "active_ticks": 0, "infeasible_ticks": 0, "max_uplink": 0, "max_downlink": 0}
    iv_all, iv_active = [], []          # Stage-B intervention ||u* - u^|| of non-braking agent-ticks
    shared = {"nbrs": runner._receive(0.0), "sigma_bar": torch.zeros(env.cfg.n_agents, dtype=torch.float64),
              "done_at": None}
    runner._send(0.0)

    def publish(stamp: float, A: torch.Tensor, H_val: torch.Tensor) -> None:
        ch = Chunk.from_normalized(A.to(torch.float64), env.chunk_map(), YAW_RATE_SCALE,
                                   torch.full((A.shape[0],), stamp, dtype=torch.float64), H_val)
        ex.publish_chunk(torch.ones(A.shape[0], dtype=torch.bool), ch, clock.now)

    async def master_loop():
        if master is None:
            return
        k = 0
        while not clock.stopped:
            await clock.sleep_until(k / args.f_master, PRIO_MASTER)
            t0 = time.perf_counter()
            ups = policy.uplinks(clock.now, ex.flags)
            msgs = master.cycle(ups, clock.now, runner.ids, [1] * len(runner.ids))
            stats["master_ms"].append((time.perf_counter() - t0) * 1e3)
            stats["uplinks"] += len(ups)
            stats["downlinks"] += len(msgs)
            stats["max_uplink"] = max([stats["max_uplink"], *map(len, ups)])
            stats["max_downlink"] = max([stats["max_downlink"], *map(len, msgs)])
            stats["master_cycles"] += 1
            t_rx = clock.now + args.link_latency
            clock.call_at(t_rx, PRIO_DELIVERY, lambda m=msgs, t=t_rx: policy.on_downlink(m, t))
            k += 1

    async def clone_loop():
        k = 0
        while not clock.stopped:
            await clock.sleep_until(k / args.f_dec, PRIO_CLONE)
            t0 = time.perf_counter()
            out = policy.decide(clock.now, shared["nbrs"])
            stats["decide_ms"].append((time.perf_counter() - t0) * 1e3)
            shared["sigma_bar"] = out["sigma_bar"].to(torch.float64)
            stamp = clock.now
            if k == 0:
                publish(stamp, out["A"], out["H_val"])        # the mission starts with a plan
            else:
                clock.call_at(stamp + args.latency, PRIO_DELIVERY,
                              lambda s=stamp, A=out["A"], h=out["H_val"]: publish(s, A, h))
            stats["decisions"] += 1
            k += 1

    async def executor_loop():
        n = 0
        while not clock.stopped:
            await clock.sleep_until(n * Tc, PRIO_EXECUTOR)
            s = n * Tc
            nbrs = runner._receive(s)
            shared["nbrs"] = nbrs
            cmd = ex.tick(s, env.sim.p, env.sim.v, nbrs, sigma_bar=shared["sigma_bar"])
            free = ~cmd.braking
            stats["interventions"] += int(((cmd.intervention > 1e-3) & free).sum())
            stats["braking_ticks"] += int(cmd.braking.sum())
            stats["agent_ticks"] += int(cmd.braking.numel())
            stats["infeasible_ticks"] += int((~cmd.stage_b_ok).sum())
            on = free & (cmd.n_active > 0)
            stats["active_ticks"] += int(on.sum())
            iv_all.append(cmd.intervention[free])
            if bool(on.any()):
                iv_active.append(cmd.intervention[on])
            env.sim.step(cmd.acceleration, cmd.position)
            env.update_metrics()
            runner._send(s + Tc)
            stats["safety_packets"] += env.cfg.n_agents
            if env.all_arrived:
                shared["done_at"] = shared["done_at"] if shared["done_at"] is not None else s
                if s - shared["done_at"] >= 0.5:
                    clock.stopped = True
            n += 1

    wall = time.perf_counter()
    tasks = [asyncio.create_task(c()) for c in (master_loop, clone_loop, executor_loop)]
    await asyncio.sleep(0)                    # every loop registers its first wake-up
    await clock.drive(args.t_max)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    causes = {}
    for e in ex.events:
        causes[e.cause] = causes.get(e.cause, 0) + 1
    out = {
        "seed": seed, "success": env.all_arrived and env.collisions == 0,
        "makespan": float(env.arrival.max()) if env.all_arrived else math.nan,
        "arrived": int((~torch.isnan(env.arrival)).sum()), "d_min": env.d_min, "collisions": env.collisions,
        "fallbacks": len(ex.events), "fallback_certified": sum(e.certified for e in ex.events),
        "fallback_causes": causes, "sim_time": clock.now, "wall": time.perf_counter() - wall,
        "tick_ms": ex.latency_stats(), **stats,
        "_iv": torch.cat(iv_all) if iv_all else torch.zeros(0, dtype=torch.float64),
        "_iv_active": torch.cat(iv_active) if iv_active else torch.zeros(0, dtype=torch.float64),
    }
    if master is not None and getattr(master, "u_g", None) is not None:
        out["u_g"] = int(master.u_g[0]) if torch.is_tensor(master.u_g) else int(master.u_g)
    if hasattr(policy, "timing"):                      # trained clones: decision-time split and Stage-A counters
        out["timing"] = policy.timing
        out["stage_a"] = dict(policy.stage_a_stats)
        out["modes"] = policy.clone.u_M.tolist()
        out["heard_per_cycle"] = list(getattr(master, "n_present", []))
    return out


# ---------------------------------------------------------------------------
# Task T2: dual-arm assembly
# ---------------------------------------------------------------------------
def build_t2(args, seed: int):
    from cma_vpa.envs import (AssemblyConfig, AssemblyModeMaster, AssemblyRunner, DualArmAssemblyEnv,
                              ExpertAssemblyPolicy, LearnedAssemblyPolicy)

    g = torch.Generator().manual_seed(seed + 17)
    if args.policy == "expert":
        env = DualArmAssemblyEnv(AssemblyConfig(instruction=args.instruction, occlusion=args.occlusion, seed=seed))
        policy = ExpertAssemblyPolicy(env, mode_source="master" if args.mode == "master" else "independent",
                                      generator=g)
    else:
        from cma_vpa.models import CloneConfig
        from cma_vpa.training.common import build_clone, load_checkpoint

        ck = load_checkpoint(args.checkpoint)
        ccfg = CloneConfig(**ck["config"])
        if ccfg.action_dim != 7:
            raise SystemExit("--task t2 --policy learned needs an arm checkpoint (CloneConfig.arm(), d_a = 7)")
        env = DualArmAssemblyEnv(AssemblyConfig(instruction=args.instruction, occlusion=args.occlusion, seed=seed,
                                                image_size=ccfg.image_size))
        policy = LearnedAssemblyPolicy(env, build_clone(ccfg, ck["clone"]).eval(), generator=g)
    master = AssemblyModeMaster(env, g) if args.mode == "master" else None
    runner = AssemblyRunner(env, policy, master, f_master=args.f_master, f_dec=args.f_dec, latency=args.latency,
                            packet_loss=args.packet_loss, stage_b=not args.no_stage_b, generator=g)
    return env, policy, master, runner


async def episode_t2(args, seed: int) -> dict:
    env, policy, master, runner = build_t2(args, seed)
    ex = runner.executor
    clock = VirtualClock()
    Tc = env.T_c
    stats = {"interventions": [], "active_ticks": 0, "infeasible": 0, "braking_ticks": 0, "downlinks": 0,
             "safety_packets": 0, "decisions": 0, "master_cycles": 0, "decide_ms": []}
    runner._send(0.0)
    flat = runner._flat

    async def master_loop():
        if master is None:
            return
        k = 0
        while not clock.stopped:
            await clock.sleep_until(k / args.f_master, PRIO_MASTER)
            msgs = master.cycle(clock.now)
            stats["downlinks"] += sum(len(m) for m in msgs)
            stats["master_cycles"] += 1
            t_rx = clock.now + args.link_latency
            clock.call_at(t_rx, PRIO_DELIVERY, lambda m=msgs, t=t_rx: policy.on_downlink(m, t))
            k += 1

    async def clone_loop():
        k = 0
        while not clock.stopped:
            await clock.sleep_until(k / args.f_dec, PRIO_CLONE)
            t0 = time.perf_counter()
            out = policy.decide(clock.now)
            stats["decide_ms"].append((time.perf_counter() - t0) * 1e3)
            stamp = clock.now
            if k == 0:
                runner._publish(stamp, out["A"], out["H_val"])
            else:
                clock.call_at(stamp + args.latency, PRIO_DELIVERY,
                              lambda s=stamp, A=out["A"], h=out["H_val"]: runner._publish(s, A, h))
            stats["decisions"] += 1
            k += 1

    async def executor_loop():
        n = 0
        while not clock.stopped:
            await clock.sleep_until(n * Tc, PRIO_EXECUTOR)
            s = n * Tc
            sim = env.sim
            nbr = runner._receive(s)
            cmd = ex.tick(s, flat(sim.p), flat(sim.R), flat(sim.v), flat(sim.w), nbr)
            twist = cmd.twist if not args.no_stage_b else torch.cat([flat(sim.v), flat(sim.w)], -1) + Tc * cmd.u_hat
            _, _, term, trunc, _ = env.step(env.to_action(twist.view(-1, 2, 6), cmd.gripper.view(-1, 2)))
            on = cmd.n_active > 0
            stats["active_ticks"] += int(on.sum())
            stats["infeasible"] += int((~cmd.stage_b_ok).sum())
            stats["braking_ticks"] += int(cmd.braking.sum())
            if bool(on.any()):
                stats["interventions"].append(cmd.sphere_intervention[on])
            runner._send(s + Tc)
            stats["safety_packets"] += sum(len(p) for p in runner.inflight)
            if bool((term | trunc).all()):
                clock.stopped = True
            n += 1

    wall = time.perf_counter()
    tasks = [asyncio.create_task(c()) for c in (master_loop, clone_loop, executor_loop)]
    await asyncio.sleep(0)
    await clock.drive(env.cfg.max_episode_steps * Tc)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    ev = env.evaluate()
    iv = torch.cat(stats.pop("interventions")) if stats["active_ticks"] else torch.zeros(1, dtype=torch.float64)
    ticks = max(1, round(clock.now / Tc) + 1)
    return {"seed": seed, "success": bool(ev["success"][0]), "fail": bool(ev["fail"][0]),
            "assembly_time": float(env.success_time[0]), "collision": bool(env.collided[0]),
            "n_placed": int(env.n_placed[0]), "first_placed": int(env.first_placed[0]),
            "min_clearance": float(env.min_clearance[0]), "min_proximal": float(env.min_proximal_clearance[0]),
            "intervention_p95": float(iv.quantile(0.95)), "infeasible_pct": 100.0 * stats["infeasible"] / (2 * ticks),
            "fallbacks": len(ex.events), "sim_time": clock.now, "wall": time.perf_counter() - wall,
            "tick_ms": ex.latency_stats(), "roles": master.u_g.tolist() if master is not None else None, **stats}


def report_t2(args, results: List[dict]) -> None:
    for r in results:
        t = f"{r['assembly_time']:.2f} s" if math.isfinite(r["assembly_time"]) else \
            f"n/a ({r['n_placed']}/2 placed{', wrong order' if r['fail'] else ''})"
        print(f"\nepisode seed {r['seed']}: {'SUCCESS' if r['success'] else 'FAILURE'}")
        print(f"  assembly time             {t}")
        print(f"  collision (arm-arm)       {r['collision']}")
        print(f"  min sphere clearance      {r['min_clearance']:.3f} m (end effectors), "
              f"{r['min_proximal']:.3f} m (proximal links)")
        print(f"  Stage-B intervention p95  {r['intervention_p95']:.2f} m/s^2 over {r['active_ticks']} active arm-ticks")
        print(f"  infeasible ticks          {r['infeasible_pct']:.3f} %; fallback onsets {r['fallbacks']}; "
              f"braking {r['braking_ticks']} arm-ticks")
        print(f"  loops                     {r['master_cycles']} master cycles, {r['decisions']} clone decisions in "
              f"{r['sim_time']:.2f} s simulated ({r['wall']:.1f} s wall)")
        if r["tick_ms"]:
            print(f"  executor tick (2 arms)    p50 {r['tick_ms']['p50']:.2f} ms, p99 {r['tick_ms']['p99']:.2f} ms")
        if r["decide_ms"]:
            print(f"  clone decision (2 arms)   median {statistics.median(r['decide_ms']):.2f} ms")
        sim = max(r["sim_time"], 1e-9)
        print(f"  traffic                   downlink {r['downlinks'] * DOWNLINK_SIZE / sim:.0f} B/s, safety channel "
              f"{r['safety_packets'] * SAFETY_SIZE / sim:.0f} B/s (one packet per sphere)")
    if len(results) > 1:
        ok = [r for r in results if r["success"]]
        line = f"\nsummary over {len(results)} episodes: success {len(ok)}/{len(results)}"
        if ok:
            line += f", assembly time mean {statistics.mean(r['assembly_time'] for r in ok):.2f} s"
        line += f", collisions {sum(r['collision'] for r in results)}, fallbacks {sum(r['fallbacks'] for r in results)}"
        print(line)


# ---------------------------------------------------------------------------
# trained-network evaluation suite (Section 7: V1, V0 and the independent-mode ablation)
# ---------------------------------------------------------------------------
T1_VARIANTS = (
    ("V1", "trained master + clones, K = 2, Stage A (nu = 0.5, 1), sampled joint mode", {"mode": "master", "stage_a": True}),
    ("V0", "trained master + clones, nu_k = 0 (Stage B only)", {"mode": "master", "stage_a": False}),
    ("IND", "trained clones, independent per-agent modes, null plan", {"mode": "independent", "stage_a": True}),
)


def _pct(x: List[float], q: float) -> float:
    if not x:
        return math.nan
    t = torch.tensor(x, dtype=torch.float64)
    return float(t.quantile(q))


def summarize_t1(results: List[dict], n_agents: int) -> dict:
    """Aggregate episodes of one (variant, scenario) cell into the metrics of Section 7.4."""
    n = len(results)
    ok = [r for r in results if r["success"]]
    iv = torch.cat([r["_iv"] for r in results]) if results else torch.zeros(0)
    iv_on = torch.cat([r["_iv_active"] for r in results]) if results else torch.zeros(0)
    ticks = sum(r["agent_ticks"] for r in results)
    onsets = sum(r["fallbacks"] for r in results)
    row = {
        "episodes": n,
        "SR": sum(r["success"] for r in results) / n,
        "CR": sum(r["collisions"] > 0 for r in results) / n,
        "stall_rate": sum((r["collisions"] == 0) and (r["arrived"] < n_agents) for r in results) / n,
        "arrived_fraction": sum(r["arrived"] for r in results) / (n * n_agents),
        "d_min_min": min(r["d_min"] for r in results), "d_min_mean": sum(r["d_min"] for r in results) / n,
        "makespan_mean": sum(r["makespan"] for r in ok) / len(ok) if ok else math.nan,
        "stage_b_intervention_mean": float(iv.mean()) if iv.numel() else math.nan,
        "stage_b_intervention_p95": float(iv.quantile(0.95)) if iv.numel() else math.nan,
        "stage_b_intervention_active_median": float(iv_on.median()) if iv_on.numel() else 0.0,
        "stage_b_intervention_active_mean": float(iv_on.mean()) if iv_on.numel() else 0.0,
        "stage_b_active_fraction": sum(r["active_ticks"] for r in results) / max(1, ticks),
        "stage_b_infeasible_fraction": sum(r["infeasible_ticks"] for r in results) / max(1, ticks),
        "fallback_rate": sum(r["braking_ticks"] for r in results) / max(1, ticks),
        "fallback_onsets": onsets,
        "fallback_certified_fraction": (sum(r["fallback_certified"] for r in results) / onsets) if onsets else math.nan,
        "max_latent_payload_bytes": max(max(r["max_uplink"], r["max_downlink"]) for r in results),
        "executor_tick_ms_p99": max((r["tick_ms"].get("p99", math.nan) for r in results if r["tick_ms"]), default=math.nan),
    }
    tm = [r["timing"] for r in results if "timing" in r]
    if tm:
        cat = {k: [v for t in tm for v in t[k]] for k in tm[0]}
        tdec = [a + b + c for a, b, c in zip(cat["network_ms"], cat["build_ms"], cat["qp_ms"])]
        sa = [r["stage_a"] for r in results]
        proj = sum(s["guided"] + s["unguided"] for s in sa)
        row.update({
            "T_dec_ms_p50": _pct(tdec, 0.5), "T_dec_ms_p95": _pct(tdec, 0.95),
            "network_ms_p50": _pct(cat["network_ms"], 0.5), "network_ms_p95": _pct(cat["network_ms"], 0.95),
            "stage_a_qp_ms_p50": _pct(cat["qp_ms"], 0.5), "stage_a_qp_ms_p95": _pct(cat["qp_ms"], 0.95),
            "stage_a_qp_per_clone_ms_p50": _pct(cat["qp_clone_ms"], 0.5),
            "stage_a_qp_per_clone_ms_p95": _pct(cat["qp_clone_ms"], 0.95),
            "stage_a_build_ms_p50": _pct(cat["build_ms"], 0.5),
            "render_ms_p50": _pct(cat["render_ms"], 0.5),
            "stage_a_backend": next((s["backend"] for s in sa if s["backend"]), None),
            "stage_a_unguided_fraction": (sum(s["unguided"] for s in sa) / proj) if proj else math.nan,
            "stage_a_native_fallbacks": sum(s["native_fallbacks"] for s in sa),
            "master_ms_p50": _pct([v for r in results for v in r["master_ms"]], 0.5),
        })
    return row


def _f(v, fmt: str = "{:.2f}") -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v)


def markdown_t1(report: dict) -> str:
    """The summary table of an evaluation suite as Markdown."""
    b = report["bundle"]
    lines = [f"# CMA-VPA trained-network evaluation, Task T1", "",
             f"Checkpoint `{report['checkpoint']}` (stage {b.get('stage')}, profile {b.get('profile')}, "
             f"clone parameters {b.get('table3_total'):,}); {report['episodes']} episodes per cell, seeds "
             f"{report['seed']}..{report['seed'] + report['episodes'] - 1}, identical across variants; device "
             f"{report['device']}; K = {report['K']}; T_max = {report['t_max']:g} s.", "",
             "| Scenario | Variant | SR | CR | Stall | d_min min / mean [m] | Makespan [s] | T_dec p50 / p95 [ms] | "
             "network p50 [ms] | Stage-A QP p50 / p95 [ms] | Stage-B intervention mean / p95 [m/s^2] | "
             "Fallback rate | Fallback onsets |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in report["results"]:
        lines.append(
            f"| {r['scenario']} | {r['variant']} | {_f(100 * r['SR'], '{:.0f}')}% | {_f(100 * r['CR'], '{:.0f}')}% | "
            f"{_f(100 * r['stall_rate'], '{:.0f}')}% | {_f(r['d_min_min'])} / {_f(r['d_min_mean'])} | "
            f"{_f(r['makespan_mean'])} | {_f(r.get('T_dec_ms_p50'))} / {_f(r.get('T_dec_ms_p95'))} | "
            f"{_f(r.get('network_ms_p50'))} | {_f(r.get('stage_a_qp_ms_p50'))} / {_f(r.get('stage_a_qp_ms_p95'))} | "
            f"{_f(r['stage_b_intervention_mean'], '{:.3f}')} / {_f(r['stage_b_intervention_p95'], '{:.3f}')} | "
            f"{_f(100 * r['fallback_rate'], '{:.2f}')}% | {r['fallback_onsets']} |")
    lines += ["", "Variants:"] + [f"- **{k}**: {d}" for k, d, _ in T1_VARIANTS]
    if report.get("with_expert"):
        lines.append("- **EXP**: privileged expert with the master's mode token (reference, not a trained network)")
    lines += ["", "Readouts:",
              "- SR / CR: fraction of episodes that succeed / contain a collision (separation below 0.70 m). "
              "Stall: no collision but not every vehicle reached its goal within T_max.",
              "- T_dec = network + P_t construction + Stage-A QP, per team decision (all clones in one batch); "
              "rendering is the simulator's and is excluded. Stage-A QP is the time of the K projections.",
              "- Stage-B intervention ||u* - u^|| over all non-braking agent-ticks. Fallback rate: braking "
              "agent-ticks / agent-ticks."]
    for c in report.get("comparisons", []):
        lines.append(f"- {c}")
    return "\n".join(lines) + "\n"


def eval_suite_t1(args) -> dict:
    """V1 / V0 / IND on T1 (N = 8, W1) and on the two-vehicle exact antipodal diagnostic."""
    clone, _, meta = load_networks(args.checkpoint, args.device)
    scenarios = (
        ("T1 N=8 W1", {"agents": 8, "wind": "W1", "angle_jitter": args.angle_jitter, "z_jitter": args.z_jitter}),
        (f"N=2 exact antipodal {args.diag_wind}", {"agents": 2, "wind": args.diag_wind, "angle_jitter": 0.0,
                                                   "z_jitter": 0.0}),
    )
    variants = list(T1_VARIANTS)
    if args.with_expert:
        variants.append(("EXP", "privileged expert, master mode token", {"mode": "master", "policy": "expert"}))
    n = args.episodes
    rows = []
    for sname, senv in scenarios:
        for vname, _, vset in variants:
            a = copy.copy(args)
            for k, v in {"policy": "learned", **senv, **vset}.items():
                setattr(a, k, v)
            t0 = time.perf_counter()
            results = [asyncio.run(episode(a, args.seed + k)) for k in range(n)]
            row = {"scenario": sname, "variant": vname, **summarize_t1(results, a.agents),
                   "wall_s": round(time.perf_counter() - t0, 1),
                   "per_episode": [{k: v for k, v in r.items() if not k.startswith("_") and k not in
                                    ("timing", "decide_ms", "master_ms", "tick_ms", "heard_per_cycle")}
                                   for r in results]}
            rows.append(row)
            print(f"  {sname:24s} {vname:4s} SR {100 * row['SR']:5.1f}%  CR {100 * row['CR']:5.1f}%  d_min "
                  f"{row['d_min_min']:.2f} m  makespan {_f(row['makespan_mean'])} s  ({row['wall_s']} s)", flush=True)
    by = {(r["scenario"], r["variant"]): r for r in rows}
    comparisons = []
    for sname, _ in scenarios:
        v1, v0, ind = by[(sname, "V1")], by[(sname, "V0")], by[(sname, "IND")]
        if v0["stage_b_intervention_active_median"] > 0:
            red = 1.0 - v1["stage_b_intervention_active_median"] / v0["stage_b_intervention_active_median"]
            comparisons.append(f"S1 ({sname}): median Stage-B intervention over active agent-ticks, V1 "
                               f"{v1['stage_b_intervention_active_median']:.3f} vs V0 "
                               f"{v0['stage_b_intervention_active_median']:.3f} m/s^2 ({100 * red:+.0f}% reduction; "
                               f"the pre-registered criterion is at least 50%).")
        else:
            comparisons.append(f"S1 ({sname}): Stage B had no active share under V0, so the reduction is undefined.")
        comparisons.append(f"S3 ({sname}): stall rate, sampled joint mode (V1) {100 * v1['stall_rate']:.0f}% vs "
                           f"independent modes (IND) {100 * ind['stall_rate']:.0f}%; SR {100 * v1['SR']:.0f}% vs "
                           f"{100 * ind['SR']:.0f}%.")
    prof = meta.get("profile") or {}
    report = {"suite": "t1", "checkpoint": os.path.abspath(args.checkpoint), "episodes": n, "seed": args.seed,
              "device": str(clone.mu_z.device), "K": args.K or clone.cfg.K, "t_max": args.t_max,
              "f_master": args.f_master, "f_dec": args.f_dec, "with_expert": bool(args.with_expert),
              "bundle": {"stage": meta.get("stage"), "profile": prof.get("name") if isinstance(prof, dict) else None,
                         "table3_total": meta["budget"]["table3_total"], "tiny": meta["tiny"],
                         "gamma_star": meta["calib"]["gamma_star"], "provenance": meta.get("provenance")},
              "variants": {k: d for k, d, _ in variants}, "results": rows, "comparisons": comparisons}
    out_dir = args.eval_out or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "eval_t1")
    os.makedirs(out_dir, exist_ok=True)
    md = markdown_t1(report)
    with open(os.path.join(out_dir, "eval_t1.json"), "w") as f:
        json.dump(report, f, indent=1, default=lambda o: o.tolist() if torch.is_tensor(o) else str(o))
    with open(os.path.join(out_dir, "eval_t1.md"), "w") as f:
        f.write(md)
    print("\n" + md)
    print(f"wrote {os.path.join(out_dir, 'eval_t1.json')} and eval_t1.md")
    return report


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _fmt_causes(c: dict) -> str:
    names = {1: "stage-B", 2: "no-chunk", 4: "stale-odom", 8: "stale-nbr", 16: "nbr-braking"}
    out = []
    for code, n in sorted(c.items()):
        tags = "+".join(v for b, v in names.items() if code & b) or str(code)
        out.append(f"{tags}:{n}")
    return ", ".join(out) or "-"


def main(argv: Optional[List[str]] = None) -> List[dict]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", choices=["t1", "t2"], default="t1")
    ap.add_argument("--instruction", choices=["red_first", "blue_first", "any"], default="red_first",
                    help="T2 assembly order")
    ap.add_argument("--occlusion", choices=["none", "moderate", "severe"], default="none", help="T2 occluders")
    ap.add_argument("--no-stage-b", action="store_true", help="T2: execute the nominal chunks without the barrier")
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--wind", choices=["W0", "W1", "W2"], default="W1")
    ap.add_argument("--v-h", type=float, default=5.0, help="horizontal speed limit [m/s]")
    ap.add_argument("--mode", choices=["master", "independent", "fixed"], default="master")
    ap.add_argument("--policy", choices=["expert", "learned"], default=None,
                    help="chunk source (default: learned if --checkpoint is given, else expert)")
    ap.add_argument("--checkpoint", default=None,
                    help="bundle.pt of run_t1_training.py (or a Stage 3-5 checkpoint): trained master and clones")
    ap.add_argument("--stage-a", action=argparse.BooleanOptionalAction, default=None,
                    help="Stage-A flow-time guidance of trained clones (default on = V1; --no-stage-a = V0)")
    ap.add_argument("--stage-a-backend", choices=["auto", "native", "torch"], default=None,
                    help="projection backend of Stage A (default auto: native C kernel if available)")
    ap.add_argument("--K", type=int, default=0, help="Euler steps of the flow solver (0: the checkpoint's K)")
    ap.add_argument("--device", default="auto", help="device of the trained networks")
    ap.add_argument("--eval-suite", choices=["t1"], default=None,
                    help="run V1 / V0 / IND on T1 (N=8, W1) and the N=2 antipodal diagnostic; write JSON + Markdown")
    ap.add_argument("--eval-out", default=None, help="directory of the suite report (default <checkpoint dir>/eval_t1)")
    ap.add_argument("--diag-wind", choices=["W0", "W1", "W2"], default="W0", help="wind of the N=2 diagnostic")
    ap.add_argument("--with-expert", action="store_true", help="add the privileged expert as a reference row")
    ap.add_argument("--z-jitter", type=float, default=0.5, help="start-altitude jitter [m]")
    ap.add_argument("--f-master", type=float, default=2.0)
    ap.add_argument("--f-dec", type=float, default=30.0)
    ap.add_argument("--latency", type=float, default=0.015, help="clone inference + transport latency [s]")
    ap.add_argument("--link-latency", type=float, default=0.01, help="downlink latency [s]")
    ap.add_argument("--packet-loss", type=float, default=0.0, help="safety-broadcast loss probability")
    ap.add_argument("--angle-jitter", type=float, default=0.0, help="start-angle jitter [deg] (0 = symmetric)")
    ap.add_argument("--t-max", type=float, default=60.0)
    ap.add_argument("--episodes", type=int, default=None, help="episodes (default 1; 5 per cell for --eval-suite)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.policy is None:
        args.policy = "learned" if args.checkpoint else "expert"
    if args.policy == "learned" and not args.checkpoint:
        ap.error("--policy learned needs --checkpoint")
    if args.stage_a is None:
        args.stage_a = args.policy == "learned"
    if args.eval_suite:
        if not args.checkpoint or args.task != "t1":
            ap.error("--eval-suite t1 needs --checkpoint and --task t1")
        args.episodes = args.episodes or 5
        print(f"CMA-VPA trained-network evaluation suite T1: {args.episodes} episodes per cell, checkpoint "
              f"{args.checkpoint}")
        return eval_suite_t1(args)
    args.episodes = args.episodes or 1
    if args.task == "t2":
        if args.mode == "fixed":
            ap.error("--task t2 supports --mode master or independent")
        print(f"CMA-VPA SITL demo, Task T2: two Panda arms, instruction '{args.instruction}', occlusion "
              f"{args.occlusion}, policy {args.policy}, mode {args.mode}{', NO Stage B' if args.no_stage_b else ''}; "
              f"loops master {args.f_master:g} Hz / clone {args.f_dec:g} Hz / executor 100 Hz")
        results = [asyncio.run(episode_t2(args, args.seed + k)) for k in range(args.episodes)]
        report_t2(args, results)
        return results

    what = args.policy if args.policy == "expert" else \
        f"trained networks ({os.path.basename(args.checkpoint)}, {'V1, Stage A on' if args.stage_a else 'V0, nu = 0'})"
    print(f"CMA-VPA SITL demo: N_a = {args.agents}, wind {args.wind}, policy {what}, mode {args.mode}; "
          f"loops master {args.f_master:g} Hz / clone {args.f_dec:g} Hz / executor 100 Hz")
    results = []
    for k in range(args.episodes):
        r = asyncio.run(episode(args, args.seed + k))
        results.append(r)
        ms = f"{r['makespan']:.2f} s" if math.isfinite(r["makespan"]) else f"n/a ({r['arrived']}/{args.agents} arrived)"
        print(f"\nepisode seed {r['seed']}: {'SUCCESS' if r['success'] else 'FAILURE'}")
        print(f"  makespan                  {ms}")
        print(f"  minimum separation d_min  {r['d_min']:.3f} m   (collision threshold 0.70 m, D = 1.20 m)")
        print(f"  collisions                {r['collisions']}")
        print(f"  Stage-B interventions     {r['interventions']} agent-ticks")
        print(f"  fallback onsets           {r['fallbacks']} (Prop. 9 certified {r['fallback_certified']}; "
              f"causes {_fmt_causes(r['fallback_causes'])}); braking {r['braking_ticks']} agent-ticks")
        print(f"  loops                     {r['master_cycles']} master cycles, {r['decisions']} clone decisions, "
              f"{round(r['sim_time'] / 0.01) + 1} executor ticks in {r['sim_time']:.2f} s simulated "
              f"({r['wall']:.1f} s wall)")
        if r["tick_ms"]:
            print(f"  executor tick (team)      p50 {r['tick_ms']['p50']:.2f} ms, p99 {r['tick_ms']['p99']:.2f} ms")
        if r["decide_ms"]:
            print(f"  clone decision (team)     median {statistics.median(r['decide_ms']):.2f} ms")
        if "timing" in r:
            tm, sa = r["timing"], r["stage_a"]
            med = lambda k: statistics.median(tm[k]) if tm[k] else 0.0  # noqa: E731
            print(f"  T_dec split (team)        network {med('network_ms'):.2f} ms, P_t build {med('build_ms'):.2f} ms, "
                  f"Stage-A QP {med('qp_ms'):.2f} ms"
                  + (f" ({med('qp_clone_ms'):.3f} ms per clone, {sa['backend']})" if tm["qp_clone_ms"] else "")
                  + f"; rendering {med('render_ms'):.2f} ms (simulator)")
            if sa["decisions"]:
                print(f"  Stage A                   {sa['guided']} guided, {sa['unguided']} unguided (empty P_t) "
                      f"clone decisions; {sa['native_fallbacks']} PyTorch fallbacks")
            print(f"  modes                     u_g = {r.get('u_g', '-')}, u_M = {r['modes']}")
        sim = max(r["sim_time"], 1e-9)
        bus = (r["uplinks"] * UPLINK_SIZE + r["downlinks"] * DOWNLINK_SIZE) / sim
        print(f"  traffic                   latent bus {bus:.0f} B/s, safety channel "
              f"{r['safety_packets'] * SAFETY_SIZE / sim:.0f} B/s")
    if len(results) > 1:
        succ = sum(r["success"] for r in results)
        mk = [r["makespan"] for r in results if math.isfinite(r["makespan"])]
        line = f"\nsummary over {len(results)} episodes: success {succ}/{len(results)}"
        if mk:
            line += f", makespan mean {statistics.mean(mk):.2f} s"
        line += (f", min d_min {min(r['d_min'] for r in results):.3f} m, collisions "
                 f"{sum(r['collisions'] for r in results)}, fallbacks {sum(r['fallbacks'] for r in results)}")
        print(line)
    return results


if __name__ == "__main__":
    main()
