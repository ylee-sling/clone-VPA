# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Statistics of the pre-registered protocol (Section 7.6) and the R0 serialized-reservation baseline."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cma_vpa.envs import (AntipodalCrossing, CrossingConfig, CrossingRunner, ExpertChunkPolicy, ModeMaster,  # noqa: E402
                          ReservationGate)
from cma_vpa.evaluation import (clopper_pearson_upper, paired_bootstrap_reduction, quantile_ucb,  # noqa: E402
                                summary_quantiles, wilson_interval)


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def test_clopper_pearson_upper_bound():
    # Section 7.6: 3,600 collision-free episodes bound the per-episode probability by about 0.083%
    assert clopper_pearson_upper(0, 3600) == pytest.approx(1 - 0.05 ** (1 / 3600), rel=1e-12)
    assert clopper_pearson_upper(0, 3600) == pytest.approx(8.32e-4, rel=1e-3)
    # the bound p solves P(Bin(n, p) <= k) = 0.05
    for k, n in ((1, 20), (3, 50), (10, 40)):
        p = clopper_pearson_upper(k, n)
        cdf = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        assert cdf == pytest.approx(0.05, abs=1e-9) and k / n < p < 1
    assert clopper_pearson_upper(5, 5) == 1.0 and math.isnan(clopper_pearson_upper(0, 0))


def test_quantile_ucb_is_the_order_statistic_bound():
    x = np.arange(1, 1001, dtype=float)
    k = int(quantile_ucb(x, 0.99, 0.95))
    # k is the smallest index with P(Bin(n, q) <= k - 1) >= 0.95
    cdf = lambda j: sum(math.comb(1000, i) * 0.99 ** i * 0.01 ** (1000 - i) for i in range(j + 1))  # noqa: E731
    assert cdf(k - 1) >= 0.95 > cdf(k - 2)
    assert quantile_ucb(np.arange(299.0), 0.99) == 298.0            # n = 299: the maximum
    assert math.isnan(quantile_ucb(np.arange(298.0), 0.99))         # too few samples for a 95% bound
    s = summary_quantiles(np.linspace(0, 1, 1001))
    assert s["n"] == 1001 and s["p50"] == pytest.approx(0.5) and s["p99_ucb95"] >= s["p99"]
    # coverage: the bound exceeds the true 99th percentile in about 95% of samples or more
    rng = np.random.default_rng(0)
    cover = np.mean([quantile_ucb(rng.exponential(size=400), 0.99) >= -math.log(0.01) for _ in range(400)])
    assert cover >= 0.92


def test_wilson_interval_and_paired_bootstrap():
    lo, hi = wilson_interval(19, 20)
    assert 0.7 < lo < 0.95 < hi <= 1.0
    a = [9.0, 9.4, 8.8, 9.1, 9.0, 9.3]
    b = [30.0, 29.0, 31.5, 30.2, 29.6, 30.8]
    r = paired_bootstrap_reduction(a, b)
    assert r["n"] == 6 and r["reduction"] == pytest.approx(1 - np.mean(a) / np.mean(b))
    assert r["ci_low"] <= r["lower_one_sided"] <= r["reduction"] <= r["ci_high"]
    assert r["ratio"] == pytest.approx(np.mean(a) / np.mean(b)) and r["ratio_ci_low"] <= r["ratio"]
    assert paired_bootstrap_reduction([], [])["reduction"] is None
    with pytest.raises(ValueError):
        paired_bootstrap_reduction([1.0], [1.0, 2.0])


# ---------------------------------------------------------------------------
# R0: serialized reservation
# ---------------------------------------------------------------------------
def test_reservation_gate_serializes_the_conflict_sphere():
    N = 4
    env = AntipodalCrossing(CrossingConfig(n_agents=N, wind="W1", seed=3, T_max=40.0))
    g = torch.Generator().manual_seed(1)
    gate = ReservationGate(ExpertChunkPolicy(env, mode_source="master", generator=g), env)
    inside = []
    update = gate.update

    def spy(now):
        update(now)
        r = torch.linalg.vector_norm(env.sim.p[:, :2], dim=-1)
        inside.append(int((r < env.cfg.conflict_radius).sum()))

    gate.__dict__["update"] = spy
    res = CrossingRunner(env, gate, ModeMaster(N, g), latency=0.015).run()
    assert res.success and res.collisions == 0
    assert max(inside) == 1 and gate.max_inside == 1                 # one vehicle at a time
    order = [a for _, a in gate.admissions]
    assert sorted(order) == list(range(N))                            # every vehicle admitted once
    assert gate.state == ["done"] * N and gate.holder is None and not gate.queue
    # serialization costs time: far slower than the concurrent crossing of the same team
    env2 = AntipodalCrossing(CrossingConfig(n_agents=N, wind="W1", seed=3, T_max=40.0))
    g2 = torch.Generator().manual_seed(1)
    free = CrossingRunner(env2, ExpertChunkPolicy(env2, mode_source="master", generator=g2), ModeMaster(N, g2),
                          latency=0.015).run()
    assert free.success and res.makespan > 1.5 * free.makespan


# ---------------------------------------------------------------------------
# the suite's cells
# ---------------------------------------------------------------------------
def test_suite_plan_defaults_and_paired_seeds():
    import run_sitl_demo as demo

    args = demo.build_parser().parse_args(["--checkpoint", "bundle.pt", "--eval-suite", "t1", "--with-expert"])
    args.episodes = 20
    plan = demo.suite_plan(args)
    assert [c["key"] for c in plan] == ["main", "diag", "tight:n8w2", "tight:n12w1"]
    main, diag, n8w2, n12w1 = plan
    assert main["cfg"]["agents"] == 8 and main["cfg"]["wind"] == "W1"
    assert main["variants"] == {"V1": 20, "V0": 20, "IND": 20, "V1_FP16": 20, "V1_FRESH": 20, "EXP": 20, "R0": 5}
    assert diag["cfg"]["agents"] == 2 and diag["cfg"]["angle_jitter"] == 0.0 and diag["variants"] == {
        "V1": 10, "V0": 10, "IND": 10}
    assert (n8w2["cfg"]["agents"], n8w2["cfg"]["wind"]) == (8, "W2") and n8w2["variants"] == {"V1": 5, "V0": 5}
    assert (n12w1["cfg"]["agents"], n12w1["cfg"]["wind"]) == (12, "W1")
    assert sum(n for c in plan for n in c["variants"].values()) == 175
    # every variant setting names an existing option of the episode builder
    for name, (_, settings) in demo.T1_VARIANTS.items():
        assert set(settings) <= {"mode", "stage_a", "gate", "plan_fp16", "fresh_noise", "policy", "stage_a_pin",
                                 "stage_a_shares", "legacy_attenuation"}, name
    assert demo.tight_cells("none") == [] and demo.tight_cells("n12w1") == ["n12w1"]
    with pytest.raises(SystemExit):
        demo.tight_cells("n8w2v8")
    args.legacy_row, args.with_expert, args.tight_cells = True, False, "none"
    keys = [c["key"] for c in demo.suite_plan(args)]
    assert keys == ["main", "diag"] and "V1_LEGACY" in demo.suite_plan(args)[0]["variants"]


# ---------------------------------------------------------------------------
# a failing loop is an error, not a stall
# ---------------------------------------------------------------------------
def test_an_episode_loop_failure_is_raised_not_a_quiet_stall(monkeypatch):
    """If a loop of an episode raises (the H1 benchmark's shadow decision did, on a GPU), the episode raises at once
    instead of letting the vehicles hover until T_max and reporting a stall."""
    import asyncio
    import time

    import run_sitl_demo as demo

    calls = {"n": 0}
    decide = ExpertChunkPolicy.decide

    def failing(self, now, nbrs=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("clone loop failed")
        return decide(self, now, nbrs)

    monkeypatch.setattr(ExpertChunkPolicy, "decide", failing)
    args = demo.build_parser().parse_args(["--agents", "2", "--wind", "W0", "--t-max", "60"])
    args.policy, args.stage_a, args.episodes, args.stall_window = "expert", False, 1, 0.0
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="clone loop failed"):
        asyncio.run(demo.episode(args, 0))
    assert calls["n"] == 3 and time.perf_counter() - t0 < 20.0      # stopped at the failure, not at T_max
