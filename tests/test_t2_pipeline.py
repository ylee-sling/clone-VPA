# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Task T2 training and evaluation: parameter budget, shards and rendering, end-to-end pipeline, Table-6 suite."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cma_vpa.envs import (AssemblyConfig, AssemblyModeMaster, AssemblyRunner, DualArmAssemblyEnv,  # noqa: E402
                          ExpertAssemblyPolicy, role_labels)
from cma_vpa.models import (TABLE3_BUDGET, TABLE3_T1_TOTAL, TABLE3_T2_TOTAL, CloneConfig,  # noqa: E402
                            analytic_budget)
from cma_vpa.training.common import build_clone  # noqa: E402
from cma_vpa.training.pipeline import check_budget, load_bundle, run_pipeline  # noqa: E402
from cma_vpa.training.t2_data import (T2Data, episodes_from_assembly_records, list_t2_shards,  # noqa: E402
                                      read_t2_shard, write_t2_shard)
from cma_vpa.training.t2_task import T2_PROFILES, collect_grid_t2, t2_clone_config  # noqa: E402

HW = (32, 40)


# ---------------------------------------------------------------------------
# parameter budget
# ---------------------------------------------------------------------------
def test_analytic_budget_is_table3_for_t1_and_t2():
    t1, t2 = analytic_budget(CloneConfig()), analytic_budget(CloneConfig.arm())
    assert all(t1[k] == n for k, n in TABLE3_BUDGET.items()) and t1["total"] == TABLE3_T1_TOTAL == 18_669_514
    assert t2["total"] == TABLE3_T2_TOTAL == 19_071_949
    diff = {k: t2[k] - t1[k] for k in TABLE3_BUDGET}
    assert diff == {"encoder": 393_216, "text_proj": 0, "selector": 0, "predictor": 7_680, "solver": 1_539, "rvq": 0,
                    "bus": 0, "plan_decoder": 0}
    for cfg in (CloneConfig.arm(), t2_clone_config(tiny=True), CloneConfig.tiny(selector_hidden=(20, 30, 10),
                                                                               pred_layers=3, cross_after=(0,))):
        built = build_clone(cfg).parameter_budget()
        closed = analytic_budget(cfg)
        assert all(built[k] == closed[k] for k in TABLE3_BUDGET), cfg


def test_check_budget_enforces_the_closed_form():
    clone = build_clone(CloneConfig.arm())
    assert check_budget(clone, "t2")["table3_total"] == 19_071_949
    with pytest.raises(RuntimeError, match="Table 3"):
        check_budget(clone, "t1")                         # the arm clone is not the T1 clone
    tiny = build_clone(t2_clone_config(tiny=True))
    assert check_budget(tiny, "t2", tiny=True)["table3_total"] == analytic_budget(tiny.cfg)["total"]
    tiny.selector.mlp[0] = torch.nn.Linear(tiny.selector.mlp[0].in_features, tiny.selector.mlp[0].out_features + 1)
    with pytest.raises(RuntimeError, match="closed form"):
        check_budget(tiny, "t2", tiny=True)


def test_arm_configuration_slots():
    cfg = CloneConfig.arm()
    assert (cfg.in_channels, cfg.action_dim, cfg.attenuate_channels, cfg.sigma_slot) == (8, 7, 6, 11)
    env = DualArmAssemblyEnv(AssemblyConfig(seed=0, image_size=HW))
    S = env.proprio(torch.full((1, 2), 0.7, dtype=torch.float64), torch.ones(1, 2, dtype=torch.bool))
    assert S.shape == (1, 2, 13) and torch.allclose(S[..., cfg.sigma_slot], torch.tensor(0.7)) and bool((S[..., 12] == 1).all())


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def test_collect_grid_t2_is_balanced():
    jobs = collect_grid_t2(T2_PROFILES["ncp-l4"], seed=3)
    assert len(jobs) == 2 * 3 * 24 and len({j["seed"] for j in jobs}) == len(jobs)
    for o in ("red_first", "blue_first"):
        for c in ("none", "moderate", "severe"):
            assert sum(j["instruction"] == o and j["occlusion"] == c for j in jobs) == 24


@pytest.fixture(scope="module")
def recorded():
    """Two envs (mixed instructions and occlusion levels) under the expert, with the live views at every decision."""
    env = DualArmAssemblyEnv(AssemblyConfig(num_envs=2, seed=2, image_size=HW))
    env.reset(seed=2, options={"instructions": ["blue_first", "red_first"], "occlusions": ["severe", "moderate"]})
    goal = env.goal_frames(HW).clone()
    g = torch.Generator().manual_seed(0)
    m = AssemblyModeMaster(env, g)
    pol = ExpertAssemblyPolicy(env, H=8, mode_source="master", generator=g)
    live = []
    decide = pol.decide

    def watched(now, nbrs=None):
        live.append(env.render_agents(HW).clone())
        return decide(now, nbrs)

    pol.decide = watched
    res = AssemblyRunner(env, pol, m, record=True, generator=g).run(max_steps=300)
    eps = episodes_from_assembly_records(res.records, env, 30.0, m.u_g, role_labels(m.u_g))
    return eps, live, goal, m.u_g.clone()


def test_stored_states_render_exactly_like_the_live_views(recorded):
    eps, live, goal, u_g = recorded
    data = T2Data.from_episodes(eps)
    assert data.n_rows == 2 * sum(e.T for e in eps) and data.n_agents == 4 and data.N_max == 2
    assert [e.occlusion for e in eps] == ["severe", "moderate"] and [e.u_g for e in eps] == u_g.tolist()
    for e, ep in enumerate(eps):
        assert torch.equal(ep.u_M, role_labels(u_g)[e])
        for t in range(0, ep.T, 11):
            rows = data.t["row0"][e] + 2 * t + torch.arange(2)
            assert torch.equal(data.render(rows, HW), live[t][e].float())
            if t + 1 < ep.T:                                   # the Stage-1 target frame of row t is decision t + 1
                assert torch.equal(data.render(rows, HW, shift=1), live[t + 1][e].float())
    assert torch.equal(data.render_milestones(torch.arange(4), HW), goal.reshape(4, 8, *HW).float())


def test_t2_shards_round_trip(recorded, tmp_path):
    eps = recorded[0]
    write_t2_shard(str(tmp_path), "expert", eps, meta={"x": 1})
    assert list_t2_shards(str(tmp_path)) == ["expert"]
    arr, manifest = read_t2_shard(str(tmp_path), "expert")
    assert manifest["episodes"] == 2 and manifest["horizon"] == 8 and manifest["meta"] == {"x": 1}
    back = T2Data.from_directory(str(tmp_path)).to_episodes()
    for a, b in zip(eps, back):
        for k in ("S", "rel_goal", "a_bar", "A", "prim", "p", "R", "sph", "prox", "part", "u_M", "goal_part", "occ",
                  "occ_r"):
            assert torch.equal(getattr(a, k), getattr(b, k)), k
        assert (a.u_g, a.text, a.occlusion, a.success) == (b.u_g, b.text, b.occlusion, b.success)
    manifest["geometry"]["base_y"] = 0.6                       # a different scene must not load silently
    (tmp_path / "expert.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="geometry"):
        read_t2_shard(str(tmp_path), "expert")


def test_team_batch_carries_nothing_from_the_future(recorded):
    eps = recorded[0]
    data = T2Data.from_episodes(eps)
    cfg = t2_clone_config(tiny=True)
    d = cfg.latent_dim
    data.set_latents(torch.arange(data.n_rows).float().unsqueeze(1).expand(-1, d).clone(), torch.zeros(4, d))
    e, t = data.sample_teams(6, generator=torch.Generator().manual_seed(0))
    tb = data.team_batch(e, t, cfg)
    assert tb.z_future is None and tb.frames is None and tb.A.shape == (6, 2, cfg.horizon, 7)
    assert torch.equal(tb.z[..., 0].long(), tb.rows)           # the latent of the decision itself
    tb_f = data.team_batch(*data.sample_teams(6, future=5, generator=torch.Generator().manual_seed(0)), cfg, future=5)
    assert torch.equal(tb_f.z_future[..., 0].long(), tb_f.rows + 10)


# ---------------------------------------------------------------------------
# end-to-end pipeline and the Table-6 suite
# ---------------------------------------------------------------------------
TEST_PROFILE = replace(T2_PROFILES["smoke"], name="test",
                       t2_cells=(("red_first", "none"), ("blue_first", "severe")), t_max=6.0,
                       s1_steps=30, s1_batch=36, stats_rows=256, s2_steps=30, s3_steps=30, s3_teams=8,
                       s4_steps=40, s4_teams=8, s5_iters=1, s5_rollouts=2, s5_steps=8, rollout_t_max=1.5,
                       log_every=0)


@pytest.fixture(scope="module")
def t2_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("t2_run")
    summary = run_pipeline(TEST_PROFILE, str(out), device="cpu", seed=1, workers=1, echo=False, task="t2")
    return out, summary


def test_t2_pipeline_end_to_end(t2_run):
    out, summary = t2_run
    for s in ("collect", "stage1", "cache", "stage2", "stage3", "stage4", "stage5", "bundle"):
        assert s in summary, s
    assert summary["collect"]["episodes"] == 2 and summary["collect"]["episodes_per_order"] == {"blue_first": 1,
                                                                                                "red_first": 1}
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["task"] == "t2" and cfg["profile"]["s1_batch"] == 36
    assert list_t2_shards(str(out / "data")) == ["dagger_00", "expert"]
    dag = T2Data.from_directory(str(out / "data"), names=["dagger_00"]).to_episodes()
    assert len(dag) == 2 and all(e.A.shape[-1] == 7 for e in dag)
    clone, master, meta = load_bundle(str(out / "bundle.pt"))
    assert meta["task"] == "t2" and meta["stage"] == 5 and clone.cfg.action_dim == 7 and clone.cfg.in_channels == 8
    assert meta["budget"]["table3_total"] == analytic_budget(clone.cfg)["total"]
    assert float(clone.gamma_star) > 0 and clone.cfg.sigma_slot == 11
    for s in ("stage1", "stage3", "stage4"):
        assert summary[s]["loss"]["last"] == summary[s]["loss"]["last"]          # finite


def test_t2_eval_suite_writes_table6(t2_run, tmp_path):
    import run_sitl_demo as demo

    out, _ = t2_run
    rep = demo.main(["--task", "t2", "--checkpoint", str(out / "bundle.pt"), "--eval-suite", "t2", "--episodes", "2",
                     "--t-max", "0.5", "--workers", "1", "--eval-out", str(tmp_path), "--device", "cpu"])
    assert rep["suite"] == "t2" and (tmp_path / "eval_t2.md").exists() and (tmp_path / "eval_t2.json").exists()
    cells = {(r["cell"], r["variant"]) for r in rep["results"]}
    assert cells == {(c, v) for c in ("none", "moderate", "severe") for v in ("V1", "V0", "IND", "V1_FP16", "EXP")}
    for r in rep["results"]:
        assert r["episodes"] == 2 and r["orders"] == {"red_first": 1, "blue_first": 1}
        assert r["max_uplink_bytes"] <= 35 and r["max_downlink_bytes"] <= 36
        if r["variant"] in ("V1", "IND", "V1_FP16"):
            assert r["stage_a_backend"] in ("native", "torch") and r["decisions"] > 0
        if r["variant"] == "V1_FP16":
            assert r["plan_bytes_out_of_band"] == 2 * 16
    md = (tmp_path / "eval_t2.md").read_text()
    assert "Table 6" in md and "Severe-occlusion SR drop" in md and set(rep["severe_drop"]) == {"V1", "V0", "IND",
                                                                                                "V1_FP16", "EXP"}
