# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""End-to-end T1 training pipeline and trained-network evaluation (tiny configuration, CPU).

* contiguous shards: bit-exact round trip, RAM and memory-mapped loading, a handful of files;
* :class:`~cma_vpa.training.shards.T1Data` reproduces the batches of the reference stage scripts
  (frames, proprioception, team tensors) and the frozen-latent cache reproduces re-encoding;
* invariants of Section 4.8: Table 3 count, Stage-1 batch ``B >= d + 1`` (Lemma 1), freezing order,
  persisted ``gamma_bar*`` and standardization statistics, EMA target in Stage 3, no future in
  Stage 4, no barrier in any loss, true-FP32 islands under autocast;
* the smoke pipeline runs collection -> Stages 1-5 -> bundle, losses fall, ``--resume`` skips;
* ``run_sitl_demo.py --checkpoint`` and ``--eval-suite t1`` on the resulting bundle.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from multiprocessing.reduction import ForkingPickler
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run_sitl_demo  # noqa: E402
from cma_vpa.comm.packet import DownlinkPacket  # noqa: E402
import cma_vpa.safety.degg_flow as degg_flow  # noqa: E402
import cma_vpa.safety.margins as margins  # noqa: E402
import cma_vpa.safety.native_qp as native_qp  # noqa: E402
import cma_vpa.safety.qp_solvers as qp_solvers  # noqa: E402
from cma_vpa.envs import PROPRIO_STD_FLOOR, LearnedMaster, proprio_scale  # noqa: E402
from cma_vpa.models import TABLE3_BUDGET, CloneConfig, ClonePolicy  # noqa: E402
from cma_vpa.training import pipeline as PL  # noqa: E402
from cma_vpa.training.common import build_clone, build_master, load_checkpoint, team_batch  # noqa: E402
from cma_vpa.training.data import collect_episodes, proprio_batch, rel_goal_batch, render_frames  # noqa: E402
from cma_vpa.training.shards import (T1Data, arrays_to_episodes, episodes_to_arrays, list_shards, read_shard,  # noqa: E402
                                     write_shard)
from cma_vpa.training.stage3_master import master_inputs  # noqa: E402
from cma_vpa.training.stage4_policy import PolicyTrainer  # noqa: E402
from cma_vpa.training.stage5_dagger import rollout  # noqa: E402

CPU = torch.device("cpu")
TEST_PROFILE = replace(
    PL.PROFILES["smoke"],
    cells=((2, "W0", 0), (4, "W1", 1), (2, "W2", 1), (4, "W0", 0)), t_max=8.0,
    s1_steps=60, s2_steps=40, s3_steps=60, s4_steps=120, s5_iters=1, s5_rollouts=2, s5_steps=20,
    rollout_t_max=2.5, log_every=20)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def episodes():
    eps = collect_episodes(3, n_agents=(2, 3), wind=("W0", "W1"), H=8, T_max=3.0, f_dec=30.0, seed=1)
    assert len(eps) == 3 and {e.N for e in eps} == {2, 3}
    return eps


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """One complete tiny run: collection, Stages 1-5 and the bundle."""
    out = tmp_path_factory.mktemp("t1run")
    summary = PL.run_pipeline(TEST_PROFILE, str(out), device="cpu", seed=0, workers=1, echo=False)
    return out, summary


class BarrierGuard:
    """Make every barrier entry point raise, wherever it was imported (used around training code)."""

    NAMES = [(margins, "reciprocal_shares"), (margins, "reciprocal_shares_reference"),
             (qp_solvers, "solve_stage_b_qp"), (qp_solvers, "stage_b_fixed"), (qp_solvers, "hildreth"),
             (qp_solvers, "project_box_halfspace"), (degg_flow, "guided_solve"),
             (degg_flow, "build_stage_a_polytope"), (native_qp, "project")]

    def __enter__(self):
        originals = {id(getattr(m, n)) for m, n in self.NAMES}
        self.saved = []

        def boom(*a, **k):
            raise AssertionError("a barrier function was evaluated inside training")

        for modname, mod in list(sys.modules.items()):
            if not modname.startswith("cma_vpa") or mod is None:
                continue
            for attr, val in list(vars(mod).items()):
                if callable(val) and id(val) in originals:
                    self.saved.append((mod, attr, val))
                    setattr(mod, attr, boom)
        assert len(self.saved) >= len(self.NAMES)
        return self

    def __exit__(self, *exc):
        for m, n, f in self.saved:
            setattr(m, n, f)
        return False


def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def sub(state: dict, prefix: str) -> dict:
    return {k: v for k, v in state.items() if k.startswith(prefix)}


# ---------------------------------------------------------------------------
# shards
# ---------------------------------------------------------------------------
def test_shard_roundtrip_ram_and_mmap(episodes, tmp_path):
    manifest = write_shard(str(tmp_path), "expert", episodes, meta={"note": "test"})
    files = sorted(os.listdir(tmp_path))
    assert list_shards(str(tmp_path)) == ["expert"] and Path(manifest).name == "expert.json"
    assert len(files) < 25 and all(f.endswith((".npy", ".json")) for f in files)     # contiguous arrays only
    m = json.loads(Path(manifest).read_text())
    assert m["episodes"] == 3 and m["rows"] == sum(e.T * e.N for e in episodes) and m["meta"]["note"] == "test"
    for mmap in (False, True):
        arr, man = read_shard(str(tmp_path), "expert", mmap=mmap)
        assert isinstance(arr["p"], np.memmap) == mmap
        back = arrays_to_episodes(arr, man["texts"])
        for a, b in zip(episodes, back):
            assert torch.equal(a.p, b.p) and torch.equal(a.v, b.v) and torch.equal(a.A, b.A)
            assert torch.equal(a.a_bar, b.a_bar) and torch.equal(a.flags, b.flags) and torch.equal(a.prim, b.prim)
            assert torch.equal(a.goals, b.goals) and torch.equal(a.yaw, b.yaw) and torch.equal(a.u_M, b.u_M)
            assert (a.u_g, a.dt, a.r_v, a.text) == (b.u_g, b.dt, b.r_v, b.text)
    arr, _ = episodes_to_arrays(episodes)
    assert all(a.flags["C_CONTIGUOUS"] for a in arr.values())
    data = T1Data.from_directory(str(tmp_path), CPU, text_dim=32, mmap=True)
    assert data.n_rows == m["rows"] and data.n_episodes == 3 and data.N_max == 3
    with pytest.raises(ValueError):
        (tmp_path / "expert.json").write_text(json.dumps({**m, "version": 99}))
        read_shard(str(tmp_path), "expert")


def test_t1data_reproduces_reference_batches(episodes):
    cfg = CloneConfig.tiny()
    data = T1Data.from_episodes(episodes, CPU, cfg.text_dim)
    ix = data.index()
    g = torch.Generator().manual_seed(0)
    rows = data.sample_rows(40, future=2, generator=g)
    assert bool((ix.row_t[rows] + 2 < data.t["T"].long()[ix.row_ep[rows]]).all())
    for shift in (0, 2):
        fr = data.render(rows, cfg.image_size, shift=shift)
        for k, r in enumerate(rows.tolist()):
            e, t, i = int(ix.row_ep[r]), int(ix.row_t[r]), int(ix.row_i[r])
            ref = render_frames(episodes[e], torch.tensor([t + shift]), cfg.image_size)[0, i]
            assert torch.allclose(fr[k], ref, atol=1e-6)
    S, rg = data.proprio(rows), data.rel_goal(rows)
    for k, r in enumerate(rows.tolist()):
        e, t, i = int(ix.row_ep[r]), int(ix.row_t[r]), int(ix.row_i[r])
        assert torch.allclose(S[k], proprio_batch(episodes[e], torch.tensor([t]))[0, i], atol=1e-6)
        assert torch.allclose(rg[k], rel_goal_batch(episodes[e], torch.tensor([t]))[0, i], atol=1e-6)

    # team tensors against cma_vpa.training.common.team_batch, and cached latents against re-encoding
    clone = build_clone(cfg).eval()
    data.set_latents(data.encode(clone.encoder, cfg.image_size), data.encode_milestones(clone.encoder, cfg.image_size))
    e, t = data.sample_teams(6, future=3, generator=g)
    tb = data.team_batch(e, t, cfg)
    ref = team_batch([(episodes[int(a)], torch.tensor([int(b)])) for a, b in zip(e, t)], cfg, CPU)
    assert tb.frames is None and tb.z_future is None
    assert torch.equal(tb.present, ref.present) and torch.equal(tb.u_g, ref.u_g) and torch.equal(tb.u_M, ref.u_M)
    assert torch.equal(tb.prim, ref.prim) and torch.equal(tb.A, ref.A) and torch.equal(tb.a_bar, ref.a_bar)
    assert torch.allclose(tb.S, ref.S, atol=1e-6) and torch.allclose(tb.rel_goal, ref.rel_goal, atol=1e-6)
    assert torch.allclose(tb.c_text, ref.c_text)
    with torch.no_grad():
        a, b = master_inputs(clone, tb), master_inputs(clone, ref)
    for key in ("x_hat", "sigma", "z_goal", "z", "z_hat"):
        assert torch.allclose(a[key], b[key], atol=1e-5), key
    assert torch.equal(a["codes"], b["codes"])
    # a future offset attaches the target latents at t + future and nothing else changes
    tf = data.team_batch(e, t, cfg, future=3)
    rows_f, _ = data.team_rows(e, t + 3)
    assert torch.equal(tf.z_future[tf.present], data.z[rows_f][tf.present]) and torch.equal(tf.z, tb.z)


def test_adding_a_shard_keeps_indices_and_texts(episodes):
    data = T1Data.from_episodes(episodes[:2], CPU, 32)
    r0, a0 = data.n_rows, data.n_agents
    data.add_episodes(episodes[2:], "dagger_00")
    assert data.shard_names == ["memory", "dagger_00"]
    assert data.n_rows == r0 + episodes[2].T * episodes[2].N and data.n_agents == a0 + episodes[2].N
    back = data.to_episodes()
    assert len(back) == 3 and torch.equal(back[2].p, episodes[2].p) and back[2].text == episodes[2].text
    assert int(data.t["row0"][2]) == r0 and int(data.t["agent0"][2]) == a0
    with pytest.raises(RuntimeError):
        data.team_batch(torch.tensor([0]), torch.tensor([0]), CloneConfig.tiny())     # latents not installed


# ---------------------------------------------------------------------------
# invariants and presets
# ---------------------------------------------------------------------------
def test_stage1_batch_rule_of_lemma1():
    assert PL.check_stage1_batch(257, 256) and PL.check_stage1_batch(512, 256)
    with pytest.raises(ValueError, match="d \\+ 1 = 257"):
        PL.check_stage1_batch(256, 256)
    with pytest.warns(RuntimeWarning, match="smoke profile only"):
        assert PL.check_stage1_batch(16, 32, allow_small=True) is False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert PL.check_stage1_batch(33, 32, allow_small=True)


def test_ncp_l4_preset_respects_section_4_8():
    P = PL.PROFILES["ncp-l4"]
    d = CloneConfig().latent_dim
    assert not P.tiny and not P.allow_small_batch and P.s1_batch == 512 >= d + 1
    assert P.plan_dropout == 0.1 and P.target_encoder == "ema" and P.T_M == 1.0 and P.stage_a
    assert P.amp == "auto" and P.tf32
    jobs = PL.collect_grid(P, seed=0)
    assert {j["n_agents"] for j in jobs} == {2, 4, 8} and {j["wind"] for j in jobs} == {"W0", "W1", "W2"}
    cells = {}
    for j in jobs:
        cells[(j["n_agents"], j["wind"], j["u_g"])] = cells.get((j["n_agents"], j["wind"], j["u_g"]), 0) + 1
    assert len(cells) == 18 and set(cells.values()) == {P.episodes_per_cell}        # balanced, both passing sides
    assert len({j["seed"] for j in jobs}) == len(jobs)
    smoke = PL.PROFILES["smoke"]
    assert smoke.tiny and smoke.allow_small_batch
    sides = [j["u_g"] for j in PL.collect_grid(smoke)]
    assert sides.count(0) == sides.count(1)


def test_table3_parameter_count_is_exact():
    clone = ClonePolicy(CloneConfig())
    budget = PL.check_table3(clone)
    assert budget["table3_total"] == PL.TABLE3_TOTAL == 18_669_514 == sum(TABLE3_BUDGET.values())
    clone.selector.mlp[-1] = torch.nn.Linear(384, 7)                # one more primitive: 316,806 -> 317,191
    with pytest.raises(RuntimeError, match="Table 3"):
        PL.check_table3(clone)
    assert PL.check_table3(build_clone(CloneConfig.tiny()), tiny=True)["table3_total"] > 0


def test_covariance_spectrum_and_lemma1_bound():
    g = torch.Generator().manual_seed(0)
    d, B = 16, 4096
    # a whitened batch, C = diag(sd^2) with sd >= 1.05, mixed by a small rotation: the premise of Lemma 1 holds
    q, _ = torch.linalg.qr(torch.randn(B, d, generator=g, dtype=torch.float64))
    q = q - q.mean(0, keepdim=True)
    q, _ = torch.linalg.qr(q)
    sd = 1.05 + 0.5 * torch.rand(d, generator=g, dtype=torch.float64)
    skew = torch.randn(d, d, generator=g, dtype=torch.float64)
    Z = math.sqrt(B - 1) * q * sd @ torch.linalg.matrix_exp(2e-3 * (skew - skew.T))
    s = PL.covariance_spectrum(Z)
    assert s["var"] == 0.0 and s["rank_possible"] and s["lemma1_premise"] and s["cov"] > 0
    assert s["lambda_min"] >= s["lemma1_bound"] > 0                # Lemma 1
    assert math.isclose(s["lambda_min"], float(torch.linalg.eigvalsh(torch.cov(Z.T))[0]), rel_tol=1e-9)
    # sampling noise alone breaks the premise (threshold of order 1/d^2): the bound stays valid but is vacuous
    r = PL.covariance_spectrum(1.1 * torch.randn(B, d, generator=g))
    assert r["var"] == 0.0 and not r["lemma1_premise"]
    assert r["lambda_min"] >= r["lemma1_bound"] and r["lemma1_bound"] < 0 < r["lambda_min"]
    assert PL.covariance_spectrum(torch.randn(8, 16, generator=g))["rank_possible"] is False
    assert PL.covariance_spectrum(torch.randn(8, 16, generator=g))["lambda_min"] < 1e-9     # rank <= B - 1


def test_precision_policy_islands():
    off = PL.Precision(CPU, "auto")
    assert off.amp == "off" and not off.tf32
    with pytest.raises(ValueError):
        PL.Precision(CPU, "fp8")
    prec = PL.Precision(CPU, "bf16")
    lin = torch.nn.Linear(8, 8)
    x = torch.randn(4, 8)
    with prec.autocast():
        assert lin(x).dtype == torch.bfloat16
        with prec.exact():
            assert lin(x).dtype == torch.float32               # autocast is off inside the island
        assert lin(x).dtype == torch.bfloat16
    assert lin(x).dtype == torch.float32
    assert "RVQ" in prec.describe()["exact_islands"]


def test_assert_frozen_and_fingerprint():
    lin = torch.nn.Linear(3, 3)
    with pytest.raises(RuntimeError):
        PL.assert_frozen(lin)
    before = PL.fingerprint(lin)
    PL.freeze(lin)
    PL.assert_frozen(lin)
    assert PL.fingerprint(lin) == before
    with torch.no_grad():
        lin.weight.add_(1e-6)
    assert PL.fingerprint(lin) != before


# ---------------------------------------------------------------------------
# the smoke pipeline
# ---------------------------------------------------------------------------
def test_pipeline_runs_all_stages_and_losses_fall(run_dir):
    out, summary = run_dir
    for stage in ("collect", "stage1", "cache", "stage2", "stage3", "stage4", "stage5", "bundle"):
        assert stage in summary, stage
    assert summary["collect"]["episodes"] == 4 and summary["collect"]["episodes_per_side"] == [2, 2]
    assert summary["collect"]["handedness_label_agreement"] == 1.0
    for stage in ("stage1", "stage3", "stage4"):
        t = summary[stage]["loss"]
        assert t["decreased"] and math.isfinite(t["first"]) and math.isfinite(t["last"]), (stage, t)
    assert math.isfinite(summary["stage2"]["loss"]["last"]) and summary["stage2"]["snr_db"] > 10.0
    assert summary["stage5"]["stage_a"] and summary["stage5"]["collisions"] == 0
    assert all(math.isfinite(v) for pair in summary["stage5"]["loss"]["per_iteration"] for v in pair)
    for name in ("stage1", "stage2", "stage3", "stage4", "stage5"):
        assert (out / "ckpt" / f"{name}.pt").exists()
    assert (out / "bundle.pt").exists() and (out / "config.json").exists()
    # metrics: JSON lines with the Stage-1 diagnostics of Lemma 1
    recs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    s1 = [r for r in recs if r["stage"] == "stage1" and "lambda_min" in r]
    assert s1 and all(k in s1[0] for k in ("loss", "pred", "var", "cov", "lambda_min", "lemma1_bound", "batch"))
    assert {r["stage"] for r in recs} >= {"collect", "stage1", "stage2", "stage3", "stage4", "stage5", "bundle"}
    s5 = [r for r in recs if r["stage"] == "stage5" and "beta" in r]
    assert s5 and s5[0]["stage_a_backend"] == ("native" if native_qp.available() else "torch")
    # data: a few contiguous files, expert and DAgger shards, no image files
    files = os.listdir(out / "data")
    assert set(list_shards(str(out / "data"))) == {"expert", "dagger_00"}
    assert len(files) < 60 and all(f.endswith((".npy", ".json")) for f in files)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["precision"]["autocast"] == "off" and cfg["profile"]["name"] == "smoke"


def test_freezing_order_and_persisted_statistics(run_dir):
    out, _ = run_dir
    ck = {k: load_checkpoint(str(out / "ckpt" / f"stage{k}.pt")) for k in range(1, 6)}
    bundle = load_checkpoint(str(out / "bundle.pt"))
    c = {k: v["clone"] for k, v in ck.items()}
    # Stage 1 freezes E_psi, P_omega (and Emb(u)): identical in every later checkpoint and in the bundle
    for prefix in ("encoder.", "predictor.", "prim_emb."):
        for k in range(2, 6):
            assert same(sub(c[1], prefix), sub(c[k], prefix)), (prefix, k)
        assert same(sub(c[1], prefix), sub(bundle["clone"], prefix))
    # Stage 2 trains and then freezes P_bus and the codebooks
    for prefix in ("bus.", "rvq."):
        assert not same(sub(c[1], prefix), sub(c[2], prefix))
        for k in range(3, 6):
            assert same(sub(c[2], prefix), sub(c[k], prefix)), (prefix, k)
    # Stage 3 trains the master and P_c and freezes them
    assert not same(sub(c[2], "text_proj."), sub(c[3], "text_proj."))
    assert same(sub(c[3], "text_proj."), sub(c[5], "text_proj.")) and same(ck[3]["master"], ck[5]["master"])
    assert same(ck[3]["master"], bundle["master"])
    # Stages 4 and 5 train the selector and v_theta
    for prefix in ("selector.", "field."):
        assert not same(sub(c[3], prefix), sub(c[4], prefix)) and not same(sub(c[4], prefix), sub(c[5], prefix))
    # gamma_bar* and the standardization statistics are fixed by Stage 1 and travel with the bundle
    calib = ck[1]["calib"]
    assert calib["gamma_star"] > 0 and "ema_encoder" in ck[1]
    for k in range(1, 6):
        assert math.isclose(float(c[k]["gamma_star"]), calib["gamma_star"], rel_tol=1e-6)
        assert torch.equal(c[k]["mu_z"], calib["mu_z"]) and torch.equal(c[k]["mu_s"], calib["mu_s"])
        assert torch.equal(c[k]["sd_s"], calib["sd_s"])
    assert bool((calib["sd_s"] >= torch.tensor(PROPRIO_STD_FLOOR) - 1e-7).all())      # floored proprio scale
    assert math.isclose(bundle["calib"]["gamma_star"], calib["gamma_star"], rel_tol=1e-6)
    assert torch.equal(bundle["calib"]["mu_z"], calib["mu_z"]) and torch.equal(bundle["calib"]["sd_s"], calib["sd_s"])
    assert float(ck[3]["master"]["gamma_star"]) == pytest.approx(calib["gamma_star"], rel=1e-6)
    assert ck[3]["stage3"]["target_encoder"] == "ema" and ck[3]["stage3"]["future_decisions"] == 30
    assert bundle["format"] == PL.BUNDLE_FORMAT and bundle["stage"] == 5 and bundle["profile"]["plan_dropout"] == 0.1


def test_resume_skips_finished_stages(run_dir):
    out, summary = run_dir
    mtimes = {p.name: p.stat().st_mtime_ns for p in (out / "ckpt").glob("stage?.pt")}
    again = PL.run_pipeline(TEST_PROFILE, str(out), device="cpu", seed=0, workers=1, resume=True, echo=False)
    assert again["collect"].get("reused") and again["cache"].get("reused")
    assert {p.name: p.stat().st_mtime_ns for p in (out / "ckpt").glob("stage?.pt")} == mtimes
    assert again["stage4"]["loss"] == summary["stage4"]["loss"]         # kept from the first run
    with pytest.raises(ValueError):
        PL.run_pipeline(TEST_PROFILE, str(out), device="cpu", stages=["stage9"], echo=False)


def test_deterministic_runs_are_bit_identical_and_stages_reseed(tmp_path):
    P = replace(TEST_PROFILE, cells=((2, "W0", 0), (2, "W1", 1)), t_max=5.0, s1_steps=8, s2_steps=40, s3_steps=10,
                log_every=0)
    stages = ("collect", "stage1", "cache", "stage2", "stage3")
    was = torch.are_deterministic_algorithms_enabled()
    try:
        PL.run_pipeline(P, str(tmp_path / "a"), device="cpu", seed=3, stages=stages, echo=False, deterministic=True)
        # the second run stops after Stage 1 and resumes: each stage is seeded from (seed, stage) alone
        PL.run_pipeline(P, str(tmp_path / "b"), device="cpu", seed=3, stages=stages[:2], echo=False,
                        deterministic=True)
        PL.run_pipeline(P, str(tmp_path / "b"), device="cpu", seed=3, stages=stages, echo=False, resume=True,
                        deterministic=True)
    finally:
        torch.use_deterministic_algorithms(was)
    a = load_checkpoint(str(tmp_path / "a" / "ckpt" / "stage3.pt"))
    b = load_checkpoint(str(tmp_path / "b" / "ckpt" / "stage3.pt"))
    assert same(a["clone"], b["clone"]) and same(a["master"], b["master"])
    assert json.loads((tmp_path / "a" / "config.json").read_text())["deterministic"] is True
    log = PL.MetricLog(tmp_path / "m.jsonl", echo=False)
    run = PL.Run(P=P, out=tmp_path / "c", data_dir=tmp_path / "a" / "data", device=CPU,
                 prec=PL.Precision(CPU, "off"), log=log, seed=3)
    run.reseed("stage2")
    first = torch.rand(4, generator=run.g)
    torch.rand(100, generator=run.g)
    run.reseed("stage2")
    assert torch.equal(torch.rand(4, generator=run.g), first)
    run.reseed("stage3")
    assert not torch.equal(torch.rand(4, generator=run.g), first)
    log.close()


COLLECT_PROFILE = replace(PL.PROFILES["smoke"], cells=((2, "W0", 0), (2, "W1", 1)), episodes_per_cell=4, t_max=2.0)


def _collect_jobs(P=COLLECT_PROFILE, seed=0, **change):
    jobs = PL.collect_grid(P, seed)
    for j in jobs:
        j.update(H=32, t_max=P.t_max, f_dec=P.f_dec, v_h=P.v_h, **change)
    return jobs


def _collect_run(tmp_path, workers, name):
    log = PL.MetricLog(tmp_path / name / "metrics.jsonl", echo=False)
    return PL.Run(P=COLLECT_PROFILE, out=tmp_path / name, data_dir=tmp_path / name / "data", device=CPU,
                  prec=PL.Precision(CPU, "off"), log=log, seed=0, workers=workers)


def _walk(obj):
    yield obj
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v)


def test_collection_worker_returns_no_torch_objects():
    """What crosses the process pool: NumPy arrays and Python scalars only, so no tensor storage is shared."""
    job = _collect_jobs()[1]
    rng = torch.get_rng_state()
    res = PL._collect_one(job)
    assert torch.equal(torch.get_rng_state(), rng)              # the caller's global RNG is left alone
    assert not any(torch.is_tensor(o) for o in _walk(res))
    assert b"torch" not in bytes(ForkingPickler.dumps(res))     # no torch reduction is used at all
    arrays = {k: v for k, v in res["episode"].items() if isinstance(v, np.ndarray)}
    assert set(arrays) == {"p", "v", "a_bar", "flags", "A", "prim", "goals", "yaw", "u_M"}
    ep = PL._episode_from_numpy(res["episode"])
    assert ep.p.dtype == torch.float64 and ep.flags.dtype == torch.uint8 and ep.prim.dtype == torch.int64
    assert ep.A.dtype == torch.float32 and ep.T == res["meta"]["decisions"] > 0
    again = PL._collect_one(job)                                # the job alone fixes the episode
    assert all(np.array_equal(arrays[k], again["episode"][k]) for k in arrays)


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts open file descriptors through /proc")
def test_parallel_collection_keeps_no_descriptors_and_matches_serial(tmp_path):
    """The NCP failure: tensors returned through the pool kept one open descriptor each in the parent."""
    jobs = _collect_jobs()
    par = _collect_run(tmp_path, 2, "par")
    before = len(os.listdir("/proc/self/fd"))
    res = PL.run_collection_jobs(par, jobs)
    held = len(os.listdir("/proc/self/fd"))
    # the 8 episodes carry 72 arrays; as tensors they kept 72 descriptors open while the results lived
    assert held - before <= 4, (before, held)
    ser = PL.run_collection_jobs(_collect_run(tmp_path, 1, "ser"), jobs)
    meta = lambda rs: json.dumps([r["meta"] for r in rs], sort_keys=True)      # NaN makespans compare as text
    assert meta(res) == meta(ser)
    for a, b in zip(res, ser):
        assert a["episode"].keys() == b["episode"].keys()
        for k, v in a["episode"].items():
            assert np.array_equal(v, b["episode"][k]) if isinstance(v, np.ndarray) else v == b["episode"][k]
    par.log.close()
    ev = [json.loads(line) for line in (tmp_path / "par" / "metrics.jsonl").read_text().splitlines()]
    prog = [e for e in ev if e.get("event") == "progress"]
    assert prog and prog[-1]["done"] == prog[-1]["total"] == len(jobs) and prog[-1]["workers"] == 2
    assert [e["done"] for e in prog] == sorted(e["done"] for e in prog)


def test_failing_collection_job_stops_the_pool(tmp_path):
    """A job that raises ends the collection with its own error instead of leaving the run waiting."""
    jobs = _collect_jobs()[:3]
    jobs[1]["wind"] = "W9"
    t0 = time.time()
    with pytest.raises(ValueError, match="unknown wind"):
        PL.run_collection_jobs(_collect_run(tmp_path, 2, "bad"), jobs)
    assert time.time() - t0 < 120


def test_collect_progress_lines():
    lines, events = [], []

    class Log:
        def say(self, stage, text):
            lines.append(text)

        def write(self, stage, **kv):
            events.append(kv)

    class FakeRun:
        log = Log()

    meta = {"success": True, "decisions": 10, "n_agents": 2}
    prog = PL.CollectProgress(FakeRun(), 25, 4, every_s=1e9)
    for _ in range(25):
        prog.add(meta)
        prog.maybe_log()
    assert [e["done"] for e in events] == [3, 6, 9, 12, 15, 18, 21, 24, 25]        # every 10 % and the end
    last = lines[-1]
    assert last.startswith("25/25 episodes (100%)") and "ETA 0s" in last and "500 agent-decisions" in last
    assert events[-1]["expert_success"] == 1.0 and events[-1]["agent_decisions"] == 500
    lines.clear(), events.clear()
    idle = PL.CollectProgress(FakeRun(), 10, 4, every_s=0.05)
    idle.maybe_log()
    assert not lines                                         # nothing due yet
    time.sleep(0.06)
    assert idle.timeout() == 0.05                            # the timed line is due now
    idle.maybe_log()
    assert lines == [lines[0]] and "waiting for the first episode" in lines[0] and events[0]["eta_s"] is None
    assert PL._hms(3725) == "1h02m05s" and PL._hms(192) == "3m12s" and PL._hms(9.6) == "10s"


def test_bundle_loads_and_is_validated(run_dir, tmp_path):
    out, _ = run_dir
    clone, master, meta = PL.load_bundle(str(out / "bundle.pt"))
    assert not clone.training and not master.training and meta["tiny"] and meta["stage"] == 5
    assert float(clone.gamma_star) == pytest.approx(meta["calib"]["gamma_star"])
    assert float(master.gamma_star) == pytest.approx(float(clone.gamma_star), rel=1e-6)
    # a Stage 3-5 checkpoint of the stage scripts loads too; a Stage-1 checkpoint has no master
    PL.load_bundle(str(out / "ckpt" / "stage4.pt"))
    with pytest.raises(ValueError, match="master"):
        PL.load_bundle(str(out / "ckpt" / "stage1.pt"))
    bad = load_checkpoint(str(out / "bundle.pt"))
    bad["version"] = 99
    torch.save(bad, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="unsupported"):
        PL.load_bundle(str(tmp_path / "bad.pt"))


# ---------------------------------------------------------------------------
# Stages 1-4 never evaluate the barrier; Stage 4 sees nothing from the future
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def staged(run_dir, tmp_path_factory):
    """The data and the frozen modules of the finished run, for step-level checks."""
    out, _ = run_dir
    cfg = CloneConfig.tiny()
    data = T1Data.from_directory(str(out / "data"), CPU, cfg.text_dim, names=["expert"])
    ck = load_checkpoint(str(out / "ckpt" / "stage3.pt"))
    clone = build_clone(cfg, ck["clone"])
    master = build_master(cfg, ck["master"], PL.MasterConfig(**ck["master_config"]))
    PL.freeze(clone, master)
    data.set_latents(data.encode(clone.encoder, cfg.image_size), data.encode_milestones(clone.encoder, cfg.image_size))
    return out, cfg, data, clone, master


def test_training_stages_never_call_the_barrier(run_dir, tmp_path):
    out, _ = run_dir
    P = replace(TEST_PROFILE, s1_steps=3, s2_steps=3, s3_steps=3, s4_steps=3, log_every=0)
    prec = PL.Precision(CPU, "off")
    log = PL.MetricLog(tmp_path / "m.jsonl", echo=False)
    run = PL.Run(P=P, out=tmp_path, data_dir=out / "data", device=CPU, prec=prec, log=log)
    data = T1Data.from_directory(str(out / "data"), CPU, run.clone_config().text_dim, names=["expert"])
    with BarrierGuard():
        PL.stage1_representation(run, data)
        ck1, _, clone1 = PL._load_stage(run, "stage1")
        PL.build_latent_cache(run, data, clone1, ck1["ema_encoder"])
        PL.stage2_bus(run, data)
        PL.stage3_master(run, data)
        PL.stage4_policy(run, data)
    log.close()
    assert set(run.summary) >= {"stage1", "cache", "stage2", "stage3", "stage4"}


def test_stage4_conditions_only_on_the_present(staged):
    out, cfg, data, clone, master = staged
    args = PL._Args(3e-4, 0.05, 1.0, 1.0, 0.1)
    tr = PolicyTrainer(clone, master, args, CPU, torch.Generator().manual_seed(0))
    g = torch.Generator().manual_seed(3)
    e, t = data.sample_teams(8, future=40, generator=g)
    # (1) a batch that carries future latents is refused
    with pytest.raises(RuntimeError, match="future"):
        tr.loss(data.team_batch(e, t, cfg, future=5))
    # (2) the plan conditioning passes through the frozen master and the RVQ (uplink and plan quantization)
    calls = {"master": 0, "rvq": 0}
    h1 = master.register_forward_hook(lambda *a: calls.__setitem__("master", calls["master"] + 1))
    enc = clone.rvq.encode
    clone.rvq.encode = lambda x: (calls.__setitem__("rvq", calls["rvq"] + 1), enc(x))[1]
    try:
        base = float(tr.evaluate([data.team_batch(e, t, cfg)], seed=5))
    finally:
        h1.remove()
        clone.rvq.encode = enc
    assert calls == {"master": 1, "rvq": 2} and math.isfinite(base)
    # (3) destroying every latent later than t (and all target-encoder latents) changes nothing
    ix = data.index()
    z_saved = data.z.clone()
    t_last = torch.full((data.n_episodes,), -1, dtype=torch.long)       # latest sampled snapshot per episode
    t_last.scatter_reduce_(0, e, t, reduce="amax")
    later = (t_last[ix.row_ep] >= 0) & (ix.row_t > t_last[ix.row_ep])
    assert int(later.sum()) > 0
    data.z[later] = float("nan")
    data.z_target = torch.full_like(z_saved, float("nan"))
    try:
        poisoned = float(tr.evaluate([data.team_batch(e, t, cfg)], seed=5))
    finally:
        data.z, data.z_target = z_saved, None
    assert poisoned == base
    # (4) only the Stage-4 modules are trainable
    trainable = {n.split(".")[0] for n, p in clone.named_parameters() if p.requires_grad}
    assert trainable == {"selector", "mode_emb", "field", "plan_decoder"} | ({"goal_token"} if clone.goal_token else set())
    assert not any(p.requires_grad for p in master.parameters())
    tr.enable()
    before = {k: v.clone() for k, v in clone.state_dict().items()}
    with BarrierGuard():
        h = tr.step(data.team_batch(e, t, cfg))
    assert math.isfinite(h["loss"])
    after = clone.state_dict()
    for prefix in ("encoder.", "predictor.", "bus.", "rvq.", "text_proj.", "prim_emb."):
        assert same(sub(before, prefix), sub(after, prefix))
    assert not same(sub(before, "field."), sub(after, "field."))
    PL.freeze(clone)


def test_stage3_targets_come_from_the_ema_encoder(run_dir, staged):
    out, cfg, data, clone, master = staged
    ck1 = load_checkpoint(str(out / "ckpt" / "stage1.pt"))
    ema = PL._ema_encoder(cfg, ck1["ema_encoder"], CPU)
    z_cached = torch.from_numpy(np.load(out / "cache" / "z_target.npy"))
    rows = torch.arange(0, data.n_rows, 97)
    assert torch.allclose(z_cached[rows], data.encode(ema, cfg.image_size, rows), atol=1e-5)
    z_online = torch.from_numpy(np.load(out / "cache" / "z.npy"))
    assert torch.allclose(z_online[rows], data.z[rows], atol=1e-5)
    assert float((z_cached - z_online).abs().max()) > 1e-4                        # the two encoders differ


def test_mixed_precision_path_keeps_exact_islands_fp32(staged):
    """bfloat16 autocast (CPU here, CUDA on the L4): losses finite, quantization identical to the FP32 path."""
    out, cfg, data, clone, master = staged
    args = PL._Args(3e-4, 0.05, 1.0, 1.0, 0.1)
    prec = PL.Precision(CPU, "bf16")
    g = torch.Generator().manual_seed(4)
    e, t = data.sample_teams(6, generator=g)
    tb = data.team_batch(e, t, cfg)
    with torch.no_grad(), prec.autocast():
        with prec.exact():
            inside = master_inputs(clone, tb)
    with torch.no_grad():
        plain = master_inputs(clone, tb)
    assert torch.equal(inside["codes"], plain["codes"]) and torch.equal(inside["x_hat"], plain["x_hat"])
    assert inside["x_hat"].dtype == torch.float32
    tr = PolicyTrainer(clone, master, args, CPU, torch.Generator().manual_seed(0), precision=prec)
    loss, terms, _ = tr.loss(tb)
    assert loss.dtype == torch.float32 and bool(torch.isfinite(loss))
    ref = PolicyTrainer(clone, master, args, CPU, torch.Generator().manual_seed(0))
    loss_ref, _, _ = ref.loss(tb)
    assert float(loss.detach()) == pytest.approx(float(loss_ref.detach()), rel=0.1)   # same objective, reduced precision
    assert all(p.dtype == torch.float32 for p in clone.parameters())
    PL.freeze(clone)


# ---------------------------------------------------------------------------
# trained-network evaluation
# ---------------------------------------------------------------------------
def test_sitl_demo_runs_a_bundle_behind_the_packet_bus(run_dir, capsys):
    out, _ = run_dir
    bundle = str(out / "bundle.pt")
    r = run_sitl_demo.main(["--checkpoint", bundle, "--agents", "4", "--t-max", "1.2", "--episodes", "2"])
    assert len(r) == 2
    for ep in r:
        tm, sa = ep["timing"], ep["stage_a"]
        assert ep["max_uplink"] == 35 and ep["max_downlink"] == 36                  # Table 1 payloads
        assert ep["decisions"] == len(tm["network_ms"]) == len(tm["qp_ms"]) > 20
        assert sa["decisions"] == ep["decisions"] and sa["guided"] + sa["unguided"] == 4 * sa["decisions"]
        assert sa["backend"] == ("native" if native_qp.available() else "torch")
        assert ep["heard_per_cycle"][0] == 4          # a reused master hears the new mission from its first cycle
        assert 4 * 120 <= ep["agent_ticks"] <= 4 * 121 and ep["collisions"] == 0 and "u_g" in ep
        assert ep["_iv"].numel() + ep["braking_ticks"] == ep["agent_ticks"]
    text = capsys.readouterr().out
    assert "trained networks" in text and "T_dec split" in text and "Stage-A QP" in text
    # V0: no guidance, no QP time
    v0 = run_sitl_demo.main(["--checkpoint", bundle, "--agents", "2", "--t-max", "0.5", "--no-stage-a"])[0]
    assert v0["stage_a"]["decisions"] == 0 and max(v0["timing"]["qp_ms"]) == 0.0
    # independent per-agent modes: no master, no downlink, null plan, tokens drawn from {0, 1}
    ind = run_sitl_demo.main(["--checkpoint", bundle, "--agents", "8", "--t-max", "0.3", "--mode", "independent",
                              "--seed", "3"])[0]
    assert ind["downlinks"] == 0 and ind["master_cycles"] == 0 and set(ind["modes"]) == {0, 1}
    clone, _, _ = run_sitl_demo.load_networks(bundle)
    assert not bool(clone.bridge.valid(0.3).any())
    with pytest.raises(SystemExit):
        run_sitl_demo.main(["--policy", "learned"])


def test_proprio_scale_is_floored():
    g = torch.Generator().manual_seed(0)
    S = torch.zeros(4096, 13)
    S[:, 0] = 0.3 * torch.randn(4096, generator=g)              # excited channel: its own deviation
    S[:, 2] = 1e-4 * torch.randn(4096, generator=g)             # barely excited by the expert: the floor
    S[:, 7] = 4e-4 * torch.randn(4096, generator=g)             # altitude error: the floor of 0.5 m
    S[:, 9] = -1.0                                              # constant: unscaled
    sd = proprio_scale(S)
    assert sd[0] == pytest.approx(0.3, rel=0.05)
    assert sd[2] == pytest.approx(PROPRIO_STD_FLOOR[2]) and sd[7] == pytest.approx(PROPRIO_STD_FLOOR[7])
    assert sd[9] == 1.0 and sd[10] == 1.0
    # one centimetre per second of vertical drift is a small input, not tens of standard deviations
    assert abs(0.01 / 8.0 / float(sd[2])) < 0.05
    assert float(proprio_scale(S, None)[2]) == pytest.approx(1e-3)      # numerical guard only


def test_closed_loop_inputs_match_the_recorded_training_inputs(staged):
    """S_t and the goal offset a trained clone sees in closed loop are the ones rebuilt from the recorded rows."""
    out, cfg, data, clone, master = staged
    seen = {"S": [], "rg": []}
    decide = clone.decide

    def spy(frames, s_t, rel_goal, now, **kw):
        seen["S"].append(s_t.clone())
        seen["rg"].append(rel_goal.clone())
        return decide(frames, s_t, rel_goal, now, **kw)

    clone.decide = spy
    try:
        ep, res = rollout(clone, master, n_agents=2, wind="W1", seed=4, beta=0.0, T_max=0.8, f_dec=30.0,
                          text=PL.INSTRUCTIONS[0], stage_a=True)
    finally:
        del clone.decide
    assert ep is not None and len(seen["S"]) >= ep.T >= 10
    rec = T1Data.from_episodes([ep], CPU, cfg.text_dim)
    rows = torch.arange(rec.n_rows)
    S_on = torch.cat(seen["S"][:ep.T]).cpu()
    S_off = rec.proprio(rows)
    keep = [j for j in range(13) if j != 10]                    # slot 10 is sigma_bar, not recorded (0 in the data)
    assert torch.allclose(S_on[:, keep], S_off[:, keep], atol=1e-5)
    assert float(S_on[2:, 3:7].abs().max()) > 0                 # a_bar is the dispatched setpoint, not a placeholder
    assert torch.allclose(torch.cat(seen["rg"][:ep.T]).cpu(), rec.rel_goal(rows), atol=1e-4)


def test_learned_master_resets_sequence_state_between_missions(staged):
    out, cfg, data, clone, master = staged
    assert master.uplink_filter.accept(0, 500)
    master.seq = 77
    LearnedMaster(master, clone.rvq, torch.zeros(1, cfg.text_proj_dim), torch.zeros(2, cfg.latent_dim))
    assert master.seq == 0 and master.uplink_filter.accept(0, 1)


def test_eval_suite_t1_writes_the_hypothesis_report(run_dir, tmp_path):
    out, _ = run_dir
    report = run_sitl_demo.main(["--checkpoint", str(out / "bundle.pt"), "--eval-suite", "t1", "--episodes", "1",
                                 "--episodes-r0", "1", "--episodes-diag", "1", "--episodes-tight", "1",
                                 "--tight-cells", "n8w2", "--bench-episodes", "1", "--bench-decisions", "30",
                                 "--workers", "1", "--t-max", "0.6", "--with-expert", "--eval-out", str(tmp_path)])
    rows = report["results"]
    cells = [(r["cell"], r["variant"]) for r in rows]
    assert cells == [("T1 N=8 W1", v) for v in ("V1", "V0", "IND", "V1_FP16", "V1_FRESH", "EXP", "R0")] + \
        [("N=2 exact antipodal W0", v) for v in ("V1", "V0", "IND")] + [("T1 N=8 W2", v) for v in ("V1", "V0")]
    need = ("SR", "CR", "CR_ucb95", "CR_feasible", "episodes_stage_b_feasible", "stall_rate", "d_min_min",
            "makespan_mean", "stage_b_intervention_mean", "stage_b_intervention_p95", "stage_b_active_ticks",
            "stage_b_active_fraction", "stage_b_intervention_active_median", "fallback_onsets",
            "fallback_in_envelope_fraction", "psi0_min_before_fallback", "psi1_min_before_fallback", "rms_jerk",
            "switch_disc_median", "switch_disc_blend_median", "max_uplink_bytes", "max_downlink_bytes")
    by = {(r["cell"], r["variant"]): r for r in rows}
    for r in rows:
        assert all(k in r for k in need), (r["cell"], r["variant"])
        assert r["episodes"] == 1 and r["CR"] == 0.0 and r["episodes_stage_b_feasible"] == 1
        assert r["per_episode"][0]["seed"] == report["seed"]                    # paired seeds in every cell
    v1, v0 = by[("T1 N=8 W1", "V1")], by[("T1 N=8 W1", "V0")]
    assert v1["stage_a_qp_ms_p50"] > 0.0 and v0["stage_a_qp_ms_p50"] == 0.0
    assert v1["max_downlink_bytes"] == 36 and v1["max_uplink_bytes"] == 35
    assert by[("T1 N=8 W1", "IND")]["max_downlink_bytes"] == 0                 # no master, no downlink
    clone, _, _ = run_sitl_demo.load_networks(str(out / "bundle.pt"))
    assert by[("T1 N=8 W1", "V1_FP16")]["plan_bytes_out_of_band"] == 2 * clone.cfg.bus_dim
    assert by[("T1 N=8 W1", "R0")]["gate_max_inside"] <= 1
    # the committed prefix is pinned under V1: what is left at a switch is the interpolation between the grids
    assert v1["switch_disc_median"] < 0.5 * v0["switch_disc_median"]
    H = report["hypotheses"]
    assert set(H) == {"H1", "H2", "H3", "H4", "S1", "S2", "S3"}
    assert H["H4"]["payload"] == "pass" and H["H4"]["max_downlink_bytes"] == 36
    assert H["H1"]["T_dec"].startswith("underpowered")                         # too few decisions for a p99 bound
    assert H["H2"]["T1 N=8 W1"]["ucb_at_most_0.1pct"].startswith("underpowered")
    assert H["H2"]["T1 N=8 W1"]["zero_collisions_when_feasible"] == "pass"
    h1 = report["h1"]
    # one 0.6 s episode gives fewer than 30 decisions: the benchmark adds a second one
    assert h1["episodes"] == 2 and h1["decisions"] >= 30 and h1["team_batch"] == 8
    assert h1["single_clone"]["T_dec"]["n"] == h1["decisions"] and h1["team"]["T_dec"]["n"] == h1["decisions"]
    assert h1["single_clone"]["T_dec"]["p50"] > 0 and h1["team"]["t_E"]["p50"] > 0
    assert h1["stage_b_per_agent_ms"]["n"] > 50
    assert h1["stage_b_per_agent_ms"]["p50"] >= h1["stage_b_qp_ms"]["p50"] > 0
    t = h1["single_clone"]
    assert t["T_dec"]["p50"] == pytest.approx(t["t_E"]["p50"] + t["t_h_plus_t_P"]["p50"] + t["K_t_v"]["p50"]
                                              + t["K_t_PiA"]["p50"], rel=0.5)
    saved = json.loads((tmp_path / "eval_t1.json").read_text())
    assert saved["suite"] == "t1" and len(saved["results"]) == 12 and saved["bundle"]["stage"] == 5
    assert saved["hypotheses"]["H4"]["payload"] == "pass"
    md = (tmp_path / "eval_t1.md").read_text()
    for part in ("| T1 N=8 W1 | V1 |", "## Hypotheses", "**H2", "**H3", "**H4", "**S1", "**S2", "**S3",
                 "Latency budget (Table 7)", "T_dec** (Table 7)"):
        assert part in md, part


def _tensors_in(v) -> int:
    if torch.is_tensor(v):
        return 1
    if isinstance(v, dict):
        return sum(_tensors_in(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return sum(_tensors_in(x) for x in v)
    return 0


def test_eval_suite_workers_return_the_in_process_results(run_dir):
    """The suite's process pool returns NumPy and plain values only, and the same episodes as the serial path."""
    out, _ = run_dir
    args = run_sitl_demo.build_parser().parse_args(["--checkpoint", str(out / "bundle.pt"), "--agents", "2",
                                                    "--wind", "W0", "--t-max", "0.5", "--device", "cpu"])
    args.policy, args.stage_a, args.stall_window, args.episodes = "learned", True, 0.0, 1
    jobs = [{"cell": "c", "variant": "V1", "seed": s, "args": vars(args)} for s in (0, 1)]
    par = run_sitl_demo.run_suite_jobs(jobs, 2, args.checkpoint, "cpu")
    ser = run_sitl_demo.run_suite_jobs(jobs, 1, args.checkpoint, "cpu")
    for a, b in zip(par, ser):
        assert _tensors_in(a) == 0 and _tensors_in(b) == 0
        assert isinstance(a["_iv"], np.ndarray) and a["_iv"].dtype == np.float64
        ForkingPickler.dumps(a)
        assert a["seed"] == b["seed"] and a["decisions"] == b["decisions"] and a["d_min"] == pytest.approx(b["d_min"])
        assert np.allclose(a["_iv"], b["_iv"])


def test_unquantized_plans_replace_only_the_plan_of_a_downlink(staged):
    """V1_FP16 (H4): the plan vector comes out of band; mode token, milestone and validity still from the packet."""
    import copy

    out, cfg, data, clone0, master0 = staged
    clone, master = copy.deepcopy(clone0), copy.deepcopy(master0)
    N = 3
    g = torch.Generator().manual_seed(0)
    zg = torch.randn(N, 2, cfg.latent_dim, generator=g)
    c_text = torch.randn(1, cfg.text_dim, generator=g)
    z_now = torch.randn(N, cfg.latent_dim, generator=g)

    def delivered(plan_override=None):
        clone.reset_mission(c_text, milestone_latents=zg)
        clone.last_z = z_now.clone()
        if plan_override is not None:
            clone.on_downlink(msgs, 0.01, plan_override=plan_override)
        else:
            clone.on_downlink(msgs, 0.01)
        assert bool(clone.bridge.valid(0.02).all())
        return clone.bridge.read(0.02), clone.u_M.clone(), clone.tracker.m.clone()

    clone.reset_mission(c_text, milestone_latents=zg)
    clone.last_z = z_now.clone()
    lm = LearnedMaster(master, clone.rvq, clone.c_tilde, clone.tracker.active(clone.milestones),
                       generator=torch.Generator().manual_seed(1))
    msgs = lm.cycle(clone.uplinks(0.0), 0.0, clone.agent_ids, [1] * N)
    assert len(msgs) == N and all(len(m) == 36 for m in msgs) and lm.last_plan.shape == (N, cfg.bus_dim)
    kv_rvq, mode_rvq, mil_rvq = delivered()
    kv_fp16, mode_fp16, mil_fp16 = delivered(lm.last_plan.half().float())
    assert torch.equal(mode_rvq, mode_fp16) and torch.equal(mil_rvq, mil_fp16)      # from the packet either way
    assert any(not torch.allclose(a, b) for a, b in zip(kv_rvq.K, kv_fp16.K))      # another plan reached the bridge
    # an override equal to the RVQ decoding of the packets gives the same keys and values as the packets
    codes = torch.stack([torch.tensor(list(DownlinkPacket.unpack(m).code), dtype=torch.uint8) for m in msgs])
    ids = [DownlinkPacket.unpack(m).agent_id for m in msgs]
    plan = torch.zeros(max(ids) + 1, cfg.bus_dim)
    plan[ids] = clone.rvq.decode(codes).float().cpu()
    kv_same, _, _ = delivered(plan)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(kv_rvq.K, kv_same.K))
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(kv_rvq.V, kv_same.V))
