# Continuous Multi-Agent Vision-Predictor-Action (CMA-VPA)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23679374.svg)](https://doi.org/10.5281/zenodo.23679374)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue.svg)](LICENSE)
[![tests](https://github.com/ylee-sling/clone-VPA/actions/workflows/tests.yml/badge.svg)](https://github.com/ylee-sling/clone-VPA/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c.svg)](https://pytorch.org/)
[![Built on VPA](https://img.shields.io/badge/built%20on-Vision--Predictor--Action-6f42c1.svg)](https://github.com/ylee-sling/Vision-Predictor-Action)
[![Cite](https://img.shields.io/badge/cite-CITATION.cff-2ea44f.svg)](CITATION.cff)

Official open-source implementation of:

> **Dynamic Latent Cloning with Continuous Barrier Guidance: Multi-Agent Vision-Predictor-Action**  
> **Yeonseok Lee**  
> *SLING AI Inc., Incheon, Republic of Korea*  
> Email: ylee@sling.ai.kr  
> DOI: [https://doi.org/10.5281/zenodo.23679374](https://doi.org/10.5281/zenodo.23679374)  
> Built upon the single-agent foundation: [https://github.com/ylee-sling/Vision-Predictor-Action](https://github.com/ylee-sling/Vision-Predictor-Action)

CMA-VPA extends the single-agent [Vision-Predictor-Action](https://github.com/ylee-sling/Vision-Predictor-Action)
pipeline to teams of robots.

* A **PR-JEPA master** (1–5 Hz, off the critical path) reads a 35-byte quantized latent uplink from every
  agent, **samples one joint mode** and returns a quantized plan per agent over a 36-byte downlink.
* Each **clone** runs a decision chain of exactly **K + 3** network evaluations: ViT encoder, primitive
  selector, ensemble JEPA predictor and K flow-matching steps.
* A decentralized **CBF-DeGG-Flow** safety layer certifies forward invariance of the collision-free set. It
  combines reciprocal high-order barrier shares with explicit margins, flow-time endpoint projection
  (Stage A) and a 100 Hz knot projection (Stage B).
* The barrier never enters a training loss.

| Task | Agents | Action (d_a) | Safety geometry | Entry point |
|---|---|---|---|---|
| **T1** antipodal crossing | 4–16 quadrotors, wind W0 / W1 / W2 | velocity setpoint and yaw rate (4) | one sphere per vehicle; 22-byte broadcasts at 1 cm | `cma_vpa/envs/antipodal_crossing.py` |
| **T2** dual-arm assembly | 2 Franka Panda arms at a shared fixture | end-effector twist (v, ω) and gripper (7) | 5 spheres per hand (Remark 1); twist-space Stage B; one 22-byte packet per sphere at 1 mm | `cma_vpa/envs/dual_arm_assembly.py` |

---

## Installation

```bash
git clone https://github.com/ylee-sling/clone-VPA.git
cd clone-VPA
pip install -e .                  # torch >= 2.3, numpy >= 1.24
pip install -e ".[test]"          # + pytest, scipy (reference QP solver in the tests)
pip install -e ".[maniskill]"     # optional: ManiSkill3 + gymnasium (make_maniskill_env)
pip install -e ".[clip]"          # optional: transformers, for the frozen CLIP text encoder
```

Everything runs on CPU. On a machine without a GPU, `pip install torch --index-url
https://download.pytorch.org/whl/cpu` first, as the CI workflow does. The training scripts take `--device auto`,
which picks CUDA or MPS when available.

Stage A and Stage B of the safety layer have small C kernels (`cma_vpa/safety/stage_a_qp.c`,
`stage_b_qp.c`). They are compiled on first use with the system C compiler (`cc`, `gcc` or `clang`, `-O3`)
into one library and loaded through `ctypes`, so they need a compiler (`sudo apt-get install build-essential`)
and no extra Python package. Without a compiler, or with `CMA_VPA_NATIVE=0`, the PyTorch solvers run instead
and nothing else changes.

```bash
python -m cma_vpa.safety.native_build --build --bench    # compile, report, time one decision against PyTorch
```

## Repository layout

```
clone-VPA/
├── cma_vpa/
│   ├── comm/
│   │   ├── rvq.py               24-stage residual VQ (256 x 64 codebooks, zero codeword, Lemma 4, Prop. 5)
│   │   └── packet.py            Bit-exact uplink (35 B), downlink (36 B), safety (22 B) codecs, CRC-16/CCITT;
│   │                            configurable safety units (Table 1 cm for T1, mm for arm spheres)
│   ├── models/
│   │   ├── encoder.py           Siamese ViT-S/16 E_psi (width 384, depth 6, d = 256), text projection, EMA target
│   │   ├── selector.py          Primitive selector pi_phi^h (433 -> 384 -> 384 -> 6), milestone pointer, goal feature
│   │   ├── predictor.py         Ensemble P_omega (5 heads, 292 -> 512 -> 512 -> 256), sigma filter, H_val
│   │   ├── bridge.py            Plan tokens (Eq. 16) and the double-buffered K/V cache with null plan
│   │   ├── solver.py            CFM vector field v_theta (width 256, depth 4, 2 KV-cached cross-attention layers)
│   │   ├── master.py            Set-transformer J_Omega, Eq. (11) mode sampling, Eq. (12) plan ensemble
│   │   ├── clone.py             The K + 3 DECIDE chain with runtime depth audit, ONDOWNLINK, uplinks;
│   │   │                        CloneConfig.arm() for d_a = 7
│   │   └── budget.py            Closed-form parameter counts: Table 3 (18,669,514) and the arm clone (19,071,949)
│   ├── safety/
│   │   ├── params.py            Table 4 defaults (R_link = 32 m)
│   │   ├── hocbf.py             Braking-consistent HOCBF (Lemma 8, Eqs. 23-25)
│   │   ├── margins.py           Reciprocal shares with margins, inactivity certificates, R_com (Lemmas 12-15)
│   │   ├── qp_solvers.py        Lemma 18 closed form, grouped Hildreth + exact polish, Stage-B routing
│   │   ├── degg_flow.py         Stage A polytope and GUIDEDSOLVE (Algorithm 2, Lemma 17), native or PyTorch
│   │   ├── native_qp.py         Native Stage A and Stage B: auto-built C kernels (ctypes), PyTorch fallback
│   │   ├── stage_a_qp.c         C99 kernel: sparse Hildreth sweeps and the certified exact projection
│   │   ├── stage_b_qp.c         C99 kernel: Eq. (27) shares, Lemmas 12-15, Lemma 18, Hildreth + enumeration
│   │   ├── native_build.py      Command line: build and benchmark the kernel
│   │   ├── fallback.py          Jerk-optimal braking (Eq. 36), Prop. 9 envelope
│   │   ├── executor.py          100 Hz TICK (Algorithm 1), radius admission, PX4 setpoints
│   │   ├── arm_barrier.py       Remark 1: collision-sphere kinematics, drift bound in e_a, twist-space
│   │   │                        Stage B, twist braking and the 100 Hz arm executor
│   │   └── arm_stage_a.py       Remark 1: twist-space Stage A for arm chunks (6H constrained channels, gripper
│   │                            passes through), sphere-pair shares along the reference, Prop. 6 pins
│   ├── evaluation/
│   │   └── stats.py             Section 7.6 statistics: Clopper-Pearson and Wilson bounds, order-statistic
│   │                            p99 bound, paired bootstrap
│   ├── training/
│   │   ├── losses.py            VICReg (Eq. 8), SIGReg, JEPA, CFM (Eq. 17), bus, master and policy losses
│   │   ├── data.py              Expert-episode collection, storage, rendering, samplers
│   │   ├── shards.py            Contiguous .npy state shards (RAM or memory-mapped), on-device rendering,
│   │   │                        frozen-latent cache, team batches
│   │   ├── pipeline.py          T1 / T2 orchestrator: collection, Stages 1-5, precision policy, invariants,
│   │   │                        bundle; the task-specific parts come from a TaskSpec
│   │   ├── t2_data.py           T2 state shards; views rendered on the device by the environment's own function
│   │   ├── t2_task.py           T2 profiles, expert collection, batched DAgger rollouts, the arm budget
│   │   ├── common.py            Devices, checkpoints, freezing, team batches
│   │   ├── stage1_repr.py       Stage 1: JEPA representation, EMA target, frozen gamma_bar* and statistics
│   │   ├── stage2_bus.py        Stage 2: P_bus (PCA init) and RVQ codebooks (k-means init)
│   │   ├── stage3_master.py     Stage 3: master on decoded quantized uplinks, mode cross-entropy
│   │   ├── stage4_policy.py     Stage 4: selector + v_theta on master-predicted quantized plans (dropout 0.1)
│   │   └── stage5_dagger.py     Stage 5: closed-loop DAgger with privileged expert relabelling
│   └── envs/
│       ├── quadrotor_sim.py     Disturbed double integrator, zero-order hold at 10 ms, W0/W1/W2 wind (Dryden)
│       ├── render.py            Procedural RGB-D cameras: T1 front camera, z-buffered sphere renderer for T2
│       ├── expert.py            Privileged team expert with shared passing handedness, labelling rules
│       ├── antipodal_crossing.py  Task T1, its multi-rate closed-loop runner, the R0 reservation gate
│       ├── dual_arm_sim.py      Panda kinematics (modified DH, Jacobian, DLS IK) and the twist-controlled
│       │                        dual-arm simulator (100 Hz, zero-order hold)
│       └── dual_arm_assembly.py Task T2 with a ManiSkill3-style API, expert, role-order master, trained
│                                master and clones (twist Stage A), runner, pd_ee_delta_pose conversion
├── tests/                       260 tests (one opt-in torch.compile test, CMA_VPA_TEST_COMPILE=1)
├── run_sitl_demo.py             asyncio master / clone / executor loops on a virtual clock (T1 and T2);
│                                trained-network evaluation with --checkpoint and --eval-suite t1 | t2
├── run_t1_training.py           one-command T1 training: expert collection and Stages 1-5 (smoke, ncp-l4)
├── run_t2_training.py           one-command T2 training (dual-arm assembly), same pipeline and profiles
├── scripts/setup_and_run_ncp_l4.sh  exact commands for an NCP Ubuntu server with one NVIDIA L4 (T1)
├── scripts/setup_and_run_t2_ncp_l4.sh  the same for T2 (sessions cma-vpa-t2 / cma-vpa-t2-eval)
├── scripts/lib_tmux_jobs.sh     tmux jobs of the launchers: record the exit code, then close the session
├── push_to_github.sh            one-shot publishing script (see "Releasing to GitHub")
├── .github/workflows/tests.yml  CI: CPU PyTorch on Python 3.10 and 3.12, with and without the native kernel
├── CITATION.cff                 citation metadata ("Cite this repository" on GitHub)
├── LICENSE                      GPL-3.0-only, the license of the single-agent VPA
└── pyproject.toml
```

## Quick start

```bash
python -m pytest                          # 260 tests (259 run, 1 opt-in), about 5 minutes on a 2-core CPU

# Task T1: antipodal crossing
python run_sitl_demo.py                                   # N_a = 8, wind W1, master joint mode
python run_sitl_demo.py --mode independent                # every vehicle chooses its passing side alone
python run_sitl_demo.py --agents 16 --wind W2 --episodes 3

# Task T1 with trained networks (see "Training pipeline")
python run_t1_training.py --profile smoke --out runs/smoke              # tiny networks, about 1 minute on a CPU
python run_sitl_demo.py --checkpoint runs/smoke/bundle.pt               # trained master + clones, Stage A + B
python run_sitl_demo.py --checkpoint runs/smoke/bundle.pt --eval-suite t1 --episodes 2

# Task T2: dual-arm assembly
python run_sitl_demo.py --task t2                         # "insert the red part first, then the blue part"
python run_sitl_demo.py --task t2 --instruction any --occlusion severe --episodes 3
python run_sitl_demo.py --task t2 --instruction any --mode independent   # every arm chooses its role alone
```

Task T2 can also be used directly. It follows the ManiSkill3 multi-agent conventions (batched torch tensors,
a `Dict` action space keyed by `panda-0` and `panda-1`):

```python
import torch
from cma_vpa.envs import (AGENT_UIDS, AssemblyConfig, AssemblyModeMaster, AssemblyRunner, DualArmAssemblyEnv,
                          ExpertAssemblyPolicy)

# gymnasium-style stepping with batched tensors
env = DualArmAssemblyEnv(AssemblyConfig(num_envs=4, instruction="any", occlusion="moderate", obs_mode="rgbd"))
obs, info = env.reset(seed=0)
print(obs["sensor_data"]["panda-0"]["rgbd"].shape)        # torch.Size([4, 8, 128, 160]): wrist + third-person RGB-D
action = {uid: torch.zeros(4, 7) for uid in AGENT_UIDS}  # normalized base-frame twist (6) + gripper (1)
obs, reward, terminated, truncated, info = env.step(action)

# the privileged expert behind the master / clone message path and the arm executor
env = DualArmAssemblyEnv(AssemblyConfig(num_envs=4, instruction="any"))   # state observations
g = torch.Generator().manual_seed(0)
result = AssemblyRunner(env, ExpertAssemblyPolicy(env, generator=g), AssemblyModeMaster(env, g), generator=g).run()
print(result.success, result.assembly_time, result.min_clearance)
```

The runner steps the environment at 100 Hz and `env.step` builds the configured observation every tick, so
runner environments should keep the default `state_dict` observations. A learned clone renders its own
views at the 30 Hz decision rate.

### Training pipeline (Section 4.8)

#### One command for Task T1

`run_t1_training.py` collects privileged-expert trajectories and runs Stages 1 to 5 with checkpoints, JSON
metrics and a deployable bundle. `scripts/setup_and_run_ncp_l4.sh` lists the exact commands for a fresh
Naver Cloud Platform server with one NVIDIA L4 (environment check, kernel build, tests, smoke run, the full
run and the evaluation in `tmux`). A `tmux` session the script opens runs nothing but its job: when the job
ends, its exit code is written to `RUN_DIR/train.status` (or `eval.status`) and to the end of the log, and the
session closes itself, so `tmux ls` lists only jobs that are still running. `bash
scripts/setup_and_run_ncp_l4.sh status` reports running, finished or FAILED with the exit code from that record
(`TMUX_KEEP_OPEN=1` keeps a finished session open for reading).

```bash
python run_t1_training.py --profile smoke  --out runs/smoke
python run_t1_training.py --profile ncp-l4 --out runs/t1 --data-dir /dev/shm/cma_vpa_t1 --resume
python run_sitl_demo.py --checkpoint runs/t1/bundle.pt --eval-suite t1 --episodes 20 --with-expert
```

| | `smoke` | `ncp-l4` |
|---|---|---|
| Purpose | wiring, checkpoints, falling losses | a T1 policy on one L4 (24 GB) |
| Networks | `CloneConfig.tiny()` | Table 3, 18,669,514 parameters (checked before training) |
| Expert episodes | 6 | 252 = 14 × N_a ∈ {2, 4, 8} × {W0, W1, W2} × {left, right} |
| Stage 1 | 200 steps, B = 64 (below d + 1, with a warning) | 20,000 steps, B = 512 ≥ d + 1 = 257 |
| Stages 2 / 3 / 4 | 150 / 150 / 300 steps | 4,000 / 8,000 / 30,000 steps |
| Stage 5 | 2 iterations × 2 rollouts | 6 iterations × 18 rollouts, 3,000 steps each |
| Precision | FP32 | bfloat16 autocast and TF32 on CUDA |

Every value is a command-line option (`python run_t1_training.py --help`). The `ncp-l4` step counts are a
starting point that has not been run on an L4 yet (see Status).

* **Data without small files.** A shard is a handful of contiguous `.npy` arrays of states plus one JSON
  manifest (`training/shards.py`). It is loaded once and kept on the training device; `--data-dir /dev/shm/...`
  keeps the shards off the block device and `mmap=True` maps them instead. Frames are rendered in batches on
  the training device. After Stage 1 the frozen latents are cached once, so Stages 2 to 5 read no images.
* **Expert collection.** The episodes are rolled out in `--collect-workers` spawned processes (default:
  min(8, CPU count)). A worker returns NumPy arrays and plain Python values, never a `torch.Tensor`: under
  PyTorch's default `file_descriptor` sharing strategy each returned tensor keeps one file open in the
  parent, and a few hundred episodes exceed the usual limit of 1024 (`received 0 items of ancdata`). The
  workers also switch to the `file_system` strategy as a safeguard. Progress, rate and ETA are logged at every
  10 % of the episodes and at least once a minute, and a failing job stops the collection with its error.
* **Precision.** On CUDA the ViT, MLP and transformer passes run under `torch.autocast(dtype=torch.bfloat16)`
  with TF32 matmuls. The VICReg and SIGReg statistics (FP64), γ̄* and the standardization statistics, P_bus
  and the RVQ (assignment, codebook updates, restarts) and every safety computation run with autocast and
  TF32 switched off.
* **Invariants, each checked at run time.**
  * The Table 3 count is 18,669,514 for the full networks.
  * Stage 1 uses B ≥ d + 1 (Lemma 1); only `smoke` may go below, with a warning. The log holds v(Z), c(Z),
    λ_min and λ_max of the sample covariance and the Lemma 1 bound.
  * E_ψ and P_ω are frozen after Stage 1, P_bus and the RVQ after Stage 2, the master after Stage 3. Every
    later stage checks that they carry no gradients and are bit-identical when the stage ends.
  * γ̄*, μ_Z, μ_S and σ_S are fixed at the end of Stage 1 and stored in every checkpoint and in the bundle.
  * Stage 3 trains on decoded quantized uplinks with the Stage-1 EMA encoder as target at T_M = 1 s.
  * Stage 4 takes its plans only from the frozen master on quantized uplinks, with 0.1 null-plan dropout.
    It refuses a batch that carries future or target-encoder latents.
  * Stage 5 flies the learned clones and master behind the packet bus with native Stage A and Stage B, and
    relabels with the expert. The barrier acts on the rollouts only and is never part of a loss.
* **Reproducibility.** Every stage is seeded from (seed, stage), so a run that resumes between stages draws
  the same numbers. Multi-threaded and CUDA kernels can still change the last bits of a gradient from run to
  run. `--deterministic` selects PyTorch's deterministic algorithms; two CPU runs then give bit-identical
  bundles (not checked on CUDA yet).
* **Outputs.** `ckpt/stage1.pt` … `stage5.pt` (Stages 1 and 4 also checkpoint every 2,000 steps),
  `metrics.jsonl` (one JSON object per log event), `summary.json`, `config.json` and `bundle.pt`.
  `--resume` skips finished stages and continues an interrupted one.

#### One command for Task T2

`run_t2_training.py` runs the same pipeline on the dual-arm assembly task. Only the task-specific parts
differ (`training/t2_task.py`, `training/t2_data.py`). `scripts/setup_and_run_t2_ncp_l4.sh` gives the
commands for the same L4 server. Its `tmux` sessions are `cma-vpa-t2` and `cma-vpa-t2-eval`, and they close
themselves like those of T1.

```bash
bash scripts/setup_and_run_t2_ncp_l4.sh eval-t1      # first: re-run eval_t1 on the T1 bundle (fills Table 7)
python run_t2_training.py --profile smoke  --out runs/t2_smoke
python run_t2_training.py --profile ncp-l4 --out runs/t2 --data-dir /dev/shm/cma_vpa_t2 --resume
python run_sitl_demo.py --task t2 --checkpoint runs/t2/bundle.pt --eval-suite t2 --episodes 12
```

| | `smoke` | `ncp-l4` |
|---|---|---|
| Networks | tiny arm clone (8 channels, d_a = 7) | `CloneConfig.arm()`: 19,071,949 parameters, checked against the closed form |
| Expert episodes | 4 | 144 = 24 × {red_first, blue_first} × {none, moderate, severe} |
| Stage 1 | 120 steps, B = 64 | 12,000 steps, B = 512 ≥ d + 1 = 257 (1,024 rendered 8-channel views per step) |
| Stages 2 / 3 / 4 | 120 / 120 / 200 steps | 4,000 / 8,000 / 30,000 steps; 512 / 256 teams of two arms per step |
| Stage 5 | 1 iteration, 2 envs | 4 iterations × 12 envs in one batched runner, 2,000 steps each |

* **Task structure.** The instruction alone decides which arm inserts first. The global mode is the
  instructed order and the local modes are leader and follower, so the master has to select the joint
  mode from `c_text`. The grid is balanced over both orders and the three occlusion levels.
* **Data.** Shards hold states only: S_t, the goal offset, the dispatched twist a̅_t, expert chunks,
  primitives, TCP poses, the end-effector sphere centres, proximal link points, parts and occluders. The
  wrist and third-person RGB-D views of an arm are rendered on the training device by
  `envs.render_arm_views`, the function the environment renders with, so a stored state renders exactly as
  the live one did (tested bit for bit). The milestone of an arm is the start scene with both parts in their
  slots in the instructed order.
* **Shared invariants.** The same invariants as T1 hold: BF16 autocast with TF32 for the networks, FP32 /
  FP64 islands, B ≥ d + 1, freezing order with fingerprints, the latent cache for Stages 2 to 4, no future
  in Stage-4 batches, 0.1 plan dropout, and no barrier term in any loss. The parameter budget is checked
  per module against `models.analytic_budget`. Each Table 3 module is counted in closed form from the
  configuration: T1 must equal 18,669,514 exactly and the arm clone 19,071,949.
* **DAgger.** Every iteration rolls 12 envs (two per cell) out in one batched `AssemblyRunner`. The trained
  master (`LearnedAssemblyMaster`) runs on the quantized uplinks. The clones decide with twist-space
  Stage A in the native kernel, and the arm executor applies Stage B and the braking fallback. Each arm
  executes the expert chunk with probability β_k. The expert follows the roles of the master's downlink
  tokens and relabels every visited state.

The `ncp-l4` counts are a starting point: neither the T2 run nor its wall time has been measured on an L4
(see Status).

#### Trained-network evaluation

With `--checkpoint`, `run_sitl_demo.py` replaces the privileged expert by the trained master and clones,
behind the same 35 / 36 / 22-byte packets and the same CBF-DeGG-Flow layer. `--eval-suite t1` produces the
pre-registered readouts of Section 7.5 from one bundle, without retraining. Every variant of a cell runs
on the same seeds.

| Variant | Setting | Readout |
|---|---|---|
| V1 | K = 2, Stage A and Stage B, joint mode sampled by the master | all |
| V0 | ν_k = 0: Stage B only | S1 |
| IND | every clone samples its mode alone and receives the null plan (Proposition 7) | S3, H2 reference |
| R0 | V1 behind a serialized reservation: one vehicle at a time in the 5 m conflict sphere, first come, first served | H3 |
| V1_FP16 | V1 with the plan vector unquantized (FP16, out of band); mode token and milestone in the 36-byte downlink | H4 |
| V1_FRESH | V1 with fresh flow noise at every decision | S2 |
| V1_LEGACY (`--legacy-row`) | the Stage A of the first release (see Implementation notes) | audit |
| EXP (`--with-expert`) | privileged expert with the master's mode token | reference |

The cells are:

* T1 with N_a = 8 and W1: V1, V0, IND, V1_FP16 and V1_FRESH with `--episodes` each, and R0 with a quarter
  as many on the same seeds.
* The exact two-vehicle antipodal standoff: V1, V0 and IND.
* Two tighter cells for S1, where nominal paths challenge the barrier more: N_a = 8 in W2, and N_a = 12 in
  W1, a team size not seen in training (`--tight-cells n8w2,n12w1`, V1 and V0 with a quarter of
  `--episodes` each). The speed limit v_h is not a factor: it sets the expert's cruise speed, while trained
  clones fly at the speed they learned.

After the episodes, an isolated benchmark (H1) runs V1 episodes alone, at least `--bench-episodes` (2) and
more until `--bench-decisions` (400) batch-one decisions are recorded, so that the p99 bounds are decided. A
batch-one copy of the clone replays agent 0's inputs and its own P_t at every decision, and Stage B of one
vehicle is timed on one CPU thread (the native kernel when the executor uses it, with the shares and the
projection also timed inside the kernel). An episode whose loops fail raises instead of ending as a stall,
so a benchmark without decisions cannot pass unnoticed.

The report (`eval_t1.json`, `eval_t1.md`) gives, per cell and variant:

* SR, CR with its one-sided 95% Clopper–Pearson bound, CR among the episodes in which Stage B stayed
  feasible, the stall rate, d_min and makespan;
* Stage-B intervention over all ticks (mean, p95) and over active ticks (count, fraction, median);
* fallback onsets, the fraction that began inside Eq. (41), and ψ0 / ψ1 minima before the first fallback;
* RMS jerk, the velocity discontinuity at chunk switches, and the bus payloads.

It then gives one verdict per hypothesis: pass, FAIL, *underpowered* (the sample cannot decide the bound:
a p99 bound needs 299 samples, the 0.1% collision bound 2,995 collision-free episodes) or n/a with the
reason. It also lists the V1/R0 makespan ratio with paired-bootstrap 95% intervals, every collision episode
with its first fallback onset, and the latency budget of Table 7 for one clone and for the team. The suite
exits with status 1 if a bus message exceeds its payload (H4).

Episodes run in spawned worker processes (`--workers`, default min(7, CPUs − 1) on a GPU host) that return
NumPy arrays and plain values. An episode in which the vehicles still flying get less than 0.5 m closer to
their goals in 10 s ends as a stall instead of running to T_max = 60 s (`--stall-window`, 0 turns it off).
`--episodes 20 --with-expert` runs 175 episodes and 2 benchmark episodes. On a 2-core CPU with tiny networks,
23 episodes take about 2 minutes; on the L4 server (8 vCPUs, 7 workers) we expect 5 to 6 minutes, which has
not been measured yet. `--episodes-r0`, `--episodes-diag`, `--episodes-tight` and `--bench-episodes`
(0 skips the benchmark) set the other counts.

##### Task T2 (Table 6)

`--task t2 --eval-suite t2` runs the variants below at each occlusion level, `none`, `moderate` and
`severe`, with `--episodes` episodes each (default 12). The instructed order alternates between red_first
and blue_first by seed, so every variant runs the same episodes.

| Variant | Setting |
|---|---|
| V1 | trained master and arm clones, K = 2, twist-space Stage A (ν = 0.5, 1) and Stage B, sampled joint mode |
| V0 | ν_k = 0: Stage B only |
| IND | every arm draws its own role token and receives the null plan (Proposition 7) |
| V1_FP16 | V1 with the plan vector unquantized (FP16, out of band); the role token stays in the 36-byte downlink |
| EXP | privileged expert with the rule master's role tokens (reference) |

The report (`eval_t2.md`, `eval_t2.json`) gives, per occlusion level and variant:

* SR (both parts placed in the instructed order within 40 s) with its Wilson interval;
* CR (any arm-arm contact) with its Clopper–Pearson bound, and the wrong-order rate;
* assembly time, and T_dec p50 / p99 (network, P_t construction and Stage-A projections for both arms of a
  team, measured inside the suite);
* Stage-B intervention at the spheres: mean and p95 over non-braking arm-ticks, median over active ones;
* the fractions of infeasible and fallback ticks, fallback onsets and the bus payloads;
* the drop in SR from no occlusion to severe occlusion, in percentage points, for each variant.

The suite exits with status 1 if a bus message exceeds 35 / 36 bytes.

#### Stage scripts

The stages can also be run one by one. Each script loads the previous checkpoint, freezes what the paper
freezes and saves a new checkpoint.

```bash
python -m cma_vpa.training.data          --out t1.pt --episodes 40
python -m cma_vpa.training.stage1_repr   --data t1.pt --steps 20000 --out ckpt/stage1.pt
python -m cma_vpa.training.stage2_bus    --data t1.pt --init ckpt/stage1.pt --out ckpt/stage2.pt
python -m cma_vpa.training.stage3_master --data t1.pt --init ckpt/stage2.pt --out ckpt/stage3.pt
python -m cma_vpa.training.stage4_policy --data t1.pt --init ckpt/stage3.pt --out ckpt/stage4.pt
python -m cma_vpa.training.stage5_dagger --data t1.pt --init ckpt/stage4.pt --out ckpt/stage5.pt
python run_sitl_demo.py --checkpoint ckpt/stage5.pt
```

`--tiny` switches every stage to a small model with the same structure for quick experiments.

The stage scripts collect and label Task T1 data. For Task T2 the pieces are in place:

* `AssemblyRunner(..., record=True)` records the plant state, the expert chunks and the primitives at every
  decision.
* `env.render_agents()` renders the eight-channel views.
* `order_label` and `role_labels` give the mode labels.
* `CloneConfig.arm()` builds the d_a = 7 clone, and `LearnedAssemblyPolicy` runs it.

Adapting `training/data.py` to these records is the remaining step for a trained T2 policy (see Status).

## What is verified

### Task T1 and the shared stack

| Statement | Check | Result |
|---|---|---|
| Table 3 | Analytic parameter count per module | Exact for every row; total **18,669,514** (plus 704 for the two 32-dimensional embedding tables) |
| Prop. 4(a), Table 1 | Packet sizes | 35 / 36 / 22 bytes; CRC detects every single-bit error |
| Lemma 4 | RVQ residual norms at scales 1e-4 to 1e3 | Non-increasing exactly; error ≤ ‖x‖; ‖x̂‖ ≤ 2‖x‖ |
| Prop. 5 | Gaussian floor | Relative MSE ≥ 2^-6 (18.06 dB) |
| Prop. 8 | Forward-hook audit over K in {1, 2, 3, 5} and H in {4, 16} | Exactly `[E_psi, pi_phi_h, P_omega] + [v_theta] * K`; bridge K/V never computed inside a decision |
| Prop. 4(c) | Two clones receive the same downlink | Bit-identical K/V |
| Eq. 11 | Mode sampling | `u_g` sampled (reproducible per generator); `u_M` is the deterministic argmax |
| Master | Permutations, team-size changes, identical agents | Equivariant and invariant; absent slots have no influence |
| Prop. 7 / Table 10 | Two-agent head-on crossing, L = 20 m | (a) Standoff at x = ±0.616 m, d_min = 1.231 m, lateral exactly 0. (b) Drift to y = ∓3.33 m, relative offset exactly 0. (c) Relative lateral acceleration exactly −4 h v_lat, offset up to 4.55 m, d_min = 3.108 m, both goals reached at **5.24 s**, which matches the paper |
| Table 9 | Barrier, margins, Theorem 1 | Reproduced in `tests/test_safety.py`, including λ_min = 1.261, α1''(0) = −79.86 and R_com = 29.864 m |
| Section 4.8 | Five steps per stage | No NaN; frozen modules bit-identical and without gradients; checkpoint reload deterministic; no barrier call in any loss |
| Lemma 17, Algorithm 2 | Native Stage A against the PyTorch solver (`tests/test_native_qp.py`) | Hildreth sweeps agree to 1e-10; exact projection agrees with the PyTorch polish and with a brute-force active-set reference; terminal chunk in P_t; empty P_t reported by both; under 2 ms per clone and more than 5× faster (asserted) |
| Eq. (27), (34), Lemmas 12-18 | Native Stage B against the PyTorch path (`tests/test_native_stage_b.py`) | Every certificate (I1, I2, far, active, ill-posed, admission), routing, feasibility and optimality flag identical on 2,300+ random encounters (warm and cold starts, gentle and adversarial, d = 2, 3, 4); shares within 1e-12 relative, u within 1e-9; KKT check of multi-share solutions; a whole T1 crossing flies the same trajectory (1e-6 m) with either backend; one vehicle's call below 0.25 ms and more than 10× faster than PyTorch (asserted) |
| Launchers | tmux jobs (`tests/test_launchers.py`) | A finished job records its exit code in `<step>.status` and the log, then closes its own session (real tmux on a private socket); `TMUX_KEEP_OPEN=1` keeps it; a user's own session is never killed; `status` reads the record |
| Prop. 6 | Stage A against Stage B (`tests/test_stage_ab_consistency.py`) | 27 guided two-neighbour encounters on both backends: Stage-B intervention at knot 0 at most 1e-10 (the first-release construction: above 1 m/s² in all 27, up to 16.9 m/s²); closed loop with N_a = 4 without intervention or fallback; Lemma 17(c) holds with the pinned prefix |
| Section 7.6 | Statistics and R0 (`tests/test_t1_evaluation.py`) | Clopper–Pearson bound solves the binomial tail (0.083% at 3,600 episodes); the p99 order-statistic bound needs 299 samples and covers; paired bootstrap; R0 admits one vehicle at a time, each once |
| Section 7.5 | Evaluation suite (`tests/test_t1_pipeline.py`) | Every cell and variant and a verdict for H1–H4 and S1–S3; payloads 35 / 36 B; FP16 plans change only the plan (an override equal to the RVQ decoding gives the same K/V); pool workers return the serial results, without tensors |
| Section 4.8 | End-to-end run (`tests/test_t1_pipeline.py`) | Shards round-trip bit-exactly; batches equal the reference loaders; every stage loss falls; freezing order and stored statistics hold; Stage 4 output is unchanged when all later and target-encoder latents are destroyed; barrier entry points raise if called in Stages 1–4; closed-loop S_t equals the recorded training input |

### Task T2 (`tests/test_dual_arm.py`)

| Statement | Check | Result |
|---|---|---|
| Panda kinematics | FK at the ready pose; Jacobian against finite differences; IK at every task pose | TCP at (0.3069, 0, 0.4869) m and flange at z = 0.5903 m, as on the robot; Jacobian within 1e-5; IK residual below 1e-6 inside the joint limits |
| Remark 1, velocity | ċ = v + ω × (c − p) against finite differences of the rigid motion | Linear in the twist (J_c ξ within 1e-12; finite differences within 1e-5) |
| Remark 1, drift | c̈ = v̇ + ω̇ × r + ω × (ω × r) against central differences | Matches; ‖ω × (ω × r)‖ ≤ ‖ω‖²‖r‖, with equality for ω ⊥ r |
| Assumption 1 for spheres | `arm_safety_params()` | ē_a = e_track + ω_max² r_max = 0.557 m/s², u_∞ = a_lin + √2 a_ang r_max, v̄ = v_max + ω_max r_max; `check_params` reports nothing; λ_b ≥ λ_min(D) for the nominal and the largest D |
| Eq. 34 with d = 6 | Twist-space Stage B against SciPy SLSQP, at least 4 active shares | Same feasibility verdict; solutions agree within 1e-6 |
| Lemma 18 | 100,000 random sphere-pair states in C_HO | Ill-posed shares only within 1 cm of D; every active share more than 2 cm beyond D is feasible with the closed form |
| Theorem 1, closed loop | Two hands driven head-on at 0.4 m/s, with and without spin | Every sphere pair stays at least D apart with Stage B, and the gripper passes through; without Stage B the hands collide |
| d_a = 7 clone | `CloneConfig.arm()` decision | Chunk (H, 7), chain of K + 3 evaluations, attenuation on the twist only |
| Sphere packets | 22-byte packets at 1 mm | Position and velocity within 0.5 mm; radius never under-reported; T1 centimetre packets unchanged |
| ManiSkill3-style API | Spaces, `state_dict` / `state` / `rgbd` observations, action normalization, `pd_ee_delta_pose` conversion | Shapes and round trips exact |
| Joint mode | Batched instructions red first / blue first / any | Every episode assembles in the instructed (or sampled) order without contact |
| Incompatible roles | Fixed roles contrary to the master | Wrong order fails the predicate; two followers deadlock; two leaders stand off without contact; without Stage B they collide |

### Task T2 training and evaluation (`tests/test_arm_stage_a.py`, `tests/test_t2_pipeline.py`)

| Statement | Check | Result |
|---|---|---|
| Twist chunk map | `TwistChunkMap` against `DualArmAssemblyEnv.to_world_twist` | Equal within 1e-12 both ways |
| Reference propagation | Constant twists over 50 knots | TCP pose equals Exp(t ω) R₀ and p₀ + t v within 1e-12 |
| P_t rows | Knot-0 share rows of every heard sphere pair | Equal [g; r × g] M and h = −T_c (β + ε)/2 of Stage B, the gripper channel free |
| Lemma 17(c), Prop. 6 pins | GUIDEDSOLVE on P_t, PyTorch and native kernel | Terminal chunk exact and in P_t; knot 0 is the current twist; the committed prefix is the executed reference |
| Proposition 6 for arms | 16+ closing encounters with active shares; the Stage-A chunk is published and the arm executor ticks once | Stage B leaves û unchanged (‖u* − û‖ ≤ 1e-6), on both backends; the construction without pins and with only the active shares needs correction in most cases |
| Parameter budget | `analytic_budget` against built clones (T1, arm, tiny, odd shapes) | Equal module by module; T1 = 18,669,514, T2 = 19,071,949; `check_budget` rejects any other count |
| Stored views | Expert run with mixed instructions and occlusion levels; every 11th decision | `T2Data.render` and `render_milestones` equal the live views bit for bit, also one decision ahead (the Stage-1 target) |
| Shards | Write, read, `to_episodes` | Bit-exact round trip; a shard of a different scene geometry is refused |
| No future in Stage 4 | `team_batch(future=0)` | No future latents; the latent of row t is the one of decision t |
| Pipeline end to end | Tiny T2 run: collection, Stages 1–5, bundle | Every stage runs, DAgger writes relabelled shards, the bundle loads as task t2 with σ̄ in slot 11 |
| Table 6 suite | `--eval-suite t2` on that bundle | 3 occlusion levels × 5 variants with balanced orders; payloads ≤ 35 / 36 B; FP16 plans out of band |
| Launcher | Fake `tmux` | train and eval open `cma-vpa-t2` and `cma-vpa-t2-eval`; `eval-t1` opens `cma-vpa-t1-eval` on the T1 run; status reads the record |

## SITL results

These numbers come from the privileged expert driving the real master/clone message path and the real
safety layer. They do not evaluate a trained network. Trained-network numbers come from
`run_sitl_demo.py --checkpoint <bundle> --eval-suite t1`; none are reported here yet, because the full
`ncp-l4` run needs a GPU (see Status).

### Task T1 (wind W1 unless noted)

| Setting | Success | Makespan | d_min | Stage-B interventions | Fallbacks |
|---|---|---|---|---|---|
| N_a = 8, master joint mode, symmetric start | 1/1 | 8.69 s | 1.922 m | 0 | 0 |
| N_a = 8, master joint mode, ±4° jitter | 4/4 | 8.68 s | ≥ 1.677 m | 0–15 agent-ticks | 0 |
| N_a = 8, W2, 5 % safety-packet loss | 2/2 | 8.69 s | ≥ 1.945 m | 0 | 0 |
| N_a = 16, W2, master joint mode | 3/3 | 8.84 s | ≥ 1.511 m | 0 | 0 |
| N_a = 8, **independent** sides | 1/4 | 20.07 s | ≥ 0.977 m | 677–1882 per episode | 24–147 per episode, none Prop. 9-certified |

With independent sides the team deadlocks (Proposition 7(b) at team scale). It recovers only through
repeated braking cascades. During those cascades separations fall below D = 1.2 m but stay above the
0.70 m collision threshold, which is the regime that Proposition 9 does not certify.

### Task T2 (two Panda arms, 40 s limit, tracking disturbance e_track = 0.3 m/s²)

The privileged expert does not use the rendered views, so occlusion has no effect on these runs; it
matters only for a learned clone.

**SITL demo** (`run_sitl_demo.py --task t2`: asynchronous loops on the virtual clock, one environment)

| Setting | Success | Assembly time | Min clearance, hands / links | Stage-B p95 | Fallbacks | Executor tick p50 / p99 |
|---|---|---|---|---|---|---|
| Red part first, master joint mode | 1/1 | 14.05 s | 0.160 m / 0.245 m | 0 (never active) | 0 | 2.30 / 5.78 ms |
| Any order, severe occlusion, 3 episodes | 3/3 | 13.94 s | ≥ 0.160 m / ≥ 0.241 m | 0 | 0 | ≤ 2.41 / ≤ 6.77 ms |
| Any order, **independent** roles, 4 episodes | 3/4 | 13.94 s | ≥ 0.159 m / ≥ 0.232 m | 0 | 0 | ≤ 2.44 / ≤ 6.00 ms |

In the failed independent episode both arms chose to follow, so each waited at its staging pose for the
other. The links carry about 145–149 B/s of downlinks and 22,016 B/s of safety packets (ten per tick).

**Role-order study** (`AssemblyRunner`, batched environments, privileged expert)

| Roles | Envs | Outcome | Collisions | Min clearance, hands / links | Stage-B p95 |
|---|---|---|---|---|---|
| Master joint mode, any order, moderate occlusion | 2 × 8 | 16/16 assembled, each in the order u_g that the master sampled; mean 13.86 s and 13.90 s | 0 | 0.159 m / 0.233 m | 0 |
| Independent roles, any order | 16 | 10/16 assembled: exactly the 10 environments whose roles differ | 0 | 0.079 m / 0.165 m | 9.45 m/s² |
| Fixed: roles contrary to "red first" | 1 | Both parts placed in the wrong order; predicate false | 0 | 0.160 m / 0.245 m | – |
| Fixed: two followers | 1 | Deadlock; nothing placed | 0 | 0.186 m / 0.250 m | – |
| Fixed: two leaders | 1 | Standoff at the fixture; nothing placed | 0 | 0.080 m / 0.166 m | 9.46 m/s² |
| Fixed: two leaders, Stage B off | 1 | Contact at the fixture | 1 | −0.107 m / −0.114 m (penetration) | off |

Without a shared mode the arms fail in the ways Proposition 7 predicts:

* Two leaders meet at the fixture, and the barrier holds them in a standoff without contact.
* Two followers wait for each other until the 40 s limit.
* Roles that contradict the instruction assemble in the wrong order.

The master's joint mode removes all three failures.

## Implementation notes

The following choices fill places where the paper leaves details open.

### Shared stack and Task T1

* **Downlink byte budget.** Table 1 fixes 36 bytes. A separate status byte would make the message 37
  bytes, so the status flags occupy the upper nibble of the mode-token byte; the 16-row mode table of
  Table 3 needs only 4 bits. The "plan uncertainty and validity" byte holds σ̄_M in its upper nibble
  (steps of 0.125, rounded up) and the validity in its lower nibble (0.25 s units; 0 means the null plan).
* **Wire conventions.** Fields are little-endian and use CRC-16/CCITT-FALSE. Uplink σ̄ is sent in steps
  of 1/64, rounded up, and the radius is rounded up to whole centimetres, so neither value is ever
  under-reported. Timestamps are µs mod 2^32 and are unwrapped against the receiver clock. Sequence
  numbers are filtered with RFC 1982 serial arithmetic.
* **Goal feature and proprioception.** Aero-VPA [26] is not part of this repository, so two inputs are
  defined here:
  * `g_t = (tanh(r/l) n, tanh(r/l))` is computed from the heading-frame goal offset.
  * `S_t ∈ R^13` holds velocity, last setpoint, altitude error, sin/cos yaw, σ̄ and the executor flags.
  * These dimensions reproduce the 433-wide selector input and the 721-wide e_t of Table 3.
* **Master mission tokens.** Agent token i cross-attends to (c̃_text, z_g^(i,m_i)). The milestone tokens
  move with the agents, so the master stays permutation-equivariant without identity embeddings. The
  master has 4.37 M parameters; the paper reports 4.40 M without a breakdown.
* **Stages 1–3.**
  * Stage 1: the ensemble heads use Poisson bootstrap weights so that their disagreement stays epistemic.
  * Stage 2: the bus reconstruction is the tied map P_busᵀ, a PCA-type objective that cannot collapse.
  * Stage 3: the text projection P_c is trained together with the master, because the master is the
    first module that consumes c̃.
  * Stage 3: plan targets use the frozen encoder by default (`--target-encoder ema` uses the stored
    Stage-1 EMA copy instead).
* **Stage 4 conditioning.** The master's global mode is set to the episode's handedness label, so that
  the plan matches the mode that the expert chunk realizes. The local mode is the master's own argmax,
  as at deployment.
* **Native Stage B.** `stage_b_qp.c` evaluates the shares of Eq. (27), the margins and certificates of
  Lemmas 12-15 and the projection of Eq. (34) for every agent of a team in one call, and the executor uses
  it whenever it is available (`ExecutorConfig.backend = auto | native | torch`; the radius admission too).
  The expressions follow `reciprocal_shares` and `solve_stage_b_qp` term by term, with the constants the
  Python code forms passed in. With one active share the closed form of Lemma 18 runs the same breakpoint
  sort; with several, warm-started Hildreth sweeps in the PyTorch row groups, the active-set polish with the
  same KKT test, and enumeration of the active sets of size at most d as the exact backstop. Certificates,
  routing, feasibility and the minimizer agree with the PyTorch path (to 4e-14 relative in the shares and
  2e-12 in u; PyTorch's float64 sqrt is not correctly rounded on every build, so bitwise equality is not
  possible); where the QP is infeasible only the verdict is compared, because the executor brakes. One
  vehicle's tick (7 neighbours, 3 active shares) takes 0.03 ms (p50) including the Python call on a 2-core
  CPU, about 10 µs of it in C, against 4.7 ms in eager PyTorch.
* **Native Stage A.** P_t has 3H = 96 variables and every row touches at most two consecutive knots, so the
  rows are stored with one shared sparsity pattern (at most 6 nonzeros). `stage_a_qp.c` runs the same
  Hildreth sweeps as the PyTorch solver (same row order and stopping test). For the exact projection at the
  last flow step it runs a Mehrotra interior-point iteration on the banded normal equations, then an
  active-set polish, and accepts the result only with a KKT certificate; an empty P_t is reported through a
  Farkas certificate. An element without a certificate is solved again by the PyTorch polish, so the
  returned chunk never depends on an uncertified native result. `CMA_VPA_STAGE_A=auto|native|torch` or
  `--stage-a-backend` selects the backend. In a stress run of 3,630 projections, 3 fell back.
* **Proprioception scale.** The expert barely excites some channels of S_t (vertical speed, altitude
  error, lateral speed of a two-vehicle crossing), so their sample deviations are 1e-3 or less. Dividing by
  them turned a centimetre of closed-loop drift into an input of tens of standard deviations, and trained
  clones diverged within a second. σ_S is therefore bounded below (`PROPRIO_STD_FLOOR`: 0.1 for the unit-scaled
  channels, 0.5 m for the altitude error). `stage1_repr --no-sd-floor` restores the old rule.
* **Last setpoint ā_t.** The data record the setpoint that the executor dispatched last. A trained clone now
  receives the same quantity at every decision (`normalize_setpoint`); before, it used the first knot of its
  own previous chunk.
* **σ̄ slot of S_t.** Expert data carry σ̄ = 0 in S_t, while a trained clone feeds its filtered σ̄ (about 0.1).
  The slot is unscaled and the difference is small, but it is a remaining train/deploy difference.
* **Learned runtime.** A reused master resets its sequence filter at the start of a mission; without the
  reset it rejected the uplinks of the next mission as old. `--mode independent` with trained clones samples
  one mode per clone and issues the null plan; before, it only removed the master.
* **Stage A / Stage B consistency (Proposition 6).** The first L4 bundle showed an S1 reversal: V1
  intervened more than V0 (all-tick mean 0.103 vs 0.029 m/s², active-tick median 11.3 vs 5.1 m/s²). The
  first release built P_t so that the projected chunk could disagree with what Stage B enforces. Four
  changes make them agree:
  1. *Committed prefix.* Knot 0 is pinned to v̂, and the knots still in flight until the chunk switch
     (latency) are pinned to the executed reference. Before, knot 0 was free, so the minimum-norm
     projection could satisfy g^T(v_1 − v_0)/Δ ≥ ζ by moving v_0 back toward the neighbour. The executor
     then computed û from the real v̂, and Stage B made up the difference (up to 16.9 m/s² in the tests).
     Pinned terms move into the right-hand side, so the sparsity pattern of the native kernel is
     unchanged, and pinned values are restored after every projection.
  2. *Shares.* P_t keeps the reciprocal share of Eq. (27) for every heard neighbour. Before, it kept only
     the shares that Stage B certified active at the reference state, so a pair certified inactive there
     had no row in P_t and could become active along the chunk. The certificates of Lemma 14 still prune
     Stage B.
  3. *Heard set.* Stage A hears the neighbours that Stage B hears: present, within R_link, and younger
     than the neighbour timeout.
  4. *Attenuation.* The uncertainty attenuation α(σ̄) is applied to the endpoint before the last
     projection, so the published chunk is the projected one. Before, it scaled the projected chunk
     afterwards (a knot-0 jump of 0.19 m/s at α = 0.95).

  In a harness with ramp nominals at N_a = 8, W2 and v_h = 8 m/s, the first-release construction gave
  SR 0, an active-tick median of 15.5 m/s² and d_min 0.82 m. With the four changes it gave SR 1.0, no
  Stage-B intervention, no fallback and d_min 1.70 m, and the Stage-A QP time fell from 4.6 to 3.0 ms.
  Frames, boxes and margins agree between the stages: yaw is frozen in T1, so the chunk map is the same at
  decision and switch time; g is mapped with the chunk map; boxes are per world axis; both stages call the
  same `reciprocal_shares` with the same D and estimation bounds. The velocity at a chunk switch still
  differs by the interpolation between the 100 Hz tick grid and the 30 Hz decision grid (about 0.02 m/s
  with the tiny test networks), which the 50 ms blend absorbs. `--stage-a-pin none --stage-a-shares
  active` and the V1_LEGACY row reproduce the first release.
* **R0.** `ReservationGate` wraps the trained policy. A vehicle within its request radius queues for the
  5 m conflict sphere and holds at R + 1.5 m, offset to its right, until it is admitted (first come, first
  served). It releases the sphere when it leaves it or arrives. The request radius includes the stopping
  distance, so at most one vehicle is inside at any time (asserted).
* **V1_FP16.** The master's unquantized plan, rounded to FP16, reaches the clones out of band at the
  arrival time of the matching 36-byte downlink, which still carries the mode token, milestone and validity.
  The out-of-band bytes (128 per clone and cycle at d_π = 64) are reported and are not counted against the
  bus limit of H4.
* **Expert.** The privileged centralized expert is a roundabout planner with a shared handedness. It
  stands in for the SCP planner [82], and its two modes are exact mirror images (Lemma 3).
* **Simulator.** Wind enters as a drag-type tracking error with slow integral compensation. It is
  clipped to 0.95 ē_a, so Assumption 1 holds by construction. Frames come from a procedural RGB-D
  renderer instead of Isaac Sim.

### Task T2

* **Collision spheres (Remark 1).** Each hand carries five spheres rigidly attached to the TCP: the tool
  tip, the two sides of the hand, the flange and the wrist. Physical radii are 3.5–6 cm, plus a 1 cm
  safety margin. Their
  centers obey ċ = v + ω × r with r = c − p, so every barrier quantity of Section 4.6 is evaluated per
  sphere pair between the two arms.
* **Disturbance and speed bounds.** The centrifugal term ω × (ω × r) is bounded by ω_max² r_max and
  added to the disturbance bound: ē_a = e_track + ω_max² r_max = 0.557 m/s². The input bound is
  u_∞ = a_lin + √2 a_ang r_max and the speed bound is v̄ = v_max + ω_max r_max.
* **Stage B in twist space.**
  * A share gᵀc̈ ≥ ζ of sphere k becomes the row [g; r_k × g] on the twist rate u = (v̇, ω̇).
  * Eq. 34 stays a 6-variable QP. Its box is the acceleration box intersected with the per-axis speed
    limits, which makes it asymmetric; Lemma 18 takes general bounds.
  * The projection uses the metric normalized by the acceleration bounds, so that the linear and angular
    channels are commensurable.
  * One active row is solved in closed form. More rows use grouped Hildreth with exact polish and an exact
    finisher.
  * The gripper channel passes through unchanged (Section 4.5).
* **Barrier constants for arms.** `arm_safety_params()` uses a_max = 3 m/s², ς = 0.4 m/s and λ_b = 6.
  * The arm disturbance is a large fraction of a_max, and with ς = 0.25 some well-posed shares were
    infeasible up to 12.6 cm beyond D.
  * With ς = 0.4 the ill-posed layer shrinks to 1 cm, and every share more than 2 cm beyond D is
    feasible.
* **Standoff distance and bin spacing.**
  * At small ρ the margin term 4ρ⁺ē_a dominates λ_b α₁, so the barrier holds static sphere pairs about
    7 cm beyond D.
  * The two part bins are therefore 0.30 m apart (y = ±0.15 m, jitter 1.5 cm), so simultaneous grasps
    stay outside that standoff.
* **Safety packets.** There is one 22-byte packet per sphere, with `agent_id = 8·arm + sphere`, at 1 mm
  and 1 mm/s resolution (`ARM_UNITS`). T1 keeps the Table 1 centimetre units. Two arms with five spheres
  at 100 Hz give about 22 kB/s.
* **Fallback.** Eq. 36 brakes the whole twist with one common duration,
  T_b = 3/2 max(‖v₀‖/a_brk,lin, ‖ω₀‖/a_brk,ang), then holds the pose. The last gripper command is held
  while braking.
* **Modes.**
  * The global mode is the assembly order: 0 is red first, 1 is blue first. The master samples it when
    the instruction is "any".
  * The local mode of each arm is its role, 0 leader or 1 follower, carried in the downlink's mode token.
  * The follower enters the shared zone only after the leader has placed its part and left the zone.
* **Clone inputs.**
  * `CloneConfig.arm()` takes eight input channels, wrist RGB-D and third-person RGB-D, and has
    d_a = 7. The attenuation α acts on the six twist channels only.
  * `S_t ∈ R^13` holds the joints (7), the gripper opening (1), the TCP position relative to the fixture
    in the base frame (3), σ̄ (1) and the braking flag (1). This keeps the Table 3 widths.
  * `g_t ∈ R^3` is the base-frame offset to the current goal.
* **Simulator.**
  * The end effectors follow twist-rate dynamics under zero-order hold at 10 ms, and the joints follow
    through damped least-squares IK every tick.
  * Kinematics use modified DH (Craig) with the datasheet joint limits.
  * The tracking-error disturbance is scaled so that every sphere sees at most e_track.
  * Grasped parts attach kinematically; there is no contact dynamics.
  * The proximal links are checked for collision but are not covered by the barrier (Remark 1).
* **Stage A in twist space (Remark 1).** `safety/arm_stage_a.py` builds P_t on the 6H twist channels of a
  chunk; the gripper channel passes through.
  * Reference: the previous chunk's world twists, shifted to the decision time, are integrated into TCP
    poses at the knots: trapezoidal positions and R_{k+1} = Exp(T_c (ω_k + ω_{k+1})/2) R_k. These give the
    own sphere centres and velocities ċ = v + ω × r. The neighbour spheres move at constant velocity from
    their latest broadcast.
  * Shares: every heard sphere pair at every knot gets the share of Eq. (27), with the Lemma 12–14 margins
    evaluated by `margins.reciprocal_shares`. Stage B of `ArmExecutor` uses the same sphere-space
    parameters, collision distances and heard rule. Each share becomes the row [g; r × g] on
    (ξ_{k+1} − ξ_k)/T_c. The rows also include the twist-rate box, the per-axis twist box and |a| ≤ 1.
  * Proposition 6 from day one: the four T1 lessons all apply. Knot 0 and the knots in flight are pinned to
    the executed path. Every heard pair keeps its share. The heard set is Stage B's. The attenuation α(σ̄)
    enters before the last projection.
  * A share or rate row has 12 nonzeros on two consecutive knots. The native Stage-A kernel takes its band
    width from the row pattern, so it projects these chunks unchanged (`n_channels = 6`). For H = 32 that
    is 192 constrained variables and about 1,900 rows, roughly 3.5 ms per arm on one CPU thread here.
  * Fast closing encounters can make P_t empty at a first decision. A reference that does not brake asks
    for the same twist rate at every knot, and the twist box cannot accumulate it. GUIDEDSOLVE then leaves
    the chunk unguided and Stage B and the fallback act. In closed loop the reference is the previous
    projected chunk, which already brakes.
* **Trained arm clones.**
  * a̅_t is the twist setpoint the executor dispatched last, normalized like an action. This holds in the
    data and at run time (`ArmExecutor.last_twist`).
  * σ̄ sits in slot 11 of S_t (`CloneConfig.sigma_slot`; slot 10 for T1), where Stage 4 writes the
    uplink uncertainty.
  * The goal feature uses a 0.5 m length scale (`goal_length_scale`; 5 m for T1).
  * `LearnedAssemblyMaster` decodes the uplinks of each env's two arms and runs J_Ω on all envs as one
    batch. It keeps the sampled global mode for the mission and answers with team-local agent ids, like
    the rule master.
  * Occlusion levels can differ per env (`reset(options={"occlusions": [...]})`). Every env draws the
    largest count of occluders and masks the extra ones, so uniform levels render exactly as before.
* **ManiSkill3.**
  * `twist_to_pd_ee_delta_pose` and `pd_ee_delta_pose_to_twist` convert to and from the 7-dimensional
    `pd_ee_delta_pose` action (0.1 m and 0.1 rad per step; opposite gripper sign).
  * `make_maniskill_env` creates `TwoRobotStackCube-v1` with that controller at 100 Hz. The tests do not
    exercise it, because ManiSkill3 is not a dependency.

## Status

* **Section 7 hardware and simulator experiments.** The paper pre-registers Isaac Sim / Pegasus, PX4 SITL
  and HITL, Jetson latency and the ManiSkill3 / SAPIEN arm experiments. They are not part of this code.
  The lightweight simulators here stand in for them.
* **Stage A and Stage B.** With the native kernels, guidance of one team decision (8 clones, K = 2) takes about
  4 ms on a 2-core CPU, 0.5 ms per clone, against about 480 ms in eager PyTorch, and Stage B of one vehicle
  0.03 ms per tick against 4.7 ms. Without a C compiler the PyTorch path is used and the 30 Hz clone budget
  does not hold.
* **Trained T1 policy.** The full `ncp-l4` run finished on an NCP L4 in 3 h 15 min (commit 34b3f97;
  18,669,514 clone and 4,369,876 master parameters). The suite of commit 7f0da9e evaluated the bundle again
  without retraining, in 8 min 20 s on the L4. S1 passed. H2 had 0 collisions in 175 episodes. H3 passed
  with a makespan ratio of 0.322 [0.316, 0.327]. H4 passed with 35 / 36 B payloads. S2 passed, and IND
  reached 0% CR. Two problems remained, both fixed since:
  * The Table 7 decision rows were empty: the observer handed CPU inputs to the CUDA benchmark clone.
  * Stage B was timed in Python, with t_Π^B at 1.17 ms (p99 UCB).

  `bash scripts/setup_and_run_t2_ncp_l4.sh eval-t1` re-runs the T1 suite on that bundle to fill Table 7.
* **Task T2 training and evaluation.** `run_t2_training.py` and `--eval-suite t2` are implemented and
  tested end to end with tiny networks on a CPU. The `ncp-l4` T2 run, its wall time on the L4 and the
  Table 6 numbers are not measured yet.
* **Stage B for arms runs in PyTorch.** A tick for both arms takes about 2 ms at p50 and 3 ms at p99 on one
  CPU thread here, without active shares. This is inside the 10 ms period, but slower than the native
  quadrotor kernel. A native twist-space Stage B needs per-axis asymmetric boxes in the C kernel and was
  not built in this round. Stage A for arms uses the native kernel.

## Publishing with `push_to_github.sh`

`push_to_github.sh` publishes this tree to an empty GitHub repository in one step. Run it from the
repository root:

```bash
./push_to_github.sh                                                      # HTTPS (token or `gh auth login`)
REMOTE_URL=git@github.com:ylee-sling/clone-VPA.git ./push_to_github.sh   # SSH key instead
FORCE_PUSH=1 ./push_to_github.sh                                         # replace an unrelated remote main
```

The script makes six steps:

1. It runs `git init` if needed and selects `main`.
2. It sets a repository-local identity only if git has none.
3. It points `origin` at `https://github.com/ylee-sling/clone-VPA.git`.
4. It completes `.gitignore` (checkpoints, data caches, `.pytest_cache`, `__pycache__`).
5. It stages everything and commits with the message
   `feat: complete CMA-VPA implementation with Task T1, Task T2, and CBF-DeGG-Flow`.
6. It pushes to `main`.

Re-running it with no changes commits nothing. If the remote `main` already holds commits that are not in
the local history, for example a README created on GitHub, the script stops and explains how to merge
them, or how to overwrite them with `FORCE_PUSH=1` (which uses `--force-with-lease`). `BRANCH`,
`GIT_USER_NAME` and `GIT_USER_EMAIL` can be overridden the same way. The script always commits with the
release message, so later changes should be committed with ordinary `git commit` and `git push`.

## Citation

If you use this code, please cite the paper. GitHub reads [`CITATION.cff`](CITATION.cff) and offers the
same entry under "Cite this repository".

```bibtex
@misc{lee2026cmavpa,
  title     = {Dynamic Latent Cloning with Continuous Barrier Guidance: Multi-Agent Vision-Predictor-Action},
  author    = {Lee, Yeonseok},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23679374},
  url       = {https://doi.org/10.5281/zenodo.23679374}
}
```

The single-agent foundation:

```bibtex
@misc{lee_vpa,
  title        = {Vision-Predictor-Action (VPA)},
  author       = {Lee, Yeonseok},
  howpublished = {\url{https://github.com/ylee-sling/Vision-Predictor-Action}},
  note         = {Single-agent foundation of CMA-VPA}
}
```

CMA-VPA also builds on the following work:

* MA-JEPA, centralized joint-embedding world models for multi-agent dynamics (Kaplowitz et al., 2026).
* DeGG-Flow, decoupled generative guidance (Lin et al., 2026).
* Reciprocal safety barrier certificates (Wang et al., 2017).
* High-order control barrier functions (Xiao and Belta, 2022).

The paper lists the full references.

## License

The code is licensed under **GPL-3.0-only**, the same license as the single-agent
[Vision-Predictor-Action](https://github.com/ylee-sling/Vision-Predictor-Action); see [`LICENSE`](LICENSE).
Every source file starts with the SPDX identifier `GPL-3.0-only` and the notice
`Copyright (C) 2026 SLING AI Inc.`
