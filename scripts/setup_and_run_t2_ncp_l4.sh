#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# CMA-VPA Task T2 (collaborative dual-arm assembly) on a Naver Cloud Platform (NCP) Ubuntu server with one
# NVIDIA L4 (24 GB VRAM, ~48 GB RAM, few vCPUs, block storage with capped IOPS).
#
# Run from the repository root, step by step or all at once:
#
#   bash scripts/setup_and_run_t2_ncp_l4.sh eval-t1   # first: re-run the T1 suite on the T1 bundle (Table 7)
#   bash scripts/setup_and_run_t2_ncp_l4.sh check     # GPU, driver, RAM, /dev/shm, compiler, Python, tmux
#   bash scripts/setup_and_run_t2_ncp_l4.sh install   # virtual environment, CUDA PyTorch, this package
#   bash scripts/setup_and_run_t2_ncp_l4.sh build     # compile and benchmark the native Stage-A/B kernels
#   bash scripts/setup_and_run_t2_ncp_l4.sh test      # pytest (all tests, native path)
#   bash scripts/setup_and_run_t2_ncp_l4.sh smoke     # T2 end-to-end smoke run on the GPU + Table-6 suite
#   bash scripts/setup_and_run_t2_ncp_l4.sh train     # full T2 ncp-l4 run in tmux session cma-vpa-t2 (resumable)
#   bash scripts/setup_and_run_t2_ncp_l4.sh status    # running / finished / failed (exit code) of train and eval
#   bash scripts/setup_and_run_t2_ncp_l4.sh eval      # Table 6 (V1, V0, IND, V1_FP16, EXP x occlusion) in
#                                                     # tmux session cma-vpa-t2-eval
#   bash scripts/setup_and_run_t2_ncp_l4.sh all       # check, install, build, test, smoke, train
#
# Table 7 of T1 first. The T1 bundle of feat/t1-l4-training needs no retraining; re-running its suite once
# with this code fills the T_dec rows of Table 7 (batch-one and 8-clone breakdowns, >= 300 decisions) and
# times Stage B in the native kernel:
#
#   bash scripts/setup_and_run_t2_ncp_l4.sh eval-t1   # = RUN_DIR=$T1_RUN_DIR bash scripts/setup_and_run_ncp_l4.sh eval
#   bash scripts/setup_and_run_ncp_l4.sh status       # then read $T1_RUN_DIR/eval_t1/eval_t1.md
#
# Long jobs (train, eval) run in tmux. Started outside tmux, the script opens a detached session
# (TMUX_SESSION, or TMUX_SESSION-eval) that runs the job and prints the 'tmux attach' command. When the
# job ends, its exit code is written to RUN_DIR/train.status (eval.status) and to the end of the log,
# and the session closes itself, so 'tmux ls' only lists jobs that are still running; 'status' reads
# the record (TMUX_KEEP_OPEN=1 keeps the finished pane open instead). Started inside tmux, the job runs
# in the foreground of the current pane. Either way the output is also appended to a log file.
#
# Settings (environment variables):
#
#   RUN_DIR    run directory on the block device                  (default runs/t2_ncp_l4)
#   DATA_DIR   shard directory; /dev/shm keeps it in RAM          (default /dev/shm/cma_vpa_t2)
#   VENV       virtual environment                                (default .venv)
#   EPISODES   episodes per occlusion level and variant of Table 6 (default 12; the instructed order
#              alternates by seed, so every variant sees the same episodes)
#   EVAL_WORKERS  worker processes of the evaluation suite         (default 0: min(7, CPUs - 1) on a GPU)
#   EVAL_EXTRA    extra arguments for the suite, e.g. EVAL_EXTRA="--stage-a-backend native"
#   EXTRA      extra arguments for run_t2_training.py, e.g. EXTRA="--episodes-per-cell 32 --seed 1"
#   TMUX_SESSION  tmux session of the full run; the evaluation uses TMUX_SESSION-eval (default cma-vpa-t2)
#   TMUX_KEEP_OPEN  1 keeps a finished job's session open for reading its last output (default 0)
#   T1_RUN_DIR    run directory of the T1 bundle for 'eval-t1'    (default runs/t1_ncp_l4)
#   TORCH_INDEX_URL  wheel index for PyTorch, if the default CUDA build does not match the driver
#
# What the T2 run does. 144 privileged-expert episodes (2 instructed orders x 3 occlusion levels x 24,
# NumPy-only collection workers) are stored as states (about 100 MB); the 8-channel wrist and third-person
# views are rendered on the GPU when a batch needs them and the frozen latents are cached once after
# Stage 1. Stage 1 uses B = 512 >= d + 1 frames per step, BF16 autocast with TF32 for the networks and
# FP32/FP64 for VICReg, RVQ, statistics and every QP; Stage 4 sees nothing later than t and drops the plan
# with probability 0.1; Stage 5 rolls 12 envs per iteration out in one batched runner behind twist-space
# Stage A and the arm executor's Stage B. The barrier never enters a loss. The clone must count
# 19,071,949 parameters (Table 3 for 8 input channels and d_a = 7), or the run stops.

set -euo pipefail

RUN_DIR="${RUN_DIR:-runs/t2_ncp_l4}"
DATA_DIR="${DATA_DIR:-/dev/shm/cma_vpa_t2}"
VENV="${VENV:-.venv}"
EPISODES="${EPISODES:-12}"
EVAL_WORKERS="${EVAL_WORKERS:-0}"
EVAL_EXTRA="${EVAL_EXTRA:-}"
EXTRA="${EXTRA:-}"
SMOKE_DIR="${SMOKE_DIR:-runs/smoke_t2_ncp_l4}"
TMUX_SESSION="${TMUX_SESSION:-cma-vpa-t2}"
T1_RUN_DIR="${T1_RUN_DIR:-runs/t1_ncp_l4}"
# settings handed to the script when it is started again inside a new tmux session
PASS_VARS=(RUN_DIR DATA_DIR VENV EPISODES EVAL_WORKERS EVAL_EXTRA EXTRA SMOKE_DIR TMUX_SESSION T1_RUN_DIR
           TORCH_INDEX_URL)

say() { printf '\n== %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ -f run_t2_training.py ] || die "run this script from the repository root"
SCRIPT="$0"
T1_SCRIPT="$(dirname "$0")/setup_and_run_ncp_l4.sh"
# shellcheck source=scripts/lib_tmux_jobs.sh
. "$(dirname "$0")/lib_tmux_jobs.sh"

activate() {
    [ -f "$VENV/bin/activate" ] || die "no virtual environment in $VENV (run: $0 install)"
    # shellcheck disable=SC1090,SC1091
    . "$VENV/bin/activate"
}

# the environment steps are those of the T1 launcher (same machine, same virtual environment)
step_check()   { VENV="$VENV" bash "$T1_SCRIPT" check; }
step_install() { VENV="$VENV" bash "$T1_SCRIPT" install; }
step_build()   { VENV="$VENV" bash "$T1_SCRIPT" build; }
step_test()    { VENV="$VENV" bash "$T1_SCRIPT" test; }

step_eval_t1() {
    # the T1 suite on the existing T1 bundle, in its own session (cma-vpa-t1-eval); no T1 retraining
    [ -f "$T1_RUN_DIR/bundle.pt" ] || die "no T1 bundle in $T1_RUN_DIR (set T1_RUN_DIR)"
    env RUN_DIR="$T1_RUN_DIR" DATA_DIR="/dev/shm/cma_vpa_t1" TMUX_SESSION="cma-vpa-t1" VENV="$VENV" \
        EPISODES="${T1_EPISODES:-20}" EVAL_WORKERS="$EVAL_WORKERS" EVAL_EXTRA="" bash "$T1_SCRIPT" eval
}

step_smoke() {
    activate
    say "T2 smoke run on $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")')"
    rm -rf "$SMOKE_DIR"
    # --amp bf16 exercises the mixed-precision path of the full run on the tiny networks
    python run_t2_training.py --profile smoke --out "$SMOKE_DIR" --amp bf16
    python run_sitl_demo.py --task t2 --checkpoint "$SMOKE_DIR/bundle.pt" --eval-suite t2 --episodes 2 --t-max 6 \
        --workers "$EVAL_WORKERS"
    echo "smoke run complete: $SMOKE_DIR/summary.json, $SMOKE_DIR/eval_t2/eval_t2.md"
    echo "(the smoke networks are tiny and barely trained; this run checks the wiring, not assembly quality)"
}

restore_data() {
    # /dev/shm does not survive a reboot: bring the shards back from the copy on disk
    if [ ! -f "$DATA_DIR/expert.json" ] && [ -f "$RUN_DIR/data_copy/expert.json" ]; then
        say "restoring shards from $RUN_DIR/data_copy"
        mkdir -p "$DATA_DIR"
        cp -a "$RUN_DIR/data_copy/." "$DATA_DIR/"
    fi
}

run_logged() {
    # run_logged LOG CMD...: live output in this pane, appended to LOG; returns the exit code of CMD
    local log="$1"; shift
    mkdir -p "$(dirname "$log")"
    printf '\n===== %s  %s\n' "$(date '+%F %T')" "$*" >> "$log"
    PYTHONUNBUFFERED=1 "$@" 2>&1 | tee -a "$log"
}

step_train() {
    activate
    mkdir -p "$RUN_DIR" "$DATA_DIR"
    job_start train "$TMUX_SESSION" "$RUN_DIR/train.log" "$RUN_DIR/train.status" || {
        echo "  metrics:  $RUN_DIR/metrics.jsonl (one JSON object per log event), $RUN_DIR/summary.json"
        echo "  stop:     Ctrl-c inside the session; then '$0 train' resumes the run"
        return 0
    }
    job_begin train "$RUN_DIR/train.log" "$RUN_DIR/train.status"
    restore_data
    say "full T2 run (profile ncp-l4) -> $RUN_DIR, shards in $DATA_DIR"
    # --resume skips finished stages and continues Stage 1 / 4 / 5 from their last in-stage checkpoint
    local rc=0
    # shellcheck disable=SC2086
    run_logged "$RUN_DIR/train.log" python run_t2_training.py --profile ncp-l4 --out "$RUN_DIR" \
        --data-dir "$DATA_DIR" --resume $EXTRA || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "training stopped with exit code $rc; '$0 train' resumes it" | tee -a "$RUN_DIR/train.log"
        return "$rc"
    fi
    mkdir -p "$RUN_DIR/data_copy"
    cp -a "$DATA_DIR/." "$RUN_DIR/data_copy/"
    echo "training finished; bundle: $RUN_DIR/bundle.pt; next: bash $0 eval" | tee -a "$RUN_DIR/train.log"
}

step_status() {
    [ -f "$RUN_DIR/train.log" ] || [ -f "$RUN_DIR/train.status" ] || die "no run in $RUN_DIR"
    # a finished job's session is gone: its exit code is read from RUN_DIR/<step>.status
    job_report train "$TMUX_SESSION" "$RUN_DIR/train.log" "$RUN_DIR/train.status"
    if [ -f "$RUN_DIR/eval.status" ] || [ -f "$RUN_DIR/eval.log" ]; then
        echo
        job_report eval "$TMUX_SESSION-eval" "$RUN_DIR/eval.log" "$RUN_DIR/eval.status"
    fi
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
    [ -f "$RUN_DIR/bundle.pt" ] && echo "bundle ready: $RUN_DIR/bundle.pt"
    return 0
}

step_eval() {
    activate
    [ -f "$RUN_DIR/bundle.pt" ] || die "no bundle in $RUN_DIR yet (training still running? see: $0 status)"
    job_start eval "$TMUX_SESSION-eval" "$RUN_DIR/eval.log" "$RUN_DIR/eval.status" || return 0
    job_begin eval "$RUN_DIR/eval.log" "$RUN_DIR/eval.status"
    say "trained-network evaluation suite T2 (Table 6), $EPISODES episodes per occlusion level and variant"
    # shellcheck disable=SC2086  # EVAL_EXTRA holds several arguments
    run_logged "$RUN_DIR/eval.log" python run_sitl_demo.py --task t2 --checkpoint "$RUN_DIR/bundle.pt" \
        --eval-suite t2 --episodes "$EPISODES" --workers "$EVAL_WORKERS" $EVAL_EXTRA
    echo "report: $RUN_DIR/eval_t2/eval_t2.md and eval_t2.json"
}

case "${1:-}" in
    eval-t1) step_eval_t1 ;;
    check)   step_check ;;
    install) step_install ;;
    build)   step_build ;;
    test)    step_test ;;
    smoke)   step_smoke ;;
    train)   step_train ;;
    status)  step_status ;;
    eval)    step_eval ;;
    all)     step_check; step_install; step_build; step_test; step_smoke; step_train ;;
    *)       sed -n '5,58p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
