#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# CMA-VPA Task T1 on a Naver Cloud Platform (NCP) Ubuntu server with one NVIDIA L4
# (24 GB VRAM, ~48 GB RAM, few vCPUs, block storage with capped IOPS).
#
# Run from the repository root, step by step or all at once:
#
#   bash scripts/setup_and_run_ncp_l4.sh check     # GPU, driver, RAM, /dev/shm, compiler, Python
#   bash scripts/setup_and_run_ncp_l4.sh install   # virtual environment, CUDA PyTorch, this package
#   bash scripts/setup_and_run_ncp_l4.sh build     # compile and benchmark the native Stage-A kernel
#   bash scripts/setup_and_run_ncp_l4.sh test      # pytest (all tests, native path)
#   bash scripts/setup_and_run_ncp_l4.sh smoke     # end-to-end smoke run on the GPU + evaluation suite
#   bash scripts/setup_and_run_ncp_l4.sh train     # full ncp-l4 run in a tmux session (resumable)
#   bash scripts/setup_and_run_ncp_l4.sh status    # running / finished / failed (exit code) of train and eval
#   bash scripts/setup_and_run_ncp_l4.sh eval      # T1 hypothesis readouts (H1-H4, S1-S3), in a tmux session
#   bash scripts/setup_and_run_ncp_l4.sh all       # check, install, build, test, smoke, train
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
#   RUN_DIR    run directory on the block device                  (default runs/t1_ncp_l4)
#   DATA_DIR   shard directory; /dev/shm keeps it in RAM          (default /dev/shm/cma_vpa_t1)
#   VENV       virtual environment                                (default .venv)
#   EPISODES   episodes per variant of the main evaluation cell   (default 20; R0 and the other cells
#              use fewer, see run_sitl_demo.py --help)
#   EVAL_WORKERS  worker processes of the evaluation suite         (default 0: min(7, CPUs - 1) on a GPU)
#   EVAL_EXTRA    extra arguments for the suite, e.g. EVAL_EXTRA="--legacy-row --episodes-tight 10"
#   TORCH_INDEX_URL  wheel index for PyTorch, if the default CUDA build does not match the driver
#              (pick the build for the driver shown by nvidia-smi: https://pytorch.org/get-started/locally/)
#   EXTRA      extra arguments for run_t1_training.py, e.g. EXTRA="--s1-steps 40000 --seed 1"
#   TMUX_SESSION  tmux session of the full run; the evaluation uses TMUX_SESSION-eval (default cma-vpa-t1)
#   TMUX_KEEP_OPEN  1 keeps a finished job's session open for reading its last output (default 0)
#
# Why the defaults look like this. The training loop does no disk I/O: the trajectories are a few
# contiguous .npy arrays of states (a few hundred MB) that are loaded once and kept on the GPU, frames
# are rendered on the GPU, and the frozen latents are cached once after Stage 1. DATA_DIR in /dev/shm
# also keeps the DAgger shards off the block device; they are copied to RUN_DIR/data_copy when the run
# ends, and restored from there if /dev/shm was emptied by a reboot. Checkpoints (a few hundred MB in
# total) are the only regular writes to RUN_DIR.

set -euo pipefail

RUN_DIR="${RUN_DIR:-runs/t1_ncp_l4}"
DATA_DIR="${DATA_DIR:-/dev/shm/cma_vpa_t1}"
VENV="${VENV:-.venv}"
EPISODES="${EPISODES:-20}"
EVAL_WORKERS="${EVAL_WORKERS:-0}"
EVAL_EXTRA="${EVAL_EXTRA:-}"
EXTRA="${EXTRA:-}"
SMOKE_DIR="${SMOKE_DIR:-runs/smoke_ncp_l4}"
TMUX_SESSION="${TMUX_SESSION:-cma-vpa-t1}"
# settings handed to the script when it is started again inside a new tmux session
PASS_VARS=(RUN_DIR DATA_DIR VENV EPISODES EVAL_WORKERS EVAL_EXTRA EXTRA SMOKE_DIR TMUX_SESSION TORCH_INDEX_URL)

say() { printf '\n== %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ -f run_t1_training.py ] || die "run this script from the repository root"
SCRIPT="$0"
# shellcheck source=scripts/lib_tmux_jobs.sh
. "$(dirname "$0")/lib_tmux_jobs.sh"

activate() {
    [ -f "$VENV/bin/activate" ] || die "no virtual environment in $VENV (run: $0 install)"
    # shellcheck disable=SC1090,SC1091
    . "$VENV/bin/activate"
}

step_check() {
    say "environment check"
    command -v nvidia-smi >/dev/null || die "nvidia-smi not found: install the NVIDIA driver for the L4 first"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "L4" || echo "note: the GPU is not an L4; the preset is tuned for 24 GB"
    echo "vCPUs:      $(nproc)"
    echo "RAM:        $(free -g | awk '/^Mem:/ {print $2 " GB total, " $7 " GB available"}')"
    echo "/dev/shm:   $(df -h /dev/shm | awk 'NR==2 {print $2 " total, " $4 " free"}')"
    echo "disk (.):   $(df -h . | awk 'NR==2 {print $4 " free"}')"
    echo "open files: $(ulimit -n) (ulimit -n)"
    if command -v tmux >/dev/null; then
        echo "tmux:       $(tmux -V)"
    else
        die "tmux not found: the train and eval steps run in tmux (sudo apt-get install -y tmux)"
    fi
    command -v python3 >/dev/null || die "python3 not found"
    python3 -c 'import sys; assert sys.version_info >= (3, 10), "Python >= 3.10 is required"; print("python:    ", sys.version.split()[0])'
    if command -v gcc >/dev/null || command -v cc >/dev/null || command -v clang >/dev/null; then
        echo "C compiler: $( (gcc --version 2>/dev/null || cc --version 2>/dev/null || clang --version) | head -n 1)"
    else
        echo "C compiler: none. Stage A will fall back to PyTorch (about 100x slower)."
        echo "            Install one with: sudo apt-get update && sudo apt-get install -y build-essential"
    fi
    shm_free_kb=$(df -k /dev/shm | awk 'NR==2 {print $4}')
    [ "$shm_free_kb" -gt 2000000 ] || echo "note: less than 2 GB free in /dev/shm; set DATA_DIR=$RUN_DIR/data to keep the shards on disk"
}

step_install() {
    say "virtual environment and packages"
    [ -d "$VENV" ] || python3 -m venv "$VENV" || die "python3 -m venv failed (sudo apt-get install -y python3-venv)"
    activate
    python -m pip install --upgrade pip
    # the default Linux wheel of PyTorch on PyPI is a CUDA build; it needs a recent NVIDIA driver
    if [ -n "${TORCH_INDEX_URL:-}" ]; then
        pip install torch --index-url "$TORCH_INDEX_URL"
    else
        pip install torch
    fi
    pip install -e ".[test]"
    python - <<'PY'
import torch
assert torch.cuda.is_available(), (
    f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) does not see the GPU. The wheel is probably newer "
    "than the NVIDIA driver supports: update the driver, or rerun 'install' with TORCH_INDEX_URL set to the "
    "wheel index of an older CUDA build (https://pytorch.org/get-started/locally/)")
dev = torch.device("cuda")
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0),
      f"| {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = torch.nn.Linear(8, 8).to(dev)(torch.randn(4, 8, device=dev))
assert y.dtype == torch.bfloat16
print("bfloat16 autocast: ok")
PY
}

step_build() {
    activate
    say "native Stage-A kernel"
    python -m cma_vpa.safety.native_build --build --require --bench
}

step_test() {
    activate
    say "test suite"
    python -m pytest -q
}

step_smoke() {
    activate
    say "smoke run on $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")')"
    rm -rf "$SMOKE_DIR"
    # --amp bf16 exercises the mixed-precision path of the full run on the tiny networks
    python run_t1_training.py --profile smoke --out "$SMOKE_DIR" --amp bf16
    python run_sitl_demo.py --checkpoint "$SMOKE_DIR/bundle.pt" --eval-suite t1 --episodes 2 --episodes-r0 1 \
        --episodes-diag 1 --episodes-tight 1 --bench-episodes 1 --bench-decisions 0 --t-max 15 \
        --workers "$EVAL_WORKERS"
    echo "smoke run complete: $SMOKE_DIR/summary.json, $SMOKE_DIR/eval_t1/eval_t1.md"
    echo "(the smoke networks are tiny and barely trained; this run checks the wiring, not flight quality)"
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
    say "full run (profile ncp-l4) -> $RUN_DIR, shards in $DATA_DIR"
    # --resume skips finished stages and continues Stage 1 / 4 / 5 from their last in-stage checkpoint,
    # so this same command restarts an interrupted run
    local rc=0
    # shellcheck disable=SC2086
    run_logged "$RUN_DIR/train.log" python run_t1_training.py --profile ncp-l4 --out "$RUN_DIR" \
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
    say "trained-network evaluation suite T1 (H1-H4, S1-S3), $EPISODES episodes per main variant"
    # shellcheck disable=SC2086  # EVAL_EXTRA holds several arguments
    run_logged "$RUN_DIR/eval.log" python run_sitl_demo.py --checkpoint "$RUN_DIR/bundle.pt" --eval-suite t1 \
        --episodes "$EPISODES" --with-expert --workers "$EVAL_WORKERS" $EVAL_EXTRA
    echo "report: $RUN_DIR/eval_t1/eval_t1.md and eval_t1.json"
}

case "${1:-}" in
    check)   step_check ;;
    install) step_install ;;
    build)   step_build ;;
    test)    step_test ;;
    smoke)   step_smoke ;;
    train)   step_train ;;
    status)  step_status ;;
    eval)    step_eval ;;
    all)     step_check; step_install; step_build; step_test; step_smoke; step_train ;;
    *)       sed -n '5,47p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
