# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""tmux job handling of the NCP L4 launchers (scripts/lib_tmux_jobs.sh): a finished job records its exit
code and closes its own session; 'status' reads the record once the session is gone."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "scripts" / "lib_tmux_jobs.sh"

FAKE_TMUX = r"""#!/usr/bin/env bash
# records every call; no session exists unless FAKE_SESSION names one
printf '%s\n' "$*" >> "$FAKE_TMUX_LOG"
case "$1" in
    has-session) [ -n "${FAKE_SESSION:-}" ] && [ "$3" = "=$FAKE_SESSION" ] ;;
    list-panes) echo 0 ;;
    list-windows) echo "0: job* (1 panes)" ;;
    *) exit 0 ;;
esac
"""


def bash(snippet: str, tmp: Path, env: dict | None = None, fake: bool = True) -> subprocess.CompletedProcess:
    """Run ``snippet`` after sourcing the library, with a fake tmux first on PATH (``fake=True``)."""
    e = {k: v for k, v in os.environ.items() if k not in ("TMUX", "CMA_VPA_JOB_SESSION", "TMUX_KEEP_OPEN")}
    if fake:
        bindir = tmp / "bin"
        bindir.mkdir(exist_ok=True)
        (bindir / "tmux").write_text(FAKE_TMUX)
        (bindir / "tmux").chmod(0o755)
        e["PATH"] = f"{bindir}:{e['PATH']}"
        e["FAKE_TMUX_LOG"] = str(tmp / "tmux.calls")
    e.update(env or {})
    prog = (f"set -euo pipefail\ndie() {{ echo \"error: $*\" >&2; exit 1; }}\nSCRIPT=launcher.sh\n"
            f"PASS_VARS=(RUN_DIR)\nRUN_DIR={tmp}/run\n. {LIB}\n{snippet}\n")
    return subprocess.run(["bash", "-c", prog], cwd=tmp, env=e, capture_output=True, text=True, timeout=60)


def calls(tmp: Path) -> str:
    f = tmp / "tmux.calls"
    return f.read_text() if f.exists() else ""


def record(path: Path) -> dict:
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


def test_launchers_parse_and_source_the_library():
    for script in sorted((ROOT / "scripts").glob("*.sh")):
        assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0, script
    for launcher in sorted((ROOT / "scripts").glob("setup_and_run_*.sh")):
        text = launcher.read_text()
        assert "lib_tmux_jobs.sh" in text and "job_start" in text and "job_begin" in text, launcher
        assert "remain-on-exit on" not in text and "nohup" not in text


def test_job_start_outside_tmux_opens_a_session_that_closes_itself(tmp_path):
    r = bash('job_start eval cma-test-eval "$RUN_DIR/eval.log" "$RUN_DIR/eval.status" || echo "rc=$?"', tmp_path)
    assert "rc=1" in r.stdout and "closes itself when the job ends" in r.stdout
    c = calls(tmp_path)
    assert "new-session -d -s cma-test-eval" in c and "remain-on-exit off" in c
    assert "CMA_VPA_JOB_SESSION=cma-test-eval" in c and "launcher.sh eval" in c
    r = bash('job_start eval s2 l st || true', tmp_path, {"TMUX_KEEP_OPEN": "1"})
    assert "remain-on-exit on" in calls(tmp_path) and "TMUX_KEEP_OPEN=1" in calls(tmp_path)
    # inside tmux the job runs in the foreground; no session is opened
    (tmp_path / "tmux.calls").unlink()
    r = bash('job_start eval s3 l st && echo foreground', tmp_path, {"TMUX": "/tmp/x,1,0"})
    assert "foreground" in r.stdout and "new-session" not in calls(tmp_path)
    # a session that still runs a job is not replaced
    r = bash('job_start eval busy l st || true', tmp_path, {"FAKE_SESSION": "busy"})
    assert r.returncode == 1 and "still running a job" in r.stderr


@pytest.mark.parametrize("rc", [0, 3])
def test_job_records_its_exit_code_and_kills_its_own_session(tmp_path, rc):
    r = bash(f'job_begin train "$RUN_DIR/train.log" "$RUN_DIR/train.status"; echo working; exit {rc}', tmp_path,
             {"CMA_VPA_JOB_SESSION": "cma-test", "TMUX": "/tmp/x,1,0"})
    assert r.returncode == rc and "working" in r.stdout
    rec = record(tmp_path / "run" / "train.status")
    assert rec["state"] == ("finished" if rc == 0 else "failed") and rec["exit"] == str(rc)
    assert rec["step"] == "train" and rec["started"] and rec["finished"]
    log = (tmp_path / "run" / "train.log").read_text()
    assert log.rstrip().endswith(f"(exit code {rc})")
    assert "kill-session -t =cma-test" in calls(tmp_path)


def test_kept_open_or_foreign_sessions_are_not_killed(tmp_path):
    bash('job_begin eval "$RUN_DIR/eval.log" "$RUN_DIR/eval.status"; exit 0', tmp_path,
         {"CMA_VPA_JOB_SESSION": "cma-test", "TMUX_KEEP_OPEN": "1", "TMUX": "/tmp/x,1,0"})
    assert "kill-session" not in calls(tmp_path)
    bash('job_begin eval "$RUN_DIR/eval.log" "$RUN_DIR/eval.status"; exit 0', tmp_path, {"TMUX": "/tmp/x,1,0"})
    assert "kill-session" not in calls(tmp_path)          # the user's own tmux session runs the job: left alone
    assert record(tmp_path / "run" / "eval.status")["state"] == "finished"


def test_status_reads_the_record_when_the_session_is_gone(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "train.log").write_text("epoch 9\n===== 2026-12-09 10:00:00  train failed (exit code 3)\n")
    (run / "train.status").write_text("step=train\nstate=failed\nexit=3\nstarted=a\nfinished=2026-12-09 10:00:00\n")
    r = bash('job_report train cma-test "$RUN_DIR/train.log" "$RUN_DIR/train.status"', tmp_path)
    assert "train: FAILED at 2026-12-09 10:00:00 (exit code 3)" in r.stdout and "epoch 9" in r.stdout
    (run / "train.status").write_text("step=train\nstate=finished\nexit=0\nfinished=2026-12-09 11:00:00\n")
    r = bash('job_report train cma-test "$RUN_DIR/train.log" "$RUN_DIR/train.status"', tmp_path)
    assert "train: finished at 2026-12-09 11:00:00 (exit code 0)" in r.stdout
    (run / "train.status").write_text("step=train\nstate=running\npid=999999999\nstarted=2026-12-09 09:00:00\n")
    r = bash('job_report train cma-test "$RUN_DIR/train.log" "$RUN_DIR/train.status"', tmp_path)
    assert "stopped without an exit record" in r.stdout
    r = bash('job_report train cma-test "$RUN_DIR/train.log" "$RUN_DIR/train.status"', tmp_path,
             {"FAKE_SESSION": "cma-test"})
    assert "train: running in tmux session 'cma-test'" in r.stdout
    r = bash('job_report eval cma-test-eval "$RUN_DIR/eval.log" "$RUN_DIR/eval.status"', tmp_path)
    assert "eval: not started" in r.stdout


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")
@pytest.mark.parametrize("keep", ["0", "1"])
def test_real_tmux_session_closes_itself_after_the_job(tmp_path, keep):
    """End to end with tmux on a private socket: the job's exit code lands in the record, then the session is
    gone (or, with TMUX_KEEP_OPEN=1, kept with a dead pane)."""
    launcher = tmp_path / "launcher.sh"
    launcher.write_text(f"""#!/usr/bin/env bash
set -euo pipefail
die() {{ echo "error: $*" >&2; exit 1; }}
SCRIPT="$0"
PASS_VARS=(RUN_DIR)
RUN_DIR="${{RUN_DIR:-{tmp_path}/run}}"
. {LIB}
case "$1" in
    job) job_start job cma-vpa-launcher-test "$RUN_DIR/job.log" "$RUN_DIR/job.status" || exit 0
         job_begin job "$RUN_DIR/job.log" "$RUN_DIR/job.status"
         echo "job output" | tee -a "$RUN_DIR/job.log"; sleep 1; exit 7 ;;
    status) job_report job cma-vpa-launcher-test "$RUN_DIR/job.log" "$RUN_DIR/job.status" ;;
esac
""")
    env = {k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_PANE", "CMA_VPA_JOB_SESSION")}
    env.update(TMUX_TMPDIR=str(tmp_path), TMUX_KEEP_OPEN=keep)
    tm = lambda *a: subprocess.run(["tmux", *a], env=env, capture_output=True, text=True)  # noqa: E731
    try:
        r = subprocess.run(["bash", str(launcher), "job"], cwd=tmp_path, env=env, capture_output=True, text=True,
                           timeout=30)
        assert r.returncode == 0 and "started 'job' in tmux session" in r.stdout, r.stderr
        status = tmp_path / "run" / "job.status"
        t0 = time.time()
        while time.time() - t0 < 30 and not (status.exists() and record(status).get("state") == "failed"):
            time.sleep(0.2)
        assert record(status)["exit"] == "7"
        t0 = time.time()
        alive = lambda: tm("list-panes", "-t", "=cma-vpa-launcher-test", "-F", "#{pane_dead}")  # noqa: E731
        while keep == "0" and time.time() - t0 < 15 and tm("has-session", "-t", "=cma-vpa-launcher-test").returncode == 0:
            time.sleep(0.2)
        if keep == "0":
            assert tm("has-session", "-t", "=cma-vpa-launcher-test").returncode != 0      # closed itself
        else:
            while time.time() - t0 < 15 and alive().stdout.strip() != "1":
                time.sleep(0.2)
            assert alive().stdout.strip() == "1"                                          # kept, pane dead
        r = subprocess.run(["bash", str(launcher), "status"], cwd=tmp_path, env=env, capture_output=True, text=True,
                           timeout=30)
        assert "job: FAILED" in r.stdout and "(exit code 7)" in r.stdout and "job output" in r.stdout
    finally:
        tm("kill-server")


def test_t2_launcher_runs_in_its_own_self_closing_sessions(tmp_path):
    """train / eval of the T2 launcher open cma-vpa-t2 / cma-vpa-t2-eval; eval-t1 hands the T1 bundle to the
    T1 launcher, which opens cma-vpa-t1-eval on the T1 run directory."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "tmux").write_text(FAKE_TMUX)
    (bindir / "tmux").chmod(0o755)
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("# test venv\n")
    e = {k: v for k, v in os.environ.items() if k not in ("TMUX", "CMA_VPA_JOB_SESSION", "TMUX_KEEP_OPEN",
                                                          "RUN_DIR", "DATA_DIR", "TMUX_SESSION")}
    e.update(PATH=f"{bindir}:{e['PATH']}", FAKE_TMUX_LOG=str(tmp_path / "tmux.calls"), VENV=str(tmp_path / "venv"),
             RUN_DIR=str(tmp_path / "t2run"), DATA_DIR=str(tmp_path / "t2data"), T1_RUN_DIR=str(tmp_path / "t1run"))
    script = ["bash", "scripts/setup_and_run_t2_ncp_l4.sh"]

    def run(step):
        return subprocess.run(script + [step], cwd=ROOT, env=e, capture_output=True, text=True, timeout=60)

    r = run("train")
    assert r.returncode == 0, r.stderr
    c = calls(tmp_path)
    assert "new-session -d -s cma-vpa-t2 " in c and "setup_and_run_t2_ncp_l4.sh train" in c
    assert "remain-on-exit off" in c and "CMA_VPA_JOB_SESSION=cma-vpa-t2 " in c
    assert run("eval").returncode != 0                         # no bundle yet
    (tmp_path / "t2run" / "bundle.pt").write_text("")
    assert run("eval").returncode == 0
    assert "new-session -d -s cma-vpa-t2-eval " in calls(tmp_path)
    assert run("eval-t1").returncode != 0                      # no T1 bundle
    (tmp_path / "t1run").mkdir()
    (tmp_path / "t1run" / "bundle.pt").write_text("")
    r = run("eval-t1")
    assert r.returncode == 0, r.stderr
    c = calls(tmp_path)
    assert "new-session -d -s cma-vpa-t1-eval " in c and "setup_and_run_ncp_l4.sh eval" in c
    assert f"RUN_DIR={tmp_path / 't1run'}" in c
    # status reads the record of a finished job whose session is gone
    (tmp_path / "t2run" / "train.status").write_text("step=train\nstate=finished\nexit=0\nfinished=2026-12-09 10:00:00\n")
    r = run("status")
    assert r.returncode == 0 and "finished" in r.stdout
    usage = subprocess.run(script, cwd=ROOT, env=e, capture_output=True, text=True, timeout=60)
    assert usage.returncode == 2 and "eval-t1" in usage.stdout and "cma-vpa-t2-eval" in usage.stdout
