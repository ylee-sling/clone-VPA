# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
#
# tmux job handling shared by the NCP L4 launchers (sourced, not run).
#
#   job_start STEP SESSION LOG STATUS    Outside tmux: start 'bash $SCRIPT STEP' in a new detached session,
#                                        print how to follow it and return 1. Inside tmux: return 0, and the
#                                        caller runs the job in the foreground of the current pane.
#   job_begin STEP LOG STATUS            Record the job as running in STATUS and arrange that its exit code is
#                                        recorded (in STATUS and at the end of LOG) when the script exits.
#   job_report STEP SESSION LOG STATUS   Print "running", "finished", "FAILED (exit code N)" or "stopped
#                                        without an exit record", then the end of LOG.
#
# A session opened by job_start runs nothing but the job and closes itself when the job ends, after the
# exit code is recorded, so 'tmux ls' lists only jobs that are still running; 'status' reads the record
# once the session is gone. TMUX_KEEP_OPEN=1 keeps the finished pane open for reading instead.
# The caller defines SCRIPT (path of the launcher), PASS_VARS (array of variables handed to the new
# session) and die().

session_alive() {
    # 0 if tmux session $1 exists with a live pane (a finished job kept with TMUX_KEEP_OPEN=1 has a dead one)
    tmux has-session -t "=$1" 2>/dev/null || return 1
    tmux list-panes -t "=$1" -F '#{pane_dead}' 2>/dev/null | grep -q '^0$'
}

_job_record() {
    # _job_record STATUS key=value...: replace the record atomically
    local f="$1"
    shift
    mkdir -p "$(dirname "$f")"
    printf '%s\n' "$@" > "$f.tmp.$$" && mv -f "$f.tmp.$$" "$f"
}

_job_field() {
    # _job_field STATUS KEY: value of KEY in a record ('' if absent)
    sed -n "s/^$2=//p" "$1" 2>/dev/null | tail -n 1
}

job_start() {
    local step="$1" session="$2" log="$3" status="$4"
    [ -n "${TMUX:-}" ] && return 0
    command -v tmux >/dev/null || die "tmux not found (sudo apt-get install -y tmux)"
    if session_alive "$session"; then
        die "tmux session '$session' is still running a job. Attach with: tmux attach -t $session
       (to start another job alongside it, set TMUX_SESSION to a different name)"
    fi
    tmux kill-session -t "=$session" 2>/dev/null || true      # a finished session kept with TMUX_KEEP_OPEN=1
    local cmd v keep=off
    [ "${TMUX_KEEP_OPEN:-0}" = 1 ] && keep=on
    cmd="cd $(printf '%q' "$PWD") && env"
    for v in "${PASS_VARS[@]}" TMUX_KEEP_OPEN; do
        cmd+=" $v=$(printf '%q' "${!v:-}")"
    done
    cmd+=" CMA_VPA_JOB_SESSION=$(printf '%q' "$session") bash $(printf '%q' "$SCRIPT") $step"
    # remain-on-exit is set on the window explicitly, so that a global tmux setting cannot keep it open
    tmux new-session -d -s "$session" -x 200 -y 50 "$cmd" \; set-option -w remain-on-exit "$keep"
    if [ "$keep" = on ]; then
        echo "started '$step' in tmux session '$session' (kept open after the job: TMUX_KEEP_OPEN=1)"
    else
        echo "started '$step' in tmux session '$session' (the session closes itself when the job ends)"
    fi
    echo "  attach:   tmux attach -t $session      (detach again with Ctrl-b d)"
    echo "  log:      $log"
    echo "  status:   bash $SCRIPT status            (exit code of a finished job: $status)"
    return 1
}

job_begin() {
    _JOB_STEP="$1"
    _JOB_LOG="$2"
    _JOB_STATUS="$3"
    _JOB_START="$(date '+%F %T')"
    local where="${CMA_VPA_JOB_SESSION:-}"
    [ -z "$where" ] && [ -n "${TMUX:-}" ] && where="(the current tmux pane)"
    _job_record "$_JOB_STATUS" "step=$_JOB_STEP" "state=running" "pid=$$" "session=$where" \
        "started=$_JOB_START" "log=$_JOB_LOG"
    trap '_job_end $?' EXIT
}

_job_end() {
    local rc="$1" state=finished end s
    [ "$rc" -eq 0 ] || state=failed
    end="$(date '+%F %T')"
    _job_record "$_JOB_STATUS" "step=$_JOB_STEP" "state=$state" "exit=$rc" "started=$_JOB_START" \
        "finished=$end" "log=$_JOB_LOG"
    mkdir -p "$(dirname "$_JOB_LOG")"
    printf '===== %s  %s %s (exit code %s)\n' "$end" "$_JOB_STEP" "$state" "$rc" >> "$_JOB_LOG"
    # the session job_start opened for this job closes now (its only window is this one)
    s="${CMA_VPA_JOB_SESSION:-}"
    if [ -n "$s" ] && [ "${TMUX_KEEP_OPEN:-0}" != 1 ] && command -v tmux >/dev/null &&
        [ "$(tmux list-windows -t "=$s" 2>/dev/null | wc -l)" -le 1 ]; then
        tmux kill-session -t "=$s" 2>/dev/null || true
    fi
    exit "$rc"
}

job_report() {
    local step="$1" session="$2" log="$3" status="$4" state pid
    if command -v tmux >/dev/null && session_alive "$session"; then
        echo "$step: running in tmux session '$session' (tmux attach -t $session)"
    elif [ -f "$status" ]; then
        state="$(_job_field "$status" state)"
        case "$state" in
            finished) echo "$step: finished at $(_job_field "$status" finished) (exit code 0)" ;;
            failed) echo "$step: FAILED at $(_job_field "$status" finished)" \
                "(exit code $(_job_field "$status" exit)); see $log" ;;
            running)
                pid="$(_job_field "$status" pid)"
                if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
                    echo "$step: running (PID $pid, $(_job_field "$status" session))"
                else
                    echo "$step: stopped without an exit record (killed, or the machine restarted);" \
                        "started $(_job_field "$status" started)"
                fi
                ;;
            *) echo "$step: unreadable record $status" ;;
        esac
    else
        echo "$step: not started"
    fi
    if [ -f "$log" ]; then
        tail -n 12 "$log"
    fi
    return 0
}
