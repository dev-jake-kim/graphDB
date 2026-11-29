#!/usr/bin/env bash
# GPU-idle watchdog for long resumable jobs running in a tmux session.
#
# Every INTERVAL seconds it samples GPU utilization. It reacts when utilization stays below
# THRESHOLD for IDLE_CHECKS consecutive samples, or as soon as the job's tmux session exits:
#   DONE       DONE_FILE exists                       → log event, exit 0
#   CRASHED    tmux session is gone without DONE_FILE → log event + last error, restart the job
#   STALLED    session alive, GPU idle, and the job log unchanged for STALL_SECONDS
#              → log event, kill + restart the job
# A GPU-idle job whose log is still advancing (e.g. CPU/Neo4j-bound Graphiti BFS search) is
# left alone. Restarts rely on the job being resumable (it skips work already saved). After
# MAX_RESTARTS restarts it logs GAVE_UP and exits 1. Every event is appended to
# logs/watchdog_events.log as "<iso time> <EVENT> <session> <detail>" so an external waiter
# can react to it.
#
# Usage: scripts/gpu_watchdog.sh SESSION DONE_FILE 'COMMAND'
#   e.g. scripts/gpu_watchdog.sh lme-answers results/.done 'python scripts/answer_lme.py'
set -uo pipefail
SESSION="${1:?tmux session}"; DONE_FILE="${2:?done marker file}"; COMMAND="${3:?command}"
INTERVAL="${INTERVAL:-60}"; THRESHOLD="${THRESHOLD:-10}"; IDLE_CHECKS="${IDLE_CHECKS:-5}"
STALL_SECONDS="${STALL_SECONDS:-1800}"; MAX_RESTARTS="${MAX_RESTARTS:-5}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
EVENTS="$ROOT/logs/watchdog_events.log"; JOBLOG="$ROOT/logs/$SESSION.log"
mkdir -p "$ROOT/logs"

event() { echo "$(date -Iseconds) $1 $SESSION ${2:-}" | tee -a "$EVENTS"; }

start_job() {
  tmux new -d -s "$SESSION" "source ~/miniconda3/etc/profile.d/conda.sh; conda activate graphdb; cd '$ROOT'; $COMMAND 2>&1 | tee -a '$JOBLOG'"
}

tmux has-session -t "$SESSION" 2>/dev/null || { rm -f "$DONE_FILE"; start_job; event STARTED "$COMMAND"; }
restarts=0; idle=0
while true; do
  sleep "$INTERVAL"
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | tail -n 1)
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    if [ "${util:-0}" -ge "$THRESHOLD" ]; then idle=0; continue; fi
    idle=$((idle + 1)); [ "$idle" -lt "$IDLE_CHECKS" ] && continue
    idle=0
    quiet=$(( $(date +%s) - $(stat -c %Y "$JOBLOG" 2>/dev/null || date +%s) ))
    [ "$quiet" -lt "$STALL_SECONDS" ] && continue   # GPU idle but job still making progress
    event STALLED "gpu ${util}%, log quiet ${quiet}s; last: $(tail -n 1 "$JOBLOG" | cut -c1-200)"
    tmux kill-session -t "$SESSION"
  elif [ -e "$DONE_FILE" ]; then
    event DONE "$DONE_FILE"; exit 0
  else
    event CRASHED "last: $(grep -E 'Error|Exception|Traceback|failures' "$JOBLOG" | tail -n 1 | cut -c1-200)"
  fi
  if [ "$restarts" -ge "$MAX_RESTARTS" ]; then event GAVE_UP "after $restarts restarts"; exit 1; fi
  restarts=$((restarts + 1)); start_job; event RESTARTED "attempt $restarts"
done
