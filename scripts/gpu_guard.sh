#!/bin/bash
# GPU contention guard: protects a HIGHER-priority GPU job by shutting down a
# LOWER-priority one when the card runs out.
#
# Usage:
#   scripts/gpu_guard.sh <victim_pid> <protect_pid> [min_free_mb] [poll_s] [breaches] [logfile]
#
#   victim_pid   PID whose process GROUP is killed when the GPU is exhausted
#   protect_pid  PID that must survive (never signalled; only watched)
#   min_free_mb  kill the victim when free GPU memory stays below this (default 400)
#   poll_s       seconds between polls (default 15)
#   breaches     consecutive low-memory polls required to kill (default 3)
#   logfile      victim's stdout log, scanned for CUDA OOM tracebacks
#
# Two independent triggers, both killing ONLY the victim:
#   1. reactive  -- a CUDA OOM appears in the victim's log
#   2. proactive -- free GPU memory sits below min_free_mb, i.e. the victim is
#                   about to starve the protected job
#
# PID/PGID-based on purpose (same rationale as memory_watchdog.sh): a pgrep
# pattern loose enough to match a training command also matches the shells
# that launched it.
#
# Exits 0 if the victim finished on its own, 2 if it had to be killed,
# 3 if the guard refused to run (victim shares this shell's session).

set -uo pipefail

VICTIM="${1:?usage: gpu_guard.sh <victim_pid> <protect_pid> [min_free_mb] [poll_s] [breaches] [logfile]}"
PROTECT="${2:?need protect_pid}"
MIN_FREE_MB="${3:-400}"
POLL_S="${4:-15}"
BREACHES="${5:-3}"
LOGFILE="${6:-}"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

# Refuse to guard anything in our own session -- otherwise killing the
# victim's process group takes the guard (and its harness) with it.
MY_SESS=$(ps -o sess= -p $$ | tr -d ' ')
VICTIM_SESS=$(ps -o sess= -p "$VICTIM" 2>/dev/null | tr -d ' ')
if [[ -z "$VICTIM_SESS" ]]; then
  log "victim pid $VICTIM not running; nothing to guard"; exit 0
fi
if [[ "$VICTIM_SESS" == "$MY_SESS" ]]; then
  log "REFUSING: victim $VICTIM shares this shell's session ($MY_SESS)"; exit 3
fi

VICTIM_PGID=$(ps -o pgid= -p "$VICTIM" | tr -d ' ')
log "gpu guard start: victim=$VICTIM (pgid=$VICTIM_PGID) protect=$PROTECT min_free=${MIN_FREE_MB}MB poll=${POLL_S}s breaches=$BREACHES"

kill_victim() {
  local why="$1"
  log "KILLING victim process group $VICTIM_PGID -- $why"
  kill -TERM -- "-$VICTIM_PGID" 2>/dev/null
  for _ in $(seq 1 15); do
    kill -0 "$VICTIM" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$VICTIM" 2>/dev/null; then
    log "victim still alive after SIGTERM; sending SIGKILL"
    kill -KILL -- "-$VICTIM_PGID" 2>/dev/null
  fi
  if kill -0 "$PROTECT" 2>/dev/null; then
    log "protected job $PROTECT still alive -- good"
  else
    log "WARNING: protected job $PROTECT is NOT running"
  fi
  log "victim shut down; GPU freed for $PROTECT"
}

count=0
while kill -0 "$VICTIM" 2>/dev/null; do
  # --- trigger 1: CUDA OOM in the victim's log ---
  if [[ -n "$LOGFILE" && -f "$LOGFILE" ]]; then
    if tail -n 200 "$LOGFILE" 2>/dev/null | grep -qiE "CUDA out of memory|torch\.OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED"; then
      log "CUDA OOM detected in $LOGFILE"
      kill_victim "GPU OOM in victim"
      exit 2
    fi
  fi

  # --- trigger 2: card nearly exhausted ---
  read -r used total < <(nvidia-smi --query-gpu=memory.used,memory.total \
                          --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
  if [[ -n "${used:-}" && -n "${total:-}" ]]; then
    free_mb=$(( total - used ))
    if (( free_mb < MIN_FREE_MB )); then
      count=$(( count + 1 ))
      log "LOW GPU: ${free_mb}MB free (< ${MIN_FREE_MB}) breach ${count}/${BREACHES}"
      if (( count >= BREACHES )); then
        kill_victim "GPU exhausted (${free_mb}MB free); protecting $PROTECT"
        exit 2
      fi
    else
      (( count > 0 )) && log "GPU recovered: ${free_mb}MB free; breach counter reset"
      count=0
    fi
  fi

  # --- alert if the protected job dies while we are guarding ---
  if ! kill -0 "$PROTECT" 2>/dev/null; then
    log "ALERT: protected job $PROTECT exited while victim still running"
    exit 0
  fi

  sleep "$POLL_S"
done

log "victim $VICTIM finished on its own; guard exiting"
exit 0
