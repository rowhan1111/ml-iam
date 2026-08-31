#!/bin/bash
# Wrapper around gpu_guard.sh that (re-)arms whenever a protected job appears.
#
# Usage: scripts/gpu_guard_rearm.sh <victim_pid> <protect_pattern> [min_free_mb] [poll_s] [breaches] [logfile]
#
# Watches for a process matching <protect_pattern>. While one exists, runs
# gpu_guard.sh so the victim is shut down first if the GPU runs out. When no
# protected job is running the victim is left alone -- it has the card to
# itself and there is nothing to protect.
set -uo pipefail
VICTIM="${1:?need victim_pid}"
PATTERN="${2:?need protect_pattern}"
MIN_FREE_MB="${3:-400}"; POLL_S="${4:-15}"; BREACHES="${5:-3}"; LOGFILE="${6:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') [rearm] $*"; }
log "watching for protected job matching '$PATTERN'; victim=$VICTIM"
while kill -0 "$VICTIM" 2>/dev/null; do
  # Resolve the protected job, skipping our own processes. pgrep -f matches
  # on the full command line, and this script's own argv contains $PATTERN --
  # so a naive match arms the guard against itself (observed 2026-08-31).
  PROTECT=""
  for cand in $(pgrep -f "$PATTERN" 2>/dev/null); do
    [[ "$cand" == "$$" || "$cand" == "$PPID" ]] && continue
    cl=$( { tr '\0' ' ' < "/proc/$cand/cmdline"; } 2>/dev/null )
    # Unreadable cmdline = the candidate already exited (typically the pgrep
    # subshell itself). Skip rather than arm the guard against a dead PID.
    [[ -z "$cl" ]] && continue
    [[ "$cl" == *gpu_guard* ]] && continue     # this guard, or its tmux/tee wrapper
    [[ "$cl" == *pgrep* ]] && continue
    kill -0 "$cand" 2>/dev/null || continue
    PROTECT="$cand"; break
  done
  if [[ -n "${PROTECT:-}" ]]; then
    log "protected job appeared (pid $PROTECT) -- arming gpu guard"
    bash "$HERE/gpu_guard.sh" "$VICTIM" "$PROTECT" "$MIN_FREE_MB" "$POLL_S" "$BREACHES" "$LOGFILE"
    rc=$?
    log "gpu guard exited rc=$rc"
    [[ $rc -eq 2 ]] && { log "victim was killed to protect $PROTECT; stopping"; exit 2; }
  fi
  sleep 10
done
log "victim $VICTIM finished; rearm watcher exiting"
