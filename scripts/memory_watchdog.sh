#!/bin/bash
# Memory watchdog for long ml-iam training runs.
#
# Polls available memory and kills the guarded process tree BEFORE the kernel
# OOM-killer fires, so the run dies cleanly (partial results and logs intact
# on disk) instead of the machine thrashing or an unrelated process getting
# reaped. Motivated by this repo's TFT runs, which grew unboundedly and twice
# had to be killed by hand at ~200MB remaining.
#
# Usage:
#   scripts/memory_watchdog.sh <root_pid> [critical_mb] [warn_mb] [poll_s] [breaches]
#
#   root_pid     PID to guard; its whole descendant tree is monitored/killed
#   critical_mb  kill when available memory stays below this (default 800)
#   warn_mb      log a warning below this (default 2000)
#   poll_s       seconds between polls (default 15)
#   breaches     consecutive critical polls required to kill (default 3)
#
# PID-based (not pattern-based) on purpose: a pgrep pattern loose enough to
# match a training command also matches the shells that launched it, so the
# watchdog would kill its own harness.
#
# Exits 0 when the guarded process finishes on its own, 2 if it had to kill.

set -uo pipefail

ROOT_PID="${1:?usage: memory_watchdog.sh <root_pid> [critical_mb] [warn_mb] [poll_s] [breaches]}"
CRITICAL_MB="${2:-800}"
WARN_MB="${3:-2000}"
POLL_S="${4:-15}"
NEED_BREACHES="${5:-3}"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }
avail_mb() { free -m | awk '/^Mem:/{print $7}'; }

# Process group of the guarded root. Killing the whole group is the reliable
# way to take down a training run plus its DataLoader workers; walking /proc
# for descendants is racy (transient pgrep/awk children get swept in).
# Requires the run to be launched with setsid so it owns a distinct group.
root_pgid() { awk '{print $5}' "/proc/$ROOT_PID/stat" 2>/dev/null; }
root_sid()  { awk '{print $6}' "/proc/$ROOT_PID/stat" 2>/dev/null; }
self_sid()  { awk '{print $6}' "/proc/$$/stat" 2>/dev/null; }

tree_rss_mb() {
  local total=0 rss pgid
  pgid=$(root_pgid); [ -z "${pgid:-}" ] && { echo 0; return; }
  for d in /proc/[0-9]*; do
    [ "$(awk '{print $5}' "$d/stat" 2>/dev/null)" = "$pgid" ] || continue
    rss=$(awk '/VmRSS/{print $2}' "$d/status" 2>/dev/null)
    [ -n "${rss:-}" ] && total=$((total + rss))
  done
  echo $((total / 1024))
}

alive() { kill -0 "$ROOT_PID" 2>/dev/null; }

if ! alive; then log "root pid $ROOT_PID is not running -- nothing to guard"; exit 1; fi
log "watchdog start: root_pid=$ROOT_PID critical=${CRITICAL_MB}MB warn=${WARN_MB}MB poll=${POLL_S}s breaches=${NEED_BREACHES}"

breaches=0
last_state=""
while true; do
  if ! alive; then
    log "guarded process $ROOT_PID exited on its own -- watchdog stopping"
    exit 0
  fi

  a=$(avail_mb)

  if [ "$a" -lt "$CRITICAL_MB" ]; then
    breaches=$((breaches + 1))
    log "CRITICAL: ${a}MB available (< ${CRITICAL_MB}) breach ${breaches}/${NEED_BREACHES}; guarded tree RSS $(tree_rss_mb)MB"
    if [ "$breaches" -ge "$NEED_BREACHES" ]; then
      pgid=$(root_pgid)
      if [ -z "${pgid:-}" ]; then log "root pid vanished before kill"; exit 0; fi
      # Session-ID guard: if the guarded run shares OUR session, killing its
      # process group would also take down the watchdog and whatever launched
      # it. Only a run started under setsid gets a distinct session.
      if [ "$(root_sid)" = "$(self_sid)" ]; then
        log "REFUSING to kill: guarded run shares our session ($(self_sid))."
        log "Relaunch it under 'setsid' so it owns a distinct session/group."
        exit 3
      fi
      log "KILLING guarded process group -$pgid to prevent kernel OOM"
      kill -TERM -- "-$pgid" 2>/dev/null
      sleep 10
      if kill -0 "$ROOT_PID" 2>/dev/null; then
        log "SIGTERM insufficient -- sending SIGKILL to group -$pgid"
        kill -KILL -- "-$pgid" 2>/dev/null
      fi
      sleep 2
      log "kill complete; $(avail_mb)MB available afterwards. Watchdog exiting."
      exit 2
    fi
  else
    [ "$breaches" -gt 0 ] && log "recovered: ${a}MB available -- breach counter reset"
    breaches=0
    if [ "$a" -lt "$WARN_MB" ]; then
      [ "$last_state" != "warn" ] && log "warning: ${a}MB available (< ${WARN_MB}); guarded tree RSS $(tree_rss_mb)MB"
      last_state="warn"
    else
      [ "$last_state" = "warn" ] && log "ok: ${a}MB available"
      last_state="ok"
    fi
  fi
  sleep "$POLL_S"
done
