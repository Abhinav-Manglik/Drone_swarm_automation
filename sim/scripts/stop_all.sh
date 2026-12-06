#!/usr/bin/env bash
# stop_all.sh — stop every simulator / drone program from this project, wherever it was started.
#
#   sim/scripts/stop_all.sh          # stop everything
#   sim/scripts/stop_all.sh --list   # only show what is running
#
# Safe to run any time. Matches only the real programs (anchored at the start of their
# command line), so editors or shells that merely mention these names are left alone.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Paths may contain spaces (this folder is "Major Project "), so the project's own
# interpreter paths are matched literally (regex-escaped) instead of with [^ ]*.
esc() { printf '%s' "$1" | sed 's/[][\\.*^$+?(){}|/]/\\&/g'; }
R="$(esc "$REPO_DIR")"
PYS="($R/\.venv/bin/python[0-9.]*|[^ ]*python[0-9.]*)"
LEFTOVER_RE="^gz sim |^[^ ]*/bin/px4 |^($R/\.venv/lib/[^ ]*|[^ ]*)/mavsdk/bin/mavsdk_server |^$PYS .*(-m leader\.leader_vision_nav|-m follower\.follower_nav|fly_leader_to_pad\.py|gz_camera_bridge\.py)|^bash .*(launch_dual_sitl|run_mission)\.sh"

# FROM_MISSION=1: called by run_mission.sh itself -> leave run_mission.sh (the caller) alone.
list() {
  pgrep -fl "$LEFTOVER_RE" | grep -v "^$$ " \
    | { if [[ "${FROM_MISSION:-0}" == "1" ]]; then grep -v "run_mission\.sh"; else cat; fi; } \
    | cut -c1-110
}

running="$(list)"
if [[ -z "$running" ]]; then echo "Nothing running."; exit 0; fi
if [[ "${1:-}" == "--list" ]]; then echo "$running"; exit 0; fi

echo "Stopping:"; echo "$running" | sed 's/^/  /'
for sig in TERM TERM KILL; do
  for pid in $(echo "$running" | awk '{print $1}'); do
    [[ "$pid" == "$$" ]] || kill -"$sig" "$pid" 2>/dev/null
  done
  sleep 2
  running="$(list)"
  [[ -z "$running" ]] && { echo "All stopped."; exit 0; }
done
echo "Still running (stop these manually):"; echo "$running"; exit 1
