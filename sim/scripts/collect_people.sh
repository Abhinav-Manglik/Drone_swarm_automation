#!/usr/bin/env bash
# collect_people.sh — record the LEADER's camera over the CROWD world, label the people, ready to train.
#
# The same flow as collect_images.sh (which is not changed), for people instead of vehicles:
# for every seed a new crowd layout (sim/worlds/make_crowd.py: groups of people + singles,
# parked and DRIVING vehicles), Gazebo + the leader only, the leader flies the search pattern
# saving a camera image every SAVE_EVERY s (with Gazebo's true pose), then the existing
# auto-labeller turns the people's known 3-D boxes into YOLO labels:
#     saved_people/<date>_seed<S>_alt<A>/frames/*.jpg + frames.jsonl
#     datasets/people/  (class 0 person; previews/ to check the boxes)
# Train afterwards (new weights file, the vehicle model is not touched):
#     .venv/bin/python -m tools.train_people
#
# Usage:  sim/scripts/collect_people.sh                       # seeds 1..6, ~4 min each
#         SEEDS="7 8" ALTITUDES="25 30" sim/scripts/collect_people.sh
# Settings: SEEDS [1 2 3 4 5 6], ALTITUDES [25 30], YAWS [0 90 45], SAVE_EVERY [0.5],
#           MOVERS (driving vehicles) [4], LABEL [1], MAX_FLIGHT_S [900], HEADLESS [1]
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"
PY="$REPO_DIR/.venv/bin/python"
LOG="$REPO_DIR/sim/logs"
OUT="$REPO_DIR/saved_people"
SEEDS="${SEEDS:-1 2 3 4 5 6}"
ALTITUDES="${ALTITUDES:-25 30}"
YAWS="${YAWS:-0 90 45}"
SAVE_EVERY="${SAVE_EVERY:-0.5}"
MOVERS="${MOVERS:-4}"
LABEL="${LABEL:-1}"
MAX_FLIGHT_S="${MAX_FLIGHT_S:-900}"
WORLD=inspection_crowd
export WORLD HEADLESS="${HEADLESS:-1}" N_FOLLOWERS=0 FOLLOWER_CAMERA=0
GZ_ENV="${PX4_DIR:-$HOME/PX4-Autopilot}/.venv/bin/px4-gz-env.sh"

say() { printf '\n\033[1;35m[people] %s\033[0m\n' "$*"; }
LAUNCH_PID="" MOVER_PID=""
stop_sim() {
  [[ -n "$MOVER_PID" ]] && kill "$MOVER_PID" 2>/dev/null || true
  MOVER_PID=""
  pkill -f "sim/scripts/move_objects.py" 2>/dev/null || true
  pkill -f "leader.leader_vision_nav" 2>/dev/null || true
  sleep 1
  pkill -f "mavsdk/bin/mavsdk_server" 2>/dev/null || true
  [[ -n "$LAUNCH_PID" ]] && kill -TERM "$LAUNCH_PID" 2>/dev/null || true
  [[ -n "$LAUNCH_PID" ]] && wait "$LAUNCH_PID" 2>/dev/null || true
  LAUNCH_PID=""
  FROM_MISSION=1 "$REPO_DIR/sim/scripts/stop_all.sh" 2>/dev/null | grep -v "^Nothing running" || true
}
trap 'stop_sim; exit 130' INT TERM

[[ -x "$PY" ]] || { echo "Project venv missing: $PY" >&2; exit 1; }
if [[ "$(FROM_MISSION=1 sim/scripts/stop_all.sh --list)" != "Nothing running." ]]; then
  echo "Something from a previous run is still running. Stop it with: sim/scripts/stop_all.sh" >&2
  exit 1
fi
mkdir -p "$LOG" "$OUT"
read -r -a ALT_LIST <<< "$ALTITUDES"
read -r -a YAW_LIST <<< "$YAWS"
k=0
for SEED in $SEEDS; do
  ALT="${ALT_LIST[$(( k % ${#ALT_LIST[@]} ))]}"
  YAW="${YAW_LIST[$(( k % ${#YAW_LIST[@]} ))]}"
  k=$(( k + 1 ))
  SESSION="$OUT/$(date +%Y%m%d_%H%M%S)_seed${SEED}_alt${ALT}"
  say "Flight $k: crowd layout seed $SEED, survey at $ALT m, heading $YAW deg -> ${SESSION#$REPO_DIR/}"
  "$PY" sim/worlds/make_crowd.py --seed "$SEED" --movers "$MOVERS" | sed 's/^/   /'

  rm -f "$LOG"/*.log
  "$REPO_DIR/sim/scripts/launch_dual_sitl.sh" > "$LOG/launcher.log" 2>&1 &
  LAUNCH_PID=$!
  until grep -q "All up\." "$LOG/launcher.log" 2>/dev/null; do
    if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
      echo "Simulator failed to start:" >&2; tail -15 "$LOG/launcher.log" >&2; exit 1
    fi
    sleep 2
  done
  ( set +u; source "$GZ_ENV" >/dev/null 2>&1; GZ_IP=127.0.0.1 exec "$CONDA_PREFIX/bin/python" -u \
      sim/scripts/move_objects.py --world "$WORLD" ) > "$LOG/move_objects.log" 2>&1 &
  MOVER_PID=$!
  "$PY" -W ignore -u -m leader.leader_vision_nav --search --detector none --altitude "$ALT" \
      --search-yaw "$YAW" --obstacles "sim/worlds/${WORLD}_obstacles.json" \
      --truth-file "sim/worlds/${WORLD}_targets.json" \
      --save-frames "$SESSION" --save-every-s "$SAVE_EVERY" \
      --save-objects "sim/worlds/${WORLD}_objects.json" --exit-after-search > "$LOG/leader.log" 2>&1 &
  LEADER_PID=$!
  t0=$SECONDS last_n=-1 last_change=$SECONDS
  while kill -0 "$LEADER_PID" 2>/dev/null; do
    sleep 5
    n=$(wc -l < "$SESSION/frames.jsonl" 2>/dev/null || echo 0)
    (( n != last_n )) && { last_n=$n; last_change=$SECONDS; }
    if (( SECONDS - last_change > (n > 0 ? 90 : 300) || SECONDS - t0 > MAX_FLIGHT_S + 120 )); then
      say "Flight $k STALLED: stopping it, keeping its $n images"
      kill "$LEADER_PID" 2>/dev/null || true
      break
    fi
  done
  wait "$LEADER_PID" 2>/dev/null || true
  stop_sim
  n=$(wc -l < "$SESSION/frames.jsonl" 2>/dev/null || echo 0)
  say "Flight $k done: $(( n )) images in ${SESSION#$REPO_DIR/}"
done

if [[ "$LABEL" == "1" ]]; then
  say "Labelling every session in saved_people/ -> datasets/people/"
  "$PY" -m tools.auto_label --images "$OUT" --out "$REPO_DIR/datasets/people" \
      --obstacles "sim/worlds/${WORLD}_obstacles.json" --min-px 4
  # the labeller writes the vehicle class names; this dataset has one class: person
  "$PY" - "$REPO_DIR/datasets/people/data.yaml" <<'EOF'
import sys, re
p = sys.argv[1]; s = open(p).read()
s = re.sub(r"names:\n(  \d+: .*\n?)+", "names:\n  0: person\n", s)
open(p, "w").write(s); print("data.yaml classes -> 0: person")
EOF
fi
say "Done."
