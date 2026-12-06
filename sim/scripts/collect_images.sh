#!/usr/bin/env bash
# collect_images.sh — record the LEADER's camera images for YOLO training, then label them.
#
# For every seed: a new random layout of parked vehicles (targets) + fake targets in the city
# (sim/worlds/make_vehicles.py), Gazebo + the leader only (no followers), the leader takes off,
# flies the whole search pattern and lands, saving a camera image every SAVE_EVERY seconds from
# the moment it leaves the ground (climb, survey, return and descent included):
#     saved_images/<date>_seed<S>_alt<A>/frames/*.jpg   + frames.jsonl (pose of every image)
# Afterwards tools/auto_label.py writes the YOLO dataset (boxes computed from the simulator's
# ground truth, no hand labelling):  datasets/vehicles/  (+ previews/ to check the boxes).
#
# Usage (from the project folder):
#   sim/scripts/collect_images.sh                        # 3 layouts (seeds 1 2 3), ~4 min each
#   SEEDS="1 2 3 4 5 6" ALTITUDES="25 30 35" sim/scripts/collect_images.sh
#   HEADLESS=0 sim/scripts/collect_images.sh             # watch it in the Gazebo window
#   VIEW=oblique SEEDS="6 7" sim/scripts/collect_images.sh   # FOLLOWER camera (45 deg down)
#
# VIEW=oblique: instead of the leader, follower 1 (camera tilted 45 deg down, like in a
# mission) circles every vehicle and fake target at 13 m and 8 m, 6 m away
# (tools/collect_oblique.py): close-up side views, which the leader's straight-down images
# do not have. Labelled together with the leader's images.
#
# Settings:
#   SEEDS        layouts to record, one flight each                   [1 2 3]
#   ALTITUDES    survey altitudes, used in turn (>= 23 m: tallest building 20 m + 3 m) [25 30]
#   YAWS         survey headings in degrees, used in turn (rotates the image)        [0 90 45]
#   SAVE_EVERY   seconds between saved images                         [0.5]
#   VEHICLES     vehicles (targets) per layout                        [10; oblique 6]
#   DECOYS       fake targets per layout                              [7; oblique 6]
#   LABEL        1 = run the auto-labeller at the end                 [1]
#   CAR_COLOURED_DECOYS  fraction of fake targets painted in car colours (white, silver, black...):
#                the detector must learn shapes, not colours        [0.6]
#   MAX_FLIGHT_S stop a flight after this long (a stalled one after 90 s without images) [900]
#   VIEW         leader (straight down, survey) or oblique (follower camera, circles) [leader]
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"
PY="$REPO_DIR/.venv/bin/python"
LOG="$REPO_DIR/sim/logs"
OUT="$REPO_DIR/saved_images"
SEEDS="${SEEDS:-1 2 3}"
ALTITUDES="${ALTITUDES:-25 30}"
YAWS="${YAWS:-0 90 45}"
SAVE_EVERY="${SAVE_EVERY:-0.5}"
VIEW="${VIEW:-leader}"
if [[ "$VIEW" == "oblique" ]]; then VEHICLES="${VEHICLES:-6}" DECOYS="${DECOYS:-6}"   # ~1 min per object
else VEHICLES="${VEHICLES:-10}" DECOYS="${DECOYS:-7}"; fi
LABEL="${LABEL:-1}"
CAR_COLOURED_DECOYS="${CAR_COLOURED_DECOYS:-0.6}"
MAX_FLIGHT_S="${MAX_FLIGHT_S:-900}"
WORLD=inspection_vehicles
[[ "$VIEW" == "oblique" ]] && NF=1 || NF=0
export WORLD HEADLESS="${HEADLESS:-1}" N_FOLLOWERS=$NF FOLLOWER_CAMERA=1

say() { printf '\n\033[1;36m[collect] %s\033[0m\n' "$*"; }
LAUNCH_PID=""
stop_sim() {
  pkill -f "leader.leader_vision_nav" 2>/dev/null || true
  pkill -f "tools.collect_oblique" 2>/dev/null || true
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
  if [[ "$VIEW" == "oblique" ]]; then
    SESSION="$OUT/$(date +%Y%m%d_%H%M%S)_seed${SEED}_oblique"
    say "Flight $k: layout seed $SEED, follower camera circling every object -> ${SESSION#$REPO_DIR/}"
  else
    SESSION="$OUT/$(date +%Y%m%d_%H%M%S)_seed${SEED}_alt${ALT}"
    say "Flight $k: layout seed $SEED, survey at $ALT m, heading $YAW deg -> ${SESSION#$REPO_DIR/}"
  fi
  "$PY" sim/worlds/make_vehicles.py --seed "$SEED" --vehicles "$VEHICLES" --decoys "$DECOYS" \
      --car-coloured-decoys "$CAR_COLOURED_DECOYS" | sed 's/^/   /'

  rm -f "$LOG"/*.log
  "$REPO_DIR/sim/scripts/launch_dual_sitl.sh" > "$LOG/launcher.log" 2>&1 &
  LAUNCH_PID=$!
  until grep -q "All up\." "$LOG/launcher.log" 2>/dev/null; do
    if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
      echo "Simulator failed to start:" >&2; tail -15 "$LOG/launcher.log" >&2; exit 1
    fi
    sleep 2
  done
  if [[ "$VIEW" == "oblique" ]]; then
    "$PY" -W ignore -u -m tools.collect_oblique --out "$SESSION" --every-s "$SAVE_EVERY" \
        --objects "sim/worlds/${WORLD}_objects.json" --obstacles "sim/worlds/${WORLD}_obstacles.json" \
        --max-s "$MAX_FLIGHT_S" > "$LOG/leader.log" 2>&1 &
  else
    "$PY" -W ignore -u -m leader.leader_vision_nav --search --detector none --altitude "$ALT" \
        --search-yaw "$YAW" --obstacles "sim/worlds/${WORLD}_obstacles.json" \
        --truth-file "sim/worlds/${WORLD}_targets.json" \
        --save-frames "$SESSION" --save-every-s "$SAVE_EVERY" \
        --save-objects "sim/worlds/${WORLD}_objects.json" --exit-after-search > "$LOG/leader.log" 2>&1 &
  fi
  LEADER_PID=$!
  ( tail -n +1 -F "$LOG/leader.log" 2>/dev/null | grep --line-buffered -E "SAVING|SAVED|SEARCH:|SEARCH COMPLETE|LANDED|OBJECT|views|DONE|ERROR|failed|Traceback" \
      | sed -u -E 's/^[0-9-]+ [0-9:,]+ [A-Z]+ [a-z_]+: /   [leader] /' ) &
  TAIL_PID=$!
  # Watchdog: a flight that stops producing images (simulator stalled) is stopped and skipped.
  t0=$SECONDS last_n=-1 last_change=$SECONDS
  while kill -0 "$LEADER_PID" 2>/dev/null; do
    sleep 5
    n=$(wc -l < "$SESSION/frames.jsonl" 2>/dev/null || echo 0)
    (( n != last_n )) && { last_n=$n; last_change=$SECONDS; }
    if (( SECONDS - last_change > (n > 0 ? 90 : 300) || SECONDS - t0 > MAX_FLIGHT_S + 120 )); then
      say "Flight $k STALLED (no new image for $(( SECONDS - last_change )) s): stopping it, keeping its $n images"
      kill "$LEADER_PID" 2>/dev/null || true
      break
    fi
  done
  wait "$LEADER_PID" 2>/dev/null || true
  kill "$TAIL_PID" 2>/dev/null || true
  pkill -f "tail -n \+1 -F $LOG/leader.log" 2>/dev/null || true
  stop_sim
  n=$(wc -l < "$SESSION/frames.jsonl" 2>/dev/null || echo 0)
  say "Flight $k done: $(( n )) images in ${SESSION#$REPO_DIR/}"
done

if [[ "$LABEL" == "1" ]]; then
  say "Labelling every session in saved_images/ -> datasets/vehicles/"
  "$PY" -m tools.auto_label
fi
say "Done."
