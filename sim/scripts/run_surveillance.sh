#!/usr/bin/env bash
# run_surveillance.sh — the surveillance modes with ONE command: crowd world + drones + the page.
#
#   1. a crowd layout (sim/worlds/make_crowd.py: groups of people, parked and DRIVING vehicles)
#   2. Gazebo + leader + followers (launch_dual_sitl.sh), the vehicles start driving
#      (sim/scripts/move_objects.py)
#   3. the followers take off and report to the leader (follower_nav, unchanged)
#   4. the leader flies its survey over the area with the ground station on (no target detector:
#      the targets of run_mission.sh are not used here), then everyone lands
#   5. the surveillance page http://127.0.0.1:8095/ analyses the leader's camera live:
#      choose PADS / Moving vehicles / People in its dropdown at any time
#
# Usage (from the project folder):
#   sim/scripts/run_surveillance.sh
#   SEED=3 MODE=moving_vehicles sim/scripts/run_surveillance.sh
#   CROWDS=90,30,8 SINGLES=10 MOVERS=6 sim/scripts/run_surveillance.sh
# Settings: SEED [11], CROWDS (sizes, default random per seed), SINGLES [12], MOVERS [4],
#           N_FOLLOWERS [2], ALTITUDE [25], SEARCH_AREA [-40,-60,80,50], MODE [people],
#           HEADLESS [1], OPEN [1] (open the page), SHOW [1] (camera windows), GS_PORT [8080], SURV_PORT [8095]
#           DISPATCH [1] (followers fly to the crowds found and circle them; 0 = they hover),
#           CROWD_MERGE_M [10] (people closer than this form one crowd target), PEOPLE_MODEL
# Ctrl-C stops everything. Logs: sim/logs/{launcher,leader,follower_*,move_objects,surveillance}.log
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"
PY="$REPO_DIR/.venv/bin/python"
LOG="$REPO_DIR/sim/logs"
SEED="${SEED:-11}"
CROWDS="${CROWDS:-}"
SINGLES="${SINGLES:-12}"
MOVERS="${MOVERS:-4}"
N_FOLLOWERS="${N_FOLLOWERS:-2}"
ALTITUDE="${ALTITUDE:-25}"
SEARCH_AREA="${SEARCH_AREA:--40,-60,80,50}"
MODE="${MODE:-people}"
OPEN="${OPEN:-1}"
SHOW="${SHOW:-1}"           # 1 = live camera windows: leader + one per follower (as in run_mission.sh)
# DISPATCH=1: the leader detects people with the trained people model; people within CROWD_MERGE_M
# of each other become ONE crowd target (at the crowd's centre), and each crowd is assigned to a
# follower, which flies there and circles it with its camera (same mission logic as run_mission.sh).
# DISPATCH=0: the leader only surveys and the followers hover (recommendation only).
DISPATCH="${DISPATCH:-1}"
CROWD_MERGE_M="${CROWD_MERGE_M:-10}"
PEOPLE_MODEL="${PEOPLE_MODEL:-models/people_yolo11n.pt}"
if [[ "$DISPATCH" == "1" && ! -f "$PEOPLE_MODEL" ]]; then
  echo "DISPATCH=1 needs $PEOPLE_MODEL (train it: sim/scripts/collect_people.sh + python -m tools.train_people);" \
       "running with DISPATCH=0 (followers hover)." >&2
  DISPATCH=0
fi
GS_PORT="${GS_PORT:-8080}"
SURV_PORT="${SURV_PORT:-8095}"
ALT_SEP="${ALT_SEP:-5}"
WORLD=inspection_crowd
GZ_ENV="${PX4_DIR:-$HOME/PX4-Autopilot}/.venv/bin/px4-gz-env.sh"
export WORLD N_FOLLOWERS FOLLOWER_CAMERA=1 HEADLESS="${HEADLESS:-1}"

LAUNCH_PID="" MOVER_PID="" SURV_PID="" CLEANED=0
FOLLOWER_PIDS=()
say() { printf '\n\033[1;35m[surveillance] %s\033[0m\n' "$*"; }
cleanup() {
  trap - INT TERM HUP EXIT
  [[ "$CLEANED" == "1" ]] && return 0
  CLEANED=1
  say "Stopping everything..."
  [[ -n "$SURV_PID" ]] && kill "$SURV_PID" 2>/dev/null || true
  [[ -n "$MOVER_PID" ]] && kill "$MOVER_PID" 2>/dev/null || true
  pkill -f "sim/scripts/move_objects.py" 2>/dev/null || true
  pkill -f "leader.leader_vision_nav" 2>/dev/null || true
  sleep 1
  pkill -f "mavsdk/bin/mavsdk_server" 2>/dev/null || true
  for p in ${FOLLOWER_PIDS[@]+"${FOLLOWER_PIDS[@]}"}; do kill -TERM "$p" 2>/dev/null || true; done
  sleep 1
  [[ -n "$LAUNCH_PID" ]] && kill -TERM "$LAUNCH_PID" 2>/dev/null || true
  [[ -n "$LAUNCH_PID" ]] && wait "$LAUNCH_PID" 2>/dev/null || true
  FROM_MISSION=1 "$REPO_DIR/sim/scripts/stop_all.sh" 2>/dev/null | grep -v "^Nothing running" || true
  say "Done."
}

[[ -x "$PY" ]] || { echo "Project venv missing: $PY (see SETUP_MACOS.md)" >&2; exit 1; }
if [[ "$(FROM_MISSION=1 sim/scripts/stop_all.sh --list)" != "Nothing running." ]]; then
  echo "Something from a previous run is still running. Stop it with: sim/scripts/stop_all.sh" >&2
  exit 1
fi
if curl -s -o /dev/null "http://127.0.0.1:$SURV_PORT/api/state"; then
  echo "Port $SURV_PORT is busy (a surveillance page is already running?). Stop it, or SURV_PORT=8096." >&2
  exit 1
fi
mkdir -p "$LOG"
trap cleanup INT TERM HUP EXIT

say "1/5  Crowd layout seed $SEED"
CROWD_ARGS=(--seed "$SEED" --singles "$SINGLES" --movers "$MOVERS")
[[ -n "$CROWDS" ]] && CROWD_ARGS+=(--crowds "$CROWDS")
"$PY" sim/worlds/make_crowd.py "${CROWD_ARGS[@]}" | sed 's/^/   /'

say "2/5  Gazebo + leader + $N_FOLLOWERS follower(s)  (log: sim/logs/launcher.log)"
"$REPO_DIR/sim/scripts/launch_dual_sitl.sh" > "$LOG/launcher.log" 2>&1 &
LAUNCH_PID=$!
until grep -q "All up\." "$LOG/launcher.log" 2>/dev/null; do
  kill -0 "$LAUNCH_PID" 2>/dev/null || { echo "Simulator failed to start:" >&2; tail -15 "$LOG/launcher.log" >&2; exit 1; }
  sleep 2
done
( set +u; source "$GZ_ENV" >/dev/null 2>&1; GZ_IP=127.0.0.1 exec "$CONDA_PREFIX/bin/python" -u \
    sim/scripts/move_objects.py --world "$WORLD" ) > "$LOG/move_objects.log" 2>&1 &
MOVER_PID=$!
say "     $MOVERS vehicles driving (log: sim/logs/move_objects.log)"

say "3/5  Surveillance page: http://127.0.0.1:$SURV_PORT/  (mode $MODE; log: sim/logs/surveillance.log)"
"$PY" -W ignore -u -m surveillance --mode "$MODE" --port "$SURV_PORT" --gs-url "http://127.0.0.1:$GS_PORT" \
  > "$LOG/surveillance.log" 2>&1 &
SURV_PID=$!
if [[ "$OPEN" == "1" ]] && command -v open >/dev/null; then
  ( for _ in $(seq 1 60); do
      curl -s -o /dev/null "http://127.0.0.1:$SURV_PORT/api/state" && { open "http://127.0.0.1:$SURV_PORT/"; break; }
      sleep 1
    done ) >/dev/null 2>&1 &
  disown $! 2>/dev/null || true
fi

say "4/5  Followers take off and report to the leader"
for (( i = 0; i < N_FOLLOWERS; i++ )); do
  FARGS=()
  if [[ "$SHOW" == "1" || "$DISPATCH" == "1" ]]; then
    FARGS+=(--camera "tcp:$(( 5602 + i ))" --photo-dir "$LOG/inspections")
    [[ "$SHOW" == "1" ]] && FARGS+=(--show)
    [[ "$DISPATCH" == "1" ]] && FARGS+=(--target-model "$PEOPLE_MODEL")   # photo check: people in view?
  fi
  "$PY" -W ignore -u -m follower.follower_nav --follower "$(( 14541 + i ))" --id "$i" --takeoff \
    --alt-sep "$ALT_SEP" --obstacles "sim/worlds/${WORLD}_obstacles.json" ${FARGS[@]+"${FARGS[@]}"} > "$LOG/follower_$i.log" 2>&1 &
  FOLLOWER_PIDS+=($!)
done
for (( i = 0; i < N_FOLLOWERS; i++ )); do
  until grep -q "Listening for the leader" "$LOG/follower_$i.log" 2>/dev/null; do
    kill -0 "${FOLLOWER_PIDS[$i]}" 2>/dev/null || { echo "Follower F$i exited; see $LOG/follower_$i.log" >&2; exit 1; }
    sleep 2
  done
done

say "5/5  Leader: survey at ${ALTITUDE} m over ${SEARCH_AREA}; ground station http://127.0.0.1:$GS_PORT/"
say "     Pick the detection mode on the surveillance page. Ctrl-C here stops early."
LARGS=(--detector none)
if [[ "$DISPATCH" == "1" ]]; then
  LARGS=(--detector yolo --model "$PEOPLE_MODEL" --imgsz 1280 --conf 0.35 --target-labels person
         --merge-m "$CROWD_MERGE_M")
  say "     Followers are sent to every crowd the leader finds (people within ${CROWD_MERGE_M} m = one crowd)."
else
  say "     DISPATCH=0: followers hover; the page only recommends drones."
fi
[[ "$SHOW" == "1" ]] && LARGS+=(--show)
[[ "$SHOW" == "1" ]] && say "     Camera windows open: leader + one per follower (may be behind other windows)."
"$PY" -W ignore -u -m leader.leader_vision_nav --altitude "$ALTITUDE" "${LARGS[@]}" \
    --search --search-area "$SEARCH_AREA" --obstacles "sim/worlds/${WORLD}_obstacles.json" \
    --truth-file "sim/worlds/${WORLD}_targets.json" --mission --alt-sep "$ALT_SEP" \
    --mission-json "$LOG/surveillance_mission.json" --gs-port "$GS_PORT" 2>&1 \
  | tee "$LOG/leader.log" | grep --line-buffered -E "SEARCH|MISSION|LANDED|landed|ERROR|failed|NEW target|assign target|inspected by|progress" \
  | sed -u -E 's/^[0-9-]+ [0-9:,]+ [A-Z]+ [a-z_]+: /   [leader] /' || true
say "Survey finished. Ground truth of this layout: sim/worlds/${WORLD}_objects.json (crowds) and _movers.json"
