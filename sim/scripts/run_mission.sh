#!/usr/bin/env bash
# run_mission.sh — the WHOLE multi-drone mission with ONE command, in ONE terminal.
#
#   1. Gazebo + leader + follower(s) + camera bridge   (launch_dual_sitl.sh)
#   2. one follower PROGRAM PER DRONE: take off to its altitude layer, send heartbeats
#      to the leader, wait for assignments
#   3. leader = MISSION COMMANDER: take off and SEARCH the area (lawnmower survey) with
#      its camera; every red target it finds -> GPS -> assigned to the best follower,
#      which acknowledges, flies there, inspects it (descend + circle) and reports back.
#      Refused / unacknowledged / silent-follower targets are re-assigned to another one.
#      The leader returns home and lands after its search.
#   4. when the search is over and every target is inspected, the leader tells every
#      follower to fly home and land, prints the MISSION SUMMARY and everything shuts
#      down by itself (summary JSON: sim/logs/mission_summary.json, search_summary.json)
#
#   SEARCH=0 uses the old flow instead: leader flies straight to the known red pad
#   (fly_leader_to_pad.py), then hovers and runs vision.
#
# Usage (from the project folder, in a normal terminal — NOT Claude's "!" box):
#   sim/scripts/run_mission.sh
#   HEADLESS=1 sim/scripts/run_mission.sh       # no Gazebo 3D window
#   N_FOLLOWERS=2 sim/scripts/run_mission.sh    # two followers
#   SHOW=0 sim/scripts/run_mission.sh           # no camera window
#   SEARCH_AREA=-40,-60,80,50 sim/scripts/run_mission.sh   # survey rectangle, m East/North of home
#   WORLD=inspection_multi N_FOLLOWERS=2 sim/scripts/run_mission.sh  # 4 red pads, 2 followers
#   TARGETS=vehicles N_FOLLOWERS=2 sim/scripts/run_mission.sh  # parked VEHICLES found by the trained
#       YOLO model (models/vehicles_yolo11n.pt), fake targets ignored; SEED=N other layout,
#       VEHICLES / DECOYS = how many (5 / 5)
#
#   Town with buildings / trees / lamp post (collision avoidance, same targets as inspection_multi):
#   WORLD=inspection_town N_FOLLOWERS=2 sim/scripts/run_mission.sh
#   City = town + roads, hills, houses, more trees, car park, pond:
#   WORLD=inspection_city N_FOLLOWERS=2 sim/scripts/run_mission.sh
#   ALT_SEP=0 puts all followers in the SAME altitude layer.
#   CROSS_TEST=1 (needs N_FOLLOWERS=2): right after takeoff F0 and F1 fly crossing paths in the
#   same layer; F1 must give way to F0 (drone-drone avoidance test), then the mission runs.
#
#   Failure tests (item 7). FAIL_FOLLOWER = which follower (1..N), FAIL_MODE = what fails:
#     radio    its radio goes dead (FAIL_AT=assign: right after accepting its first target,
#              or FAIL_AT=S: S seconds after first contact); it lands by itself (failsafe)
#     drone    total failure 8 s after accepting its first target: motors off, it falls
#     battery  its battery starts draining after accepting its first target; it aborts the
#              target at 30%, flies home and lands
#   WORLD=inspection_multi N_FOLLOWERS=2 FAIL_FOLLOWER=2 FAIL_MODE=drone sim/scripts/run_mission.sh
#   PACKET_LOSS=0.3 drops 30% of all mission messages, each way (leader and followers).
#
#   Ground station (live map in the browser): http://127.0.0.1:8080/ while the mission runs
#   (opens by itself when SHOW=1; GS_OPEN=0 to not open it, GS_PORT=0 to switch it off).
#   Every mission is recorded to sim/logs/mission_track.jsonl; replay it afterwards with
#   .venv/bin/python -m ground_station.replay --open
#   Follower YOLO dashboard (follower cameras + YOLO + how each target is found, with GPS):
#   http://127.0.0.1:8090/ while the mission runs, started with the ground station and opened
#   with it (YOLO_DASH=0 to not start it, YOLO_DASH_PORT=N other port). Log: sim/logs/follower_dashboard.log
#
# Ctrl-C stops everything early. Logs: sim/logs/{launcher,leader,follower_0,follower_1..}.log

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"
PY="$REPO_DIR/.venv/bin/python"          # always the PROJECT venv (mavsdk<4), never PX4's
LOG="$REPO_DIR/sim/logs"
N_FOLLOWERS="${N_FOLLOWERS:-1}"
ALTITUDE="${ALTITUDE:-25}"
SHOW="${SHOW:-1}"
SEARCH="${SEARCH:-1}"
SEARCH_AREA="${SEARCH_AREA:--40,-60,80,50}"
TARGETS="${TARGETS:-pads}"              # pads = red pads (colour detector) | vehicles = YOLO
if [[ "$TARGETS" == "vehicles" ]]; then
  WORLD="${WORLD:-inspection_vehicles}"
  SEED="${SEED:-100}"                     # layout of the vehicles world (100+: not in the training data)
  MODEL="${MODEL:-models/vehicles_yolo11n.pt}"
  [[ -f "$MODEL" ]] || { echo "No trained model $MODEL: run  .venv/bin/python -m tools.train_yolo" >&2; exit 1; }
  if [[ "$WORLD" == "inspection_vehicles" ]]; then
    "$PY" sim/worlds/make_vehicles.py --seed "$SEED" --vehicles "${VEHICLES:-5}" --decoys "${DECOYS:-5}" \
      | sed 's/^/   /' || exit 1
  fi
elif [[ "$TARGETS" != "pads" ]]; then
  echo "TARGETS must be pads or vehicles" >&2; exit 1
fi
WORLD="${WORLD:-inspection_world}"
FAIL_FOLLOWER="${FAIL_FOLLOWER:-0}"     # 0 = no radio-failure test
FAIL_AT="${FAIL_AT:-assign}"
FAIL_MODE="${FAIL_MODE:-radio}"         # radio | drone | battery
PACKET_LOSS="${PACKET_LOSS:-0}"         # 0..0.9: fraction of mission datagrams dropped each way
GS_PORT="${GS_PORT:-8080}"              # live map http://127.0.0.1:GS_PORT/ (0 = off)
GS_OPEN="${GS_OPEN:-$SHOW}"             # 1 = open the map in the default browser
YOLO_DASH="${YOLO_DASH:-1}"              # 1 = also start the follower YOLO dashboard (follower_dashboard/)
YOLO_DASH_PORT="${YOLO_DASH_PORT:-8090}"
FOLLOWER_CAMERA="${FOLLOWER_CAMERA:-1}"  # 1 = followers photograph each target (sim/logs/inspections/)
CROSS_TEST="${CROSS_TEST:-0}"            # 1 = F0 and F1 fly crossing paths right after takeoff
[[ "$CROSS_TEST" == "1" ]] && ALT_SEP="${ALT_SEP:-0}"   # ... in the same layer (they must give way)
ALT_SEP="${ALT_SEP:-5}"                  # metres between follower altitude layers (0 = same layer)
# Obstacle map for collision avoidance: sim/worlds/<WORLD>_obstacles.json (if the world has one)
OBSTACLES="$REPO_DIR/sim/worlds/${WORLD}_obstacles.json"
[[ -f "$OBSTACLES" ]] || OBSTACLES=""
# Ground truth, only used to LOG the error: sim/worlds/<WORLD>_targets.json, else targets.json
TRUTH_FILE="$REPO_DIR/sim/worlds/${WORLD}_targets.json"
[[ -f "$TRUTH_FILE" ]] || TRUTH_FILE="$REPO_DIR/sim/worlds/targets.json"
export N_FOLLOWERS WORLD FOLLOWER_CAMERA HEADLESS="${HEADLESS:-0}"

LAUNCH_PID="" TAIL_PID="" DASH_PID="" CLEANED=0
FOLLOWER_PIDS=()
say() { printf '\n\033[1;36m[mission] %s\033[0m\n' "$*"; }

cleanup() {
  trap - INT TERM HUP EXIT
  [[ "$CLEANED" == "1" ]] && return 0
  CLEANED=1
  say "Stopping everything..."
  [[ -n "$TAIL_PID" ]] && kill "$TAIL_PID" 2>/dev/null || true
  [[ -n "$DASH_PID" ]] && kill -TERM "$DASH_PID" 2>/dev/null || true
  pkill -f "tail -n \+1 -F $LOG/follower_" 2>/dev/null || true   # live follower display chain
  pkill -f "leader.leader_vision_nav" 2>/dev/null || true
  pkill -f "grep --line-buffered -v" 2>/dev/null || true
  sleep 1
  # MAVSDK's helper processes outlive their Python parent and would keep the UDP ports busy.
  pkill -f "mavsdk/bin/mavsdk_server" 2>/dev/null || true
  for p in ${FOLLOWER_PIDS[@]+"${FOLLOWER_PIDS[@]}"}; do kill -TERM "$p" 2>/dev/null || true; done
  sleep 1
  [[ -n "$LAUNCH_PID" ]] && kill -TERM "$LAUNCH_PID" 2>/dev/null || true
  [[ -n "$LAUNCH_PID" ]] && wait "$LAUNCH_PID" 2>/dev/null || true
  # Final sweep: whatever survived (it would block the next run).
  FROM_MISSION=1 "$REPO_DIR/sim/scripts/stop_all.sh" 2>/dev/null | grep -v "^Nothing running" || true
  say "Done."
}

# ---- 0. checks -----------------------------------------------------------------
[[ -x "$PY" ]] || { echo "Project venv missing: $PY (see SETUP_MACOS.md)" >&2; exit 1; }
if [[ "$FAIL_FOLLOWER" != "0" ]] && ! (( FAIL_FOLLOWER >= 1 && FAIL_FOLLOWER <= N_FOLLOWERS )); then
  echo "FAIL_FOLLOWER must be 1..$N_FOLLOWERS (or 0 = no test)" >&2; exit 1
fi
if [[ "$(FROM_MISSION=1 sim/scripts/stop_all.sh --list)" != "Nothing running." ]]; then
  echo "Something from a previous run is still running:" >&2
  FROM_MISSION=1 sim/scripts/stop_all.sh --list | sed 's/^/  /' >&2
  echo "Stop it with:  sim/scripts/stop_all.sh   then run this again." >&2
  exit 1
fi
mkdir -p "$LOG"
rm -f "$LOG"/*.log "$LOG"/*_summary.json
rm -rf "$LOG/inspections"
trap cleanup INT TERM HUP EXIT

# ---- 1. simulator ------------------------------------------------------------------
say "1/3  Starting Gazebo + leader + $N_FOLLOWERS follower(s)  (log: sim/logs/launcher.log)"
"$REPO_DIR/sim/scripts/launch_dual_sitl.sh" > "$LOG/launcher.log" 2>&1 &
LAUNCH_PID=$!
until grep -q "All up\." "$LOG/launcher.log" 2>/dev/null; do
  if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
    echo "Simulator failed to start:" >&2; tail -15 "$LOG/launcher.log" >&2; exit 1
  fi
  sleep 2
done
grep "^\[launch\]" "$LOG/launcher.log" | sed 's/^/   /'

# ---- follower YOLO dashboard (separate read-only page; the mission does not depend on it) ----------
if [[ "$YOLO_DASH" == "1" ]]; then
  DASH_URL="http://127.0.0.1:$YOLO_DASH_PORT/"
  if curl -s -o /dev/null "${DASH_URL}api/info"; then
    say "     FOLLOWER YOLO DASHBOARD: already running at $DASH_URL (using that one)"
  else
    DASH_ARGS=(--port "$YOLO_DASH_PORT" --followers "$N_FOLLOWERS" --photo-dir "$LOG/inspections"
               --leader-alt "$ALTITUDE" --alt-sep "$ALT_SEP" --truth-file "$TRUTH_FILE")
    [[ "$TARGETS" == "vehicles" ]] && DASH_ARGS+=(--model "$MODEL")
    [[ -n "$OBSTACLES" ]] && DASH_ARGS+=(--obstacles "$OBSTACLES")
    [[ "$FOLLOWER_CAMERA" != "1" ]] && DASH_ARGS+=(--no-live)
    if [[ "$GS_PORT" != "0" ]]; then DASH_ARGS+=(--gs-url "http://127.0.0.1:$GS_PORT"); else DASH_ARGS+=(--gs-url ""); fi
    "$PY" -W ignore -u -m follower_dashboard "${DASH_ARGS[@]}" > "$LOG/follower_dashboard.log" 2>&1 &
    DASH_PID=$!
    disown "$DASH_PID" 2>/dev/null || true
    say "     FOLLOWER YOLO DASHBOARD: $DASH_URL   (log: sim/logs/follower_dashboard.log)"
  fi
  if [[ "$GS_OPEN" == "1" ]] && command -v open >/dev/null; then
    ( for _ in $(seq 1 120); do
        curl -s -o /dev/null "${DASH_URL}api/info" && { open "$DASH_URL"; break; }
        sleep 1
      done ) >/dev/null 2>&1 &
    disown $! 2>/dev/null || true
  fi
fi

# ---- 2. followers: one program per drone ---------------------------------------------------
say "2/3  Followers: one program per drone; take off to altitude layers, then report to the leader"
for (( i = 0; i < N_FOLLOWERS; i++ )); do
  ARGS=(--follower "$(( 14541 + i ))" --id "$i" --takeoff --alt-sep "$ALT_SEP")
  [[ -n "$OBSTACLES" ]] && ARGS+=(--obstacles "$OBSTACLES")
  # Follower i's camera bridge: tcp 5602+i (launch_dual_sitl.sh); photos -> sim/logs/inspections/
  [[ "$FOLLOWER_CAMERA" == "1" ]] && ARGS+=(--camera "tcp:$(( 5602 + i ))" --photo-dir "$LOG/inspections")
  [[ "$FOLLOWER_CAMERA" == "1" && "$SHOW" == "1" ]] && ARGS+=(--show)   # live camera window
  [[ "$FOLLOWER_CAMERA" == "1" && "$TARGETS" == "vehicles" ]] && ARGS+=(--target-model "$MODEL")
  # Crossing test: X-shaped paths through (-12, 3) m (clear of the town's obstacles at 15 m)
  if [[ "$CROSS_TEST" == "1" ]]; then
    (( i == 0 )) && ARGS+=(--cross-test "-27,13;3,-7")
    (( i == 1 )) && ARGS+=(--cross-test "3,13;-27,-7")
  fi
  if (( FAIL_FOLLOWER == i + 1 )); then
    case "$FAIL_MODE" in
      radio)
        if [[ "$FAIL_AT" == "assign" ]]; then ARGS+=(--radio-fail-on-assign 1)
        else ARGS+=(--radio-fail-at "$FAIL_AT"); fi
        say "     RADIO-FAILURE TEST: follower F$i loses its radio ($([[ "$FAIL_AT" == assign ]] \
            && echo "right after accepting its first target" || echo "${FAIL_AT} s after first contact"))" ;;
      drone)
        ARGS+=(--die-on-assign 1)
        say "     DRONE-FAILURE TEST: follower F$i: motors off 8 s after accepting its first target" ;;
      battery)
        ARGS+=(--battery-fail-on-assign 1)
        say "     BATTERY-FAILURE TEST: follower F$i: battery drains after accepting its first target" ;;
      *) echo "FAIL_MODE must be radio, drone or battery" >&2; exit 1 ;;
    esac
  fi
  [[ "$PACKET_LOSS" != "0" ]] && ARGS+=(--packet-loss "$PACKET_LOSS")
  "$PY" -W ignore -u -m follower.follower_nav "${ARGS[@]}" > "$LOG/follower_$i.log" 2>&1 &
  FOLLOWER_PIDS+=($!)
done
# Show follower messages live in this terminal, prefixed (tail -F: files may appear late).
( tail -n +1 -F "$LOG"/follower_*.log 2>/dev/null | grep --line-buffered -vE "mavsdk_server|^==> |^$" \
    | sed -u -E 's/^[0-9-]+ [0-9:,]+ [A-Z]+ follower: /   [follower] /' ) &
TAIL_PID=$!
disown "$TAIL_PID" 2>/dev/null || true   # no "Terminated" message when it is stopped
followers_alive() {
  for i in "${!FOLLOWER_PIDS[@]}"; do
    kill -0 "${FOLLOWER_PIDS[$i]}" 2>/dev/null || { echo "Follower F$i exited; see $LOG/follower_$i.log" >&2; return 1; }
  done
}
sleep 3   # a busy port or bad argument makes a follower quit at once: catch it before the leader flies
followers_alive || exit 1

# Wait until every follower is airborne and listening.
say "     waiting for the follower(s) to take off (first GPS fix can take 1-3 min)"
for (( i = 0; i < N_FOLLOWERS; i++ )); do
  until grep -q "Listening for the leader" "$LOG/follower_$i.log" 2>/dev/null; do
    followers_alive || exit 1
    sleep 2
  done
done

if [[ "$TARGETS" == "vehicles" ]]; then
  # trained YOLO model, class 0 (vehicle) only: fake targets (class 1) are ignored
  DETECTOR_ARGS=(--detector yolo --model "$MODEL" --target-labels vehicle --conf 0.5 --imgsz 960 --merge-m 4)
  say "     Targets: VEHICLES (YOLO $MODEL), fake targets ignored; layout seed $SEED"
else
  DETECTOR_ARGS=(--detector color)
fi
LEADER_ARGS=("${DETECTOR_ARGS[@]}" --altitude "$ALTITUDE" --truth-file "$TRUTH_FILE"
             --summary-json "$LOG/search_summary.json"
             --mission --mission-json "$LOG/mission_summary.json" --alt-sep "$ALT_SEP")
[[ -n "$OBSTACLES" ]] && LEADER_ARGS+=(--obstacles "$OBSTACLES")
[[ -n "$OBSTACLES" ]] && say "     Obstacle map: ${OBSTACLES#$REPO_DIR/} (followers plan routes around obstacles)"
[[ "$PACKET_LOSS" != "0" ]] && LEADER_ARGS+=(--packet-loss "$PACKET_LOSS") \
  && say "     PACKET-LOSS TEST: ${PACKET_LOSS} of all mission messages dropped, each way"
[[ "$CROSS_TEST" == "1" ]] && say "     CROSS_TEST=1: F0 and F1 fly crossing paths after takeoff (F1 must give way)"
[[ "$ALT_SEP" == "0" ]] && say "     ALT_SEP=0: all followers fly in the SAME altitude layer (drone-drone avoidance test)"
if [[ "$SEARCH" == "1" ]]; then
  # ---- 3. autonomous search ------------------------------------------------------------------
  say "3/3  Leader: take off to ${ALTITUDE} m and SEARCH the area ${SEARCH_AREA} (m East/North of home)"
  say "     Each target is assigned to a follower as soon as it is found."
  LEADER_ARGS+=(--search --search-area "$SEARCH_AREA")
else
  # ---- 3. old flow: fly straight to the known pad, then vision -----------------------------------
  say "3/3  Leader: take off and fly over the red pad at ${ALTITUDE} m (SEARCH=0)"
  "$PY" -W ignore -u sim/scripts/fly_leader_to_pad.py --altitude "$ALTITUDE" | sed -u 's/^/   [leader] /'
fi
[[ "$SHOW" == "1" ]] && say "     Camera windows open: leader + one per follower (may be behind VS Code). Ctrl-C here stops early."
[[ "$SHOW" == "1" ]] && LEADER_ARGS+=(--show)
if [[ "$GS_PORT" != "0" ]]; then
  LEADER_ARGS+=(--gs-port "$GS_PORT" --gs-record "$LOG/mission_track.jsonl" --gs-photos "$LOG/inspections")
  say "     GROUND STATION (live map): http://127.0.0.1:$GS_PORT/   (recording: sim/logs/mission_track.jsonl)"
  if [[ "$GS_OPEN" == "1" ]] && command -v open >/dev/null; then
    # open the page as soon as the leader serves it (it starts before take-off)
    ( for _ in $(seq 1 120); do
        curl -s -o /dev/null "http://127.0.0.1:$GS_PORT/api/state" && { open "http://127.0.0.1:$GS_PORT/"; break; }
        sleep 1
      done ) >/dev/null 2>&1 &
    disown $! 2>/dev/null || true
  fi
fi
"$PY" -W ignore -u -m leader.leader_vision_nav "${LEADER_ARGS[@]}" 2>&1 \
  | tee "$LOG/leader.log" | grep --line-buffered -vE "mavsdk_server" \
  | sed -u -E 's/^[0-9-]+ [0-9:,]+ [A-Z]+ (leader|mission|ground_station): /   [leader] /' &
LEADER_PIPE=$!

# ---- 4. wait for the end of the mission ------------------------------------------------------
# The leader (mission commander) exits by itself once every target is handled, every follower
# has landed (or is out of contact) and it has landed itself; the followers exit after landing.
# (`sleep & wait` keeps Ctrl-C responsive: bash runs the stop handler during `wait`.)
while kill -0 "$LEADER_PIPE" 2>/dev/null; do sleep 1 & wait $!; done
for (( k = 0; k < 60; k++ )); do          # followers linger a few seconds after landing
  alive=0; for p in "${FOLLOWER_PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  (( alive )) || break
  sleep 1 & wait $!
done
sleep 1   # let the live display print the last lines
if [[ -f "$LOG/mission_summary.json" ]]; then
  if grep -q '"result": "complete"' "$LOG/mission_summary.json"; then
    say "MISSION COMPLETE: all targets handled, all drones down."
  else
    say "MISSION ENDED (time limit reached): see the summary above."
  fi
  say "Metrics: sim/logs/mission_summary.json (mission), sim/logs/search_summary.json (leader search)"
  [[ -d "$LOG/inspections" ]] && say "Inspection photos: sim/logs/inspections/  (target<ID>_F<i>_sheet.jpg = all views of one target)" || true
  [[ -s "$LOG/mission_track.jsonl" ]] && say "Replay this mission on the map: .venv/bin/python -m ground_station.replay --open" || true
  [[ "$YOLO_DASH" == "1" ]] && say "Follower YOLO dashboard of this mission: .venv/bin/python -m follower_dashboard --open" || true
else
  echo "Leader ended without a mission summary; see $LOG/leader.log" >&2; exit 1
fi
