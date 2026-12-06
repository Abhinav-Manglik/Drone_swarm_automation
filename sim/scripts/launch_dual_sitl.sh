#!/usr/bin/env bash
# launch_dual_sitl.sh — one Gazebo world + 1 leader + N follower PX4 SITL instances.
#
# Instance map (PX4 instance N -> MAVSDK UDP port 14540+N):
#   instance 0  Leader     gz_x500_mono_cam_down (airframe 4014)  udpin://0.0.0.0:14540
#   instance 1  Follower 1 x500_inspect_cam      (airframe 4001)  udpin://0.0.0.0:14541
#   instance 2  Follower 2 x500_inspect_cam      (airframe 4001)  udpin://0.0.0.0:14542 (N_FOLLOWERS>=2)
#   camera bridges: leader camera   -> tcp://127.0.0.1:5601  (leader_vision_nav --source tcp:5601)
#                   follower i cam  -> tcp://127.0.0.1:5601+i (follower_nav --camera tcp:5602 ...)
#
# Followers use this project's model sim/models/x500_inspect_cam (x500 + camera tilted 45 deg
# down for inspection photos). We spawn it ourselves and PX4 attaches to it
# (PX4_GZ_MODEL_NAME), so nothing in PX4 is modified. FOLLOWER_CAMERA=0: plain gz_x500.
#
# How it works (PX4 main, macOS/pixi Gazebo):
#   1. Load PX4's Gazebo env (~/PX4-Autopilot/.venv/bin/px4-gz-env.sh, made by macos.sh --sim-tools).
#   2. Start `gz sim` OURSELVES with sim/worlds/<WORLD>.sdf. (PX4's gz_env.sh hard-codes
#      PX4_GZ_WORLDS to its own folder, so we don't rely on it; nothing in PX4 is modified.)
#   3. Start each PX4 instance with PX4_GZ_STANDALONE=1: it attaches to the running world
#      and spawns its model at PX4_GZ_MODEL_POSE.
#   4. Start sim/scripts/gz_camera_bridge.py with the pixi Python (has gz bindings).
#
# Usage:
#   ./sim/scripts/launch_dual_sitl.sh                    # GUI
#   HEADLESS=1 ./sim/scripts/launch_dual_sitl.sh         # no Gazebo GUI (lighter)
#   N_FOLLOWERS=2 DRY_RUN=1 ./sim/scripts/launch_dual_sitl.sh
#
# Environment variables (defaults in brackets):
#   PX4_DIR         PX4-Autopilot checkout              [$HOME/PX4-Autopilot]
#   WORLD           world name in sim/worlds (no .sdf)  [inspection_world]
#   N_FOLLOWERS     number of followers                 [1]
#   LEADER_MODEL    leader PX4_SIM_MODEL                [gz_x500_mono_cam_down]
#   LEADER_AIRFRAME leader PX4_SYS_AUTOSTART            [4014]
#   FOLLOWER_MODEL  follower PX4_SIM_MODEL              [gz_x500]
#   FOLLOWER_AIRFRAME follower PX4_SYS_AUTOSTART        [4001]
#   FOLLOWER_CAMERA 1 = followers carry an inspection camera [1]
#   SPACING         metres between spawn points (y)     [3]
#   HEADLESS        1 = no Gazebo GUI                   [0]
#   CAMERA_BRIDGE   1 = start gz_camera_bridge.py       [1]
#   BRIDGE_PORT     camera bridge TCP port              [5601]
#   GZ_START_DELAY  max seconds to wait for Gazebo      [90]
#   GZ_RENDER_BACKEND Gazebo graphics API              [metal]
#   DRY_RUN         1 = print commands only             [0]
#
# Ctrl-C stops everything this script started.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
WORLD="${WORLD:-inspection_world}"
N_FOLLOWERS="${N_FOLLOWERS:-1}"
LEADER_MODEL="${LEADER_MODEL:-gz_x500_mono_cam_down}"
LEADER_AIRFRAME="${LEADER_AIRFRAME:-4014}"
FOLLOWER_MODEL="${FOLLOWER_MODEL:-gz_x500}"
FOLLOWER_AIRFRAME="${FOLLOWER_AIRFRAME:-4001}"
FOLLOWER_CAMERA="${FOLLOWER_CAMERA:-1}"
FOLLOWER_CAM_MODEL="x500_inspect_cam"
SPACING="${SPACING:-3}"
HEADLESS="${HEADLESS:-0}"
CAMERA_BRIDGE="${CAMERA_BRIDGE:-1}"
BRIDGE_PORT="${BRIDGE_PORT:-5601}"
GZ_START_DELAY="${GZ_START_DELAY:-90}"
GZ_RENDER_BACKEND="${GZ_RENDER_BACKEND:-metal}"   # macOS: Metal (OpenGL plugin fails to load)
DRY_RUN="${DRY_RUN:-0}"
BASE_MAVSDK_PORT=14540
LOG_DIR="$REPO_DIR/sim/logs"
PX4_BIN="$PX4_DIR/build/px4_sitl_default/bin/px4"
GZ_ENV="$PX4_DIR/.venv/bin/px4-gz-env.sh"
WORLD_FILE="$REPO_DIR/sim/worlds/$WORLD.sdf"

PIDS=()
log() { printf '[launch] %s\n' "$*"; }

cleanup() {
  trap - INT TERM HUP EXIT
  log "Stopping everything..."
  if (( ${#PIDS[@]} )); then kill "${PIDS[@]}" 2>/dev/null || true; fi
  sleep 2
  if (( ${#PIDS[@]} )); then kill -9 "${PIDS[@]}" 2>/dev/null || true; fi
  # Safety net for anything started here that slipped through (e.g. after a closed terminal).
  for (( p = BRIDGE_PORT; p <= BRIDGE_PORT + N_FOLLOWERS; p++ )); do
    pkill -f "gz_camera_bridge\.py --port $p" 2>/dev/null || true
  done
  log "Done."
}

# background a command, remember its PID, send output to a log file
spawn() {   # $1=logfile, rest=command
  local logf="$1"; shift
  if [[ "$DRY_RUN" == "1" ]]; then printf '[dry-run] %s  > %s\n' "$*" "$logf"; return; fi
  "$@" > "$logf" 2>&1 &
  PIDS+=("$!")
}

# ---- checks ---------------------------------------------------------------------
[[ "$N_FOLLOWERS" =~ ^[0-9]+$ ]] || { echo "N_FOLLOWERS must be an integer" >&2; exit 1; }
[[ -f "$WORLD_FILE" ]] || { echo "World file not found: $WORLD_FILE" >&2; exit 1; }
mkdir -p "$LOG_DIR"
if [[ "$DRY_RUN" != "1" ]]; then
  [[ -d "$PX4_DIR" ]] || { echo "PX4_DIR not found: $PX4_DIR" >&2; exit 1; }
  [[ -f "$GZ_ENV" ]] || { echo "Missing $GZ_ENV — run: cd $PX4_DIR && ./Tools/setup/macos.sh --sim-tools" >&2; exit 1; }
  [[ -x "$PX4_BIN" ]] || { echo "Missing $PX4_BIN — build once: cd $PX4_DIR && make px4_sitl" >&2; exit 1; }
  ulimit -n 4096 2>/dev/null || log "WARNING: could not raise ulimit -n"
  if pgrep -f "gz sim" >/dev/null || pgrep -f "px4_sitl_default/bin/px4" >/dev/null; then
    echo "A Gazebo or PX4 SITL process is already running. Stop it first (Ctrl-C in its terminal)." >&2
    exit 1
  fi
  # shellcheck disable=SC1090
  set +u; source "$GZ_ENV"; set -u      # puts pixi's gz + python on PATH, sets CONDA_PREFIX
  command -v gz >/dev/null || { echo "gz not on PATH after sourcing $GZ_ENV" >&2; exit 1; }
fi

# Let the Gazebo server resolve PX4 models/meshes (model://x500 etc.) and our world dir.
# Gazebo's messaging (gz-transport) on the loopback interface only: otherwise it follows the
# Wi-Fi interface and breaks ("multicast ... Can't assign requested address") when the
# network changes or the Mac sleeps, and PX4 stops getting simulator data.
export GZ_IP="${GZ_IP:-127.0.0.1}"
export GZ_SIM_RESOURCE_PATH="$PX4_DIR/Tools/simulation/gz/models:$PX4_DIR/Tools/simulation/gz/worlds:$REPO_DIR/sim/worlds:$REPO_DIR/sim/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
trap cleanup INT TERM HUP EXIT

# ---- 1. Gazebo ----------------------------------------------------------------------
log "Starting Gazebo server: $WORLD_FILE"
spawn "$LOG_DIR/gz_server.log" gz sim --verbose=1 -r -s --render-engine-api-backend "$GZ_RENDER_BACKEND" "$WORLD_FILE"
if [[ "$HEADLESS" != "1" ]]; then
  log "Starting Gazebo GUI (HEADLESS=1 to skip)"
  spawn "$LOG_DIR/gz_gui.log" gz sim -g --render-engine-gui-api-backend "$GZ_RENDER_BACKEND"
else
  log "HEADLESS=1: no Gazebo GUI"
fi

if [[ "$DRY_RUN" != "1" ]]; then
  log "Waiting up to ${GZ_START_DELAY}s for world '$WORLD'..."
  t=0
  until gz service -i --service "/world/$WORLD/scene/info" 2>&1 | grep -q "Service providers"; do
    sleep 2; t=$(( t + 2 ))
    if (( t >= GZ_START_DELAY )); then echo "Gazebo did not start; see $LOG_DIR/gz_server.log" >&2; exit 1; fi
  done
  log "Gazebo world is up."
fi

# ---- 2. PX4 instances ------------------------------------------------------------
start_px4() {   # $1=instance  $2=model  $3=airframe  $4=label  [$5=existing Gazebo model to attach to]
  local id="$1" model="$2" airframe="$3" label="$4" attach="${5:-}" y=$(( $1 * SPACING ))
  log "$label: instance=$id model=${attach:-$model} airframe=$airframe spawn=(0,$y) MAVSDK=udpin://0.0.0.0:$(( BASE_MAVSDK_PORT + id ))"
  spawn "$LOG_DIR/px4_instance_${id}.log" env \
    PX4_GZ_STANDALONE=1 PX4_GZ_WORLD="$WORLD" PX4_SYS_AUTOSTART="$airframe" \
    PX4_SIM_MODEL="$model" PX4_GZ_MODEL_POSE="0,$y" ${attach:+PX4_GZ_MODEL_NAME="$attach"} \
    "$PX4_BIN" -d -i "$id"     # -d: daemon mode, no interactive pxh> shell (we run in background)
}

# Spawn one of THIS project's models (sim/models/<name>) at (0, y); PX4 then attaches to it.
spawn_model() {   # $1=model dir name  $2=instance name  $3=y
  [[ "$DRY_RUN" == "1" ]] && { printf '[dry-run] spawn %s as %s at y=%s\n' "$1" "$2" "$3"; return 0; }
  local sdf="<sdf version=\"1.6\"> <include> <uri>model://$1</uri> <pose>0 $3 0 0 0 0</pose> </include> </sdf>"
  gz service -s "/world/$WORLD/create" --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean \
    --timeout 10000 --req "name: \"$2\", allow_renaming: false, sdf: '$sdf'" 2>&1 | grep -q "data: true" \
    || { echo "Could not spawn $1 as $2 (see $LOG_DIR/gz_server.log)" >&2; exit 1; }
  sleep 1
}

wait_ready() {  # $1=instance
  [[ "$DRY_RUN" == "1" ]] && return 0
  local logf="$LOG_DIR/px4_instance_$1.log" t=0
  until grep -qE "Ready for takeoff|home set|Startup script returned successfully" "$logf" 2>/dev/null; do
    sleep 2; t=$(( t + 2 ))
    if grep -qE "ERROR \[init\]|Failed to start" "$logf" 2>/dev/null; then
      echo "PX4 instance $1 failed to start; see $logf" >&2; tail -5 "$logf" >&2; exit 1
    fi
    if (( t >= 60 )); then log "instance $1 still starting after 60s (continuing; see $logf)"; return 0; fi
  done
  return 0
}

# SIMULATION ONLY: PX4's default reaction to losing the ground-station link (NAV_DLL_ACT)
# is Return-to-Launch. Our helper scripts connect, command and exit (e.g. fly_leader_to_pad.py),
# which PX4 sees as "link lost" and flies home. Disable that reaction on the simulated
# vehicles so they keep hovering between scripts. Set SIM_KEEP_DL_FAILSAFE=1 to keep it.
sim_params() {  # $1=instance
  [[ "$DRY_RUN" == "1" || "${SIM_KEEP_DL_FAILSAFE:-0}" == "1" ]] && return 0
  ( cd "$PX4_DIR/build/px4_sitl_default/rootfs/$1" 2>/dev/null || cd "$PX4_DIR"
    "$PX4_DIR/build/px4_sitl_default/bin/px4-param" --instance "$1" set NAV_DLL_ACT 0 >/dev/null 2>&1 ) \
    && log "instance $1: NAV_DLL_ACT=0 (no RTL on GCS disconnect, sim only)" \
    || log "WARNING: could not set NAV_DLL_ACT on instance $1"
  # The battery-failure test (FAIL_MODE=battery) changes the simulated battery, and PX4 saves
  # parameters: put PX4's defaults back every launch (drains to 50% within 30 s of arming).
  ( cd "$PX4_DIR/build/px4_sitl_default/rootfs/$1" 2>/dev/null || cd "$PX4_DIR"
    "$PX4_DIR/build/px4_sitl_default/bin/px4-param" --instance "$1" set SIM_BAT_DRAIN 60 >/dev/null 2>&1
    "$PX4_DIR/build/px4_sitl_default/bin/px4-param" --instance "$1" set SIM_BAT_MIN_PCT 50 >/dev/null 2>&1 ) \
    || log "WARNING: could not reset the simulated battery on instance $1"
  return 0
}

start_px4 0 "$LEADER_MODEL" "$LEADER_AIRFRAME" "Leader    "
wait_ready 0
sim_params 0
for (( i = 1; i <= N_FOLLOWERS; i++ )); do
  if [[ "$FOLLOWER_CAMERA" == "1" ]]; then
    spawn_model "$FOLLOWER_CAM_MODEL" "${FOLLOWER_CAM_MODEL}_$i" $(( i * SPACING ))
    start_px4 "$i" "$FOLLOWER_MODEL" "$FOLLOWER_AIRFRAME" "Follower $i" "${FOLLOWER_CAM_MODEL}_$i"
  else
    start_px4 "$i" "$FOLLOWER_MODEL" "$FOLLOWER_AIRFRAME" "Follower $i"
  fi
  wait_ready "$i"
  sim_params "$i"
done

# ---- 3. camera bridge -------------------------------------------------------------
if [[ "$CAMERA_BRIDGE" == "1" ]]; then
  log "Camera bridge: leader camera -> tcp://127.0.0.1:$BRIDGE_PORT"
  spawn "$LOG_DIR/camera_bridge.log" "${CONDA_PREFIX:-PIXI_ENV}/bin/python" \
    "$REPO_DIR/sim/scripts/gz_camera_bridge.py" --port "$BRIDGE_PORT" \
    --model-hint "${LEADER_MODEL#gz_}_0" --with-pose
  if [[ "$FOLLOWER_CAMERA" == "1" ]]; then
    for (( i = 1; i <= N_FOLLOWERS; i++ )); do
      log "Camera bridge: follower $i camera -> tcp://127.0.0.1:$(( BRIDGE_PORT + i ))"
      spawn "$LOG_DIR/camera_bridge_$i.log" "${CONDA_PREFIX:-PIXI_ENV}/bin/python" \
        "$REPO_DIR/sim/scripts/gz_camera_bridge.py" --port "$(( BRIDGE_PORT + i ))" \
        --model-hint "${FOLLOWER_CAM_MODEL}_$i" --strict --max-fps 10 --with-pose
    done
  fi
fi

log "All up. MAVSDK: leader 14540, followers 14541..$(( BASE_MAVSDK_PORT + N_FOLLOWERS )). Logs: $LOG_DIR/"
if [[ "$DRY_RUN" == "1" ]]; then trap - INT TERM EXIT; exit 0; fi
log "Press Ctrl-C to stop everything."
wait
