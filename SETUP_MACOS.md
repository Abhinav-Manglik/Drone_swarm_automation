# macOS (Apple Silicon) Setup & Run Checklist

Software-only multi-drone leader/follower inspection project:
PX4 SITL + Gazebo Harmonic + MAVSDK-Python + Ultralytics YOLO / OpenCV.
No ROS 2, no `ros_gz_bridge`, no x86_64 Docker.

Two separate Python environments are involved — don't mix them up:

| Env | Path | Used for |
|---|---|---|
| PX4's venv (+ pixi Gazebo) | `~/PX4-Autopilot/.venv` | building/running PX4 and Gazebo, camera bridge |
| This project's venv | `"/Users/vrinda/Desktop/Major Project /.venv"` | leader / follower / tests |

---

## Part A — One-time setup

- [x] Xcode Command Line Tools (`xcode-select -p` prints a path)
- [x] Homebrew (`brew --version`)
- [x] `ulimit -n 4096` in `~/.zshenv`
- [x] `git clone https://github.com/PX4/PX4-Autopilot.git --recursive` → `~/PX4-Autopilot`
- [x] Project venv: `.venv` with `mavsdk<4`, `ultralytics`, `opencv-python`, `numpy`
- [ ] **PX4 toolchain + Gazebo** (installs Homebrew packages, Gazebo via pixi, XQuartz —
      asks for your Mac password near the end):
  ```bash
  cd ~/PX4-Autopilot
  ./Tools/setup/macos.sh --sim-tools
  ```
  > **Known issues (Dec 2026, PX4 main):**
  > - `brew install` of `fastdds` fails: *"boost@1.85 has been disabled"*. `fastdds` is only
  >   for ROS 2/DDS — skip it. Run the rest of the script's steps without it (Python venv,
  >   `brew install exiftool glog graphviz libgeotiff pixi`,
  >   `pixi install --locked --manifest-path Tools/setup/macos/pixi.toml`, env hook).
  > - CMake: *"Could NOT find PkgConfig"* → `brew install pkgconf`.
- [ ] **Build PX4 SITL + single-drone check** (first build takes several minutes):
  ```bash
  cd ~/PX4-Autopilot
  source .venv/bin/activate          # loads PX4 python + pixi Gazebo
  export PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig"   # lets the camera plugin find GStreamer
  make px4_sitl gz_x500
  ```
  Expected: Gazebo opens, a quadcopter on the ground, `Ready for takeoff!` in the
  `pxh>` shell. Try `commander takeoff`, then `commander land`. Stop with `Ctrl-C`.

> **MAVSDK version:** `pip install mavsdk` now gives the v4+ *native* binding (different
> API). `requirements.txt` pins `mavsdk<4` (3.17.x), which this code is written for.

---

## Part B — Running the multi-drone simulation (every time)

### Easiest: one command, one terminal (recommended)
In VS Code: **Terminal → New Terminal** (not Claude's `!` box), then:
```bash
cd "/Users/vrinda/Desktop/Major Project "
sim/scripts/run_mission.sh
```
It starts Gazebo + both drones and takes off the follower. Then the leader **searches the
area by itself**: it flies a lawnmower pattern (3 lanes, ~130 s) with its down-camera, and
every red target it finds is georeferenced and **assigned** to a follower (the leader is the
mission commander; each follower is its own program and reports back). The follower checks the
target against its own safety rules, acknowledges, flies there and **inspects** it: descends to its inspection height (8 m; follower 2: 13 m)
and circles the target (radius 6 m) facing it, then climbs back. After its search the leader
flies home and lands. When the search is over and every target is inspected, the followers
are told to fly home **in their own altitude layers** and land, the leader prints the
**MISSION SUMMARY** and the script stops everything by itself (about 5 minutes in total).
Progress is printed with `[leader]` and `[follower]` prefixes, e.g.
```
[leader] MISSION: commander listening for followers on UDP 14610
[leader] F0 joined (state idle)
[leader] NEW target #1 red_target lat=47.3975662 lon=8.5457625 n=5 err=0.20 m (target_west) (track #2)
[leader] assign target #1 -> F0 (57 m away)
[leader] F0 acknowledged target #1 (0.0 s)
[follower] [F0] accepted target #1 (own safety check ok, cruise 15 m)
[leader] target #1 inspected by F0: found->assigned 0.0 s, flight 13.5 s, inspection 38.7 s, offset over target 0.14 m
[leader] SEARCH COMPLETE in 130s: 4 target(s) found
[leader] MISSION COMPLETE: search finished and every target is handled
[follower] [F0] LANDED at home (0.7 m from home point)
[leader] MISSION SUMMARY: COMPLETE, 262.2 s, 4/4 targets inspected (leader reported 4), 0 re-assignment(s)
[leader]   target  follower  state      found@   wait  flight  inspect  offset
[leader]   #1      F0        done        29.4 s  0.0 s  13.5 s   38.7 s  0.14 m
[leader]   #2      F1        done        77.7 s  0.0 s  11.5 s   38.6 s  0.12 m
[leader]   #3      F0        done        86.7 s  0.0 s  41.1 s   38.5 s  0.14 m
[leader]   #4      F1        done       115.6 s 12.6 s  35.6 s   38.3 s  0.13 m
[leader]   F0: flew 254 m, air time 253.1 s, inspected 2, landed
[leader]   F1: flew 277 m, air time 279.1 s, inspected 2, landed
[mission] MISSION COMPLETE: all targets handled, all drones down.
```
(that run: `WORLD=inspection_multi N_FOLLOWERS=2`)
(`err=` is the distance to the true pad from `sim/worlds/targets.json`; it is only logged,
never used for flying.)
The metrics are also saved as JSON: `sim/logs/mission_summary.json` (every target: who
inspected it, waiting/flight/inspection time, offset; every follower: distance, air time) and
`sim/logs/search_summary.json` (search time, targets found, georeferencing error each).
**Ctrl-C** stops everything early (closing the terminal does too). If it ever says *"Something from a
previous run is still running"*, run `sim/scripts/stop_all.sh` and start again. Options: `HEADLESS=1` (no 3D window), `N_FOLLOWERS=2`,
`SHOW=0` (no camera window), `ALTITUDE=30`, `SEARCH_AREA=E_MIN,N_MIN,E_MAX,N_MAX`
(metres from home), `SEARCH=0` (old flow: fly straight to the known pad, no search).

**Several followers, several targets:** `WORLD=inspection_multi N_FOLLOWERS=2 sim/scripts/run_mission.sh`
uses a world with 4 red pads. The followers share one target list: each waiting target goes
to an idle follower by an optimal assignment (least total flight distance), two followers
fly at the same time, and no target is visited twice. A follower re-aims when the leader's
estimate improves (`re-aim target #2 by 0.95 m`). Follower metrics:
```
[follower] target #3 inspected by F0: found->assigned 0.0 s, flight 23.5 s, hover offset 0.22 m
[follower] progress: 3/3 inspected, 0 in flight, 0 waiting | flown: F0 137 m, F1 46 m
[follower] ALL KNOWN TARGETS INSPECTED: 4 target(s), 105.6 s from first detection
```
**Inspection photos:** each follower photographs the target from every point of its
circle (8 views, every 45°), checks each photo for the red target and saves them in
`sim/logs/inspections/`: `target<ID>_F<i>_<k>.jpg` plus `target<ID>_F<i>_sheet.jpg`
(all 8 views in one image). The summary gets a `seen` column:
```
[follower] [F0] target #1 photos: target seen in 8/8 -> sim/logs/inspections/target1_F0_sheet.jpg
[leader]   target  follower  state      found@   wait  flight  inspect  offset   seen
[leader]   #1      F0        done        31.5 s  0.0 s  13.6 s   44.4 s  0.15 m    8/8
```
Open them with `open sim/logs/inspections/` (Finder).

**Live follower cameras:** with `SHOW=1` (the default) every follower opens its own window
"follower F0 camera", "follower F1 camera" (below the leader's window, may be behind VS Code;
look in the Dock under Python). It shows what the follower sees, its state and target, a
green box on the red target, and "PHOTO k: target SEEN" at each inspection photo. The window
opens once the follower is airborne. Manual runs: add `--show` to the follower command.

**Live map (ground station, item 8):** the leader serves a map page at
**http://127.0.0.1:8080/**; `run_mission.sh` opens it in your browser as soon as it answers
(`GS_OPEN=0` to not open it, `GS_PORT=8081` for another port, `GS_PORT=0` to turn it off).
It shows every drone, its path, the detected targets (coloured by state), the task status,
the photos (click "6/6" in the target table), failures/recovery, safety and the log.
Wheel = zoom, drag = pan, double-click = fit, "Follow" keeps one drone centred.
After the mission the page says "leader offline"; replay the recording any time:
```bash
.venv/bin/python -m ground_station.replay --open
```
(plays `sim/logs/mission_track.jsonl` with play/pause, speed and a time slider; `--port 8081`
if 8080 is busy. The next mission overwrites the recording: copy it and `sim/logs/inspections/`
to keep a run.)

**Follower YOLO dashboard:** the same command also starts the follower dashboard at
**http://127.0.0.1:8090/** and opens it together with the map (`YOLO_DASH=0` to not start it,
`YOLO_DASH_PORT=8091` for another port). Tab 1 shows how each target is found, its GPS position
and the calculation (leader pixel → GPS, target message, follower distance/bearing, inspection
circle and aim point); tab 2 shows the follower cameras and photos with the YOLO detections.
It stops with the mission; `.venv/bin/python -m follower_dashboard --open` shows the last mission
afterwards. Details: `follower_dashboard/README.md`.

**Failure tests** (item 7): something goes wrong in mid-mission and the team must still
finish. `FAIL_FOLLOWER` = which follower (1..N), `FAIL_MODE` = what fails:

| Command (all start with `WORLD=inspection_multi N_FOLLOWERS=2`) | What happens |
|---|---|
| `FAIL_FOLLOWER=2 FAIL_MODE=radio sim/scripts/run_mission.sh` | F1's radio dies right after it accepts its first target (`FAIL_AT=60`: 60 s after first contact) |
| `FAIL_FOLLOWER=2 FAIL_MODE=drone sim/scripts/run_mission.sh` | F1's motors stop 8 s after it accepts its first target: it falls, its program ends |
| `FAIL_FOLLOWER=2 FAIL_MODE=battery sim/scripts/run_mission.sh` | F1's battery drains after it accepts its first target (PX4's simulated battery) |
| `PACKET_LOSS=0.3 sim/scripts/run_mission.sh` | 30% of all mission messages are lost, each way |

Each run ends with `FAILURES / RECOVERY` in the summary (what failed, when the target was
taken back, re-assigned and finally inspected). The three runs below are real outputs.

*Low battery* (every follower always watches its battery: refuses targets below 40%, aborts and
lands below 30%; PX4's simulated battery normally sits at 50% in flight):
```
[follower] [F1] BATTERY FAILURE (test, after accepting target #2): battery 50% now draining (full discharge 200 s, down to 20%)
[follower] [F1] LOW BATTERY 29% (< 30%): aborting target #2, returning home to land
[leader] target #2 taken back from F1 (aborted: low battery (29%)): back in the queue for another follower
[follower] [F1] LANDED at home (0.8 m from home point)
[leader] MISSION SUMMARY: COMPLETE, 369.0 s, 4/4 targets inspected (leader reported 4), 1 re-assignment(s)
[leader]   FAILURES / RECOVERY:
[leader]      122.3 s  target #2 taken back from F1 (aborted: low battery (29%))
[leader]      174.6 s  target #2 re-assigned to F0
[leader]      229.7 s  target #2 RECOVERED: inspected by F0
```
*Drone failure*:
```
[follower] [F1] DRONE FAILURE (test, 8 s after accepting target #2): motors off at 20.0 m, program ends
[leader] F1 LOST: no heartbeat for 5 s
[leader] target #2 taken back from F1 (lost contact): back in the queue for another follower
[leader]   F1: flew 31 m, air time 105.4 s, inspected 0, lowest battery 50%, NO CONTACT since 87 s (...)
[leader]      229.5 s  target #2 RECOVERED: inspected by F0
```
(`sim/logs/px4_instance_2.log` shows PX4's side: "Disarmed by external command".)
*Packet loss*: acknowledgements that get lost are replaced by heartbeats:
```
[leader] F0 acknowledged target #1 (0.3 s, via heartbeat: its ack was lost)
[leader] F0 did not confirm the position update for target #3; keeping the assignment
[leader]   RADIO (leader): packet loss 30%: sent 3282 (1004 dropped), received 1520 (467 dropped)
```
The waits are long (target #2 is recovered 1-2 minutes later) because one follower is gone
and the other first finishes its own targets.

*Radio failure*. Expected:
```
[follower] [F1] accepted target #2 (own safety check ok, cruise 20 m)
[follower] [F1] RADIO FAILURE (test, right after accepting target #2): nothing sent or received from now on
[leader] F1 LOST: no heartbeat for 5 s
[leader] target #2 taken back from F1 (lost contact): back in the queue for another follower
[leader] assign target #2 -> F0 (103 m away)
[follower] [F1] LOST LINK: no message from the leader for 21 s
[follower] [F1] LANDED at home (0.8 m from home point)          <- by itself (failsafe)
[leader] MISSION SUMMARY: COMPLETE, 346.5 s, 4/4 targets inspected (leader reported 4), 1 re-assignment(s)
[leader]   #2      F0        done        77.5 s  5.0 s  51.6 s   38.6 s  0.10 m   (re-assigned: F1 lost contact)
```
The leader cannot see a follower it has lost, so its summary says "NO CONTACT ... landing not
confirmed"; the follower's own log (`sim/logs/follower_1.log`) shows the failsafe landing.
While F1 still flies toward the old target, F0 goes there in a different altitude layer
(15 m vs 20 m), so they cannot collide.

**Town world + collision avoidance** (same 4 red pads, plus 3 buildings, 5 trees and a lamp post):
```bash
WORLD=inspection_town N_FOLLOWERS=2 sim/scripts/run_mission.sh
```
The buildings stand on the straight lines between home and the targets, so the followers fly
around them; inspection views too close to a tree or the lamp post are skipped. Expected:
```
[leader] MISSION: obstacle map .../inspection_town_obstacles.json: 9 obstacles, tallest 20 m (targets assigned by route length)
[follower] [F1] route around apartments: 2 legs, 62 m (direct 59 m)
[follower] [F0] view 7 from 090 deg skipped: too close to lamp_post
[leader]   #2      F0        done        78.4 s  0.0 s  14.1 s   39.8 s  0.17 m    6/6
[leader]   F0: flew 272 m, air time 284.5 s, inspected 2, gave way 0x, 3 detour(s), landed
[leader]   SAFETY: closest two drones came 5.8 m (F0-F1, 3.0 m sideways, 5.0 m vertical, at 22 s)
[leader]   SAFETY: F1 closest to an obstacle: 3.0 m (tree_red_east)
```
No `SAFETY: COLLISION` line means no drone came within 0.5 m of an obstacle or another drone.
**Drone-drone avoidance test:** `ALT_SEP=0` puts all followers in the SAME altitude layer, and
`CROSS_TEST=1` makes F0 and F1 fly an X right after takeoff (before the leader assigns
anything), so their paths cross at the same height and the same moment:
```bash
WORLD=inspection_town N_FOLLOWERS=2 CROSS_TEST=1 sim/scripts/run_mission.sh
```
(`CROSS_TEST=1` sets `ALT_SEP=0` by itself.) Expected: F1 (lower priority) stops for F0:
```
[follower] [F1] traffic: now tracking F0 (position + velocity relayed by the leader)
[follower] [F1] CROSS TEST: go (waited 18 s for the others)
[follower] [F1] GIVE WAY to F0 (predicted 1.7 m apart, 0.0 m vertical, in 3.2 s): stopping
[follower] [F1] F0 has passed (waited 1.4 s); continuing
[leader]   F1: flew 345 m, air time 294.7 s, inspected 2, gave way 1x, 3 detour(s), landed
[leader]   SAFETY: closest two drones came 3.5 m (F0-F1, 3.5 m sideways, 0.1 m vertical, at 28 s)
```
**City world** (the town plus roads, terrain, houses and more trees):
```bash
WORLD=inspection_city N_FOLLOWERS=2 sim/scripts/run_mission.sh
```
It adds 4 roads with white lane markings and edge lines, 2 grassy hills (6 m and 7 m),
4 houses with pitched slate roofs, 5 street/car-park trees, a car park and a pond: 20 obstacles
in all. Roads, car park and pond are flat (nothing to avoid) and appear on the live map; the
drones treat each hill as a cylinder of its height and fly over it at cruise altitude.
Then the normal mission runs. To change the town or the city, edit
`OBSTACLES` (town), `CITY_EXTRA` / `CITY_GROUND` (city) in `sim/worlds/make_town.py` and run `.venv/bin/python sim/worlds/make_town.py`
(keep obstacles below 22 m so the leader's 25 m survey stays clear).

To collect them after a run (or open the two JSON files):
```bash
grep -E "SEARCH COMPLETE|   target #" sim/logs/leader.log
grep -E "assign target|acknowledged|inspected by|LOST|taken back|progress|SAFETY" sim/logs/leader.log
grep -E "accepted|REFUSED|re-aim|RADIO|LOST LINK|LANDED|route around|skipped|GIVE WAY|FAILURE|BATTERY" sim/logs/follower_*.log
```

### YOLO training images (item 9): the leader's camera, labelled automatically

Targets in this world are **parked vehicles** (hatchback, blue hatchback, pickup — Gazebo Fuel
models by Nate Koenig/Open Robotics, see `sim/models/VEHICLE_MODELS_CREDITS.md` — plus sedan,
SUV and van in random colours). **Fake targets** that are NOT targets: shipping container,
dumpster, car-shaped tarp, flatbed trailer. Every seed gives a new random layout (positions,
headings, colours, sun direction) in the city (roads, hills, buildings, trees).
For training, 60% of the fake targets are painted in car colours (mostly white, silver, black,
grey; `CAR_COLOURED_DECOYS=0.6`), so the detector cannot tell them apart by colour and has to
learn their shape (missions use the normal colours).
```bash
sim/scripts/collect_images.sh                                   # 3 layouts, ~4-5 min each
SEEDS="1 2 3 4 5 6" ALTITUDES="25 30 35" sim/scripts/collect_images.sh   # more data
```
Only the leader flies. It records from the moment it leaves the ground (climb, whole search,
return, descent), one image every 0.5 s (`SAVE_EVERY`):
`saved_images/<date>_seed<S>_alt<A>/frames/*.jpg` + `frames.jsonl` (pose of each image).

**Follower-camera images (45 deg down, close up)**: the followers see vehicles from the side,
6 m away, which the leader's straight-down images never show. This flies follower 1 around
every vehicle and fake target (circles at 13 m and 8 m, like an inspection), ~13 min per layout:
```bash
VIEW=oblique SEEDS="6 7" sim/scripts/collect_images.sh   # saved_images/<date>_seed<S>_oblique/
```

**Labels (no hand labelling, no ML model):** Gazebo knows the exact 3-D box of every vehicle
and fake target, and the camera bridge attaches Gazebo's *true* drone pose to every image.
`tools/auto_label.py` projects each box into each image with the camera model; objects under
a tree or behind a building are left out. Result, in YOLO format (class 0 = vehicle,
1 = decoy): `datasets/vehicles/` (`images/`, `labels/`, `data.yaml`, `stats.json`) and
**`datasets/vehicles/previews/`: images with the boxes drawn — look at a few.**
Re-label any time (e.g. after more flights): `.venv/bin/python -m tools.auto_label`

**Train the vehicle detector** (YOLO11n, Ultralytics, open source AGPL-3.0; starts from the
COCO-pretrained `models/yolo11n.pt`, 10 epochs, ~25 min on the Mac's GPU for the leader images
alone, about twice that with the follower images too):
```bash
.venv/bin/python -m tools.train_yolo
.venv/bin/python -m tools.train_yolo --weights models/vehicles_yolo11n_v1.pt   # continue from a trained model
```
Result: `models/vehicles_yolo11n.pt` (+ `.json` with precision/recall/mAP) and the training
graphs in `runs/detect/vehicles/` (`results.png`, `confusion_matrix.png`, `PR_curve.png`).
Ultralytics' settings stay in `.ultralytics/` inside the project; nothing is downloaded.

**Mission with vehicles as targets** (the leader finds them with the trained model; followers
check their inspection photos with it too):
* the leader detects vehicles AND fake targets, and a tracked object becomes a target only if
  at least 60% of its detections say "vehicle" (`--target-labels vehicle --vote-frac 0.6`): a
  container called a vehicle in a few frames is outvoted by the others;
* a follower counts a vehicle in a photo only near the spot where the target must appear
  (computed from its height and distance; drawn as a yellow cross), within 30% of half the image
  width (`--target-max-off 0.3`): another car in the background does not count.
```bash
TARGETS=vehicles N_FOLLOWERS=2 sim/scripts/run_mission.sh
```
`SEED=N` picks another random layout (default 100: a layout never used for training),
`VEHICLES=5 DECOYS=5` how many, `MODEL=...` other weights.

### Manual: 3 terminal tabs (to run each part yourself)
Use **3 terminal tabs**. Always use the project's Python (`.venv/bin/python ...`), never
PX4's — both prompts show `(.venv)`, and PX4's has the wrong `mavsdk` version. In tabs 2–3 first run:
```bash
cd "/Users/vrinda/Desktop/Major Project "
source .venv/bin/activate
```

### Tab 1 — Simulator (Gazebo + leader + follower + camera bridge)
```bash
cd "/Users/vrinda/Desktop/Major Project "
sim/scripts/launch_dual_sitl.sh                 # with Gazebo GUI
# or lighter:
HEADLESS=1 sim/scripts/launch_dual_sitl.sh
# more followers:
N_FOLLOWERS=2 sim/scripts/launch_dual_sitl.sh
```
Wait for `All up.` Leave it running; `Ctrl-C` here stops everything.
The `Ogre2RenderEngine ... Unable to load Ogre Plugin` and `MotorFailurePlugin` errors in
`sim/logs/gz_server.log` are harmless — the camera renders fine.
After `All up.`, PX4 can take **1–3 minutes** to get its first GPS/EKF fix; the scripts
below simply wait for it.
The launcher sets `NAV_DLL_ACT=0` on the simulated drones (sim only) so they keep
hovering when a helper script disconnects instead of flying home.

| Drone      | PX4 instance | MAVSDK address           | Model                   | Spawn (E,N) |
|------------|--------------|--------------------------|-------------------------|-------------|
| Leader     | 0            | `udpin://0.0.0.0:14540`  | `x500_mono_cam_down`    | (0, 0)      |
| Follower 1 | 1            | `udpin://0.0.0.0:14541`  | `x500_inspect_cam`      | (0, 3)      |
| Follower 2 | 2            | `udpin://0.0.0.0:14542`  | `x500_inspect_cam`      | (0, 6)      |
| Camera     | —            | `tcp://127.0.0.1:5601`   | leader's down camera    | —           |
| Camera     | —            | `tcp://127.0.0.1:5602`, `5603` | follower 1, 2 inspection cameras | — |

The followers are this project's model `sim/models/x500_inspect_cam`: PX4's x500 plus a camera
looking forward and 45° down (640×480, 10 Hz). The launcher spawns it and PX4 attaches to it, so
nothing in PX4 is changed. `FOLLOWER_CAMERA=0` uses plain `x500` followers without cameras.

### Tab 2 — Followers (start before the leader; one program per drone)
```bash
python -m follower.follower_nav --follower 14541 --id 0 --takeoff --camera tcp:5602
# second follower, in another tab:
python -m follower.follower_nav --follower 14542 --id 1 --takeoff --camera tcp:5603
```
`--camera` makes the follower photograph each target (photos in `sim/logs/inspections/`);
leave it out for no photos.
Each follower climbs to its own altitude layer (15 m, 20 m, …), sends heartbeats to the
leader (UDP 14610) and waits for assignments. If it hears nothing from the leader for 20 s
after first contact (`--link-timeout`), it flies home and lands by itself.

### Tab 3 — Leader: autonomous search + vision + target broadcast
```bash
python -m leader.leader_vision_nav --detector color --search --altitude 25 --show \
    --mission --mission-json sim/logs/mission_summary.json --truth-file sim/worlds/targets.json
```
Takes off, flies the survey over `--search-area` (default `-40,-60,80,50` m East/North of
home), detects and georeferences every target it finds and (`--mission`) assigns each one
to a follower; it exits after every follower has landed.
Older alternative (no search): `python sim/scripts/fly_leader_to_pad.py --altitude 25`, wait
for it to exit, then run the command above **without** `--search`.

Defaults: `--source tcp:5601` (camera bridge), `--mount-pitch 90` (down camera),
`--dest 127.0.0.1:14600` (followers). Expected log lines:
```
NEW target #1 red_target lat=47.39806.. lon=8.54656.. n=5 err=0.8 m (target_red)
map: #1 red_target n=101 err=0.21 m (target_red); #2 red_target n=140 err=0.19 m (target_far)
```
Tab 2 then shows the follower accepting each target, flying to it and inspecting it.
`--latency-s 0.38` (default) pairs each frame with the drone pose from when it was taken;
without it, estimates made while flying shift ~1.5 m along the flight direction.

`--detector yolo --model <weights.pt>` switches to YOLO. Stock COCO weights won't
recognise the red pad — train/fine-tune on frames saved from this camera.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Missing .../px4-gz-env.sh` | Part A: run `./Tools/setup/macos.sh --sim-tools` |
| `Missing .../bin/px4` | Part A: build once with `make px4_sitl gz_x500` |
| `Something from a previous run is still running` / `A Gazebo or PX4 SITL process is already running` | `sim/scripts/stop_all.sh` (stops every sim program from this project; `--list` only shows them) |
| Gazebo GUI doesn't appear | Use `HEADLESS=1`; logs in `sim/logs/gz_gui.log` |
| Leader: `camera bridge ... reconnecting` | See `sim/logs/camera_bridge.log`; check `gz topic -l \| grep image` |
| MAVSDK never connects | Port = 14540 + instance; nothing else may use it (e.g. QGroundControl is fine, a 2nd script is not) |
| `Too many open files` | New terminal so `~/.zshenv` (`ulimit -n 4096`) applies |
| Large georef error | Error along the flight direction -> tune `--latency-s`; otherwise check `--hfov`/`--mount-pitch` |
| Leader flies off / "magnetometer is in legacy mode" | World must set `use_units_gauss=false`, `use_earth_frame_ned=false` on the Magnetometer plugin (already in `inspection_world.sdf`) |
| Drone flies home after a script exits | `NAV_DLL_ACT` not 0 — launcher sets it; check the `NAV_DLL_ACT=0` line in its output |
| Logs | `sim/logs/px4_instance_N.log`, `gz_server.log`, `camera_bridge.log` |
