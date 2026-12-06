# Multi-Drone Leader/Follower Target Inspection (software-only, macOS)

PX4 SITL + Gazebo (Harmonic) + MAVSDK-Python + Ultralytics YOLO / OpenCV.

```
common/geo.py          Haversine, bearing, pixel->GPS georeferencing, geofence helper
common/protocol.py     UDP JSON messages: TargetPacket/StatusPacket + two-way mission messages
                       (assign, ack, heartbeat, result, result_ack, cancel, end, leader)
common/survey.py       area-search planner (lawnmower lanes from the camera footprint)
common/safety.py       safety rules (geofence, range, altitude layers) used by leader AND followers
common/coordination.py target registry + optimal assignment + re-assignment (Coordinator)
common/obstacles.py    obstacle map + route planner (around buildings/trees, over low ones)
common/traffic.py      drone-drone conflict prediction (closest approach) + right of way
common/lossy.py        packet-loss simulator for the mission radio (failure tests)
ground_station/        live browser map (served by the leader, http://127.0.0.1:8080/) + replay
                       of recorded missions: python -m ground_station.replay
follower_dashboard/    follower YOLO dashboard (http://127.0.0.1:8090/, also started by run_mission.sh):
                       follower cameras + YOLO, how each target is found, target GPS + calculation
leader/                search flight + camera -> detect/track -> georeference -> target map;
                       mission.py: leader = MISSION COMMANDER (assigns, timeouts, re-assigns, end)
follower/              one program per drone: heartbeat, own safety check (accept/refuse),
                       fly + inspect, report result, lost-link failsafe; allocation.py;
                       inspection_camera.py: photo + red-target check at every circle point
sim/models/            x500_inspect_cam: follower drone with a camera tilted 45 deg down;
                       hatchback, hatchback_blue, pickup: vehicle targets (Gazebo Fuel, credits file)
sim/worlds/            inspection_world.sdf (2 red pads + decoy), inspection_multi.sdf (4 red pads),
                       inspection_town.sdf (same 4 pads + 3 buildings, 5 trees, a lamp post;
                       generated with the obstacle map by make_town.py),
                       inspection_city.sdf (the town + 4 roads with lane markings, 2 hills, 4 houses
                       with pitched roofs, 5 more trees, a car park and a pond; also make_town.py)
                       + ground-truth JSON for each
                       inspection_vehicles.sdf (make_vehicles.py --seed N: the city with parked
                       vehicles as targets + fake targets, random layout per seed; YOLO dataset)
sim/scripts/           run_mission.sh (whole mission, one command), launch_dual_sitl.sh, stop_all.sh,
                       collect_images.sh (leader / VIEW=oblique follower camera images for YOLO
                       training, auto-labelled)
tools/auto_label.py    YOLO labels from the simulator's ground truth -> datasets/vehicles/
tools/collect_oblique.py  follower-camera flight around every object (VIEW=oblique)
tools/train_yolo.py    trains YOLO11n on it -> models/vehicles_yolo11n.pt (TARGETS=vehicles missions)
common/yolo_util.py    loads the YOLO model (offline, settings in .ultralytics/) + frame-to-frame tracker
docs/                  TARGET_PLACEMENT.md (ground truth + accuracy test)
tests/                 offline tests (no simulator needed): python -m tests.test_offline
SETUP_MACOS.md         install + run checklist  <-- start here
```

Data flow: `Leader lawnmower search -> camera -> detector -> pixel_to_gps (+ MAVSDK pose at
frame time) -> target map (one ID per physical target) -> leader assigns each target to the
best idle follower (optimal assignment, least total distance) -> follower checks it with its
own safety rules, acks, flies, inspects, reports the result -> leader re-assigns if a follower
refuses, does not ack (4 s) or goes silent (5 s); followers land by themselves if the leader
is silent for 20 s (lost-link failsafe)`.

Two-way messages (UDP JSON, leader port 14610, follower i port 14620+i):

| Leader -> follower | Follower -> leader |
|---|---|
| `assign` (resent until `ack`; again with a better position) | `heartbeat` 1 Hz: position, state, current target, distance |
| `cancel`, `end` (go home and land), `leader` heartbeat 1 Hz | `ack`, `result` (resent until `result_ack`): inspected / not reached / refused |
| `traffic` 5 Hz: position + velocity of every drone | heartbeat 4 Hz also carries velocity, give-way and detour counts |

Collision avoidance (item 6):
* **Obstacles** (`common/obstacles.py`): each follower has the world's obstacle map. An obstacle
  blocks a flight altitude if its top + 3 m is above it; blocking obstacles are grown by 3 m and
  the follower flies the shortest path around them (visibility graph + Dijkstra), straight when
  the line is clear. Inspection views too close to a tree/pole are skipped; the leader assigns
  targets by route length and rejects a survey altitude below the tallest obstacle + 3 m.
* **Other drones** (`common/traffic.py`): the leader relays every drone's position and velocity.
  Each follower predicts the closest approach over the next 4 s; if it would come within
  2.5 m sideways and 2 m vertically of a drone with right of way (leader > F0 > F1 ...), it
  stops (or climbs 4 m), and after 8 s of waiting re-plans around that drone.
* **Metrics** in the summary: closest pair of drones, each drone's closest obstacle, collisions.

Failure tests (item 7), each injected for real in the simulation:
* **Packet loss** (`PACKET_LOSS=0.3`): leader and followers drop that fraction of all mission
  messages, each way. Assignments and results are repeated until confirmed; a follower's
  heartbeat (4 Hz, naming its current target) also counts as an acknowledgement, so lost acks
  never take a target away; an unconfirmed position update keeps the assignment.
* **Drone failure** (`FAIL_MODE=drone`): 8 s after accepting a target, the follower's motors
  stop in the air (PX4 kill: it falls) and its program ends. The leader notices the silence
  after 5 s and gives the target to another follower.
* **Low battery** (`FAIL_MODE=battery`): PX4's simulated battery starts draining. Every
  follower watches its battery: below 40% it refuses new targets, below 30% it aborts its
  target ("aborted: low battery"), flies home and lands; the leader re-assigns the target.
* **Radio failure** (`FAIL_MODE=radio`, item 5): the follower lands by itself (lost-link failsafe).
* The summary lists every failure and the recovery with times (`FAILURES / RECOVERY`), the
  lowest battery of each drone, and the radio statistics.

Ground station (item 8): while a mission runs, the leader serves a live map page at
http://127.0.0.1:8080/ (standard library only, local machine only; `run_mission.sh` opens it).
It shows every drone (heading, altitude, speed, battery, state, current target), its flown path,
the search area and survey lanes, the buildings/trees with their 3 m safety margin, each
detected target coloured by state (waiting / assigned / inspected / failed) with a line to the
drone working on it, the inspection photos (click a target's photos), the failures and recovery
timeline, the safety metrics (closest drones, closest obstacle, collisions), radio statistics and
the leader's log. Pan, zoom, follow one drone, toggle paths/margins/labels. Every mission is also
recorded (`sim/logs/mission_track.jsonl`, 2 frames/s); `python -m ground_station.replay --open`
plays it back with play/pause, speed and a time slider, without the simulator.

Measured in Gazebo (default 3-lane survey at 25 m, 4 m/s, ~130 s): both red pads found, blue
decoy ignored, georeferencing error 0.19-0.21 m while flying (camera latency compensated),
follower inspects both targets.

Full mission cycle (one command, ends by itself): leader search -> followers fly to each target,
descend and circle it (inspection) -> leader lands after its search -> when every target is
inspected, followers return home in their own altitude layers and land -> summary table +
`sim/logs/mission_summary.json`, `sim/logs/search_summary.json`.

| Run | Targets | Result |
|---|---|---|
| `sim/scripts/run_mission.sh` (1 follower) | 2/2 inspected | 273 s total, offsets 0.08-0.12 m, landed 0.8 m from home |
| `WORLD=inspection_multi N_FOLLOWERS=2 ...` | 4/4 inspected, 2 each | 280 s total, offsets 0.05-0.12 m, both landed |
| same, two-way messaging (item 5) | 4/4 inspected, 2 each, 0 re-assignments | 262 s total, offsets 0.12-0.14 m, both landed 0.7-0.8 m from home |
| same, follower cameras (photo at each of the 8 circle points) | 4/4 inspected, target seen in 8/8 photos each | 281 s total, offsets 0.12-0.16 m, 32 photos + 4 contact sheets in `sim/logs/inspections/` |
| same + `FAIL_FOLLOWER=2 FAIL_AT=assign` (F1 radio cut after accepting #2) | 4/4 inspected: #2 re-assigned to F0 5 s later | 347 s total, offsets 0.10-0.14 m; F1 landed by itself (lost-link failsafe) 0.8 m from home |
| `WORLD=inspection_town N_FOLLOWERS=2` (buildings, trees, lamp post) | 4/4 inspected, 2 each | 267 s total, offsets 0.09-0.17 m; 5 detours around buildings, 4 views skipped (lamp post, tree); closest obstacle 3.0 m, closest drones 5.8 m, 0 collisions |
| same + `CROSS_TEST=1` (F0 and F1 fly crossing paths in the same layer after takeoff) | 4/4 inspected | F1 predicted 1.7 m separation, gave way 1.4 s, F0 passed; closest drones 3.5 m, 0 collisions, 279 s total |
| `WORLD=inspection_multi N_FOLLOWERS=2 PACKET_LOSS=0.3` | 4/4 inspected, 0 re-assignments | 284 s total (281 s without loss); ~30% of 3282 leader / ~2350 follower datagrams dropped |
| same, `FAIL_FOLLOWER=2 FAIL_MODE=drone` (F1 motors off at 20 m, 8 s after accepting #2) | 4/4 inspected: #2 re-assigned to F0 | F1 lost after 5 s, #2 inspected by F0 137 s after the failure (F0 finished its own targets first); 367 s total |
| same, `FAIL_FOLLOWER=2 FAIL_MODE=battery` (F1 battery drains after accepting #2) | 4/4 inspected: #2 re-assigned to F0 | F1 aborted at 29%, flew home and landed; #2 inspected by F0 107 s later; 369 s total |
| `WORLD=inspection_town N_FOLLOWERS=2` with the live map (item 8) | 4/4 inspected, 2 each | 277 s total, offsets 0.10-0.14 m; page refreshed every 0.5 s for the whole run, recording 816 kB, replayed in the browser with the photos |
| `WORLD=inspection_city N_FOLLOWERS=2` (town + roads, 2 hills, 4 houses, 5 more trees, car park, pond: 20 obstacles) | 4/4 inspected, 2 each | 277.6 s total, offsets 0.09-0.14 m; 5 detours, 6 views skipped (trees, lamp post); closest obstacle 3.0 m, closest drones 5.8 m, 0 collisions |
| `TARGETS=vehicles N_FOLLOWERS=2` (seed 100, layout not in training; 5 vehicles + 5 fake targets; YOLO11n trained 10 epochs: val P 0.976 R 0.955 mAP50 0.976 mAP50-95 0.846) | 5/5 vehicles found (0.7-1.5 m) + 1 false target (grey container called a vehicle); 6/6 inspected | 394 s total, offsets 0.11-0.16 m, 0 collisions; follower photos: vehicle confirmed in 33/42, SUV close-up at 45 deg never recognised (0/6), the false target's photos 'confirmed' a different car in the background |
| same, after 3 fixes: leader class vote (`--target-labels vehicle`), follower checks only the expected spot, model retrained 10 more epochs with +3022 follower-camera images (VIEW=oblique, seeds 6-7; val P 0.950 R 0.941 mAP50 0.962 mAP50-95 0.826 on the harder mixed set) | 5/5 vehicles found (0.3-0.6 m, was 0.5-1.5 m), 6 decoy tracks rejected by the vote, but 2 false targets (grey container, white trailer: decoy colours never seen at 45 deg in training) | 384 s total, 7/7 inspected, offsets 0.08-0.16 m; SUV close-up now seen 7/7 (was 0/6), no background car counted; the 2 false targets were 'confirmed' 8/8 by the followers too (the model calls them vehicles) |
