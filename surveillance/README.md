# Surveillance modes: PADS · moving vehicles · people + crowd + drone recommendation

A separate page and pipeline (port **8095**) with a **detection-mode dropdown**:

| Mode | What it does | Model |
|---|---|---|
| **PADS** (existing) | Nothing new: the running mission keeps its own detector (red pads: colour detector; `TARGETS=vehicles`: the trained vehicle YOLO). The page shows the mission's targets from the ground station. | unchanged |
| **Moving vehicles** | Detects vehicles, tracks them on the ground, measures their speed, and marks each one **MOVING** or **stopped**. | simulator: `models/vehicles_yolo11n.pt` (existing, read only); video/photos: `models/yolo11n.pt` (car, bus, truck, motorcycle) |
| **People** | Detects and tracks people, counts **unique** people, computes density and the crowd level, **recommends a number of drones**, and shows **popups** when the level changes. | simulator: `models/people_yolo11n.pt` (new, trained on the crowd world); video/photos: `models/yolo11n.pt` (person) |

Switching modes (or the camera, or the confidence) takes effect on the next frame, with no restart.
The mission, the ground station (8080), the follower dashboard (8090), the models and the datasets
are not changed.

## Run it

```bash
sim/scripts/run_surveillance.sh                    # crowd world + drones + page (opens http://127.0.0.1:8095/)
SEED=3 MODE=moving_vehicles sim/scripts/run_surveillance.sh
CROWDS=90,30,8 MOVERS=6 sim/scripts/run_surveillance.sh
```

What the script does:
1. Builds a crowd layout (`sim/worlds/make_crowd.py`): groups of people, parked vehicles and driving vehicles.
2. Starts Gazebo with the leader and 2 followers. The vehicles start driving (`sim/scripts/move_objects.py`).
3. Starts the page.
4. The followers take off.
5. The leader flies its survey with the ground station on, then everyone lands.

The page alone, on other sources:

```bash
.venv/bin/python -m surveillance --open                              # simulator cameras (leader by default)
.venv/bin/python -m surveillance --video street.mp4 --source video0 --mode people
.venv/bin/python -m surveillance --photos my_photos/ --source photos0 --mode moving_vehicles
```

During `run_mission.sh` the page can also run next to the mission, read only: it picks the
leader or a follower camera.

## The pipeline

```
mode (dropdown) → model manager → frame (camera / video / photos) → YOLO → ground position
     → tracking → counting → crowd level / moving state → drone recommendation → popups → page
```

| File | Part |
|---|---|
| `config/surveillance.json` | **every setting**: models, classes, confidence, tracking, speed thresholds, crowd levels, drone rules |
| `modes.py` | detection manager: the active mode and what is done with each frame |
| `model_manager.py` | picks the weights per mode and source, loads each file once (falls back with a warning when a file is missing) |
| `sources.py` | simulator cameras (existing camera bridges, one more viewer), video files, photo folders |
| `geometry.py` | pixel → ground (m East/North) from the drone's **true pose** sent with every simulator frame |
| `tracking.py` | ground tracker: identity, speed, moving/stopped with hysteresis |
| `crowd.py` | unique people, density, crowd level with hysteresis |
| `deployment.py` | drone recommendation |
| `notifications.py` | popups: only on a change, never repeated, Dismiss |
| `pipeline.py`, `server.py`, `static/index.html` | thread, HTTP API, page |

**Ground positions.** Simulator frames carry Gazebo's exact drone pose (the camera bridges already
send it). Each box centre is turned into a ray and intersected with the ground at the object's
height. This is the inverse of the projection the project's auto-labeller uses, and the tests check
the round trip. Because the positions are on the ground, the drone's own motion is already removed:
a parked car stays still while the drone flies over it.

For video or photos there is no pose. Positions are then pixels × `metres_per_pixel`, which assumes
a fixed camera, and the page says so.

**Moving vehicles.**
- Speed is the distance a track moved over the last second, divided by the time.
- A vehicle becomes MOVING above 1.0 m/s (2 updates in a row) and stopped again only below 0.5 m/s.
- New tracks show "measuring" until they have a speed.
- In the crowd world the page compares each track with the simulator's true speeds
  (`sim/logs/movers_truth.json`) and shows ✓ / ✗.

**Unique people.**
- A person counts after being tracked for 3 frames.
- A new track at the place of a person seen recently (within 1 m, within 300 s, and not seen in this
  frame) is the same person. So the next survey lane over the same crowd does not double the count.
- Limit: someone who walks away while out of view and comes back is counted again.

**Crowd numbers.**
- *people* = unique people seen in the last 60 s.
- *density* = people in view / ground area in view × 100 (per 100 m²).
- *crowd area* = convex hull of the people + 5 m all round.

## Crowd levels and drone recommendation

| Level | Enter at | Leave below | Min. drones |
|---|---|---|---|
| low | – | – | 1 |
| medium | 30 people **or** 1.0 / 100 m² | 25 people and 0.8 / 100 m² | 2 |
| high | 80 people **or** 3.0 / 100 m² | 70 people and 2.5 / 100 m² | 4 |

```
recommended = max(level minimum, ceil(people / 25), ceil(crowd area / 1500 m²)), at most the fleet size
additional  = recommended − drones flying now
```

- A new level or recommendation counts only after it has held for **10 s** (`dwell_s`), so small
  changes in the count don't cause a redeployment.
- A popup is made only when the (level, recommendation) pair changes.
- The fleet size and "deployed" (followers flying) come from the live ground station. Without it,
  deployed is shown as **unknown**.
- **This is a recommendation in simulation: no command is sent to any drone.** The simulation's
  number of followers is fixed when it starts. Launching more drones mid-run would be a new feature
  of the mission code, which is not changed here.

### Changing the thresholds

Edit `surveillance/config/surveillance.json` and restart the page:
- `crowd.levels[].people.enter / leave` and `density_per_100m2.enter / leave` set the levels.
  Add a level by adding an entry, and give it `deployment.min_drones_by_level` and
  `notifications.actions` entries too.
- `crowd.window_s` and `crowd.dwell_s` set the counting window and how long a change must hold.
- `deployment.people_per_drone`, `coverage_m2_per_drone`, `crowd_margin_m` and `dwell_s` set the
  drone rule.
- `modes.*.conf` sets the starting confidence. It can also be changed live with the slider.

### Adding a detection category

1. Make sure a model knows the class. The pretrained `models/yolo11n.pt` has the 80 COCO classes,
   such as bicycle, bus or boat. For simulator images, a class needs its own training data, like the
   people model.
2. Add the model under `models` in the config if it is a new file.
3. Add a mode under `modes` with an existing `kind`:
   - `moving`: tracked, with speed;
   - `people`: unique count + crowd.

   Give it its `model` (per source kind `sim` / `video`) and its `classes` per model. For example, a
   "Moving trucks" mode is `kind: moving`, model `coco`, classes `["truck"]`.
4. Restart the page. The dropdown is built from the config.

A new *kind* of processing is a new method next to `_moving` / `_people` in `modes.py`.

## The people model (simulator)

The pretrained COCO model recognises real people, not the simulator's figures seen from 25–30 m
straight above, where a person is about 13 pixels. So a separate model is trained, with the
project's existing tools and without touching the vehicle data:

```bash
sim/scripts/collect_people.sh             # crowd layouts, leader survey, labels -> datasets/people/
.venv/bin/python -m tools.train_people        # own run folder runs/detect/people/, 1280 px
```

The labels come from the simulator's ground truth: every person's 3-D box is projected with the
drone's true pose by `tools/auto_label.py`, which is reused unchanged. Images go to
`saved_people/`, the dataset to `datasets/people/`, and the weights to `models/people_yolo11n.pt`.
Until the file exists, people mode on simulator cameras falls back to the COCO model and says so.

## Packages

None new: OpenCV and Ultralytics are already installed. Tracking is our own (the project's
`SimpleTracker` idea, on ground positions), so Ultralytics' ByteTrack and its `lap` package are not
needed.

## Tests

```bash
.venv/bin/python -m tests.test_surveillance    # geometry, tracking, unique count, levels, drones, popups, mode switching
```
