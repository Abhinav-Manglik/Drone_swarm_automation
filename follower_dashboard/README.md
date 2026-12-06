# Follower YOLO detection dashboard

A separate page that shows what the **follower drones' cameras** see and what the project's
trained YOLO model detects in it. It runs as its own process on port **8090**. It only reads,
so the mission, the ground station (port 8080) and every other part of the project work exactly
as before, with or without it.

**One command starts everything.** `run_mission.sh` starts this dashboard together with the
ground station (tracking map), and opens both pages when it opens the map:

```bash
TARGETS=vehicles N_FOLLOWERS=2 sim/scripts/run_mission.sh
#   ground station (tracking map)  http://127.0.0.1:8080/
#   follower YOLO dashboard        http://127.0.0.1:8090/
```

- `YOLO_DASH=0` does not start it; `YOLO_DASH_PORT=N` uses another port.
- If a dashboard is already running on that port, the mission uses that one.
- It stops with the mission. Its log is `sim/logs/follower_dashboard.log`.

To look at the last mission afterwards (its photos in `sim/logs/inspections/`), start it on its own:

```bash
.venv/bin/python -m follower_dashboard --open
```

## Two parts (tabs)

### 1 · How the follower finds the target

The 4 steps, live during a mission (from the ground station). With no mission running, it
shows the last mission (from `sim/logs/mission_summary.json` and `search_summary.json`).

| Step | What happens | Shown |
|---|---|---|
| 1 Leader finds it | Survey at 25–35 m with the camera straight down. YOLO boxes are converted to GPS. A target needs ≥ 5 sightings, ≥ 60% of them "vehicle". | targets found, search finished, false targets (no real vehicle within 3 m) |
| 2 Leader sends it | The GPS position goes by radio (UDP) to a free follower (optimal assignment: shortest total flight), resent until confirmed. | sent / waiting / re-assigned |
| 3 Follower flies there | It flies in its own height layer around obstacles, then descends to 8 m (F0) or 13 m (F1). | each follower: state, target, distance |
| 4 Follower checks it | It circles 6 m around the target and takes 8 photos at 45°. YOLO must find a vehicle at the aim point. | inspected, the follower's own photo check, this dashboard's YOLO check |

Below the steps:
- **Every target, step by step**: one row per target, with its **GPS position** (lat, lon, 7 decimals,
  about 1 cm). "photos ›" opens that target's photos in part 2. Click a row to show its calculation.
- **How the target was found: the calculation**: the numbers for the chosen target, in 4 boxes:
  1. **Leader: pixel → GPS.** The camera model (focal length in pixels, ground size of one pixel and
     image footprint at the survey height), the formulas from the box centre to the ground point and
     its GPS, the averaged GPS of all sightings and, when the simulator's ground truth is known,
     the real vehicle's GPS and the error in metres.
  2. **Leader → follower: the target message.** The fields of the UDP target packet. The
     coordinator gives the target to a follower with an optimal assignment (smallest total flight
     distance), and the follower must acknowledge it.
  3. **Follower: distance and direction.** From the follower's position (current position, else its
     home): Δlat/Δlon, north/east metres, the haversine terms, the distance and the bearing.
  4. **Inspection.** The 8 circle points (GPS and camera heading), and the aim point: where the
     target must appear in the photo, from the inspection height, the 6 m radius and the 45° camera.
- **Followers now**: each follower's state, height and distance to its target, and whether it is circling the target.

The calculation uses the project's own functions (`common/geo.py`, `follower_nav.orbit_waypoints`,
`inspection_camera.expected_pixel`), in `follower_dashboard/geometry.py`. The GPS of a target comes
from its east/north metres and the mission origin (ground station, else the world's targets file).

### 2 · YOLO detection

| Panel | Content |
|---|---|
| Captured image + detections | The newest image (or one you click), with every detected object boxed and labelled with its class and confidence. The yellow cross is the aim point, where the follower points its camera at the target. A line under the image says whether the target was identified. |
| Objects detected in this image | One row per object: role, class, confidence, box in pixels, size, and distance from the aim point. Click a row to highlight that object. |
| Live follower cameras | The latest frame of every follower camera, refreshed about every second, plus the follower's state and height and whether its target is in view. |
| Categories the model can detect | The class labels **read from the model file** (`model.names`), which classes are targets, and how often each class was seen so far. |
| All images | A history strip, newest first. Filter it by source (live camera or inspection photos), follower or target. |

Box colours:
- **green**: TARGET, the target-class object at the aim point;
- **cyan**: another object of a target class, such as another parked vehicle;
- **orange**: any other object, such as a fake target (decoy).

## Where the images come from

These are the followers' existing camera system, unchanged:
- **Live frames**: each follower's camera bridge (`tcp://127.0.0.1:5602` for F0, `5603` for F1, ...).
  The dashboard connects as an extra viewer, because the bridge serves every client separately.
  It analyses one raw frame per follower every `--every-s` seconds (default 1).
- **Inspection photos**: `sim/logs/inspections/target<ID>_F<i>_<k>.jpg`, picked up as soon as the
  follower writes them.
  - These photos already carry the follower's own drawing: its box, the cross and the caption strip.
  - The caption strip is blanked before detection, so its text can't be mistaken for an object.

## Which object is the target

The target is identified with the same rule the follower uses for its photo check
(`follower/inspection_camera.py`): a box of a target class (`--target-labels`, default `vehicle`)
whose centre lies within 30% of half the image width of the aim point (`--max-off`), or which
covers the aim point.

The aim point is computed with the follower's own formula (`expected_pixel`), from its height and
its distance to the target:
- **Live frames**: from the live ground station (`http://127.0.0.1:8080/api/state`). It tells which
  target each follower is inspecting, its height and its position. The aim point is used only while
  the follower is on its inspection circle; elsewhere all objects are shown and none is marked as
  the target.
- **Photos**: from the inspection geometry, height `--inspect-alt + i * --alt-sep` and
  `--orbit-radius` from the target. The defaults match `follower_nav`.

## Model

`models/vehicles_yolo11n.pt`, the project's trained YOLO11n (classes `vehicle` and `decoy`).
The dashboard does not train or change it. `--model` selects other existing weights, for example
`models/vehicles_yolo11n_v1.pt`; the category list follows whatever classes that file contains.

## Options

```
--model PATH          weights (default models/vehicles_yolo11n.pt)
--conf 0.25           smallest confidence shown
--target-labels ...   classes that count as targets (default: vehicle)
--followers 2         live cameras F0..F(n-1), ports --camera-base + i (5602)
--no-live             inspection photos only
--every-s 1.0         one live frame per follower this often
--photo-dir DIR       inspection photo folder (default sim/logs/inspections)
--gs-url URL          live ground station ('' = do not use)
--leader-alt 25       survey height, for the leader camera numbers
--inspect-alt 8 --alt-sep 5 --orbit-radius 6 --views 8   inspection geometry (as follower_nav)
--truth-file FILE     simulator ground truth, for the error in metres
--port 8090  --open
```

Test (no simulator needed): `.venv/bin/python -m tests.test_follower_dashboard`
