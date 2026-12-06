# Ground Targets at Known Coordinates

`sim/worlds/inspection_world.sdf` places flat, high-contrast pads whose GPS
positions are known exactly, so georeferencing error can be measured.

| Model        | World ENU (x=E, y=N) | Latitude      | Longitude    | Look                 |
|--------------|----------------------|---------------|--------------|----------------------|
| `target_red` | (30, 10)             | 47.39806099   | 8.54656232   | 4 m red, white centre|
| `decoy_blue` | (-20, 25)            | 47.39819589   | 8.54589802   | 3 m blue distractor  |
| `target_far` | (60, -40)            | 47.39761133   | 8.54696089   | 4 m red, long range  |

World origin = PX4's default home (lat 47.397971057728974, lon 8.546163739800146).
The same numbers live in `sim/worlds/targets.json`.

## How the coordinates are tied together

1. The SDF `<spherical_coordinates>` block maps Gazebo ENU metres to GPS.
2. PX4 SITL's home position defaults to the same lat/lon (Gazebo's NavSat sensor
   feeds the simulated GPS), so MAVSDK telemetry and the SDF share one origin.
3. `common.geo.enu_to_gps(origin_lat, origin_lon, east_m, north_m)` converts any
   world pose to GPS (that is how the table above was computed).

> A drone spawned at world (0, 0) starts at ≈ the origin. A drone spawned with
> `PX4_GZ_MODEL_POSE="0,3"` starts 3 m north, but PX4 still reports GPS
> consistent with the world origin — telemetry stays comparable to the table.

## Adding your own target

Copy a `<model>` block in the SDF and change `name` and `<pose>x y 0.01 0 0 yaw</pose>`.
Then compute its GPS:

```bash
python - <<'EOF'
from common.geo import enu_to_gps
print(enu_to_gps(47.397971057728974, 8.546163739800146, east_m=30, north_m=10))
EOF
```

Keep pads **flat and thin** (≤ 2 cm): the georeferencing assumes flat ground at the
takeoff altitude. Use solid saturated colours — the `color` detector in the
leader looks for red; for YOLO, train/fine-tune on screenshots of the pad (stock
COCO weights will not know it).

## Accuracy test procedure

1. Launch dual SITL (`sim/scripts/launch_dual_sitl.sh`).
2. Fly the leader to a viewing point (script arms, takes off, flies there, exits;
   the drone keeps hovering):
   ```bash
   python sim/scripts/fly_leader_to_pad.py --altitude 20            # forward camera
   python sim/scripts/fly_leader_to_pad.py --camera nadir           # straight above the pad
   ```
   For the forward camera it stands off `altitude / tan(25°)` ≈ 43 m south of the
   pad, facing it (tune with `--depression-deg`, `--from-bearing`).
   It must exit before step 3: both programs bind UDP 14540.
3. Run the leader **without** `--takeoff`, with
   `--truth-lat 47.39806099 --truth-lon 8.54656232` (add `--mount-pitch 90` for nadir).
   It logs `err=X.XX m` for every packet.
4. Repeat at different altitudes (10/20/40 m), headings, and pitch/roll to see
   what degrades. Typical sources of error:
   - wrong `--hfov` / image size (check the model SDF in PX4: `x500_mono_cam`),
   - camera not exactly nadir (`--mount-pitch`),
   - latency between frame capture and telemetry sample (fly slowly when testing),
   - altitude: `relative_altitude_m` is height above takeoff point, not terrain.

## Camera facts to verify

**Verified against PX4 main:** `mono_cam` is 1280×960, HFOV 1.74 rad (99.7°).
The launcher uses `x500_mono_cam_down` (camera pitched 90° down, image-top = nose),
so the leader defaults to `--mount-pitch 90`. To re-check after a PX4 update:

```bash
grep -n -A6 "<camera" ~/PX4-Autopilot/Tools/simulation/gz/models/mono_cam/model.sdf
```

`x500_mono_cam` looks **forward**, not down, so the drone must be able to see the
pad ahead and below the horizon (the pad must be within the lower half of the
frame). For nadir imaging, switch to a gimbal/down-facing variant (`x500_gimbal`)
or edit the model's camera `<pose>` pitch to 1.5708, then run the leader with
`--mount-pitch 90`. Always set `--mount-pitch` to the real tilt below the horizon.
