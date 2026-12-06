# Mission launcher: choose the targets from a dropdown

```bash
.venv/bin/python -m launcher --open          # http://127.0.0.1:8070/
```

The page has a **Targets** dropdown, a few settings and **Start / Restart / Stop** buttons:

| Dropdown entry | Runs | Detector |
|---|---|---|
| Red landing pads | `run_mission.sh` (TARGETS=pads) | colour detector |
| Red landing pads, 4 pads | `run_mission.sh` (WORLD=inspection_multi) | colour detector |
| Red landing pads in a town | `run_mission.sh` (WORLD=inspection_town) | colour detector, obstacle avoidance |
| Red landing pads in a city | `run_mission.sh` (WORLD=inspection_city) | colour detector, obstacle avoidance |
| Parked vehicles | `run_mission.sh` (TARGETS=vehicles) | YOLO `models/vehicles_yolo11n.pt` |
| Crowd surveillance | `run_surveillance.sh` | People / Moving vehicles on page 8095 |

Settings:
- **follower drones:** 1–3;
- **radio packet loss:** none / 10 / 20 / 30 %;
- **layout seed:** vehicles and crowd only;
- **Gazebo 3-D window:** on or off.

While a run is going, the page shows:
- its phase (starting, searching, inspecting, finished);
- the elapsed time;
- the latest lines of the script output (also saved in `sim/logs/launcher/run.log`);
- links to the pages that are up:
  - ground station 8080;
  - follower YOLO dashboard 8090;
  - surveillance 8095.

**Changing the targets.** Each target type is its own simulated world, which Gazebo loads at start-up,
so the choice applies to a whole run. To switch during a run, pick the new entry and press **Restart
with this choice**. The page stops the current run (Ctrl-C to the script, then `stop_all.sh`) and
starts the new one.

Only one run at a time. The page refuses to start while processes from another run are still alive
(press Stop first). It only listens on 127.0.0.1 and only runs the entries in its dropdown. The
mission scripts, dashboards and models are used as they are (not changed).

Tests: `.venv/bin/python -m tests.test_launcher` (uses stand-in scripts, starts no simulator).
