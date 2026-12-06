#!/usr/bin/env python3
"""Drive the vehicles of the crowd world along their roads (moving targets for the surveillance modes).

Reads sim/worlds/<world>_movers.json (written by sim/worlds/make_crowd.py) and moves every
vehicle back and forth between its start and end point at its own speed, by setting the
models' poses through Gazebo's /world/<world>/set_pose_vector service, 20 times a second.
Needs Gazebo's Python bindings: run it with the PX4 pixi Python, like the camera bridge:

    source ~/PX4-Autopilot/.venv/bin/px4-gz-env.sh
    GZ_IP=127.0.0.1 "$CONDA_PREFIX/bin/python" sim/scripts/move_objects.py --world inspection_crowd

(sim/scripts/run_surveillance.sh starts it for you.)
The true position and speed of every vehicle (moving and parked) is written once a second to
sim/logs/movers_truth.json, so the moving-vehicle detection can be checked against it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def position(m: dict, t: float):
    """(east, north, yaw rad, speed m/s) of a mover at time t: back and forth along its road."""
    (x1, y1), (x2, y2) = m["start"], m["end"]
    length = math.hypot(x2 - x1, y2 - y1)
    d = (m.get("phase", 0.0) * 2 * length + m["speed_mps"] * t) % (2 * length)
    fwd = d < length
    s = d if fwd else 2 * length - d
    e, n = x1 + (x2 - x1) * s / length, y1 + (y2 - y1) * s / length
    yaw = math.atan2(y2 - y1, x2 - x1) + (0.0 if fwd else math.pi)
    return e, n, yaw, m["speed_mps"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", default="inspection_crowd")
    p.add_argument("--movers", default="", help="movers file (default sim/worlds/<world>_movers.json)")
    p.add_argument("--rate", type=float, default=20.0, help="pose updates per second")
    p.add_argument("--truth", default=os.path.join(REPO, "sim", "logs", "movers_truth.json"))
    a = p.parse_args()

    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.transport13 import Node

    path = a.movers or os.path.join(REPO, "sim", "worlds", f"{a.world}_movers.json")
    cfg = json.load(open(path))
    movers = cfg["movers"]
    if not movers:
        print("no driving vehicles in", path)
        return
    node = Node()
    service = f"/world/{a.world}/set_pose_vector"
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    t0, last_truth, fails = time.time(), 0.0, 0
    print(f"driving {len(movers)} vehicles in {a.world}: " +
          ", ".join(f"{m['name']} {m['speed_mps']} m/s" for m in movers), flush=True)
    while not stop["now"]:
        t = time.time() - t0
        req = Pose_V()
        states = []
        for m in movers:
            e, n, yaw, v = position(m, t)
            ps = req.pose.add()
            ps.name = m["name"]
            ps.position.x, ps.position.y, ps.position.z = e, n, 0.0
            ps.orientation.w, ps.orientation.z = math.cos(yaw / 2), math.sin(yaw / 2)
            states.append({"name": m["name"], "e": round(e, 2), "n": round(n, 2), "speed_mps": v,
                           "heading_deg": round(math.degrees(yaw) % 360, 1), "moving": True})
        ok, rep = node.request(service, req, Pose_V, Boolean, 1000)
        if not (ok and rep.data):
            fails += 1
            if fails in (1, 20) or fails % 200 == 0:
                print(f"set_pose_vector failed ({fails}x): is Gazebo running world '{a.world}'?", flush=True)
        else:
            fails = 0
        if t - last_truth >= 1.0:
            last_truth = t
            states += [{"name": o["name"], "e": o["e"], "n": o["n"], "speed_mps": 0.0, "moving": False}
                       for o in cfg.get("parked", [])]
            tmp = a.truth + ".tmp"
            os.makedirs(os.path.dirname(a.truth), exist_ok=True)
            with open(tmp, "w") as f:
                json.dump({"t": round(t, 2), "wall": time.time(), "vehicles": states}, f)
            os.replace(tmp, a.truth)
        time.sleep(max(0.0, 1.0 / a.rate - (time.time() - t0 - t)))
    print("stopped", flush=True)


if __name__ == "__main__":
    main()
