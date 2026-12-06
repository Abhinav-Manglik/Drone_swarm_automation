#!/usr/bin/env python3
"""Offline tests of the surveillance modes (surveillance/), no simulator needed.

    .venv/bin/python -m tests.test_surveillance

The synthetic positions below exist only inside these tests (to check the logic with known
answers); the running pipeline only ever uses real YOLO detections.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import urllib.request

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
CFG = json.load(open(os.path.join(REPO, "surveillance", "config", "surveillance.json")))


def test_geometry_round_trip() -> None:
    """pixel -> ground is the exact inverse of the auto-labeller's ground -> pixel (nadir and 45 deg)."""
    from surveillance import geometry
    from tools.auto_label import project
    pose = {"x": 10.0, "y": -5.0, "z": 25.0, "qw": math.cos(0.3), "qx": 0.0, "qy": 0.0, "qz": math.sin(0.3)}
    for name in ("leader", "follower0"):
        src = CFG["sources"][name]
        cam = geometry.camera(src)
        centre, r = geometry.camera_pose(pose, src)
        g = (14.0, 3.0, 0.9) if name == "leader" else None
        if g is None:                                    # a point the tilted camera sees
            fwd = r[2]
            t = (0.9 - centre[2]) / fwd[2]
            g = tuple(centre + t * fwd + np.array([1.0, -2.0, 0.0]))
        px, _ = project(np.array([g]), centre, r, cam)
        back = geometry.pixel_to_ground(px[0, 0], px[0, 1], centre, r, cam, g[2])
        assert math.hypot(back[0] - g[0], back[1] - g[1]) < 1e-6, (name, g, back)
    # nadir footprint at 25 m: 1280 x 960, hfov 99.7 -> 59.3 x 44.5 m (as on the follower dashboard)
    src = CFG["sources"]["leader"]
    centre, r = geometry.camera_pose({"x": 0, "y": 0, "z": 24.9, "qw": 1, "qx": 0, "qy": 0, "qz": 0}, src)
    area = geometry.polygon_area(geometry.footprint(centre, r, geometry.camera(src)))
    assert abs(area - 59.3 * 44.5) < 30, area
    assert abs(geometry.hull_area_with_margin([(0, 0), (10, 0), (10, 10), (0, 10)], 0) - 100) < 1e-6
    print("geometry OK")


def test_tracking_moving_vs_stopped() -> None:
    """A car at 5 m/s becomes MOVING; a parked car with 0.25 m position noise stays stopped; ids stable."""
    from surveillance.tracking import GroundTracker
    m = CFG["modes"]["moving_vehicles"]
    trk = GroundTracker(m["tracking"]["gate_m"], m["tracking"]["min_hits"], m["tracking"]["max_missed_s"],
                        m["speed_window_s"], m["moving_above_mps"], m["stopped_below_mps"])
    rng = random.Random(1)
    ids = set()
    for k in range(20):                                   # 4 frames/s for 5 s
        t = k * 0.25
        dets = [{"xy": (5.0 * t + rng.gauss(0, 0.15), 0.0), "cls": "vehicle"},
                {"xy": (30 + rng.gauss(0, 0.25), 10 + rng.gauss(0, 0.25)), "cls": "vehicle"}]
        out = trk.update(t, dets)
        ids.add(tuple(out))
    assert len(ids) == 1, ids                             # the same two track ids all along
    a, b = (trk.tracks[i] for i in ids.pop())
    assert a.moving and abs(a.speed - 5.0) < 0.6, (a.moving, a.speed)
    assert not b.moving and b.speed < 0.6, (b.moving, b.speed)
    # the car stops: it becomes stopped again
    for k in range(20, 32):
        trk.update(k * 0.25, [{"xy": (25.0, 0.0), "cls": "vehicle"}])
    assert not a.moving
    print("tracking OK")


def test_unique_people() -> None:
    """Same person lost and found again = 1 person; two people side by side = 2."""
    from surveillance.crowd import UniqueCounter
    c = UniqueCounter(merge_m=1.0, reid_window_s=300)
    c.update(0.0, [(1, 0.0, 0.0), (2, 0.6, 0.0)])          # two people 0.6 m apart
    c.update(1.0, [(1, 0.05, 0.0), (2, 0.6, 0.05)])
    assert c.total() == 2
    c.update(30.0, [(7, 0.1, 0.1)])                        # new track id at person 1's place (came back)
    assert c.total() == 2 and c.track_to_uid[7] == c.track_to_uid[1]
    c.update(31.0, [(8, 20.0, 20.0)])                      # someone new
    assert c.total() == 3 and len(c.recent(31.0, 5.0)) == 2
    c.update(400.0, [(9, 20.0, 20.0)])                     # too long ago: counted as new
    assert c.total() == 4
    print("unique counting OK")


def test_crowd_levels_hysteresis() -> None:
    from surveillance.crowd import CrowdLevel
    lv = CrowdLevel(CFG["crowd"]["levels"], dwell_s=10)
    t = 0.0

    def run(people, seconds, density=0.0):
        nonlocal t
        out = None
        for _ in range(int(seconds)):
            out = lv.update(t, people, density)
            t += 1.0
        return out[0]
    assert run(8, 5) == "low"
    assert run(35, 5) == "low"                             # not yet: must hold 10 s
    assert run(35, 6) == "medium"
    for p in (31, 29, 31, 26, 28):                         # small changes: stays medium (leave 25)
        assert run(p, 3) == "medium"
    assert run(100, 11) == "high"
    assert run(75, 15) == "high"                           # above "leave" 70
    assert run(40, 11) == "medium"
    assert run(3, 11, density=3.2) == "high"               # density alone can make it high
    assert run(3, 11, density=0.1) == "low"
    print("crowd levels OK")


def test_deployment_and_notifications() -> None:
    from surveillance.deployment import DeploymentEngine, fleet_from_gs
    from surveillance.notifications import NotificationManager
    eng = DeploymentEngine({**CFG["deployment"], "dwell_s": 5})
    fleet = {"size": 3, "deployed": 1, "available": 0, "source": "ground station (simulated followers)"}
    r = eng.update(0, "low", 8, 300.0, fleet)
    assert r["recommended"] == 1 and r["additional_needed"] == 0
    r = eng.update(1, "medium", 35, 800.0, fleet)
    assert r["recommended"] == 1 and r["pending"] == 2      # wait for dwell
    r = eng.update(7, "medium", 35, 800.0, fleet)
    assert r["recommended"] == 2 and r["changed"] and r["additional_needed"] == 1
    r = eng.update(8, "high", 100, 2500.0, fleet)
    r = eng.update(14, "high", 100, 2500.0, fleet)
    assert r["uncapped"] == 4 and r["recommended"] == 3 and r["capped"]   # fleet has 3
    g = fleet_from_gs({"drones": [{"name": "F0", "state": "busy", "alt": 8}, {"name": "F1", "state": "landed", "alt": 0}]}, 2)
    assert (g["size"], g["deployed"]) == (2, 1)
    assert fleet_from_gs(None, 2)["source"].startswith("config")

    nm = NotificationManager(CFG["notifications"])
    crowd = {"level": "low", "people": 0, "visible": 0, "density_per_100m2": 0.0}
    dep = {"recommended": 1, "deployed": 0, "additional_needed": 1, "capped": False, "uncapped": 1,
           "fleet_size": 2, "mode": "recommendation", "fleet_source": "ground station"}
    assert nm.consider("People", crowd, dep) is None               # nobody seen yet: no popup
    crowd = {**crowd, "people": 8, "visible": 8}
    a = nm.consider("People", crowd, dep)
    assert a and a["severity"] == "info"
    assert nm.consider("People", crowd, dep) is None               # identical: not repeated
    b = nm.consider("People", {**crowd, "level": "high", "people": 100}, {**dep, "recommended": 4, "additional_needed": 4})
    assert b["severity"] == "critical" and "4 more" in b["action"]
    items = nm.list()
    assert items[0]["superseded"] and not items[1]["superseded"]
    assert nm.ack(b["id"]) and nm.list()[1]["acked"]
    print("deployment + notifications OK")


def test_server_mode_switch() -> None:
    """Switch modes and sources over HTTP without restarting; real model, photo source."""
    from http.server import ThreadingHTTPServer
    from surveillance.server import build, build_parser, make_handler
    tmp = tempfile.mkdtemp()
    try:
        img = np.full((480, 640, 3), 110, np.uint8)
        cv2.rectangle(img, (200, 200), (260, 230), (30, 30, 200), -1)
        cv2.imwrite(os.path.join(tmp, "a.jpg"), img)
        a = build_parser().parse_args(["--photos", tmp, "--source", "photos0", "--gs-url", "", "--mode", "pads"])
        pipe = build(a)
        pipe.sources["photos0"].every_s = 0.2
        pipe.start()
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(pipe))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        def get(p):
            return json.loads(urllib.request.urlopen(base + p, timeout=10).read())

        def post(p, body):
            req = urllib.request.Request(base + p, json.dumps(body).encode(), {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=10).read())

        def wait(pred, s=30):
            end = time.time() + s
            while time.time() < end:
                st = get("/api/state")
                if pred(st):
                    return st
                time.sleep(0.3)
            raise AssertionError(st)
        st = wait(lambda st: st["result"].get("kind") == "existing")
        assert [m["key"] for m in st["modes"]] == ["pads", "moving_vehicles", "people"]
        assert post("/api/mode", {"mode": "people"})["mode"] == "people"
        st = wait(lambda st: st["result"].get("kind") == "people" and st["result"].get("model"))
        assert st["result"]["model"] in ("models/people_yolo11n.pt", "models/yolo11n.pt")
        assert st["result"]["georeferenced"] is False and st["result"]["crowd"]["level"] == "low"
        post("/api/mode", {"mode": "moving_vehicles"})
        st = wait(lambda st: st["result"].get("kind") == "moving")
        assert st["result"]["model"] == "models/yolo11n.pt"          # photos -> pretrained COCO model
        assert set(st["result"]["classes_used"]) == {"car", "bus", "truck", "motorcycle"}
        post("/api/conf", {"mode": "moving_vehicles", "conf": 0.6})
        assert [m for m in get("/api/state")["modes"] if m["key"] == "moving_vehicles"][0]["conf"] == 0.6
        assert urllib.request.urlopen(base + "/frame.jpg", timeout=5).read()[:2] == b"\xff\xd8"
        try:
            post("/api/mode", {"mode": "nope"})
            raise AssertionError("bad mode accepted")
        except urllib.error.HTTPError as e:
            assert e.code == 400
        srv.shutdown()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("server mode switching OK")


if __name__ == "__main__":
    test_geometry_round_trip()
    test_tracking_moving_vs_stopped()
    test_unique_people()
    test_crowd_levels_hysteresis()
    test_deployment_and_notifications()
    test_server_mode_switch()
    print("SURVEILLANCE TESTS PASSED")
