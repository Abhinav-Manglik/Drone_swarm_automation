#!/usr/bin/env python3
"""Offline tests of the follower YOLO dashboard (follower_dashboard/), no simulator needed.

    .venv/bin/python -m tests.test_follower_dashboard
"""

from __future__ import annotations

import json
import os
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
MODEL = os.path.join(REPO, "models", "vehicles_yolo11n.pt")


def test_roles() -> None:
    """Target = the target-class box at the aim point; other vehicles / other objects marked apart."""
    from follower_dashboard.detection import aim_point, assign_roles
    from follower.inspection_camera import expected_pixel
    assert aim_point(640, 480, 6.0, 12.4) == expected_pixel(640, 480, 6.0, 12.4)   # the follower's own rule
    box = lambda x, y, s=40: [x - s, y - s, x + s, y + s]
    dets = [{"name": "vehicle", "box": box(320, 300)}, {"name": "vehicle", "box": box(100, 60)},
            {"name": "decoy", "box": box(330, 310)}]
    assert assign_roles(dets, 640, ["vehicle"], (320, 300)) == 0
    assert [d["role"] for d in dets] == ["target", "vehicle", "other"]
    assert dets[0]["aim_off"] == 0.0 and dets[1]["aim_off"] > 60
    # a decoy at the aim point is never the target; no aim point -> no target
    dets = [{"name": "decoy", "box": box(320, 300)}, {"name": "vehicle", "box": box(600, 450, 10)}]
    assert assign_roles(dets, 640, ["vehicle"], (320, 300)) is None
    assert assign_roles([{"name": "vehicle", "box": box(320, 300)}], 640, ["vehicle"], None) is None
    print("dashboard roles OK")


def test_server_photos() -> None:
    """Photos dropped into the folder are picked up, analysed with the model, served over HTTP."""
    if not os.path.isfile(MODEL):
        print("dashboard server: SKIPPED (no trained model in models/)")
        return
    from http.server import ThreadingHTTPServer
    from follower_dashboard.detection import Detector
    from follower_dashboard.server import Dashboard, build_parser, make_handler

    tmp = tempfile.mkdtemp()
    try:
        a = build_parser().parse_args(["--no-live", "--photo-dir", tmp, "--gs-url", "", "--port", "0"])
        det = Detector(a.model, a.conf, a.imgsz, a.device)
        assert det.names == {0: "vehicle", 1: "decoy"}, det.names           # read from the model file
        dash = Dashboard(a, det)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(dash))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        threading.Thread(target=dash.worker, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        get = lambda p: urllib.request.urlopen(base + p, timeout=5).read()

        img = np.full((480, 640, 3), 120, np.uint8)
        cv2.imwrite(os.path.join(tmp, "target3_F1_2.jpg"), img)
        cv2.imwrite(os.path.join(tmp, "target3_F1_sheet.jpg"), img)           # contact sheet: ignored
        deadline = time.time() + 20
        caps = []
        while time.time() < deadline and not caps:
            time.sleep(0.3)
            caps = json.loads(get("/api/captures?since=0"))
        assert len(caps) == 1, caps
        c = caps[0]
        assert (c["source"], c["follower"], c["target_id"], c["view"]) == ("photo", "F1", 3, 2)
        assert c["alt"] == 13.0 and c["aim"][0] == 320 and c["detections"] == [] and c["target_index"] is None
        assert get(f"/img/{c['id']}.jpg")[:2] == b"\xff\xd8"
        info = json.loads(get("/api/info"))
        assert [x["name"] for x in info["classes"]] == ["vehicle", "decoy"] and info["classes"][0]["target"]
        assert b"YOLO detection" in get("/")
        assert json.loads(get(f"/api/captures?since={c['id']}")) == []
        pipe = json.loads(get("/api/pipeline"))                  # no live mission, no summary in tmp/..
        assert pipe["source"] in ("last", "none") and isinstance(pipe["targets"], list)
        srv.shutdown()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("dashboard server OK")


if __name__ == "__main__":
    test_roles()
    test_server_photos()
    print("FOLLOWER DASHBOARD TESTS PASSED")
