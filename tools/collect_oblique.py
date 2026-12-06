#!/usr/bin/env python3
"""Record FOLLOWER-camera images (camera tilted 45 deg down) for YOLO training.

The leader's images all look straight down from 25-35 m. The followers photograph a target
from 6 m away at 8-13 m height, 45 deg down: vehicles look big, from the side, in
perspective. This flight adds such images to the dataset.

Follower 1 (sim/models/x500_inspect_cam, camera bridge tcp:5602 started with --with-pose)
takes off and circles EVERY object of the world (vehicles and fake targets), the same circles
the followers fly in a mission: radius 6 m at 13 m and at 8 m, camera facing the object,
going round obstacles with the follower's route planner. A frame is saved every --every-s
seconds the whole time (circles and transit between objects), with Gazebo's true camera pose,
in the same format as the leader's frames: tools/auto_label.py labels both.

Started by:  VIEW=oblique sim/scripts/collect_images.sh
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
import threading
import time

import cv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from common.geo import haversine_m  # noqa: E402
from common.obstacles import ObstacleMap  # noqa: E402
from follower.follower_nav import FollowerAgent, orbit_waypoints  # noqa: E402
from leader.leader_vision_nav import TcpFrameSource  # noqa: E402

log = logging.getLogger("collect")

# sim/models/x500_inspect_cam/model.sdf: camera <pose>0.12 0 0.22 0 0.7854 0</pose>, hfov 1.74 rad
CAMERA = {"hfov_deg": math.degrees(1.74), "mount_pitch_deg": 45.0, "fwd_m": 0.12, "up_m": 0.22}


class Saver:
    """Reads the camera in a thread; saves a frame + true pose every ``every_s`` seconds."""

    def __init__(self, folder: str, port: int, every_s: float, agent: FollowerAgent, session: dict):
        self.folder, self.every_s, self.agent, self.session = folder, every_s, agent, session
        self.phase = "takeoff"
        self.n = 0
        self.stop = False
        self.source = TcpFrameSource(port=port)
        os.makedirs(os.path.join(folder, "frames"), exist_ok=True)
        self.meta = open(os.path.join(folder, "frames.jsonl"), "a")
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        last = 0.0
        while not self.stop:
            frame = self.source.read()
            pose = self.source.last_meta
            if frame is None or pose is None:
                continue
            if "width" not in self.session["camera"]:
                h, w = frame.shape[:2]
                self.session["camera"].update(width=w, height=h)
                with open(os.path.join(self.folder, "session.json"), "w") as f:
                    json.dump(self.session, f, indent=2)
            t = time.time()
            a = self.agent
            if t - last < self.every_s or not a.rel_alt > 2.0 or self.phase == "takeoff":
                continue
            last = t
            name = f"{self.n:06d}.jpg"
            cv2.imwrite(os.path.join(self.folder, "frames", name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            self.meta.write(json.dumps({
                "file": name, "t": round(t, 3), "lat": a.lat, "lon": a.lon, "rel_alt_m": round(a.rel_alt, 3),
                "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0, "phase": self.phase,
                "gz_pose": {k: round(v, 6) for k, v in pose.items()}}) + "\n")
            self.meta.flush()
            self.n += 1
            if self.n % 100 == 0:
                log.info("SAVED %d follower images so far", self.n)

    def close(self) -> None:
        self.stop = True
        self.thread.join(timeout=3.0)
        self.meta.close()
        self.source.close()
        log.info("SAVED %d follower images in %s", self.n, self.folder)


def tour(objects, start_en):
    """Visit order: always the nearest object not yet visited."""
    left, pos, order = list(objects), start_en, []
    while left:
        o = min(left, key=lambda o: math.hypot(o["e"] - pos[0], o["n"] - pos[1]))
        left.remove(o)
        order.append(o)
        pos = (o["e"], o["n"])
    return order


async def run(a) -> None:
    with open(a.objects) as f:
        world = json.load(f)
    om = ObstacleMap.load(a.obstacles, h_margin=3.0, v_margin=3.0)
    agent = FollowerAgent(index=1, address=f"udpin://0.0.0.0:{a.mavlink_port}", grpc_port=a.grpc_port)
    agent.obstacles = om
    agent.avoid.enabled = False                     # alone in the air
    session = {"camera": dict(CAMERA), "view": "follower (oblique)", "passes": a.passes,
               "started": time.strftime("%Y-%m-%d %H:%M:%S"), "objects_file": a.objects, "world": world}
    await agent.connect()
    saver = Saver(a.out, a.camera_port, a.every_s, agent, session)
    passes = [tuple(float(x) for x in p.split(":")) for p in a.passes.split(",")]
    t0 = time.time()
    try:
        await agent.takeoff(passes[0][0])
        saver.phase = "transit"
        order = tour(world["objects"], om.to_local(agent.lat, agent.lon))
        for i, o in enumerate(order):
            if time.time() - t0 > a.max_s:
                log.warning("time limit %.0f s reached: stopping", a.max_s)
                break
            clat, clon = om.to_gps(o["e"], o["n"])
            log.info("OBJECT %d/%d: %s (%s) at E%+.0f N%+.0f", i + 1, len(order), o["name"], o["class_name"],
                     o["e"], o["n"])
            for alt, radius in passes:
                start = (math.degrees(math.atan2(agent.lon - clon, agent.lat - clat)) + 360.0) % 360.0
                pts = orbit_waypoints(clat, clon, radius, a.views, start_bearing_deg=start)
                saver.phase = f"orbit {o['name']} {alt:.0f}m r{radius:.0f}"
                n_ok = 0
                for plat, plon, yaw in pts:
                    if om.point_clear(om.to_local(plat, plon), alt):
                        continue                      # too close to a tree / wall
                    if await agent.fly_path(plat, plon, alt, yaw, 1.5, 40.0, a.speed):
                        n_ok += 1
                        await asyncio.sleep(0.5)      # hold a moment: a sharp frame at each view
                log.info("   %s at %.0f m, r %.0f m: %d/%d views", o["name"], alt, radius, n_ok, len(pts))
                saver.phase = "transit"
        log.info("DONE: %d objects, %d images in %.0f s", len(order), saver.n, time.time() - t0)
    finally:
        saver.phase = "landing"
        try:
            home_yaw = 0.0
            await agent.fly_path(agent.home_lat, agent.home_lon, passes[0][0], home_yaw, 2.0, 180.0)
            await agent.drone.action.land()
            for _ in range(120):
                if agent.rel_alt < 0.3:
                    break
                await asyncio.sleep(1.0)
        finally:
            saver.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="session folder (saved_images/<name>)")
    p.add_argument("--objects", default=os.path.join(REPO, "sim", "worlds", "inspection_vehicles_objects.json"))
    p.add_argument("--obstacles", default=os.path.join(REPO, "sim", "worlds", "inspection_vehicles_obstacles.json"))
    p.add_argument("--mavlink-port", type=int, default=14541, help="follower 1's MAVLink port")
    p.add_argument("--grpc-port", type=int, default=50062)
    p.add_argument("--camera-port", type=int, default=5602, help="follower 1's camera bridge")
    p.add_argument("--passes", default="13:6,8:6", help="circles per object, ALT:RADIUS,... (m)")
    p.add_argument("--views", type=int, default=8, help="points per circle")
    p.add_argument("--speed", type=float, default=2.5, help="m/s on the circle")
    p.add_argument("--every-s", type=float, default=0.5, help="save a frame this often, s")
    p.add_argument("--max-s", type=float, default=1500.0, help="stop visiting objects after this long, s")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
