#!/usr/bin/env python3
"""Gazebo camera topic -> localhost TCP frame stream (stdlib + gz bindings only).

Why this exists
---------------
On macOS, PX4 installs Gazebo through pixi (conda-forge). Its Python bindings
(gz.transport13 / gz.msgs10) are built for the pixi env's Python (3.13), not
for this project's venv. This tiny bridge runs with the pixi Python, subscribes
to the leader's camera topic, and serves raw frames on 127.0.0.1:<port>.
``leader_vision_nav --source tcp:<port>`` reads them with plain OpenCV/numpy.

Wire format, per frame (all big-endian):
    4 bytes  magic b"GZIM"
    4 bytes  width   (uint32)
    4 bytes  height  (uint32)
    4 bytes  channels (uint32, 3 = RGB, 4 = RGBA)
    4 bytes  payload length (uint32)
    N bytes  pixel data, row-major, RGB(A) order
With --with-pose the magic is b"GZIP" and 64 more bytes follow the header (before the pixels):
    8 doubles  sim time of the image (s), drone model position x y z (m, world ENU) and
               orientation qw qx qy qz: Gazebo's TRUE pose of the drone when the image was
               rendered (exact labels for the YOLO dataset, tools/auto_label.py)

Run (normally started for you by launch_dual_sitl.sh):
    source ~/PX4-Autopilot/.venv/bin/px4-gz-env.sh
    "$CONDA_PREFIX/bin/python" sim/scripts/gz_camera_bridge.py --port 5601
"""

from __future__ import annotations

import argparse
import socket
import struct
import sys
import threading
import time

try:
    from gz.transport13 import Node
    from gz.msgs10.image_pb2 import Image
except ImportError as exc:  # pragma: no cover - only meaningful inside the pixi env
    sys.exit(f"Gazebo Python bindings not found ({exc}). Run this with the PX4 pixi Python: "
             "source ~/PX4-Autopilot/.venv/bin/px4-gz-env.sh && \"$CONDA_PREFIX/bin/python\" ...")

HEADER = struct.Struct(">4sIIII")
POSE = struct.Struct(">8d")
MAGIC = b"GZIM"
MAGIC_POSE = b"GZIP"
RGBA_INT8 = 4  # gz.msgs.PixelFormatType


class Latest:
    """Holds the newest frame; consumers wait on a condition variable."""

    def __init__(self):
        self.cond = threading.Condition()
        self.frame = None  # (w, h, c, bytes, sim stamp)
        self.seq = 0

    def put(self, frame):
        with self.cond:
            self.frame, self.seq = frame, self.seq + 1
            self.cond.notify_all()


def find_topic(node: Node, model_hint: str, timeout_s: float, strict: bool = False) -> str:
    """First camera image topic, preferring ones containing ``model_hint``.

    ``strict``: only a topic of that model (several drones have cameras: never pick another's).
    """
    deadline = time.time() + timeout_s
    hint = f"/model/{model_hint}/"
    while time.time() < deadline:
        cands = [t for t in node.topic_list() if t.endswith("/image") and "camera" in t]
        hinted = [t for t in cands if hint in t]
        if hinted or (cands and not strict):
            return (hinted or cands)[0]
        time.sleep(1.0)
    raise SystemExit("No Gazebo camera image topic found (is the leader spawned?). Try: gz topic -l | grep image")


class PoseBuffer:
    """Recent true poses of one model (from /world/<w>/dynamic_pose/info), looked up by sim time."""

    def __init__(self, model: str):
        self.model = model
        self.lock = threading.Lock()
        self.buf = []          # (t, x, y, z, qw, qx, qy, qz), increasing t

    def on_poses(self, msg) -> None:
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        for p in msg.pose:
            if p.name == self.model:
                row = (t, p.position.x, p.position.y, p.position.z,
                       p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)
                with self.lock:
                    self.buf.append(row)
                    if len(self.buf) > 2000:
                        del self.buf[:1000]
                return

    def at(self, t: float, max_gap: float = 0.05):
        """Pose at sim time t (linear interpolation; quaternion nlerp), or None if not known yet."""
        with self.lock:
            b = list(self.buf[-400:])
        if not b or t > b[-1][0] + max_gap or t < b[0][0] - max_gap:
            return None
        if t >= b[-1][0]:
            return b[-1]
        if t <= b[0][0]:
            return b[0]
        i = next(k for k in range(len(b) - 1, 0, -1) if b[k - 1][0] <= t)
        a, c = b[i - 1], b[i]
        f = (t - a[0]) / (c[0] - a[0]) if c[0] > a[0] else 0.0
        q1, q2 = a[4:], c[4:]
        if sum(x * y for x, y in zip(q1, q2)) < 0:
            q2 = tuple(-x for x in q2)
        q = [x + f * (y - x) for x, y in zip(q1, q2)]
        nq = sum(x * x for x in q) ** 0.5 or 1.0
        return (t,) + tuple(a[k] + f * (c[k] - a[k]) for k in (1, 2, 3)) + tuple(x / nq for x in q)


def serve_client(conn: socket.socket, latest: Latest, max_fps: float, poses=None) -> None:
    last_seq, min_dt = -1, 1.0 / max_fps
    try:
        while True:
            t0 = time.time()
            with latest.cond:
                latest.cond.wait_for(lambda: latest.seq != last_seq, timeout=5.0)
                if latest.frame is None or latest.seq == last_seq:
                    continue
                w, h, c, data, stamp = latest.frame
                last_seq = latest.seq
            pose = None
            if poses is not None:
                for _ in range(10):                  # the pose message may arrive a little later
                    pose = poses.at(stamp)
                    if pose is not None or poses.buf and poses.buf[-1][0] >= stamp:
                        break
                    time.sleep(0.005)
            if pose is not None:
                conn.sendall(HEADER.pack(MAGIC_POSE, w, h, c, len(data)) + POSE.pack(stamp, *pose[1:]) + data)
            else:
                conn.sendall(HEADER.pack(MAGIC, w, h, c, len(data)) + data)
            time.sleep(max(0.0, min_dt - (time.time() - t0)))
    except (BrokenPipeError, ConnectionResetError):
        pass
    finally:
        conn.close()


def exit_with_parent() -> None:
    """Never outlive the launcher: Ctrl-C must work, and if the launcher dies, quit too.

    A program started in the background by a bash script inherits "ignore Ctrl-C", so
    without this the bridge survives every stop and blocks the next run.
    """
    import os
    import signal
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    parent = os.getppid()

    def watch() -> None:
        while True:
            time.sleep(1.0)
            if os.getppid() != parent:      # re-parented => launcher is gone
                print("[gz_camera_bridge] launcher exited; stopping", flush=True)
                os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def main() -> None:
    exit_with_parent()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", help="Gazebo image topic (default: auto-discover)")
    ap.add_argument("--model-hint", default="x500_mono_cam_down_0", help="prefer topics containing this")
    ap.add_argument("--port", type=int, default=5601)
    ap.add_argument("--max-fps", type=float, default=15.0)
    ap.add_argument("--discover-timeout", type=float, default=60.0)
    ap.add_argument("--strict", action="store_true", help="only use a topic of --model-hint's model")
    ap.add_argument("--with-pose", action="store_true",
                    help="attach Gazebo's true pose of the --model-hint model to every frame (GZIP frames)")
    args = ap.parse_args()

    node = Node()
    topic = args.topic or find_topic(node, args.model_hint, args.discover_timeout, args.strict)
    latest = Latest()

    def on_image(msg: Image) -> None:
        c = 4 if msg.pixel_format_type == RGBA_INT8 else 3
        if len(msg.data) == msg.width * msg.height * c:
            stamp = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
            latest.put((msg.width, msg.height, c, bytes(msg.data), stamp))

    poses = None
    if args.with_pose:
        from gz.msgs10.pose_v_pb2 import Pose_V
        pose_topic = ""
        for _ in range(int(args.discover_timeout)):
            pose_topic = next((t for t in node.topic_list() if t.endswith("/dynamic_pose/info")), "")
            if pose_topic:
                break
            time.sleep(1.0)
        if not pose_topic or not node.subscribe(Pose_V, pose_topic, (poses := PoseBuffer(args.model_hint)).on_poses):
            sys.exit("--with-pose: no /world/<name>/dynamic_pose/info topic")
        print(f"[gz_camera_bridge] true pose of {args.model_hint} from {pose_topic}", flush=True)

    if not node.subscribe(Image, topic, on_image):
        sys.exit(f"Failed to subscribe to {topic}")
    print(f"[gz_camera_bridge] {topic} -> tcp://127.0.0.1:{args.port}", flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(4)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[gz_camera_bridge] client {addr} connected", flush=True)
        threading.Thread(target=serve_client, args=(conn, latest, args.max_fps, poses), daemon=True).start()


if __name__ == "__main__":
    main()
