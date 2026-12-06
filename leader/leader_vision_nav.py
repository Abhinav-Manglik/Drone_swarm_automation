#!/usr/bin/env python3
"""Leader drone: camera -> detection/tracking -> GPS georeferencing -> UDP broadcast.

Pipeline
--------
1. Connect to the leader's PX4 SITL over MAVSDK (default ``udpin://0.0.0.0:14540``)
   and keep the latest position (lat/lon/relative altitude) and attitude (yaw/pitch/roll)
   in a shared ``Telemetry`` object.
2. Grab frames from a ``FrameSource``:
     tcp[:port]   frames from sim/scripts/gz_camera_bridge.py (default, recommended on macOS)
     gz:[topic]   Gazebo topic directly (only if THIS Python can import gz.transport13)
     gst[:port]   GStreamer RTP/H264 UDP stream (needs OpenCV built WITH GStreamer)
     video:PATH   test video file (loops)
     image:PATH   single test image (repeats)
     cam:N        local webcam index (debug)
3. Detect with Ultralytics YOLO tracking (``--detector yolo``) or a simple red-blob
   detector (``--detector color``; handy for the red pad in inspection_world.sdf).
4. For each *confirmed* track (>= ``--min-hits`` observations above ``--conf``),
   project the bbox centre to the ground (``common.geo.pixel_to_gps``) and average the
   estimates over time. Boxes touching the image edge and frames taken while the drone
   is tilted (turning) are skipped.
5. Merge tracks into a *target map* (one stable ID per physical target, ``--merge-m``)
   and broadcast every known target as a JSON ``TargetPacket`` over UDP to every
   ``--dest`` every ``--resend-s`` seconds.

``--search`` makes the leader autonomous: it takes off and flies a lawnmower survey
over ``--search-area`` (see ``common/survey.py``) while steps 2-5 run, then returns
home and lands (``--after-search``), still broadcasting what it found plus a ``StatusPacket``
(search done? how many targets?) so the followers know when the mission is over.

``--mission`` makes the leader the MISSION COMMANDER (``leader/mission.py``): it listens
for follower heartbeats on ``--mission-port``, assigns each target to one follower, waits
for acknowledgements and results, re-assigns a target when a follower refuses it, does not
answer or goes silent, and tells everyone to land at the end. It then writes the mission
summary (``--mission-json``) and exits.

Run ``python -m leader.leader_vision_nav --help`` for all options.
Offline test with no simulator (fake telemetry + image):
    python -m leader.leader_vision_nav --source image:test.jpg --detector color \
        --mock-telemetry 47.39797,8.54616,20,0 --show
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import os
import logging
import math
import socket
import struct
import threading
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from common.geo import CameraModel, bbox_center, haversine_m, pixel_to_gps
from common.protocol import DEFAULT_TARGET_PORT, LEADER_PORT, StatusPacket, TargetPacket

log = logging.getLogger("leader")


# ==========================================================================
# Telemetry
# ==========================================================================
@dataclass
class Telemetry:
    """Latest leader state (written by MAVSDK tasks, read by the vision loop)."""

    lat: float = float("nan")
    lon: float = float("nan")
    rel_alt_m: float = float("nan")
    abs_alt_m: float = float("nan")
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    updated: float = 0.0  # time.time() of last position update
    # Recent poses (t, lat, lon, rel_alt, abs_alt, yaw, pitch, roll) for latency compensation.
    history: "deque" = field(default_factory=lambda: deque(maxlen=200), repr=False)

    def valid(self, max_age_s: float = 2.0) -> bool:
        return (math.isfinite(self.lat) and math.isfinite(self.rel_alt_m)
                and (time.time() - self.updated) < max_age_s)

    def snapshot(self) -> "Telemetry":
        d = dict(self.__dict__)
        d["history"] = deque(maxlen=1)
        return Telemetry(**d)

    def record(self) -> None:
        self.history.append((self.updated, self.lat, self.lon, self.rel_alt_m, self.abs_alt_m,
                             self.yaw_deg, self.pitch_deg, self.roll_deg))

    def at(self, t: float) -> "Telemetry":
        """Pose at wall-clock time ``t`` (linear interpolation in the history).

        Camera frames reach us some time after they were taken (render -> bridge -> TCP
        -> processing). Pairing a frame with the *current* pose shifts every estimate
        forward along the flight direction by speed x latency; asking for the pose at
        the frame's capture time removes that bias.
        """
        snap = self.snapshot()
        h = self.history
        if len(h) < 2 or t >= h[-1][0]:
            return snap
        if t <= h[0][0]:
            row = h[0]
        else:
            i = next(k for k in range(len(h) - 1, 0, -1) if h[k - 1][0] <= t)
            a, b = h[i - 1], h[i]
            f = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
            row = tuple(a[j] + f * (b[j] - a[j]) for j in range(5)) + (b[5] if f > 0.5 else a[5],) + \
                tuple(a[j] + f * (b[j] - a[j]) for j in (6, 7))
        _, snap.lat, snap.lon, snap.rel_alt_m, snap.abs_alt_m, snap.yaw_deg, snap.pitch_deg, snap.roll_deg = row
        return snap


async def _watch_position(drone, tel: Telemetry) -> None:
    async for p in drone.telemetry.position():
        tel.lat, tel.lon = p.latitude_deg, p.longitude_deg
        tel.rel_alt_m, tel.abs_alt_m = p.relative_altitude_m, p.absolute_altitude_m
        tel.updated = time.time()
        tel.record()


async def _watch_attitude(drone, tel: Telemetry) -> None:
    async for a in drone.telemetry.attitude_euler():
        tel.yaw_deg, tel.pitch_deg, tel.roll_deg = a.yaw_deg, a.pitch_deg, a.roll_deg


async def connect_leader(address: str, grpc_port: int, tel: Telemetry):
    """Connect MAVSDK, wait for a position fix, and start telemetry watchers."""
    from mavsdk import System  # imported lazily so --mock-telemetry works without it

    drone = System(port=grpc_port)  # distinct gRPC port per System() instance
    log.info("Connecting to leader at %s (mavsdk_server gRPC port %d)...", address, grpc_port)
    await drone.connect(system_address=address)
    async for s in drone.core.connection_state():
        if s.is_connected:
            log.info("Leader connected")
            break
    async for h in drone.telemetry.health():
        if h.is_global_position_ok and h.is_home_position_ok:
            log.info("Global position OK")
            break
    asyncio.create_task(_watch_position(drone, tel))
    asyncio.create_task(_watch_attitude(drone, tel))
    return drone


async def takeoff(drone, altitude_m: float) -> None:
    """Arm and take off to ``altitude_m`` (relative), then wait until reached."""
    await drone.action.set_takeoff_altitude(altitude_m)
    await drone.action.arm()
    await drone.action.takeoff()
    log.info("Taking off to %.1f m ...", altitude_m)
    async for p in drone.telemetry.position():
        if p.relative_altitude_m >= altitude_m * 0.9:
            log.info("Reached %.1f m", p.relative_altitude_m)
            return


# ==========================================================================
# Frame sources
# ==========================================================================
class FrameSource:
    """Interface: ``read()`` returns a BGR uint8 image (blocking) or None if no frame."""

    def read(self) -> Optional[np.ndarray]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class ImageSource(FrameSource):
    def __init__(self, path: str, fps: float = 10.0):
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        self._img, self._dt = img, 1.0 / fps

    def read(self):
        time.sleep(self._dt)
        return self._img.copy()


class CaptureSource(FrameSource):
    """cv2.VideoCapture wrapper for video files, webcams and GStreamer pipelines."""

    def __init__(self, target, api: int = cv2.CAP_ANY, loop: bool = False):
        self._cap = cv2.VideoCapture(target, api)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open video source: {target!r}")
        self._loop = loop

    def read(self):
        ok, frame = self._cap.read()
        if not ok and self._loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        return frame if ok else None

    def close(self):
        self._cap.release()


def gstreamer_pipeline(port: int) -> str:
    """Standard PX4/Gazebo-style RTP H264 receive pipeline."""
    return (f"udpsrc port={port} caps=\"application/x-rtp, media=(string)video, "
            f"clock-rate=(int)90000, encoding-name=(string)H264\" "
            f"! rtph264depay ! h264parse ! avdec_h264 ! videoconvert "
            f"! video/x-raw,format=BGR ! appsink drop=true sync=false")


class GzTopicSource(FrameSource):
    """Subscribe to a Gazebo camera topic using Gazebo's Python bindings.

    Needs ``gz.transport*`` and ``gz.msgs*`` (installed with Homebrew Gazebo).
    No GStreamer required. If ``topic`` is None, the first topic that looks like a
    camera image topic is used.
    """

    def __init__(self, topic: Optional[str] = None, discover_timeout_s: float = 15.0):
        self._Node, self._Image = self._import_gz()
        self._node = self._Node()
        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._new = threading.Event()
        self.topic = topic or self._discover(discover_timeout_s)
        if not self._node.subscribe(self._Image, self.topic, self._on_image):
            raise RuntimeError(f"failed to subscribe to Gazebo topic {self.topic}")
        log.info("Subscribed to Gazebo camera topic %s", self.topic)

    @staticmethod
    def _import_gz():
        import importlib
        node_cls = img_cls = None
        for v in ("14", "13", "12", ""):
            try:
                node_cls = importlib.import_module(f"gz.transport{v}").Node
                break
            except Exception:
                continue
        for v in ("11", "10", "9", "8", ""):
            try:
                img_cls = importlib.import_module(f"gz.msgs{v}.image_pb2").Image
                break
            except Exception:
                continue
        if node_cls is None or img_cls is None:
            raise RuntimeError(
                "Gazebo Python bindings (gz.transport*/gz.msgs*) not importable. "
                "See SETUP_MACOS.md step 4 or use --source video:/image:.")
        return node_cls, img_cls

    def _discover(self, timeout_s: float) -> str:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            for t in self._node.topic_list():
                if t.endswith("/image") and ("camera" in t or "imager" in t):
                    return t
            time.sleep(0.5)
        raise RuntimeError("no Gazebo camera image topic found; check `gz topic -l | grep image`")

    def _on_image(self, msg) -> None:
        # pixel_format_type 3 == RGB_INT8, 4 == RGBA_INT8 (gz.msgs PixelFormatType)
        channels = 4 if msg.pixel_format_type == 4 else 3
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        if arr.size != msg.width * msg.height * channels:
            return
        arr = arr.reshape(msg.height, msg.width, channels)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if channels == 4 else cv2.COLOR_RGB2BGR)
        with self._lock:
            self._latest = bgr
        self._new.set()

    def read(self):
        if not self._new.wait(timeout=2.0):
            return None
        self._new.clear()
        with self._lock:
            return None if self._latest is None else self._latest.copy()


class TcpFrameSource(FrameSource):
    """Frames from sim/scripts/gz_camera_bridge.py (localhost TCP, raw RGB/RGBA).

    This is the recommended source on macOS: the bridge runs with the PX4 pixi
    Python that has Gazebo's bindings; this side needs only numpy/OpenCV.
    Reconnects automatically if the bridge restarts.
    """

    _HDR = struct.Struct(">4sIIII")
    _POSE = struct.Struct(">8d")

    def __init__(self, host: str = "127.0.0.1", port: int = 5601):
        self.addr = (host, port)
        self._sock: Optional[socket.socket] = None
        # Gazebo's true drone pose for the last frame (bridge --with-pose), else None
        self.last_meta: Optional[Dict[str, float]] = None

    def _connect(self) -> bool:
        try:
            self._sock = socket.create_connection(self.addr, timeout=3.0)
            self._sock.settimeout(5.0)
            log.info("Connected to camera bridge %s:%d", *self.addr)
            return True
        except OSError:
            self._sock = None
            return False

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = self._sock.recv_into(view[got:], n - got)
            if k == 0:
                raise ConnectionError("bridge closed connection")
            got += k
        return bytes(buf)

    def read(self):
        if self._sock is None and not self._connect():
            time.sleep(1.0)
            return None
        try:
            magic, w, h, c, n = self._HDR.unpack(self._recv_exact(self._HDR.size))
            if magic not in (b"GZIM", b"GZIP") or n != w * h * c:
                raise ConnectionError("bad frame header")
            self.last_meta = None
            if magic == b"GZIP":
                v = self._POSE.unpack(self._recv_exact(self._POSE.size))
                self.last_meta = dict(zip(("sim_t", "x", "y", "z", "qw", "qx", "qy", "qz"), v))
            arr = np.frombuffer(self._recv_exact(n), dtype=np.uint8).reshape(h, w, c)
        except (OSError, ConnectionError) as exc:
            log.warning("camera bridge: %s; reconnecting", exc)
            self.close()
            return None
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if c == 4 else cv2.COLOR_RGB2BGR)

    def close(self):
        if self._sock is not None:
            self._sock.close()
            self._sock = None


def open_source(spec: str) -> FrameSource:
    kind, _, arg = spec.partition(":")
    if kind == "tcp":
        host, _, port = arg.rpartition(":")
        return TcpFrameSource(host or "127.0.0.1", int(port or 5601))
    if kind == "gz":
        return GzTopicSource(arg or None)
    if kind == "gst":
        port = int(arg or 5600)
        if "GStreamer:                   YES" not in cv2.getBuildInformation():
            log.warning("This OpenCV build has no GStreamer; --source gst will likely fail. "
                        "Use --source gz instead (see SETUP_MACOS.md).")
        return CaptureSource(gstreamer_pipeline(port), cv2.CAP_GSTREAMER)
    if kind == "video":
        return CaptureSource(arg, loop=True)
    if kind == "image":
        return ImageSource(arg)
    if kind == "cam":
        return CaptureSource(int(arg or 0))
    raise ValueError(f"unknown --source {spec!r} "
                     "(use tcp[:port], gz[:topic], gst[:port], video:PATH, image:PATH, cam:N)")


# ==========================================================================
# Detectors
# ==========================================================================
@dataclass
class Detection:
    track_id: int
    label: str
    conf: float
    xyxy: Tuple[float, float, float, float]


class YoloDetector:
    """Ultralytics YOLO (e.g. the trained vehicle model) + a simple frame-to-frame tracker.

    Tracking uses common.yolo_util.SimpleTracker, not Ultralytics' ByteTrack (which needs the
    extra ``lap`` package). Only --classes are kept; with the vehicle model keep both
    classes and let --target-labels vehicle decide per track (TargetAggregator).
    """

    def __init__(self, weights: str, conf: float, classes: Optional[Sequence[int]], imgsz: int):
        from common.yolo_util import SimpleTracker, load_yolo  # lazy: heavy import

        self.model = load_yolo(weights)
        self.conf, self.classes, self.imgsz = conf, list(classes) if classes else None, imgsz
        self.tracker = SimpleTracker()     # class-agnostic: a box keeps its track when its class flips
        log.info("YOLO detector: %s, classes %s, conf >= %.2f, %d px", weights,
                 self.classes if self.classes is not None else "all", conf, imgsz)

    def __call__(self, frame: np.ndarray) -> List[Detection]:
        from common.yolo_util import predict
        dets = predict(self.model, frame, self.conf, self.classes, self.imgsz)
        ids = self.tracker.update([(box, 0) for box, _, _, _ in dets])   # one class: see __init__
        return [Detection(tid, name, c, box) for tid, (box, c, k, name) in zip(ids, dets)]


class ColorBlobDetector:
    """Detect saturated red blobs (the red pad in inspection_world.sdf).

    Includes a tiny nearest-centroid tracker so track IDs stay stable.
    """

    def __init__(self, min_area_px: int = 150, match_px: float = 60.0):
        self.min_area, self.match_px = min_area_px, match_px
        self._tracks: Dict[int, Tuple[float, float]] = {}
        self._next_id = 1

    def __call__(self, frame: np.ndarray) -> List[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: List[Detection] = []
        new_tracks: Dict[int, Tuple[float, float]] = {}
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cx, cy = x + w / 2, y + h / 2
            # match to nearest previous track
            tid, best = None, self.match_px
            for t, (px, py) in self._tracks.items():
                d = math.hypot(cx - px, cy - py)
                if d < best and t not in new_tracks:
                    tid, best = t, d
            if tid is None:
                tid, self._next_id = self._next_id, self._next_id + 1
            new_tracks[tid] = (cx, cy)
            conf = float(min(1.0, area / max(1, w * h)))  # fill ratio as a crude confidence
            dets.append(Detection(tid, "red_target", conf, (x, y, x + w, y + h)))
        self._tracks = new_tracks
        return dets


# ==========================================================================
# Target aggregation
# ==========================================================================
@dataclass
class NullDetector:
    """No detection at all (image collection for the YOLO dataset)."""

    def __call__(self, frame: np.ndarray) -> List["Detection"]:
        return []


class FrameSaver:
    """Saves the leader's camera frames + the pose at capture time, for the YOLO dataset.

    <folder>/frames/000123.jpg   the camera image, exactly as received
    <folder>/frames.jsonl        one line per image: drone lat/lon, altitude, yaw/pitch/roll at
                                 the moment the image was TAKEN (latency-compensated), phase
    <folder>/session.json        camera model + a copy of the world's object list (ground truth)
    tools/auto_label.py turns this into YOLO boxes by projecting each object into each image.
    """

    def __init__(self, folder: str, every_s: float, min_alt: float, cam: CameraModel, args) -> None:
        self.folder, self.every_s, self.min_alt = folder, every_s, min_alt
        os.makedirs(os.path.join(folder, "frames"), exist_ok=True)
        self.meta = open(os.path.join(folder, "frames.jsonl"), "a")
        self.n, self.last = 0, 0.0
        session = {"camera": {"width": cam.width, "height": cam.height, "hfov_deg": cam.hfov_deg,
                              "mount_pitch_deg": cam.mount_pitch_deg},
                   "latency_s": args.latency_s, "survey_altitude_m": args.altitude,
                   "search_area": args.search_area, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "objects_file": args.save_objects or None}
        if args.save_objects:
            with open(args.save_objects) as f:
                session["world"] = json.load(f)       # copy: the world file changes every seed
        with open(os.path.join(folder, "session.json"), "w") as f:
            json.dump(session, f, indent=2)
        log.info("SAVING leader camera frames every %.2f s (from %.1f m up) to %s", every_s, min_alt, folder)

    def maybe_save(self, frame: np.ndarray, t_frame: float, snap: "Telemetry", state: str,
                   gz_pose: Optional[Dict[str, float]] = None) -> None:
        if t_frame - self.last < self.every_s or not snap.valid(5.0) or snap.rel_alt_m < self.min_alt:
            return
        self.last = t_frame
        name = f"{self.n:06d}.jpg"
        cv2.imwrite(os.path.join(self.folder, "frames", name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.meta.write(json.dumps({
            "file": name, "t": round(t_frame, 3), "lat": snap.lat, "lon": snap.lon,
            "rel_alt_m": round(snap.rel_alt_m, 3), "yaw_deg": round(snap.yaw_deg, 3),
            "pitch_deg": round(snap.pitch_deg, 3), "roll_deg": round(snap.roll_deg, 3),
            "phase": state, "gz_pose": {k: round(v, 6) for k, v in gz_pose.items()} if gz_pose else None}) + "\n")
        self.meta.flush()
        self.n += 1
        if self.n % 100 == 0:
            log.info("SAVED %d leader images so far (%s)", self.n, self.folder)

    def close(self) -> None:
        self.meta.close()
        log.info("SAVED %d leader images in %s", self.n, self.folder)


class TrackState:
    """One tracked object: averaged position and a class vote over all its detections."""

    def __init__(self) -> None:
        self.n = 0
        self.lat_sum = self.lon_sum = self.conf_max = 0.0
        self.label = "target"               # the class most of its detections had
        self.votes: Dict[str, int] = {}     # class name -> number of detections
        self.ignored = False                # already logged as "not a target"
        self.last_sent = 0.0
        self.sent_count = 0

    @property
    def vote_frac(self) -> float:
        return self.votes.get(self.label, 0) / max(1, sum(self.votes.values()))

    @property
    def lat(self) -> float:
        return self.lat_sum / self.n

    @property
    def lon(self) -> float:
        return self.lon_sum / self.n


class TargetAggregator:
    """Averages per-track GPS estimates, rejects outliers, decides when to send.

    Class vote (``target_labels``, e.g. {"vehicle"}): the detector reports every class
    (vehicle AND decoy), and a track only becomes a target once most of its detections
    (>= ``vote_frac``) say it is a target class. One frame that calls a container a
    "vehicle" (seen from the image edge, half in shadow, ...) is outvoted by the others.
    """

    def __init__(self, min_hits: int, resend_s: float, outlier_m: float,
                 target_labels: Optional[Sequence[str]] = None, vote_frac: float = 0.6):
        self.min_hits, self.resend_s, self.outlier_m = min_hits, resend_s, outlier_m
        self.target_labels = set(target_labels) if target_labels else None
        self.vote_frac = vote_frac
        self.tracks: Dict[int, TrackState] = {}

    def update(self, tid: int, label: str, conf: float, lat: float, lon: float) -> Optional[TrackState]:
        """Add an observation; return the TrackState once the track is confirmed (>= min_hits)."""
        st = self.tracks.setdefault(tid, TrackState())
        if st.n >= 3 and haversine_m(lat, lon, st.lat, st.lon) > self.outlier_m:
            return None  # outlier (bad frame/telemetry sync)
        st.n += 1
        st.lat_sum += lat
        st.lon_sum += lon
        st.conf_max = max(st.conf_max, conf) if label in (self.target_labels or {label}) else st.conf_max
        st.votes[label] = st.votes.get(label, 0) + 1
        st.label = max(st.votes, key=lambda k: (st.votes[k], k in (self.target_labels or ())))
        if st.n < self.min_hits:
            return None
        if self.target_labels is not None and (st.label not in self.target_labels
                                               or st.vote_frac < self.vote_frac):
            if not st.ignored and st.n >= 2 * self.min_hits:
                st.ignored = True
                log.info("IGNORED track #%d: %s (votes %s), not a target", tid, st.label,
                         ", ".join(f"{k} {v}" for k, v in sorted(st.votes.items())))
            return None
        return st


@dataclass
class MapTarget:
    """One physical target, possibly seen as several tracks (e.g. from different lanes)."""

    target_id: int
    label: str
    conf: float
    members: Dict[int, Tuple[float, float, int]] = field(default_factory=dict)  # track -> (lat, lon, n)

    @property
    def n(self) -> int:
        return sum(m[2] for m in self.members.values())

    @property
    def lat(self) -> float:
        return sum(m[0] * m[2] for m in self.members.values()) / self.n

    @property
    def lon(self) -> float:
        return sum(m[1] * m[2] for m in self.members.values()) / self.n


class TargetMap:
    """Merges confirmed tracks into physical targets with stable IDs (1, 2, ...).

    The tracker gives a new track ID whenever a target leaves and re-enters the image
    (next survey lane, a turn, ...). A confirmed track within ``merge_m`` of a known
    target of the same label is treated as the same target.
    """

    def __init__(self, merge_m: float = 8.0):
        self.merge_m = merge_m
        self.targets: Dict[int, MapTarget] = {}
        self._track_to_target: Dict[int, int] = {}

    def update(self, track_id: int, st: TrackState) -> Tuple[MapTarget, bool]:
        """Feed a confirmed track; return (target, is_new_target)."""
        tid = self._track_to_target.get(track_id)
        is_new = False
        if tid is None:
            near = [(haversine_m(st.lat, st.lon, t.lat, t.lon), t) for t in self.targets.values()
                    if t.label == st.label]
            near = [x for x in near if x[0] <= self.merge_m]
            if near:
                tid = min(near, key=lambda x: x[0])[1].target_id
            else:
                tid, is_new = len(self.targets) + 1, True
                self.targets[tid] = MapTarget(tid, st.label, st.conf_max)
            self._track_to_target[track_id] = tid
        t = self.targets[tid]
        t.members[track_id] = (st.lat, st.lon, st.n)
        t.conf = max(t.conf, st.conf_max)
        return t, is_new


def load_truth(path: Optional[str], lat: Optional[float], lon: Optional[float]) -> List[Tuple[str, float, float]]:
    """Ground-truth points for error logging: targets.json entries and/or --truth-lat/lon."""
    out: List[Tuple[str, float, float]] = []
    if path:
        import json
        with open(path) as f:
            for t in json.load(f).get("targets", []):
                out.append((t["name"], float(t["lat"]), float(t["lon"])))
    if lat is not None and lon is not None:
        out.append(("truth", lat, lon))
    return out


def truth_error(truth: Sequence[Tuple[str, float, float]], lat: float, lon: float) -> str:
    """' err=0.21 m (target_red)' against the nearest ground-truth point, or ''."""
    if not truth:
        return ""
    d, name = min((haversine_m(lat, lon, tl, tn), n) for n, tl, tn in truth)
    return f" err={d:.2f} m" + (f" ({name})" if name != "truth" else "")


# ==========================================================================
# Main loop
# ==========================================================================
class UdpSender:
    def __init__(self, dests: Sequence[Tuple[str, int]]):
        self.dests = list(dests)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0

    def send(self, pkt) -> None:  # TargetPacket or StatusPacket
        self.seq += 1
        pkt.seq = self.seq
        data = pkt.to_bytes()
        for d in self.dests:
            self.sock.sendto(data, d)


def parse_dest(s: str) -> Tuple[str, int]:
    host, _, port = s.rpartition(":")
    return (host or "127.0.0.1", int(port))


def annotate(frame: np.ndarray, dets: Sequence[Detection]) -> np.ndarray:
    for d in dets:
        x1, y1, x2, y2 = map(int, d.xyxy)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"#{d.track_id} {d.label} {d.conf:.2f}", (x1, max(12, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return frame


def touches_border(xyxy: Sequence[float], width: int, height: int, margin_px: int) -> bool:
    """A box cut off by the image edge has a biased centre -> don't georeference it."""
    x1, y1, x2, y2 = xyxy
    return x1 <= margin_px or y1 <= margin_px or x2 >= width - 1 - margin_px or y2 >= height - 1 - margin_px


async def _wait_reached(tel: Telemetry, lat: float, lon: float, radius_m: float, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if tel.valid() and haversine_m(tel.lat, tel.lon, lat, lon) <= radius_m:
            return True
        await asyncio.sleep(0.2)
    return False


async def _wait_landed(drone, timeout_s: float) -> bool:
    async def _watch() -> None:
        async for in_air in drone.telemetry.in_air():
            if not in_air:
                return
    try:
        await asyncio.wait_for(_watch(), timeout_s)
        return True
    except asyncio.TimeoutError:
        return False


async def fly_survey(drone, tel: Telemetry, cam: CameraModel, args, tmap: "TargetMap",
                     truth: Sequence[Tuple[str, float, float]], mission: Dict[str, object]) -> None:
    """Fly the lawnmower over --search-area while the vision loop keeps detecting."""
    from common.survey import SearchArea, plan_survey

    async for hm in drone.telemetry.home():
        home_lat, home_lon, home_abs = hm.latitude_deg, hm.longitude_deg, hm.absolute_altitude_m
        break
    plan = plan_survey(home_lat, home_lon, SearchArea.parse(args.search_area), args.altitude,
                       args.hfov, cam.width, cam.height, args.overlap)
    amsl = home_abs + args.altitude
    mission["survey_ne"] = list(plan.waypoints_ne)      # for the ground-station map
    log.info("SEARCH: %s, at %.0f m, %.1f m/s", plan.summary(), args.altitude, args.search_speed)
    t_start = time.time()
    for i, ((lat, lon), (e, n)) in enumerate(zip(plan.waypoints, plan.waypoints_ne)):
        if i % 2 == 0:
            log.info("SEARCH: lane %d/%d (East %+.0f m)  targets so far: %d",
                     i // 2 + 1, plan.n_lanes, e, len(tmap.targets))
        await drone.action.goto_location(lat, lon, amsl, args.search_yaw)
        if args.search_speed > 0:
            await drone.action.set_current_speed(args.search_speed)  # after goto: PX4 resets it per goto
        dist = haversine_m(tel.lat, tel.lon, lat, lon) if tel.valid() else 200.0
        timeout = 30.0 + 2.5 * dist / max(args.search_speed, 1.0)
        if not await _wait_reached(tel, lat, lon, args.wp_radius, timeout):
            log.warning("SEARCH: waypoint %d not reached in %.0fs; continuing", i + 1, timeout)
    search_s = time.time() - t_start
    mission["search_done"] = True  # followers learn this from the status packets
    log.info("SEARCH COMPLETE in %.0fs: %d target(s) found", search_s, len(tmap.targets))
    for t in tmap.targets.values():
        log.info("   target #%d %s lat=%.7f lon=%.7f n=%d%s", t.target_id, t.label, t.lat, t.lon, t.n,
                 truth_error(truth, t.lat, t.lon))
    if args.summary_json:
        write_leader_summary(args.summary_json, plan, search_s, tmap, truth)

    if args.after_search in ("home", "land"):
        mission["state"] = "returning"
        log.info("SEARCH: returning above home%s (still broadcasting targets)",
                 " to land" if args.after_search == "land" else " to hover")
        await drone.action.goto_location(home_lat, home_lon, amsl, args.search_yaw)
        await _wait_reached(tel, home_lat, home_lon, args.wp_radius, 120.0)
        if args.after_search == "land":
            mission["state"] = "landing"
            await drone.action.land()
            landed = await _wait_landed(drone, 120.0)
            mission["state"] = "landed" if landed else "landing"
            log.info("LEADER LANDED at home" if landed else "leader landing not confirmed after 120 s")
        else:
            mission["state"] = "hover"
    else:
        mission["state"] = "hover"
        await drone.action.hold()


def write_leader_summary(path: str, plan, search_s: float, tmap: "TargetMap",
                         truth: Sequence[Tuple[str, float, float]]) -> None:
    """Search metrics as JSON (for experiments / the report)."""
    import json
    targets = []
    for t in tmap.targets.values():
        row = {"target_id": t.target_id, "label": t.label, "lat": t.lat, "lon": t.lon, "n_obs": t.n}
        if truth:
            d, name = min((haversine_m(t.lat, t.lon, tl, tn), n) for n, tl, tn in truth)
            row.update(error_m=round(d, 3), truth=name)
        targets.append(row)
    data = {"search_time_s": round(search_s, 1), "n_lanes": plan.n_lanes, "lane_spacing_m": plan.spacing_m,
            "path_m": round(plan.length_m, 1), "targets_found": len(targets), "targets": targets}
    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        log.info("search summary written to %s", path)
    except OSError as exc:
        log.warning("cannot write %s: %s", path, exc)


class MissionEndpoint(asyncio.DatagramProtocol):
    """UDP socket for follower -> leader mission messages."""

    def __init__(self, mc):
        self.mc = mc

    def datagram_received(self, data: bytes, addr) -> None:
        from common.protocol import parse_msg
        if self.mc.link is not None and not self.mc.link.recv_ok():
            return   # packet-loss test: this datagram never arrived
        try:
            kind, msg = parse_msg(data)
        except ValueError as exc:
            log.debug("dropped bad mission message from %s: %s", addr, exc)
            return
        self.mc.handle(kind, msg, time.time(), addr)


async def open_mission(args):
    """Create MissionControl + its UDP endpoint (before take-off, so a busy port fails early)."""
    from common.safety import SafetyConfig
    from leader.mission import MissionControl

    cfg = SafetyConfig(min_conf=args.min_conf_mission, fence_radius_m=args.fence_radius,
                       max_range_m=args.max_range, base_alt_m=args.base_alt, alt_sep_m=args.alt_sep,
                       min_sep_m=args.min_sep, max_alt_m=args.max_alt)
    holder = {}
    obstacles = None
    if args.obstacles:
        from common.obstacles import ObstacleMap
        obstacles = ObstacleMap.load(args.obstacles, h_margin=args.h_margin, v_margin=args.v_margin)
        log.info("MISSION: obstacle map %s: %d obstacles, tallest %.0f m (targets assigned by route length)",
                 args.obstacles, len(obstacles.obstacles), obstacles.max_height)
    from common.lossy import LossyLink
    link = LossyLink(args.packet_loss)
    if args.packet_loss > 0:
        log.warning("MISSION: PACKET-LOSS TEST: %.0f%% of mission datagrams dropped each way",
                    100 * args.packet_loss)

    def send(m, data):
        if link.send_ok():
            holder["tr"].sendto(data, m.addr)

    mc = MissionControl(cfg, send=send, hb_timeout_s=args.hb_timeout, ack_timeout_s=args.ack_timeout,
                        mission_timeout_s=args.mission_timeout, obstacles=obstacles, link=link)
    try:
        holder["tr"], _ = await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: MissionEndpoint(mc), local_addr=("127.0.0.1", args.mission_port))
    except OSError as e:
        raise SystemExit(f"Cannot listen on UDP 127.0.0.1:{args.mission_port} ({e}). "
                         "A previous leader is probably still running: run sim/scripts/stop_all.sh")
    log.info("MISSION: commander listening for followers on UDP %d", args.mission_port)
    return mc, holder["tr"]


def leader_velocity(tel: "Telemetry", window_s: float = 0.5) -> Tuple[float, float, float]:
    """(east, north, up) m/s from the position history over the last ``window_s``."""
    h = tel.history
    if len(h) < 2:
        return 0.0, 0.0, 0.0
    b = h[-1]
    a = next((r for r in reversed(h) if b[0] - r[0] >= window_s), h[0])
    dt = b[0] - a[0]
    if dt <= 0:
        return 0.0, 0.0, 0.0
    m_lat = haversine_m(a[1], a[2], a[1] + 0.001, a[2]) / 0.001
    m_lon = haversine_m(a[1], a[2], a[1], a[2] + 0.001) / 0.001
    return ((b[2] - a[2]) * m_lon / dt, (b[1] - a[1]) * m_lat / dt, (b[3] - a[3]) / dt)


async def mission_loop(mc, tel: "Telemetry", tmap: "TargetMap", mission: Dict[str, object], args) -> None:
    """Feed the target map + leader status into MissionControl until the mission is over."""
    while not mc.done:
        now = time.time()
        s = tel.snapshot()
        if s.valid():
            mc.set_leader(s.lat, s.lon, s.rel_alt_m, leader_velocity(tel))
        mc.sync_targets([TargetPacket(target_id=t.target_id, lat=t.lat, lon=t.lon, confidence=t.conf,
                                      label=t.label, n_obs=t.n, ts=now, leader_lat=s.lat, leader_lon=s.lon,
                                      leader_rel_alt_m=s.rel_alt_m) for t in tmap.targets.values()], now)
        mc.on_status(bool(mission["search_done"]), len(tmap.targets), str(mission["state"]))
        mc.tick(now)
        await asyncio.sleep(0.2)
    mc.log_summary()
    if args.mission_json and mc.summary is not None:
        import json
        try:
            with open(args.mission_json, "w") as f:
                json.dump(mc.summary, f, indent=2)
            log.info("mission summary written to %s", args.mission_json)
        except OSError as exc:
            log.warning("cannot write %s: %s", args.mission_json, exc)


async def start_ground_station(args, drone, tel: "Telemetry"):
    """Live browser map (item 8): GroundStation state + HTTP server; None if --gs-port 0."""
    if not args.gs_port:
        return None, None
    from ground_station.model import GroundStation, LogBuffer
    from ground_station.server import GroundStationServer
    home = None
    if drone is not None:
        async for hm in drone.telemetry.home():
            home = (hm.latitude_deg, hm.longitude_deg)
            break
    else:
        home = (tel.lat, tel.lon)
    obstacles = None
    if args.obstacles:
        from common.obstacles import ObstacleMap
        obstacles = ObstacleMap.load(args.obstacles)
    area = None
    if args.search:
        from common.survey import SearchArea
        a = SearchArea.parse(args.search_area)
        area = (a.e_min, a.n_min, a.e_max, a.n_max)
    buf = LogBuffer()
    logging.getLogger().addHandler(buf)
    gs = GroundStation(home[0], home[1], obstacles=obstacles,
                       truth=load_truth(args.truth_file, args.truth_lat, args.truth_lon), search_area=area,
                       photo_dir=args.gs_photos, record_path=args.gs_record or None, log_buffer=buf)
    gs.leader_home = home
    srv = GroundStationServer(state_fn=gs.live_state, photo_dir=args.gs_photos, port=args.gs_port)
    try:
        await srv.start()
    except OSError as exc:
        log.warning("GROUND STATION: port %d busy (%s); map disabled", args.gs_port, exc)
        logging.getLogger().removeHandler(buf)
        gs.close()
        return None, None
    if args.gs_record:
        log.info("GROUND STATION: recording the mission to %s (replay: python -m ground_station.replay)",
                 args.gs_record)
    return gs, srv


async def ground_station_loop(gs, tel: "Telemetry", mc, tmap: "TargetMap", mission: Dict[str, object]) -> None:
    while True:
        try:
            s = tel.snapshot()
            lead = (s.lat, s.lon, s.rel_alt_m, *leader_velocity(tel)) if s.valid() else None
            if mission.get("survey_ne") and not gs.static["survey"]:
                gs.set_survey(mission["survey_ne"])
            gs.update(time.time(), lead, str(mission["state"]), mc, tmap, bool(mission["search_done"]),
                      leader_home=gs.leader_home)
        except Exception as exc:  # noqa: BLE001 - the map must never stop the mission
            log.debug("ground station update failed: %r", exc)
        await asyncio.sleep(0.25)


async def run(args) -> None:
    tel = Telemetry()
    mc = mc_transport = None
    if args.mission:
        mc, mc_transport = await open_mission(args)
    if args.obstacles and args.search:
        from common.obstacles import ObstacleMap
        top = ObstacleMap.load(args.obstacles).max_height
        if args.altitude < top + args.v_margin:
            raise SystemExit(f"Survey altitude {args.altitude:.0f} m is too low: tallest obstacle {top:.0f} m "
                             f"+ {args.v_margin:.0f} m margin. Use --altitude {top + args.v_margin:.0f} or more.")
    drone = None
    if args.mock_telemetry:
        lat, lon, alt, yaw = (float(x) for x in args.mock_telemetry.split(","))
        tel.lat, tel.lon, tel.rel_alt_m, tel.yaw_deg, tel.updated = lat, lon, alt, yaw, time.time()
        log.warning("Using MOCK telemetry (no MAVSDK connection)")
        if args.search:
            raise SystemExit("--search needs a real drone (not --mock-telemetry)")
    else:
        drone = await connect_leader(args.mavsdk, args.grpc_port, tel)
    gs, gs_srv = await start_ground_station(args, drone, tel)
    climb: Optional[asyncio.Task] = None
    source = None
    if drone is not None and (args.takeoff or args.search):
        if args.save_frames:
            # Dataset collection: camera on BEFORE take-off, so the climb is recorded too.
            source = open_source(args.source)
            climb = asyncio.create_task(takeoff(drone, args.altitude))
        else:
            await takeoff(drone, args.altitude)
    if source is None:
        source = open_source(args.source)
    first = None
    while first is None:  # need one frame to learn the true image size
        first = await asyncio.get_running_loop().run_in_executor(None, source.read)
    t_frame = time.time()
    gz_meta = getattr(source, "last_meta", None)
    h, w = first.shape[:2]
    cam = CameraModel(width=w, height=h, hfov_deg=args.hfov, mount_pitch_deg=args.mount_pitch)
    log.info("Camera %dx%d hfov=%.1f deg mount_pitch=%.1f deg", w, h, args.hfov, args.mount_pitch)

    detector = (YoloDetector(args.model, args.conf, args.classes, args.imgsz) if args.detector == "yolo"
                else NullDetector() if args.detector == "none" else ColorBlobDetector())
    saver = FrameSaver(args.save_frames, args.save_every_s, args.save_min_alt, cam, args) \
        if args.save_frames else None
    agg = TargetAggregator(args.min_hits, args.resend_s, args.outlier_m, args.target_labels, args.vote_frac)
    tmap = TargetMap(args.merge_m)
    sender = UdpSender(args.dest)
    truth = load_truth(args.truth_file, args.truth_lat, args.truth_lon)
    loop = asyncio.get_running_loop()
    min_dt = 1.0 / args.max_fps
    frame = first
    last_bcast = last_status = 0.0

    def send_target(t: MapTarget) -> None:
        s = tel.snapshot()
        sender.send(TargetPacket(
            target_id=t.target_id, lat=t.lat, lon=t.lon, confidence=t.conf, label=t.label,
            n_obs=t.n, leader_lat=s.lat, leader_lon=s.lon, leader_rel_alt_m=s.rel_alt_m))

    # Without --search there is no "end of search": followers keep waiting (until their timeout).
    mission: Dict[str, object] = {"search_done": False, "state": "search" if args.search else "hover"}
    survey: Optional[asyncio.Task] = None
    mtask: Optional[asyncio.Task] = None
    if mc is not None:
        mtask = asyncio.create_task(mission_loop(mc, tel, tmap, mission, args))
        mtask.add_done_callback(
            lambda t: t.cancelled() or t.exception() is None
            or log.error("MISSION control failed: %r", t.exception()))
    gtask = asyncio.create_task(ground_station_loop(gs, tel, mc, tmap, mission)) if gs is not None else None
    if args.search:
        async def _climb_then_survey() -> None:
            if climb is not None:
                await climb
            await fly_survey(drone, tel, cam, args, tmap, truth, mission)
        survey = asyncio.create_task(_climb_then_survey())
        survey.add_done_callback(
            lambda t: t.cancelled() or t.exception() is None
            or log.error("SEARCH failed: %r", t.exception()))

    try:
        while True:
            t0 = time.time()
            # Pose at the moment the frame was taken (arrival time minus pipeline latency).
            snap = tel.at(t_frame - args.latency_s)
            if saver is not None:
                saver.maybe_save(frame, t_frame, snap, str(mission["state"]), gz_meta)
            dets = await loop.run_in_executor(None, detector, frame)

            if not snap.valid():
                log.warning("No fresh telemetry; skipping georeferencing")
            elif snap.rel_alt_m < args.min_alt:
                log.debug("Altitude %.1f m < --min-alt; skipping", snap.rel_alt_m)
            elif max(abs(snap.pitch_deg), abs(snap.roll_deg)) > args.max_tilt:
                log.debug("Tilted %.0f/%.0f deg (turning); skipping", snap.pitch_deg, snap.roll_deg)
            else:
                for d in dets:
                    if touches_border(d.xyxy, cam.width, cam.height, args.edge_margin):
                        continue  # partly outside the image: centre would be biased
                    u, v = bbox_center(*d.xyxy)
                    try:
                        lat, lon = pixel_to_gps(u, v, cam, snap.lat, snap.lon, snap.rel_alt_m,
                                                snap.yaw_deg, snap.pitch_deg, snap.roll_deg)
                    except ValueError as exc:  # ray above horizon, etc.
                        log.debug("track %d not georeferenced: %s", d.track_id, exc)
                        continue
                    st = agg.update(d.track_id, d.label, d.conf, lat, lon)
                    if st is None:
                        continue
                    t, is_new = tmap.update(d.track_id, st)
                    if is_new:
                        # Log first, then send: anything reacting to the packet
                        # (followers, tests) can rely on the log line already existing.
                        log.info("NEW target #%d %s lat=%.7f lon=%.7f n=%d%s (track #%d)", t.target_id,
                                 t.label, t.lat, t.lon, t.n, truth_error(truth, t.lat, t.lon), d.track_id)
                        send_target(t)

            # Re-broadcast every known target, so followers that are busy (or start late)
            # still get fresh packets after the leader has flown past a target.
            now = time.time()
            if now - last_bcast >= args.resend_s:
                last_bcast = now
                for t in tmap.targets.values():
                    send_target(t)
                # Mission status: lets followers know when no more targets will come.
                sender.send(StatusPacket(search_done=bool(mission["search_done"]),
                                         n_targets=len(tmap.targets), leader_state=str(mission["state"])))
            if tmap.targets and now - last_status >= args.status_s:
                last_status = now
                log.info("map: " + "; ".join(
                    f"#{t.target_id} {t.label} n={t.n}{truth_error(truth, t.lat, t.lon)}"
                    for t in tmap.targets.values()))

            if args.exit_after_search and survey is not None and survey.done():
                log.info("leader: search flight over, exiting")
                break
            # Commander mode: stop once the followers are done and the leader itself has landed.
            if mtask is not None and mtask.done() and (survey is None or survey.done()):
                log.info("leader: mission over, exiting")
                break

            if args.show:
                cv2.imshow("leader", annotate(frame.copy(), dets))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # Next frame (blocking read in a thread so MAVSDK tasks keep running).
            nxt = None
            while nxt is None:
                nxt = await loop.run_in_executor(None, source.read)
                if nxt is None:
                    log.warning("No frame received yet...")
                    await asyncio.sleep(0.5)
            frame, t_frame = nxt, time.time()
            gz_meta = getattr(source, "last_meta", None)
            await asyncio.sleep(max(0.0, min_dt - (time.time() - t0)))
    finally:
        if saver is not None:
            saver.close()
        if climb is not None and not climb.done():
            climb.cancel()
        if gs is not None:
            if gtask is not None:
                gtask.cancel()
            s_ = tel.snapshot()
            gs.update(time.time(), (s_.lat, s_.lon, s_.rel_alt_m, 0.0, 0.0, 0.0) if s_.valid() else None,
                      str(mission["state"]), mc, tmap, bool(mission["search_done"]), leader_home=gs.leader_home)
            gs.close()
            if args.gs_linger > 0:
                log.info("GROUND STATION: page stays up %.0f s more (final state)", args.gs_linger)
                await asyncio.sleep(args.gs_linger)
            await gs_srv.close()
        if survey is not None:
            survey.cancel()
        if mtask is not None:
            mtask.cancel()
        if mc_transport is not None:
            mc_transport.close()
        source.close()
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("MAVSDK")
    g.add_argument("--mavsdk", default="udpin://0.0.0.0:14540", help="leader MAVSDK address")
    g.add_argument("--grpc-port", type=int, default=50051, help="local mavsdk_server gRPC port")
    g.add_argument("--takeoff", action="store_true", help="arm and take off before starting")
    g.add_argument("--altitude", type=float, default=20.0, help="takeoff altitude, m (relative)")
    g.add_argument("--mock-telemetry", metavar="LAT,LON,ALT,YAW",
                   help="skip MAVSDK; use fixed telemetry (offline testing)")
    g = p.add_argument_group("Area search (--search)")
    g.add_argument("--search", action="store_true",
                   help="take off and fly a lawnmower survey over --search-area while detecting")
    g.add_argument("--search-area", default="-40,-60,80,50", metavar="E_MIN,N_MIN,E_MAX,N_MAX",
                   help="rectangle in metres East/North of home (default covers inspection_world)")
    g.add_argument("--search-speed", type=float, default=4.0, help="survey ground speed, m/s")
    g.add_argument("--overlap", type=float, default=0.3, help="side overlap between lanes (0..0.9)")
    g.add_argument("--search-yaw", type=float, default=0.0, help="heading during the survey, deg (0 = North)")
    g.add_argument("--wp-radius", type=float, default=2.0, help="waypoint acceptance radius, m")
    g.add_argument("--after-search", choices=["land", "home", "hover"], default="land",
                   help="after the survey: return home and land (default), hover above home, or hover in place")
    g.add_argument("--summary-json", help="write search metrics (time, targets, errors) to this JSON file")
    g = p.add_argument_group("Ground station (live browser map)")
    g.add_argument("--gs-port", type=int, default=0, help="serve the live map on http://127.0.0.1:PORT/ (0 = off)")
    g.add_argument("--gs-record", default="", metavar="JSONL", help="record the mission for replay to this file")
    g.add_argument("--gs-photos", default=None, help="inspection photo folder (contact sheets on the map)")
    g.add_argument("--gs-linger", type=float, default=0.0, help="keep the page up this long after the mission, s")
    g = p.add_argument_group("Mission commander (--mission)")
    g.add_argument("--mission", action="store_true",
                   help="allocate targets to followers over two-way messages (leader/mission.py)")
    g.add_argument("--mission-port", type=int, default=LEADER_PORT, help="UDP port for follower messages")
    g.add_argument("--packet-loss", type=float, default=0.0, metavar="P",
                   help="failure test: drop this fraction (0-1) of mission datagrams each way")
    g.add_argument("--mission-json", help="write the mission summary (targets, followers) to this JSON file")
    g.add_argument("--hb-timeout", type=float, default=5.0, help="follower silent this long -> lost, s")
    g.add_argument("--ack-timeout", type=float, default=4.0, help="assignment not acknowledged -> re-assign, s")
    g.add_argument("--mission-timeout", type=float, default=900.0,
                   help="end the mission after this many s from the first follower heard (0 = never)")
    g.add_argument("--base-alt", type=float, default=15.0, help="follower 0 cruise altitude, m")
    g.add_argument("--alt-sep", type=float, default=5.0, help="extra altitude per follower index, m")
    g.add_argument("--min-sep", type=float, default=5.0, help="min vertical separation follower-leader, m")
    g.add_argument("--max-alt", type=float, default=60.0, help="follower altitude ceiling, m")
    g.add_argument("--fence-radius", type=float, default=150.0, help="geofence radius around each follower home, m")
    g.add_argument("--max-range", type=float, default=200.0, help="max follower->target distance, m")
    g.add_argument("--min-conf-mission", type=float, default=0.5, help="min target confidence to assign")
    g.add_argument("--obstacles", metavar="JSON", help="obstacle map: route-length allocation, survey altitude "
                   "check, clearance metrics (sim/worlds/<world>_obstacles.json)")
    g.add_argument("--h-margin", type=float, default=3.0, help="followers keep this far from obstacles, m")
    g.add_argument("--v-margin", type=float, default=3.0, help="vertical margin over obstacles, m")
    g = p.add_argument_group("Video")
    g.add_argument("--source", default="tcp:5601",
                   help="tcp[:port] (gz_camera_bridge, default) | gz[:topic] | gst[:port] | "
                        "video:PATH | image:PATH | cam:N")
    g.add_argument("--hfov", type=float, default=math.degrees(1.74),
                   help="camera horizontal FOV, deg (PX4 mono_cam: 1.74 rad = 99.7 deg)")
    g.add_argument("--mount-pitch", type=float, default=90.0,
                   help="camera tilt below horizon, deg (90=nadir: x500_mono_cam_down; 0=forward: x500_mono_cam)")
    g.add_argument("--max-fps", type=float, default=10.0, help="processing rate cap")
    g.add_argument("--latency-s", type=float, default=0.38,
                   help="camera pipeline delay, s: a frame is georeferenced with the pose from this long "
                        "before it arrived (0.38 s measured in Gazebo on Apple Silicon; 0 = off)")
    g.add_argument("--show", action="store_true", help="show annotated preview window (q quits)")
    g = p.add_argument_group("Detection")
    g.add_argument("--detector", choices=["yolo", "color", "none"], default="yolo",
                   help="none = no detection (image collection only)")
    g.add_argument("--model", default="yolov8n.pt", help="Ultralytics weights path/name")
    g.add_argument("--conf", type=float, default=0.5, help="min detection confidence")
    g.add_argument("--classes", type=int, nargs="*", help="class ids to keep (default all)")
    g.add_argument("--imgsz", type=int, default=640)
    g.add_argument("--min-hits", type=int, default=5, help="observations before a track is sent")
    g.add_argument("--target-labels", nargs="*", metavar="NAME",
                   help="class names that are targets (e.g. vehicle); other detected classes (decoy) "
                        "vote against: a track is a target only if most detections say so (default: all)")
    g.add_argument("--vote-frac", type=float, default=0.6,
                   help="with --target-labels: share of a track's detections that must be a target class")
    g.add_argument("--min-alt", type=float, default=3.0, help="ignore detections below this altitude, m")
    g.add_argument("--outlier-m", type=float, default=15.0, help="reject estimates this far from running mean")
    g.add_argument("--merge-m", type=float, default=8.0, help="tracks closer than this are the same target")
    g.add_argument("--max-tilt", type=float, default=12.0, help="skip georeferencing above this roll/pitch, deg")
    g.add_argument("--edge-margin", type=int, default=3, help="ignore boxes within this many px of the image edge")
    g = p.add_argument_group("Output")
    g.add_argument("--dest", type=parse_dest, action="append",
                   help=f"UDP destination host:port (repeatable; default 127.0.0.1:{DEFAULT_TARGET_PORT})")
    g.add_argument("--resend-s", type=float, default=2.0, help="re-broadcast all known targets this often, s")
    g.add_argument("--status-s", type=float, default=10.0, help="log the target map this often, s")
    g.add_argument("--truth-file", help="ground truth JSON (sim/worlds/targets.json) to log errors against")
    g.add_argument("--truth-lat", type=float, help="ground-truth lat to log error against")
    g.add_argument("--truth-lon", type=float, help="ground-truth lon to log error against")
    g = p.add_argument_group("Dataset collection (YOLO training images)")
    g.add_argument("--save-frames", default="", metavar="DIR",
                   help="save camera frames + pose to DIR (camera starts before take-off)")
    g.add_argument("--save-every-s", type=float, default=0.5, help="save one frame this often, s")
    g.add_argument("--save-min-alt", type=float, default=1.5, help="save only above this altitude, m")
    g.add_argument("--save-objects", default="", metavar="JSON",
                   help="world object list (ground truth boxes) to copy into DIR/session.json")
    g.add_argument("--exit-after-search", action="store_true",
                   help="exit when the search flight (and landing) is over")
    g.add_argument("-v", "--verbose", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.dest = args.dest or [("127.0.0.1", DEFAULT_TARGET_PORT)]
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    code = 0
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    except SystemExit as e:
        if e.code not in (None, 0):
            print(e.code if isinstance(e.code, str) else f"exit {e.code}", file=sys.stderr, flush=True)
            code = 1
    except BaseException:
        logging.getLogger().exception("fatal error")
        code = 1
    # Exit for real: MAVSDK's background helper would otherwise keep a crashed process
    # alive, holding its UDP ports and blocking the next run.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
