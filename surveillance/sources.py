"""Frame sources for the surveillance pipeline. Each keeps only its newest frame, read in a thread.

    CameraSource  a drone camera of the running simulation (the existing camera bridges,
                  tcp://127.0.0.1:5601 leader, 5602+ followers; this is one more viewer). Frames
                  carry Gazebo's true drone pose -> detections are placed on the ground.
    VideoSource   a video file (loops), for real footage; no pose.
    ImageSource   a folder of photos, shown one after another (loops); no pose.
latest() -> (sequence number, frame BGR, pose dict or None, time s); time = simulation time for
camera frames, video time for video, wall time for photos.
"""

from __future__ import annotations

import glob
import os
import threading
import time
from typing import Optional

import cv2


class _Base:
    kind = "sim"

    def __init__(self, name: str, label: str):
        self.name, self.label = name, label
        self._lock = threading.Lock()
        self._frame, self._meta, self._t, self._seq, self._wall = None, None, 0.0, 0, 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name=f"source {self.name}", daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def _put(self, frame, meta, t):
        with self._lock:
            self._frame, self._meta, self._t = frame, meta, t
            self._seq += 1
            self._wall = time.time()

    def latest(self):
        with self._lock:
            return self._seq, self._frame, self._meta, self._t

    @property
    def connected(self) -> bool:
        return time.time() - self._wall < 3.0

    def _run(self):
        raise NotImplementedError


class CameraSource(_Base):
    kind = "sim"

    def __init__(self, name: str, cfg: dict):
        super().__init__(name, cfg.get("label", name))
        self.cfg = cfg

    def _run(self):
        from leader.leader_vision_nav import TcpFrameSource     # the project's own frame reader
        src = TcpFrameSource(port=int(self.cfg["tcp"]))
        while not self._stop.is_set():
            f = src.read()
            if f is None:
                continue
            meta = src.last_meta
            self._put(f, meta, meta["sim_t"] if meta else time.time())
        src.close()


class VideoSource(_Base):
    kind = "video"

    def __init__(self, name: str, path: str):
        super().__init__(name, f"Video: {os.path.basename(path)}")
        self.path = path

    def _run(self):
        offset = 0.0
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            i, t_start = 0, time.time()
            while not self._stop.is_set():
                ok, f = cap.read()
                if not ok:
                    break
                t = offset + i / fps
                self._put(f, None, t)
                i += 1
                time.sleep(max(0.0, t_start + i / fps - time.time()))      # real-time pace
            offset += i / fps + 1.0
            cap.release()
            if i == 0:
                time.sleep(1.0)


class ImageSource(_Base):
    kind = "video"

    def __init__(self, name: str, folder: str, every_s: float = 1.0):
        super().__init__(name, f"Photos: {os.path.basename(os.path.normpath(folder))}")
        self.folder, self.every_s = folder, every_s

    def _run(self):
        while not self._stop.is_set():
            files = sorted(p for ext in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(self.folder, f"*.{ext}")))
            if not files:
                time.sleep(1.0)
                continue
            for p in files:
                if self._stop.is_set():
                    return
                f = cv2.imread(p)
                if f is not None:
                    self._put(f, None, time.time())
                time.sleep(self.every_s)
