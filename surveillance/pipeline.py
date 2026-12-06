"""The running pipeline: active source + active mode, processed continuously in a thread.

    source (camera / video / photos) -> DetectionManager.process() -> latest result + JPEG

The ground station (http://127.0.0.1:8080/api/state, served by the leader during a mission) is
polled once a second, read only: PADS mode shows the mission's targets from it, and the drone
recommendation takes the fleet (followers and how many are flying) from it.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Dict, Optional

import cv2

from surveillance.modes import DetectionManager
from surveillance.sources import CameraSource, ImageSource, VideoSource


class Pipeline:
    def __init__(self, cfg: dict, manager: DetectionManager, videos=(), image_dirs=(), source: str = "leader"):
        self.cfg, self.manager = cfg, manager
        self.sources: Dict[str, object] = {k: CameraSource(k, s) for k, s in cfg["sources"].items()}
        self.source_cfg: Dict[str, Optional[dict]] = dict(cfg["sources"])
        for i, v in enumerate(videos):
            self.sources[f"video{i}"] = VideoSource(f"video{i}", v)
            self.source_cfg[f"video{i}"] = None
        for i, d in enumerate(image_dirs):
            self.sources[f"photos{i}"] = ImageSource(f"photos{i}", d)
            self.source_cfg[f"photos{i}"] = None
        self.active = source if source in self.sources else "leader"
        self.sources[self.active].start()
        self.gs: dict = {}
        self.gs_ok = False
        self.result: dict = {}
        self.jpeg: Optional[bytes] = None
        self.fps = 0.0
        self.error: Optional[str] = None
        self._lock = threading.Lock()
        self._seq_done = 0
        self.frames_done = 0

    # ---- control ------------------------------------------------------------------------------
    def set_source(self, name: str) -> None:
        if name not in self.sources:
            raise ValueError(f"unknown source {name}")
        if name == self.active:
            return
        self.sources[self.active].stop()
        self.active = name
        self.sources[name].start()
        self.manager.set_mode(self.manager.mode)          # new view: fresh tracks and counts
        self._seq_done = 0

    def source_list(self):
        return [{"key": k, "label": s.label, "kind": s.kind, "active": k == self.active,
                 "connected": s.connected if k == self.active else None} for k, s in self.sources.items()]

    # ---- threads ------------------------------------------------------------------------------------
    def start(self):
        threading.Thread(target=self._gs_loop, name="ground station poll", daemon=True).start()
        threading.Thread(target=self._loop, name="pipeline", daemon=True).start()
        return self

    def _gs_loop(self):
        url = self.cfg["pipeline"].get("gs_url") or ""
        while url:
            try:
                with urllib.request.urlopen(url.rstrip("/") + "/api/state", timeout=2) as r:
                    st = json.loads(r.read())
                self.gs = st.get("live_state", st) if isinstance(st, dict) else {}
                self.gs_ok = True
            except (OSError, ValueError):
                self.gs, self.gs_ok = {}, False
            time.sleep(self.cfg["pipeline"].get("gs_poll_s", 1.0))

    def _loop(self):
        min_dt = 1.0 / max(0.5, self.cfg["pipeline"].get("max_fps", 4))
        q = int(self.cfg["pipeline"].get("jpeg_quality", 80))
        last = 0.0
        while True:
            src = self.sources[self.active]
            seq, frame, meta, t = src.latest()
            now = time.time()
            if frame is None or seq == self._seq_done or now - last < min_dt:
                if frame is None and self.manager.mode == "pads":
                    self._pads_without_frame()
                time.sleep(0.02)
                continue
            self._seq_done = seq
            try:
                res, img = self.manager.process(frame, meta, t, self.active, src.kind, self.source_cfg[self.active],
                                                self.gs)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
                with self._lock:
                    self.result, self.error = res, None
                    if ok:
                        self.jpeg = buf.tobytes()
                    self.fps = 0.8 * self.fps + 0.2 / max(1e-3, now - last) if last else 0.0
                    self.frames_done += 1
            except Exception as exc:                      # keep running; show the error on the page
                with self._lock:
                    self.error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.5)
            last = now

    def _pads_without_frame(self):
        import numpy as np
        res, _ = self.manager._pads(np.zeros((10, 10, 3), np.uint8), self.gs)
        with self._lock:
            self.result, self.jpeg = res, None
        time.sleep(0.5)

    def state(self) -> dict:
        with self._lock:
            return {"mode": self.manager.mode, "modes": self.manager.modes(), "source": self.active,
                    "sources": self.source_list(), "fps": round(self.fps, 1), "frames": self.frames_done,
                    "ground_station": self.gs_ok, "error": self.error, "result": self.result,
                    "models": self.manager.models.info(), "notifications": self.manager.notes.list(),
                    "has_image": self.jpeg is not None}

    def image(self) -> Optional[bytes]:
        with self._lock:
            return self.jpeg
