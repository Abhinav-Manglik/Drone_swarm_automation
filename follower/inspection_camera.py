"""Follower inspection camera: photos of a target from every point of the inspection circle.

The follower model (sim/models/x500_inspect_cam) has a camera looking forward and 45 deg
down; ``sim/scripts/gz_camera_bridge.py`` serves it on tcp://127.0.0.1:5601+i.

* ``CameraFeed``  reads frames in a background thread and keeps the newest one.
* ``PhotoSet``    for one target: takes a photo at each circle point, checks it for the red
                  target (same colour detector as the leader), saves it with the result drawn
                  on, and at the end writes a contact sheet (all photos in one image).

Files: <photo_dir>/target<ID>_F<i>_<k>.jpg  and  target<ID>_F<i>_sheet.jpg
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger("follower")


class CameraFeed:
    """Newest frame from a frame source (``open_source`` spec, e.g. "tcp:5602"), read in a thread."""

    def __init__(self, spec: str):
        from leader.leader_vision_nav import open_source  # lazy: OpenCV-only dependencies
        self.spec = spec
        self.source = open_source(spec)
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._t = 0.0
        self.n_frames = 0
        self._stop = False
        threading.Thread(target=self._run, name=f"camera {spec}", daemon=True).start()

    def _run(self) -> None:
        while not self._stop:
            f = self.source.read()
            if f is None:
                continue
            with self._lock:
                self._frame, self._t = f, time.time()
                self.n_frames += 1

    def latest(self, newer_than: float = 0.0) -> Tuple[Optional[np.ndarray], float]:
        with self._lock:
            if self._frame is None or self._t < newer_than:
                return None, 0.0
            return self._frame.copy(), self._t

    async def wait_frame(self, newer_than: float, timeout_s: float = 2.0) -> Optional[np.ndarray]:
        import asyncio
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            f, _ = self.latest(newer_than)
            if f is not None:
                return f
            await asyncio.sleep(0.05)
        return None

    def close(self) -> None:
        self._stop = True
        try:
            self.source.close()
        except Exception:
            pass


_YOLO = None          # (model, conf, classes, imgsz, max_off) when use_yolo() was called

CAM_HFOV_DEG = 99.7   # sim/models/x500_inspect_cam: horizontal_fov 1.74 rad
CAM_PITCH_DEG = 45.0  # tilted 45 deg down (pose pitch 0.7854)
CAM_UP_M = 0.22       # camera above the drone's origin


def use_yolo(weights: str, conf: float = 0.35, classes=(0,), imgsz: int = 960, max_off: float = 0.3) -> None:
    """Check photos with the trained YOLO model (vehicles) instead of the red-colour rule.

    ``max_off``: a vehicle box counts as THE target only if its centre is within this
    fraction of the half image width of where the target should appear (or the box covers
    that point); a vehicle elsewhere in the photo is another vehicle.
    """
    global _YOLO
    from common.yolo_util import load_yolo
    _YOLO = (load_yolo(weights), conf, list(classes), imgsz, max_off)
    log.info("inspection photos checked with YOLO %s (classes %s, conf >= %.2f, within %.0f%% of the "
             "expected spot)", weights, list(classes), conf, 100 * max_off)


def expected_pixel(w: int, h: int, horiz_m: float, height_m: float) -> Tuple[int, int]:
    """Where a target horiz_m ahead and height_m below the camera appears in the photo.

    The follower yaws to face the target, so it is on the vertical centre line; its row
    follows from the angle below the horizon versus the camera's 45 deg tilt.
    """
    import math
    f = (w / 2) / math.tan(math.radians(CAM_HFOV_DEG / 2))
    below = math.degrees(math.atan2(height_m, max(horiz_m, 0.1))) - CAM_PITCH_DEG
    v = h / 2 + f * math.tan(math.radians(max(-80.0, min(80.0, below))))
    return int(round(w / 2)), int(round(min(max(v, 0), h - 1)))


def find_target(frame: np.ndarray, min_area_px: int = 80,
                expect: Optional[Tuple[int, int]] = None) -> Optional[Tuple[int, int, int, int]]:
    """The target in a photo (x0, y0, x1, y1), or None.

    Red-colour rule (red pads), or with use_yolo(): the detected vehicle nearest to ``expect``
    (where the target should be; default the image centre), and only if it is close to it.
    """
    if _YOLO is not None:
        from common.yolo_util import predict
        model, conf, classes, imgsz, max_off = _YOLO
        dets = predict(model, frame, conf, classes, imgsz)
        h, w = frame.shape[:2]
        ex, ey = expect if expect is not None else (w / 2, h / 2)

        def dist(b) -> float:
            return float(np.hypot((b[0] + b[2]) / 2 - ex, (b[1] + b[3]) / 2 - ey))
        ok = [d[0] for d in dets
              if dist(d[0]) <= max_off * w / 2 or (d[0][0] <= ex <= d[0][2] and d[0][1] <= ey <= d[0][3])]
        if not ok:
            return None
        return tuple(int(round(v)) for v in min(ok, key=dist))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = max(contours, key=cv2.contourArea, default=None)
    if best is None or cv2.contourArea(best) < min_area_px:
        return None
    x, y, w, h = cv2.boundingRect(best)
    return x, y, x + w, y + h


async def live_view(feed: CameraFeed, title: str, status, stop, pos: Tuple[int, int] = (0, 0),
                    fps: float = 10.0) -> None:
    """Show the camera live in an OpenCV window until ``stop()`` is true.

    ``status()`` returns (text, flash) drawn on the image: a status line, and a short message
    (e.g. "PHOTO 3/8") shown big for a moment after each inspection photo.
    Runs in the asyncio loop on the main thread (macOS only allows windows there).
    """
    import asyncio
    placed = False
    while not stop():
        frame, _ = feed.latest()
        if frame is not None:
            text, flash = status()
            box = find_target(frame) if _YOLO is None else None   # YOLO: only on photos (CPU)
            if box is not None:
                cv2.rectangle(frame, box[:2], box[2:], (0, 255, 0), 2)
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 24), (0, 0, 0), -1)
            cv2.putText(frame, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            if flash:
                cv2.putText(frame, flash, (w // 2 - 90, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(title, frame)
            if not placed:
                cv2.moveWindow(title, *pos)
                placed = True
                log.info("live camera window '%s' open", title)
        cv2.waitKey(1)
        await asyncio.sleep(1.0 / fps)
    cv2.destroyWindow(title)
    cv2.waitKey(1)


class PhotoSet:
    """Photos of one target taken by one follower."""

    def __init__(self, photo_dir: str, target_id: int, follower: str):
        self.dir, self.target_id, self.follower = photo_dir, target_id, follower
        os.makedirs(photo_dir, exist_ok=True)
        self.files: List[str] = []
        self.thumbs: List[np.ndarray] = []
        self.seen = 0

    @property
    def n(self) -> int:
        return len(self.files)

    def add(self, frame: np.ndarray, k: int, bearing_deg: float,
            expect: Optional[Tuple[int, int]] = None) -> bool:
        """Check + annotate + save one photo. Returns True if the target is in it.

        ``expect``: pixel where the target should be (expected_pixel), marked with a cross.
        """
        box = find_target(frame, expect=expect)
        img = frame.copy()
        h, w = img.shape[:2]
        ex, ey = expect if expect is not None else (w // 2, h // 2)
        if expect is not None:
            cv2.drawMarker(img, (ex, ey), (0, 255, 255), cv2.MARKER_CROSS, 16, 1)
        if box is not None:
            self.seen += 1
            cv2.rectangle(img, box[:2], box[2:], (0, 255, 0), 2)
            cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            off = 100.0 * np.hypot(cx - ex, cy - ey) / (w / 2)
            text = f"target #{self.target_id} SEEN ({off:.0f}% from {'expected spot' if expect else 'centre'})"
        else:
            text = f"target #{self.target_id} NOT seen"
        label = f"{self.follower}  view {k}  from {bearing_deg:03.0f} deg   {text}"
        cv2.rectangle(img, (0, h - 26), (w, h), (0, 0, 0), -1)
        cv2.putText(img, label, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0) if box is not None else (0, 0, 255), 1, cv2.LINE_AA)
        path = os.path.join(self.dir, f"target{self.target_id}_{self.follower}_{k}.jpg")
        cv2.imwrite(path, img)
        self.files.append(path)
        self.thumbs.append(cv2.resize(img, (w // 2, h // 2)))
        return box is not None

    def contact_sheet(self, cols: int = 4) -> Optional[str]:
        """All photos of this target in one image (for the report)."""
        if not self.thumbs:
            return None
        th, tw = self.thumbs[0].shape[:2]
        rows = (len(self.thumbs) + cols - 1) // cols
        sheet = np.zeros((rows * th + 30, cols * tw, 3), np.uint8)
        for i, t in enumerate(self.thumbs):
            r, c = divmod(i, cols)
            sheet[30 + r * th:30 + (r + 1) * th, c * tw:(c + 1) * tw] = cv2.resize(t, (tw, th))
        cv2.putText(sheet, f"Target #{self.target_id} inspected by {self.follower}: seen in "
                    f"{self.seen}/{self.n} photos", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        path = os.path.join(self.dir, f"target{self.target_id}_{self.follower}_sheet.jpg")
        cv2.imwrite(path, sheet)
        return path
