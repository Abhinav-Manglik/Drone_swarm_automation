"""Loading the YOLO vehicle detector (Ultralytics) without touching anything outside the project.

Ultralytics keeps its settings in .ultralytics/ inside the project (YOLO_CONFIG_DIR) and is told
to stay offline (no update checks, no automatic downloads). Tracking is done by
``SimpleTracker`` here instead of Ultralytics' ByteTrack, which needs the extra ``lap`` package.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(REPO, ".ultralytics"))
os.environ.setdefault("YOLO_OFFLINE", "1")

Box = Tuple[float, float, float, float]


def load_yolo(weights: str):
    """Ultralytics YOLO model from a local .pt file (relative paths: from the project folder)."""
    path = weights if os.path.isabs(weights) or os.path.isfile(weights) else os.path.join(REPO, weights)
    if not os.path.isfile(path):
        raise SystemExit(f"YOLO weights not found: {weights} (train them: python -m tools.train_yolo)")
    os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)
    from ultralytics import YOLO
    return YOLO(path)


def predict(model, frame, conf: float, classes: Optional[Sequence[int]], imgsz: int,
            device: Optional[str] = None) -> List[Tuple[Box, float, int, str]]:
    """Boxes (x1, y1, x2, y2), confidence, class id, class name for one BGR image."""
    kw = {"device": device} if device else {}
    res = model.predict(frame, conf=conf, classes=list(classes) if classes else None, imgsz=imgsz,
                        verbose=False, **kw)[0]
    out = []
    if res.boxes is None:
        return out
    for box, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.int().tolist()):
        out.append((tuple(box), float(c), int(k), str(res.names.get(k, k))))
    return out


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class SimpleTracker:
    """Keeps the same id for an object from frame to frame (greedy IoU / centre matching).

    The camera moves slowly between frames (4 m/s, 10 frames/s at 25 m: a few pixels), so an
    object's box in the next frame overlaps its box in this one.
    """

    def __init__(self, min_iou: float = 0.2, max_px: float = 80.0, max_age: int = 10):
        self.min_iou, self.max_px, self.max_age = min_iou, max_px, max_age
        self.tracks: Dict[int, Tuple[Box, int, int]] = {}      # id -> (box, class, frames since seen)
        self._next = 1

    def update(self, boxes: Sequence[Tuple[Box, int]]) -> List[int]:
        """Track id for each (box, class), in the same order."""
        pairs = []
        for i, (b, k) in enumerate(boxes):
            cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            for tid, (tb, tk, _) in self.tracks.items():
                if tk != k:
                    continue
                ov = iou(b, tb)
                d = math.hypot(cb[0] - (tb[0] + tb[2]) / 2, cb[1] - (tb[1] + tb[3]) / 2)
                if ov >= self.min_iou or d <= self.max_px:
                    pairs.append((-ov, d, i, tid))
        pairs.sort()
        ids: List[Optional[int]] = [None] * len(boxes)
        used = set()
        for _, _, i, tid in pairs:
            if ids[i] is None and tid not in used:
                ids[i] = tid
                used.add(tid)
        for i, (b, k) in enumerate(boxes):
            if ids[i] is None:
                ids[i], self._next = self._next, self._next + 1
            self.tracks[ids[i]] = (b, k, 0)
        for tid in list(self.tracks):
            if tid not in ids:
                b, k, age = self.tracks[tid]
                if age + 1 > self.max_age:
                    del self.tracks[tid]
                else:
                    self.tracks[tid] = (b, k, age + 1)
        return [int(t) for t in ids]
