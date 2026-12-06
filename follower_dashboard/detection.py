"""YOLO detection for the follower dashboard: the project's existing trained model, unchanged.

``Detector``      loads the weights once (models/vehicles_yolo11n.pt by default) and returns every
                  detected object (class id, class name from the MODEL's own labels, confidence, box).
``assign_roles``  marks each detection as
                    "target"  the target-class object at the spot the follower aims its camera at
                              (the object it is inspecting),
                    "vehicle" another object of a target class (e.g. another parked vehicle),
                    "other"   an object of any other class (e.g. a fake target / decoy),
                  using the same aim-point rule as the follower's own photo check
                  (follower/inspection_camera.py: expected_pixel, 30% of half the image width).
"""

from __future__ import annotations

import math
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class Detector:
    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 960, device: Optional[str] = None):
        from common.yolo_util import load_yolo        # same loader as the leader and followers
        self.weights, self.conf, self.imgsz, self.device = weights, conf, imgsz, device
        self.model = load_yolo(weights)
        self.names: Dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        self._lock = threading.Lock()                 # one inference at a time (HTTP + worker threads)

    def __call__(self, frame: np.ndarray) -> List[dict]:
        from common.yolo_util import predict
        with self._lock:
            dets = predict(self.model, frame, self.conf, None, self.imgsz, self.device)
        out = []
        for (x1, y1, x2, y2), c, k, name in sorted(dets, key=lambda d: -d[1]):
            out.append({"cls": int(k), "name": name, "conf": round(float(c), 3),
                        "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "w": round(x2 - x1, 1), "h": round(y2 - y1, 1)})
        return out


def aim_point(w: int, h: int, horiz_m: float, height_m: float) -> Tuple[int, int]:
    """Pixel where the inspected target appears (the follower's own formula, imported)."""
    from follower.inspection_camera import expected_pixel
    return expected_pixel(w, h, horiz_m, height_m)


def assign_roles(dets: List[dict], w: int, target_labels: Sequence[str],
                 aim: Optional[Tuple[int, int]], max_off: float = 0.3) -> Optional[int]:
    """Set det["role"] and det["aim_off"]; return the index of the target (or None)."""
    best, best_d = None, float("inf")
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = d["box"]
        d["role"] = "vehicle" if d["name"] in target_labels else "other"
        d["aim_off"] = None
        if aim is None:
            continue
        dist = math.hypot((x1 + x2) / 2 - aim[0], (y1 + y2) / 2 - aim[1])
        d["aim_off"] = round(100.0 * dist / (w / 2), 1)              # % of half the image width
        inside = x1 <= aim[0] <= x2 and y1 <= aim[1] <= y2
        if d["role"] == "vehicle" and (dist <= max_off * w / 2 or inside) and dist < best_d:
            best, best_d = i, dist
    if best is not None:
        dets[best]["role"] = "target"
    return best
