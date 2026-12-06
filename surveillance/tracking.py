"""Object tracking on the ground (metres), with speed and a moving / stopped state.

Every detection has a ground position (surveillance/geometry.py: from the drone's true pose, so
the drone's own motion is already removed; video sources: pixels x metres per pixel). A track is
the same object from frame to frame:

    predict  each track's position now = last position + its velocity x elapsed time
    match    detections to predictions, nearest first, within gate_m and the same class
    new      a detection with no track starts one; it is CONFIRMED after min_hits matches
    drop     a track not matched for max_missed_s is ended

Speed = distance between the first and last position in the last speed_window_s, divided by the
time. Moving / stopped uses two thresholds (hysteresis): it becomes moving above moving_above_mps
(2 updates in a row) and stopped again only below stopped_below_mps.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple


@dataclass
class Track:
    id: int
    cls: str
    pts: Deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=64))   # (t, x, y)
    hits: int = 0
    last_t: float = 0.0
    box: Optional[List[float]] = None
    conf: float = 0.0
    speed: float = 0.0
    heading_deg: Optional[float] = None
    moving: bool = False
    measured: bool = False            # enough history for a speed
    _fast: int = 0
    matched_now: bool = False

    @property
    def xy(self) -> Tuple[float, float]:
        return self.pts[-1][1], self.pts[-1][2]


class GroundTracker:
    def __init__(self, gate_m: float = 2.0, min_hits: int = 3, max_missed_s: float = 2.0,
                 speed_window_s: float = 1.0, moving_above_mps: float = 1.0, stopped_below_mps: float = 0.5):
        self.gate_m, self.min_hits, self.max_missed_s = gate_m, min_hits, max_missed_s
        self.speed_window_s = speed_window_s
        self.moving_above, self.stopped_below = moving_above_mps, stopped_below_mps
        self.tracks: Dict[int, Track] = {}
        self._next = 1

    def _velocity(self, tr: Track) -> Tuple[float, float]:
        if len(tr.pts) < 2:
            return 0.0, 0.0
        t1, x1, y1 = tr.pts[-1]
        old = [p for p in tr.pts if t1 - p[0] <= self.speed_window_s]
        t0, x0, y0 = old[0] if len(old) >= 2 else tr.pts[-2]
        dt = t1 - t0
        return ((x1 - x0) / dt, (y1 - y0) / dt) if dt > 1e-3 else (0.0, 0.0)

    def update(self, t: float, dets: Sequence[dict]) -> List[int]:
        """dets: dicts with "xy" (x, y metres), "cls", optional "box", "conf". Returns a track id per det."""
        for tr in self.tracks.values():
            tr.matched_now = False
        preds = {}
        for tid, tr in self.tracks.items():
            vx, vy = self._velocity(tr)
            dt = t - tr.last_t
            preds[tid] = (tr.xy[0] + vx * dt, tr.xy[1] + vy * dt)
        pairs = []
        for i, d in enumerate(dets):
            for tid, (px, py) in preds.items():
                if self.tracks[tid].cls != d["cls"]:
                    continue
                dist = math.hypot(d["xy"][0] - px, d["xy"][1] - py)
                if dist <= self.gate_m:
                    pairs.append((dist, i, tid))
        pairs.sort()
        ids: List[Optional[int]] = [None] * len(dets)
        used = set()
        for _, i, tid in pairs:
            if ids[i] is None and tid not in used:
                ids[i] = tid
                used.add(tid)
        for i, d in enumerate(dets):
            if ids[i] is None:
                ids[i], self._next = self._next, self._next + 1
                self.tracks[ids[i]] = Track(id=ids[i], cls=d["cls"])
            tr = self.tracks[ids[i]]
            tr.pts.append((t, float(d["xy"][0]), float(d["xy"][1])))
            tr.hits += 1
            tr.last_t = t
            tr.box, tr.conf, tr.matched_now = d.get("box"), d.get("conf", 0.0), True
            self._motion(tr)
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_t > self.max_missed_s]:
            del self.tracks[tid]
        return [int(x) for x in ids]

    def _motion(self, tr: Track) -> None:
        span = tr.pts[-1][0] - tr.pts[0][0]
        if span < 0.5 * self.speed_window_s:              # not enough history for a speed yet
            return
        vx, vy = self._velocity(tr)
        tr.measured = True
        tr.speed = math.hypot(vx, vy)
        tr.heading_deg = (math.degrees(math.atan2(vx, vy)) % 360) if tr.speed > 0.2 else tr.heading_deg
        if not tr.moving:
            tr._fast = tr._fast + 1 if tr.speed > self.moving_above else 0
            if tr._fast >= 2:
                tr.moving = True
        elif tr.speed < self.stopped_below:
            tr.moving, tr._fast = False, 0

    def confirmed(self) -> List[Track]:
        return [tr for tr in self.tracks.values() if tr.hits >= self.min_hits]

    def visible(self) -> List[Track]:
        """Confirmed tracks seen in the latest update."""
        return [tr for tr in self.confirmed() if tr.matched_now]
