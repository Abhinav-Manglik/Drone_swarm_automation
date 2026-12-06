"""Unique people counting and crowd level (low / medium / high) with hysteresis.

UniqueCounter
    One record per real person. A confirmed track (tracking.py) is linked to a record; a NEW track
    (the person left the image and came back, or the tracker lost them) is linked to an existing
    record when that record is not already seen in this frame, lies within merge_m and was seen
    within reid_window_s. So the same person seen again on the next survey lane is not counted twice.
    Limit: a person who walks far away while out of view and comes back counts again.

CrowdLevel
    people  = unique people seen in the last window_s
    density = people in view now per 100 m2 of ground in view
    raw level = the highest level whose "enter" threshold people OR density reaches.
    Going down needs both values below the current level's "leave" thresholds (hysteresis), and any
    change is committed only after the new level has held for dwell_s (no flicker).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple


class UniqueCounter:
    def __init__(self, merge_m: float = 1.0, reid_window_s: float = 300.0):
        self.merge_m, self.reid_window_s = merge_m, reid_window_s
        self.records: List[dict] = []                 # {uid, x, y, first_t, last_t}
        self.track_to_uid: Dict[int, int] = {}

    def update(self, t: float, tracks: Sequence[Tuple[int, float, float]]) -> None:
        """tracks: (track id, x, y) of the confirmed tracks seen in this frame."""
        seen_now = set()
        for tid, x, y in tracks:
            uid = self.track_to_uid.get(tid)
            if uid is None:
                best, best_d = None, self.merge_m
                for rec in self.records:
                    if rec["uid"] in seen_now or rec["uid"] in self._active_uids(tracks, tid):
                        continue
                    if t - rec["last_t"] > self.reid_window_s:
                        continue
                    d = math.hypot(rec["x"] - x, rec["y"] - y)
                    if d <= best_d:
                        best, best_d = rec, d
                if best is None:
                    best = {"uid": len(self.records) + 1, "x": x, "y": y, "first_t": t, "last_t": t}
                    self.records.append(best)
                uid = best["uid"]
                self.track_to_uid[tid] = uid
            rec = self.records[uid - 1]
            rec["x"], rec["y"], rec["last_t"] = x, y, t
            seen_now.add(uid)

    def _active_uids(self, tracks, except_tid) -> set:
        return {self.track_to_uid[t] for t, _, _ in tracks if t != except_tid and t in self.track_to_uid}

    def total(self) -> int:
        return len(self.records)

    def recent(self, t: float, window_s: float) -> List[dict]:
        return [r for r in self.records if t - r["last_t"] <= window_s]


class Hysteresis:
    """A value that changes only after the new value has held for dwell_s."""

    def __init__(self, dwell_s: float, initial=None):
        self.dwell_s, self.value = dwell_s, initial
        self.pending, self.since = None, 0.0

    def update(self, t: float, candidate) -> bool:
        """Returns True when the committed value changed."""
        if self.value is None:
            self.value = candidate
            return True
        if candidate == self.value:
            self.pending = None
            return False
        if candidate != self.pending:
            self.pending, self.since = candidate, t
        if t - self.since >= self.dwell_s:
            self.value, self.pending = candidate, None
            return True
        return False


class CrowdLevel:
    def __init__(self, levels: Sequence[dict], dwell_s: float):
        self.levels = list(levels)
        self.names = [lv["name"] for lv in self.levels]
        self.state = Hysteresis(dwell_s, initial=None)

    def candidate(self, people: float, density: float, current: Optional[str]) -> str:
        def reaches(i, key):
            lv = self.levels[i]
            return people >= lv["people"][key] or density >= lv["density_per_100m2"][key]
        raw = max(i for i in range(len(self.levels)) if reaches(i, "enter"))
        cur = self.names.index(current) if current in self.names else 0
        if raw >= cur:
            return self.names[raw]
        # going down: stay on any level whose "leave" threshold is still reached
        keep = max([i for i in range(1, cur + 1) if reaches(i, "leave")], default=0)
        return self.names[max(raw, keep)]

    def update(self, t: float, people: float, density: float) -> Tuple[str, str, bool]:
        """(committed level, raw candidate, changed)."""
        cand = self.candidate(people, density, self.state.value)
        changed = self.state.update(t, cand)
        return self.state.value, cand, changed
