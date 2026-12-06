"""Drone-to-drone conflict prediction + right-of-way (pure functions).

Every drone's position and velocity is shared (followers -> leader in heartbeats, leader ->
everyone in ``traffic`` messages, several times a second). Each follower checks the others:

* closest point of approach (CPA) within the next ``lookahead_s`` seconds, assuming both keep
  their current velocity (horizontal plane), and the vertical gap at that moment;
* a CONFLICT is a predicted horizontal distance < ``sep_h`` while the vertical gap < ``sep_v``
  (or the two are already that close now);
* RIGHT OF WAY: leader (id -1) > F0 > F1 > ...  The lower-priority drone yields (stops and
  waits); the other one keeps going. If it has to wait too long it re-plans around the other.

Positions are (east, north, up) metres in a shared local frame, velocities (ve, vn, vu) m/s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

Vec3 = Tuple[float, float, float]
LEADER_ID = -1


@dataclass
class Track:
    """Another drone as last reported."""

    drone_id: int
    pos: Vec3              # east, north, up (m)
    vel: Vec3              # ve, vn, vu (m/s)
    t: float               # time of the report

    def at(self, now: float) -> Vec3:
        """Position extrapolated to ``now`` (reports are up to a few hundred ms old)."""
        dt = max(0.0, min(now - self.t, 2.0))
        return tuple(p + v * dt for p, v in zip(self.pos, self.vel))  # type: ignore


def name_of(drone_id: int) -> str:
    return "leader" if drone_id == LEADER_ID else f"F{drone_id}"


def has_priority(a: int, b: int) -> bool:
    """True if drone ``a`` has right of way over drone ``b`` (leader first, then lower index)."""
    return a < b          # LEADER_ID = -1 < 0 < 1 < ...


def cpa(p1: Vec3, v1: Vec3, p2: Vec3, v2: Vec3, horizon_s: float) -> Tuple[float, float, float]:
    """Closest horizontal approach within [0, horizon]: (t, horizontal distance, vertical gap)."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dvx, dvy = v2[0] - v1[0], v2[1] - v1[1]
    vv = dvx * dvx + dvy * dvy
    t = 0.0 if vv < 1e-9 else max(0.0, min(horizon_s, -(dx * dvx + dy * dvy) / vv))
    d_h = math.hypot(dx + dvx * t, dy + dvy * t)
    d_v = abs((p2[2] + v2[2] * t) - (p1[2] + v1[2] * t))
    return t, d_h, d_v


def conflict(p1: Vec3, v1: Vec3, p2: Vec3, v2: Vec3, sep_h: float = 2.5, sep_v: float = 2.0,
             lookahead_s: float = 4.0) -> Optional[Tuple[float, float, float]]:
    """(t, d_h, d_v) of a predicted loss of separation, or None.

    Also checks the vertical gap NOW and at the end of the look-ahead, so a drone climbing or
    descending through another's altitude right above/below it is caught.
    """
    for t, d_h, d_v in (cpa(p1, v1, p2, v2, lookahead_s),):
        if d_h < sep_h and d_v < sep_v:
            return t, d_h, d_v
    # vertical crossing while horizontally close (CPA in the plane may be "now")
    for t in (0.0, lookahead_s / 2, lookahead_s):
        a = [p + v * t for p, v in zip(p1, v1)]
        b = [p + v * t for p, v in zip(p2, v2)]
        d_h, d_v = math.hypot(b[0] - a[0], b[1] - a[1]), abs(b[2] - a[2])
        if d_h < sep_h and d_v < sep_v:
            return t, d_h, d_v
    return None


def must_yield(me: int, my_pos: Vec3, my_vel: Vec3, others: Iterable[Track], now: float,
               sep_h: float = 2.5, sep_v: float = 2.0, lookahead_s: float = 4.0,
               max_age_s: float = 2.0) -> Optional[Tuple[Track, float, float, float]]:
    """The higher-priority drone this one must give way to (and the predicted t, d_h, d_v)."""
    worst = None
    for o in others:
        if o.drone_id == me or now - o.t > max_age_s or not has_priority(o.drone_id, me):
            continue
        c = conflict(my_pos, my_vel, o.at(now), o.vel, sep_h, sep_v, lookahead_s)
        if c is not None and (worst is None or c[1] < worst[2]):
            worst = (o, *c)
    return worst


class SeparationLog:
    """Closest approach between every pair of drones over a mission (metrics)."""

    def __init__(self):
        self.min_3d: Dict[Tuple[int, int], Tuple[float, float, float, float]] = {}   # pair -> (d3, dh, dv, t)

    def update(self, positions: Dict[int, Vec3], t: float) -> None:
        ids = sorted(positions)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                pa, pb = positions[a], positions[b]
                dh = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                dv = abs(pb[2] - pa[2])
                d3 = math.hypot(dh, dv)
                if (a, b) not in self.min_3d or d3 < self.min_3d[(a, b)][0]:
                    self.min_3d[(a, b)] = (d3, dh, dv, t)

    def closest(self) -> Optional[Tuple[Tuple[int, int], Tuple[float, float, float, float]]]:
        if not self.min_3d:
            return None
        return min(self.min_3d.items(), key=lambda kv: kv[1][0])
