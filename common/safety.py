"""Safety rules shared by the leader (when it allocates) and each follower (when it accepts).

Pure logic, no I/O (unit-tested in tests/test_offline.py).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from common.geo import haversine_m
from common.protocol import TargetPacket


@dataclass
class SafetyConfig:
    max_age_s: float = 5.0
    min_conf: float = 0.5
    fence_radius_m: float = 150.0      # target must be within this of the fence centre
    max_range_m: float = 200.0         # max follower->target distance
    base_alt_m: float = 15.0           # relative altitude of follower index 0
    alt_sep_m: float = 5.0             # extra altitude per follower index
    min_sep_m: float = 5.0             # min vertical separation from the leader
    alt_tol_m: float = 0.5             # leader altitude wobble accepted around min_sep_m
    max_alt_m: float = 60.0            # hard ceiling (relative altitude)
    dedupe_m: float = 5.0              # same target if closer than this to a handled one


def cruise_altitude(index: int, leader_rel_alt_m: Optional[float], cfg: SafetyConfig) -> Optional[float]:
    """Relative altitude this follower should fly at, or None if no safe one exists."""
    alt = cfg.base_alt_m + index * cfg.alt_sep_m
    # A leader holding 25 m reports 24.8-25.2 m: a 20 m layer still counts as 5 m below it.
    if leader_rel_alt_m is not None and abs(alt - leader_rel_alt_m) < cfg.min_sep_m - cfg.alt_tol_m:
        # Move to whichever side of the leader keeps us inside the ceiling.
        above = leader_rel_alt_m + cfg.min_sep_m
        below = leader_rel_alt_m - cfg.min_sep_m
        if above <= cfg.max_alt_m:
            alt = above
        elif below >= 5.0:
            alt = below
        else:
            return None
    return alt if alt <= cfg.max_alt_m else None


def check_target(
    pkt: TargetPacket,
    follower_lat: float,
    follower_lon: float,
    fence_lat: float,
    fence_lon: float,
    index: int,
    cfg: SafetyConfig,
    handled: List[Tuple[float, float]],
    now: Optional[float] = None,
) -> Tuple[bool, str, Optional[float]]:
    """Return (ok, reason, relative_cruise_altitude_m)."""
    now = time.time() if now is None else now
    if now - pkt.ts > cfg.max_age_s:
        return False, f"stale packet ({now - pkt.ts:.1f}s)", None
    if pkt.confidence < cfg.min_conf:
        return False, f"low confidence {pkt.confidence:.2f}", None
    d_fence = haversine_m(pkt.lat, pkt.lon, fence_lat, fence_lon)
    if d_fence > cfg.fence_radius_m:
        return False, f"outside geofence ({d_fence:.0f} m > {cfg.fence_radius_m:.0f} m)", None
    d_me = haversine_m(pkt.lat, pkt.lon, follower_lat, follower_lon)
    if d_me > cfg.max_range_m:
        return False, f"too far from follower ({d_me:.0f} m)", None
    for hlat, hlon in handled:
        if haversine_m(pkt.lat, pkt.lon, hlat, hlon) < cfg.dedupe_m:
            return False, "duplicate of handled target", None
    alt = cruise_altitude(index, pkt.leader_rel_alt_m, cfg)
    if alt is None:
        return False, "no safe altitude separation from leader", None
    return True, "ok", alt


