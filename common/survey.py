"""Area-search (survey) planning for the leader's downward camera.

Pure functions, no I/O, so they are easy to test and to reuse.

The leader flies a *lawnmower* (boustrophedon) pattern: straight lanes running
North-South, stepping East between lanes, alternating direction:

        N  ^   lane1   lane2   lane3
           |   ^ |     | ^     ^ |
           |   | |     | |     | |
           |   | v-----v |     | v ...
           |   |         |-----|
           +------------------------> E

Lane spacing comes from the camera's ground footprint so neighbouring lanes
overlap by ``overlap`` (default 30 %), i.e. nothing in the area is missed.

Area coordinates are metres East/North of the leader's *home* (take-off point).
In ``inspection_world.sdf`` the leader spawns at the world origin, so these are
the same as Gazebo x/y.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from common.geo import enu_to_gps


@dataclass(frozen=True)
class SearchArea:
    """Axis-aligned rectangle in metres relative to home (East, North)."""

    e_min: float
    n_min: float
    e_max: float
    n_max: float

    def __post_init__(self) -> None:
        if not (self.e_max > self.e_min and self.n_max > self.n_min):
            raise ValueError(f"empty search area: {self}")

    @classmethod
    def parse(cls, text: str) -> "SearchArea":
        """Parse ``"E_MIN,N_MIN,E_MAX,N_MAX"`` (metres from home)."""
        parts = [float(x) for x in text.split(",")]
        if len(parts) != 4:
            raise ValueError("search area must be E_MIN,N_MIN,E_MAX,N_MAX")
        return cls(*parts)

    @property
    def width_m(self) -> float:
        return self.e_max - self.e_min

    @property
    def height_m(self) -> float:
        return self.n_max - self.n_min


def ground_footprint_m(alt_m: float, hfov_deg: float, width_px: int, height_px: int) -> Tuple[float, float]:
    """(across, along) ground size seen by a *nadir* camera at ``alt_m`` above flat ground.

    ``across`` = image width direction, ``along`` = image height direction.
    With the leader's camera (image top = drone nose) and the drone facing North,
    ``across`` is East-West and ``along`` is North-South.
    """
    if alt_m <= 0:
        raise ValueError("altitude must be > 0")
    half_h = math.radians(hfov_deg) / 2.0
    across = 2.0 * alt_m * math.tan(half_h)
    # square pixels: tan(vfov/2) = tan(hfov/2) * H / W
    along = 2.0 * alt_m * math.tan(half_h) * height_px / width_px
    return across, along


def lane_spacing_m(alt_m: float, hfov_deg: float, width_px: int, height_px: int, overlap: float) -> float:
    """Distance between neighbouring lanes so their image strips overlap by ``overlap``."""
    if not 0.0 <= overlap < 0.9:
        raise ValueError("overlap must be within 0 .. 0.9")
    across, _ = ground_footprint_m(alt_m, hfov_deg, width_px, height_px)
    return across * (1.0 - overlap)


def lawnmower_ne(area: SearchArea, spacing_m: float) -> List[Tuple[float, float]]:
    """Waypoints (east, north) of a N-S lawnmower covering ``area``.

    Lanes are spread evenly so that the outer strips reach the area border:
    n_lanes = ceil(width / spacing), lane i sits at e_min + (i + 0.5) * width / n_lanes.
    Each lane contributes two waypoints (its two ends), alternating direction.
    """
    if spacing_m <= 0:
        raise ValueError("spacing must be > 0")
    n_lanes = max(1, math.ceil(area.width_m / spacing_m - 1e-9))
    step = area.width_m / n_lanes
    pts: List[Tuple[float, float]] = []
    for i in range(n_lanes):
        e = area.e_min + (i + 0.5) * step
        ends = (area.n_min, area.n_max) if i % 2 == 0 else (area.n_max, area.n_min)
        pts.extend((e, n) for n in ends)
    return pts


@dataclass
class SurveyPlan:
    waypoints: List[Tuple[float, float]]      # (lat, lon)
    waypoints_ne: List[Tuple[float, float]]   # (east, north) metres from home
    n_lanes: int
    spacing_m: float
    footprint_m: Tuple[float, float]          # (across, along)
    length_m: float                           # path length from first to last waypoint

    def summary(self) -> str:
        return (f"{self.n_lanes} lanes, spacing {self.spacing_m:.1f} m, camera footprint "
                f"{self.footprint_m[0]:.0f} x {self.footprint_m[1]:.0f} m, path {self.length_m:.0f} m")


def plan_survey(home_lat: float, home_lon: float, area: SearchArea, alt_m: float,
                hfov_deg: float, width_px: int, height_px: int, overlap: float = 0.3) -> SurveyPlan:
    """Full survey plan in GPS coordinates."""
    spacing = lane_spacing_m(alt_m, hfov_deg, width_px, height_px, overlap)
    ne = lawnmower_ne(area, spacing)
    length = sum(math.hypot(e2 - e1, n2 - n1) for (e1, n1), (e2, n2) in zip(ne, ne[1:]))
    gps = [enu_to_gps(home_lat, home_lon, e, n) for e, n in ne]
    return SurveyPlan(gps, ne, len(ne) // 2, area.width_m / (len(ne) // 2),
                      ground_footprint_m(alt_m, hfov_deg, width_px, height_px), length)


def covers(plan: SurveyPlan, east_m: float, north_m: float) -> bool:
    """True if a ground point (metres from home) is inside some lane's camera strip."""
    half_across = plan.footprint_m[0] / 2.0
    half_along = plan.footprint_m[1] / 2.0
    for (e1, n1), (e2, n2) in zip(plan.waypoints_ne[::2], plan.waypoints_ne[1::2]):
        lo, hi = min(n1, n2) - half_along, max(n1, n2) + half_along
        if abs(east_m - e1) <= half_across and lo <= north_m <= hi:
            return True
    return False


if __name__ == "__main__":  # quick look: python -m common.survey
    p = plan_survey(47.397971057728974, 8.546163739800146, SearchArea(-40, -60, 80, 50),
                    25.0, math.degrees(1.74), 1280, 960)
    print(p.summary())
    for (e, n), (lat, lon) in zip(p.waypoints_ne, p.waypoints):
        print(f"  E{e:+7.1f} N{n:+7.1f}  ->  {lat:.7f}, {lon:.7f}")
    for name, e, n in (("target_red", 30, 10), ("decoy_blue", -20, 25), ("target_far", 60, -40)):
        print(f"  {name:11s} covered: {covers(p, e, n)}")
