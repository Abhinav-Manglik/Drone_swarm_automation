"""The numbers behind "how the follower finds the target", for one target.

Everything is computed with the project's own functions (common/geo.py, follower_nav.orbit_waypoints,
inspection_camera.expected_pixel), so the page shows exactly what the drones compute:

  1 leader      camera model: focal length in pixels, ground size of one pixel, image footprint at the
                survey height; the pixel -> GPS formula; the target's averaged GPS (+ error to the
                real vehicle when the simulator's ground truth is known)
  2 radio       the target packet the follower receives
  3 follower    from the follower's position: distance (haversine) and bearing to the target GPS;
                its inspection height
  4 inspection  the 8 circle points (GPS, camera heading) and the aim point in the photo
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from common.geo import EARTH_RADIUS_M, bearing_deg, haversine_m

LEADER_CAM = {"width": 1280, "height": 960, "hfov_deg": 99.7}          # x500_mono_cam_down
FOLLOWER_CAM = {"width": 640, "height": 480, "hfov_deg": math.degrees(1.74), "pitch_deg": 45.0,
                "up_m": 0.22}                                            # sim/models/x500_inspect_cam
TARGET_HEIGHT_M = 0.8


def _r(v, d=2):
    return None if v is None else round(v, d)


def leader_camera(alt_m: float) -> dict:
    w, h, hfov = LEADER_CAM["width"], LEADER_CAM["height"], LEADER_CAM["hfov_deg"]
    f = (w / 2) / math.tan(math.radians(hfov / 2))
    return {"width": w, "height": h, "hfov_deg": hfov, "f_px": _r(f, 1), "alt_m": alt_m,
            "cm_per_px": _r(100 * alt_m / f, 1), "footprint_w_m": _r(w * alt_m / f, 1),
            "footprint_h_m": _r(h * alt_m / f, 1)}


def nearest_truth(truth: Sequence[Tuple[str, float, float]], lat: float, lon: float) -> Optional[dict]:
    if not truth:
        return None
    d, name, tl, tn = min((haversine_m(lat, lon, a, b), n, a, b) for n, a, b in truth)
    return {"name": name, "lat": round(tl, 7), "lon": round(tn, 7), "error_m": round(d, 2)}


def follower_leg(f_lat: float, f_lon: float, t_lat: float, t_lon: float) -> dict:
    """Distance and initial bearing from the follower to the target, with the haversine terms."""
    p1, p2 = math.radians(f_lat), math.radians(t_lat)
    dphi, dlmb = p2 - p1, math.radians(t_lon - f_lon)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    d = 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))
    north = dphi * EARTH_RADIUS_M
    east = dlmb * EARTH_RADIUS_M * math.cos(p1)
    return {"from_lat": round(f_lat, 7), "from_lon": round(f_lon, 7), "dlat_deg": round(t_lat - f_lat, 7),
            "dlon_deg": round(t_lon - f_lon, 7), "north_m": _r(north), "east_m": _r(east), "a": a,
            "distance_m": _r(d), "check_m": _r(haversine_m(f_lat, f_lon, t_lat, t_lon)),
            "bearing_deg": _r(bearing_deg(f_lat, f_lon, t_lat, t_lon), 1)}


def inspection(t_lat: float, t_lon: float, alt_m: float, radius_m: float, n: int) -> dict:
    from follower.follower_nav import orbit_waypoints
    from follower.inspection_camera import expected_pixel
    pts = orbit_waypoints(t_lat, t_lon, radius_m, n)[:-1]          # last point = first again
    w, h, hfov = FOLLOWER_CAM["width"], FOLLOWER_CAM["height"], FOLLOWER_CAM["hfov_deg"]
    f = (w / 2) / math.tan(math.radians(hfov / 2))
    h_cam = alt_m + FOLLOWER_CAM["up_m"] - TARGET_HEIGHT_M
    dep = math.degrees(math.atan2(h_cam, radius_m))
    below = dep - FOLLOWER_CAM["pitch_deg"]
    u, v = expected_pixel(w, h, radius_m, h_cam)
    return {"alt_m": alt_m, "radius_m": radius_m, "f_px": _r(f, 1), "h_cam_m": _r(h_cam),
            "depression_deg": _r(dep, 1), "below_axis_deg": _r(below, 1), "aim_u": u, "aim_v": v,
            "points": [{"k": k + 1, "lat": round(la, 7), "lon": round(lo, 7), "camera_heading_deg": round(yaw, 1),
                        "from_deg": round((yaw + 180) % 360, 1)} for k, (la, lo, yaw) in enumerate(pts)]}


def target_calc(t: dict, follower_pos: Optional[Tuple[float, float, str]], follower_alt: Optional[float],
                leader_alt: float, radius_m: float, n_views: int) -> dict:
    """All numbers for one target (t has lat, lon, follower, sightings, ...)."""
    out = {"leader": leader_camera(leader_alt)}
    if follower_pos is not None:
        out["follower"] = {**follower_leg(follower_pos[0], follower_pos[1], t["lat"], t["lon"]),
                           "from": follower_pos[2]}
    if follower_alt is not None:
        out["inspection"] = inspection(t["lat"], t["lon"], follower_alt, radius_m, n_views)
    return out
