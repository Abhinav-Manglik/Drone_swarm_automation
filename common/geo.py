"""Geodesy + camera georeferencing helpers (no third-party deps except numpy).

Conventions
-----------
* Latitude/longitude in decimal degrees (WGS84, spherical approximation).
* Bearings are degrees clockwise from true North, range [0, 360).
* Local frames: NED = (north, east, down) metres; ENU = (east, north, up).
* Camera frame (OpenCV-style): x right, y down, z forward (optical axis).
* Body frame: FRD = x forward, y right, z down (PX4/MAVSDK convention).
* Yaw/pitch/roll are MAVSDK ``attitude_euler`` degrees (yaw 0 = North,
  positive clockwise; pitch positive nose-up; roll positive right-wing-down).

The spherical model is accurate to ~0.3 % — far better than the errors from
pixel noise and altitude uncertainty for the distances used here (< 1 km).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


# --------------------------------------------------------------------------
# Basic geodesy
# --------------------------------------------------------------------------
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two lat/lon points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing (deg, 0=N, clockwise) from point 1 to point 2."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlmb = math.radians(lon2 - lon1)
    y = math.sin(dlmb) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlmb)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def destination_point(lat: float, lon: float, bearing: float, distance_m: float) -> Tuple[float, float]:
    """Point reached by travelling ``distance_m`` along ``bearing`` from (lat, lon)."""
    d = distance_m / EARTH_RADIUS_M
    b = math.radians(bearing)
    p1, l1 = math.radians(lat), math.radians(lon)
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(b))
    l2 = l1 + math.atan2(math.sin(b) * math.sin(d) * math.cos(p1),
                         math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 540.0) % 360.0 - 180.0


def offset_ne(lat: float, lon: float, north_m: float, east_m: float) -> Tuple[float, float]:
    """Lat/lon after moving ``north_m`` / ``east_m`` metres from (lat, lon)."""
    dist = math.hypot(north_m, east_m)
    if dist == 0.0:
        return lat, lon
    brg = (math.degrees(math.atan2(east_m, north_m)) + 360.0) % 360.0
    return destination_point(lat, lon, brg, dist)


def enu_to_gps(origin_lat: float, origin_lon: float, east_m: float, north_m: float) -> Tuple[float, float]:
    """Convert Gazebo world ENU (x=east, y=north) to lat/lon for a given world origin.

    Use this to compute the GPS ground truth of a target placed in the SDF world
    (the world origin is the ``<spherical_coordinates>`` lat/lon).
    """
    return offset_ne(origin_lat, origin_lon, north_m, east_m)


# --------------------------------------------------------------------------
# Camera georeferencing
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera description.

    width/height: image size in pixels.
    hfov_deg:     horizontal field of view in degrees (Gazebo x500_mono_cam ≈ 99.7°,
                  i.e. 1.74 rad — verify in the model's SDF).
    mount_pitch_deg: camera tilt below the horizon relative to the airframe;
                  90 = straight down (nadir), 0 = looking forward. PX4's
                  ``x500_mono_cam`` is forward-looking, hence default 0.
    """

    width: int = 1280
    height: int = 960
    hfov_deg: float = 99.7
    mount_pitch_deg: float = 0.0

    @property
    def fx(self) -> float:
        return (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    @property
    def fy(self) -> float:  # square pixels assumed
        return self.fx

    @property
    def cx(self) -> float:
        return self.width / 2.0

    @property
    def cy(self) -> float:
        return self.height / 2.0


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def pixel_to_ned_offset(
    u: float,
    v: float,
    cam: CameraModel,
    altitude_agl_m: float,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> Tuple[float, float]:
    """Project pixel (u, v) onto flat ground; return (north_m, east_m) from the drone.

    Raises ValueError if the pixel's ray does not hit the ground (points at/above
    the horizon) or altitude is non-positive.
    """
    if altitude_agl_m <= 0.0:
        raise ValueError("altitude_agl_m must be > 0")

    # 1) Ray in camera frame (x right, y down, z forward), un-normalised.
    ray_cam = np.array([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, 1.0])

    # 2) Camera -> body (FRD). Start with a forward-looking camera:
    #    cam z -> body x, cam x -> body y, cam y -> body z.
    r_fwd = np.array([[0, 0, 1],
                      [1, 0, 0],
                      [0, 1, 0]], dtype=float)
    #    Then pitch the camera down by mount_pitch (rotation about body y by -theta).
    r_body_cam = _rot_y(-math.radians(cam.mount_pitch_deg)) @ r_fwd

    # 3) Body -> NED using the aircraft attitude (yaw-pitch-roll, ZYX).
    r_ned_body = (_rot_z(math.radians(yaw_deg))
                  @ _rot_y(math.radians(pitch_deg))
                  @ _rot_x(math.radians(roll_deg)))

    d_ned = r_ned_body @ r_body_cam @ ray_cam
    if d_ned[2] <= 1e-6:
        raise ValueError("pixel ray does not intersect the ground (at/above horizon)")

    # 4) Intersect with the ground plane `altitude_agl_m` below the drone.
    t = altitude_agl_m / d_ned[2]
    return float(t * d_ned[0]), float(t * d_ned[1])


def pixel_to_gps(
    u: float,
    v: float,
    cam: CameraModel,
    drone_lat: float,
    drone_lon: float,
    altitude_agl_m: float,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> Tuple[float, float]:
    """Georeference an image pixel to (lat, lon) assuming flat ground.

    ``altitude_agl_m`` is height above the ground at the target. With PX4 SITL
    on flat terrain, MAVSDK ``position().relative_altitude_m`` (height above the
    takeoff point) is a good stand-in.
    """
    north, east = pixel_to_ned_offset(u, v, cam, altitude_agl_m, yaw_deg, pitch_deg, roll_deg)
    return offset_ne(drone_lat, drone_lon, north, east)


def bbox_center(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float]:
    """Pixel centre of an xyxy bounding box."""
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


# --------------------------------------------------------------------------
# Geofence
# --------------------------------------------------------------------------
def inside_geofence(lat: float, lon: float, center_lat: float, center_lon: float, radius_m: float) -> bool:
    """True if (lat, lon) lies within ``radius_m`` of the fence centre."""
    return haversine_m(lat, lon, center_lat, center_lon) <= radius_m


if __name__ == "__main__":  # tiny self-test:  python -m common.geo
    # 1) Haversine: 0.001 deg latitude ~ 111.19 m
    assert abs(haversine_m(47.0, 8.0, 47.001, 8.0) - 111.19) < 0.5
    # 2) Bearing due east
    assert abs(bearing_deg(47.0, 8.0, 47.0, 8.1) - 90.0) < 0.1
    # 3) offset round trip
    la, lo = offset_ne(47.0, 8.0, 30.0, 40.0)
    assert abs(haversine_m(47.0, 8.0, la, lo) - 50.0) < 0.05
    # 4) Nadir camera, yaw 0, image centre -> directly below
    cam = CameraModel(mount_pitch_deg=90.0)
    n, e = pixel_to_ned_offset(cam.cx, cam.cy, cam, 20.0, 0.0)
    assert abs(n) < 1e-6 and abs(e) < 1e-6
    # 5) Nadir, yaw 0: pixel right of centre -> East; pixel above centre -> North
    n, e = pixel_to_ned_offset(cam.cx + cam.fx, cam.cy, cam, 20.0, 0.0)
    assert abs(e - 20.0) < 1e-6 and abs(n) < 1e-6
    n, e = pixel_to_ned_offset(cam.cx, cam.cy - cam.fy, cam, 20.0, 0.0)
    assert abs(n - 20.0) < 1e-6 and abs(e) < 1e-6
    # 6) Yaw 90 (facing East): image-up now points East
    n, e = pixel_to_ned_offset(cam.cx, cam.cy - cam.fy, cam, 20.0, 90.0)
    assert abs(e - 20.0) < 1e-6 and abs(n) < 1e-6
    # 7) Forward camera (pitch 0), yaw 0, 45 deg below horizon at 20 m AGL -> 20 m North
    cam_f = CameraModel(mount_pitch_deg=0.0)
    n, e = pixel_to_ned_offset(cam_f.cx, cam_f.cy + cam_f.fy, cam_f, 20.0, 0.0)
    assert abs(n - 20.0) < 1e-6 and abs(e) < 1e-6
    print("common.geo self-test OK")
