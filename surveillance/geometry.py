"""Image pixel -> ground position (metres East/North), from Gazebo's true drone pose.

The camera bridges send the drone's exact pose with every frame (gz_camera_bridge.py --with-pose).
The camera geometry is the project's own (tools/auto_label.camera_from_gazebo and project(), used
to make the training labels), here run in reverse: pixel -> ray -> where the ray meets the
horizontal plane at the object's height.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from common.geo import CameraModel


def camera(src: dict) -> CameraModel:
    return CameraModel(width=src["width"], height=src["height"], hfov_deg=src["hfov_deg"],
                       mount_pitch_deg=src["pitch_deg"])


def camera_pose(meta: dict, src: dict):
    """(camera centre ENU, rotation rows: image right, image down, optical axis) from a frame's pose."""
    from tools.auto_label import camera_from_gazebo
    return camera_from_gazebo(meta, src.get("cam_up_m", 0.10), src.get("cam_fwd_m", 0.0), src["pitch_deg"])


def pixel_to_ground(u: float, v: float, centre: np.ndarray, r: np.ndarray, cam: CameraModel,
                    z_plane: float = 0.0) -> Optional[Tuple[float, float]]:
    """East, North (m) where the ray through pixel (u, v) meets the plane z = z_plane (None: above it)."""
    d_cam = np.array([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, 1.0])
    d = r.T @ d_cam                                    # camera -> ENU
    if d[2] >= -1e-6:                                  # ray does not go down
        return None
    t = (z_plane - centre[2]) / d[2]
    if t <= 0:
        return None
    p = centre + t * d
    return float(p[0]), float(p[1])


def footprint(centre: np.ndarray, r: np.ndarray, cam: CameraModel, max_range_m: float = 200.0) -> List[Tuple[float, float]]:
    """Ground polygon seen by the camera (corners; rays near the horizon are cut at max_range_m)."""
    pts = []
    for u, v in ((0, 0), (cam.width, 0), (cam.width, cam.height), (0, cam.height)):
        g = pixel_to_ground(u, v, centre, r, cam)
        if g is None or math.hypot(g[0] - centre[0], g[1] - centre[1]) > max_range_m:
            d = r.T @ np.array([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, 1.0])
            h = math.hypot(d[0], d[1]) or 1.0
            g = (centre[0] + d[0] / h * max_range_m, centre[1] + d[1] / h * max_range_m)
        pts.append(g)
    return pts


def polygon_area(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    return abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))) / 2.0


def hull_area_with_margin(points: Sequence[Tuple[float, float]], margin: float) -> float:
    """Area (m2) of the convex hull of the points grown by `margin` metres on every side."""
    import cv2
    disc = math.pi * margin * margin
    if len(points) < 3:
        if len(points) == 2:
            (x1, y1), (x2, y2) = points
            return disc + 2 * margin * math.hypot(x2 - x1, y2 - y1)
        return disc if points else 0.0
    hull = cv2.convexHull(np.asarray(points, dtype=np.float32))
    return float(cv2.contourArea(hull) + cv2.arcLength(hull, True) * margin + disc)
