#!/usr/bin/env python3
"""Automatic YOLO labels for the leader's saved camera images (no hand labelling, no ML model).

How a box is made: the simulator knows the exact 3-D box of every vehicle and fake target
(sim/worlds/inspection_vehicles_objects.json, copied into each session), and every saved image
comes with the drone's pose at the moment it was rendered: Gazebo's TRUE pose (the camera
bridge attaches it to each frame: exact) or, for older sessions, PX4's estimate (GPS/attitude
noise: boxes can be ~1 m off). Each box's 8 corners are projected through the pinhole camera
model the leader uses for georeferencing (common/geo.py, run backwards); the smallest rectangle
around them is the label.
Objects hidden under a tree or behind a building (checked by tracing rays through the obstacle
map) are not labelled; objects cut by the image edge are labelled if enough of them is visible.

    .venv/bin/python -m tools.auto_label                 # every session in saved_images/
    .venv/bin/python -m tools.auto_label --val 0.2 --max-tilt 15

Output (rebuilt from scratch every time):
    datasets/vehicles/images/{train,val}/*.jpg   (hard links to saved_images/, no copies)
    datasets/vehicles/labels/{train,val}/*.txt   YOLO format: class cx cy w h (0..1)
    datasets/vehicles/data.yaml                  for Ultralytics:  yolo train data=.../data.yaml
    datasets/vehicles/previews/*.jpg             images with the boxes drawn: CHECK THESE
    datasets/vehicles/stats.json                 counts per class / split, skipped frames
Classes: 0 vehicle (target), 1 decoy (fake target).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from common.geo import CameraModel, _rot_x, _rot_y, _rot_z  # noqa: E402
from common.obstacles import ObstacleMap, inside  # noqa: E402

COLOURS = {0: (60, 220, 60), 1: (0, 150, 255)}     # BGR: vehicle green, decoy orange


# ---- camera geometry ---------------------------------------------------------------------------
def world_to_camera_matrix(cam: CameraModel, yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Rotation NED -> camera (x right, y down, z forward): inverse of common.geo.pixel_to_ned_offset."""
    r_fwd = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    r_body_cam = _rot_y(-math.radians(cam.mount_pitch_deg)) @ r_fwd
    r_ned_body = _rot_z(math.radians(yaw_deg)) @ _rot_y(math.radians(pitch_deg)) @ _rot_x(math.radians(roll_deg))
    return (r_ned_body @ r_body_cam).T


ENU_TO_NED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float)


def camera_from_px4(meta: dict, cam: CameraModel, om_local: ObstacleMap, cam_height_offset: float):
    """Camera centre (ENU) + rotation ENU -> camera, from PX4's estimate saved by the leader."""
    e_d, n_d = om_local.to_local(meta["lat"], meta["lon"])
    r = world_to_camera_matrix(cam, meta["yaw_deg"], meta["pitch_deg"], meta["roll_deg"]) @ ENU_TO_NED
    return np.array([e_d, n_d, meta["rel_alt_m"] + cam_height_offset]), r


def camera_from_gazebo(g: dict, cam_up: float = 0.10, cam_fwd: float = 0.0, pitch_deg: float = 90.0):
    """Camera centre + rotation from Gazebo's true model pose.

    The camera sits ``cam_fwd`` ahead of and ``cam_up`` above the model origin, looking forward
    and ``pitch_deg`` down (leader x500_mono_cam_down: 0.10 m up, 90 deg = straight down, image
    up = body forward; follower x500_inspect_cam: 0.12 m ahead, 0.22 m up, 45 deg down).
    Image right = body right in both."""
    w, x, y, z = g["qw"], g["qx"], g["qy"], g["qz"]
    rb = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])   # body FLU -> ENU
    centre = np.array([g["x"], g["y"], g["z"]]) + rb @ np.array([cam_fwd, 0.0, cam_up])
    p = math.radians(pitch_deg)
    fwd, left, up = rb[:, 0], rb[:, 1], rb[:, 2]
    axis = math.cos(p) * fwd - math.sin(p) * up
    down = -math.sin(p) * fwd - math.cos(p) * up
    r = np.stack([-left, down, axis])                        # rows: image right, image down, optical axis
    return centre, r


def project(points_enu: np.ndarray, centre_enu: Sequence[float], r_cam_enu: np.ndarray,
            cam: CameraModel) -> Tuple[np.ndarray, np.ndarray]:
    """ENU points (k x 3) -> pixels (k x 2) and depth along the optical axis (k)."""
    c = (points_enu - np.asarray(centre_enu)) @ r_cam_enu.T
    z = c[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam.cx + cam.fx * c[:, 0] / z
        v = cam.cy + cam.fy * c[:, 1] / z
    return np.stack([u, v], axis=1), z


def box_corners(o: dict) -> np.ndarray:
    """8 corners (ENU) of an object's box; yaw counter-clockwise from East (Gazebo)."""
    a = math.radians(o["yaw_deg"])
    fwd, left = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.array([o["e"], o["n"]]) + o.get("cx", 0.0) * fwd
    out = []
    for sl in (-1, 1):
        for sw in (-1, 1):
            xy = c + sl * o["length"] / 2 * fwd + sw * o["width"] / 2 * left
            for z in (0.0, o["height"]):
                out.append((xy[0], xy[1], z))
    return np.array(out)


def blocked(p0: Sequence[float], p1: Sequence[float], om: Optional[ObstacleMap], steps: int = 30) -> bool:
    """Does the straight line camera -> point pass through an obstacle (tree, building, hill)?"""
    if om is None:
        return False
    for i in range(1, steps):
        f = i / steps
        e, n, z = (p0[k] + f * (p1[k] - p0[k]) for k in range(3))
        for o in om.obstacles:
            if z < o.height and inside((e, n), o.polygon(0.0)):
                return True
    return False


def label_frame(meta: dict, objects: List[dict], cam: CameraModel, om_local: ObstacleMap,
                obst: Optional[ObstacleMap], cam_height_offset: float, min_visible: float,
                min_px: float, cam_up: float = 0.10,
                cam_fwd: float = 0.0) -> Tuple[List[Tuple[int, float, float, float, float]], int]:
    """YOLO boxes (class, x1, y1, x2, y2 in pixels) for one image, and how many objects were hidden."""
    if meta.get("gz_pose"):
        drone, r = camera_from_gazebo(meta["gz_pose"], cam_up, cam_fwd, cam.mount_pitch_deg)
    else:
        drone, r = camera_from_px4(meta, cam, om_local, cam_height_offset)
    boxes, hidden = [], 0
    for o in objects:
        px, z = project(box_corners(o), drone, r, cam)
        if np.any(z <= 0.5):                      # behind / too close to the camera
            continue
        x1, y1 = px[:, 0].min(), px[:, 1].min()
        x2, y2 = px[:, 0].max(), px[:, 1].max()
        cx1, cy1 = max(x1, 0.0), max(y1, 0.0)
        cx2, cy2 = min(x2, cam.width - 1.0), min(y2, cam.height - 1.0)
        if cx2 - cx1 < min_px or cy2 - cy1 < min_px:
            continue                              # outside the image (or a few pixels of it)
        if (cx2 - cx1) * (cy2 - cy1) < min_visible * (x2 - x1) * (y2 - y1):
            continue                              # mostly outside the image
        # hidden? rays to the top centre and the 4 top corners
        a = math.radians(o["yaw_deg"])
        top = [(o["e"] + o.get("cx", 0.0) * math.cos(a), o["n"] + o.get("cx", 0.0) * math.sin(a), o["height"])]
        top += [tuple(p) for p in box_corners(o) if p[2] > 0]
        if sum(blocked(drone, t, obst) for t in top) >= 4:
            hidden += 1
            continue
        boxes.append((o["cls"], cx1, cy1, cx2, cy2))
    return boxes, hidden


# ---- dataset -----------------------------------------------------------------------------------
def load_session(folder: str):
    with open(os.path.join(folder, "session.json")) as f:
        s = json.load(f)
    frames = []
    with open(os.path.join(folder, "frames.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    return s, frames


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", default=os.path.join(REPO, "saved_images"), help="saved sessions folder")
    p.add_argument("--out", default=os.path.join(REPO, "datasets", "vehicles"), help="dataset folder")
    p.add_argument("--obstacles", default=os.path.join(REPO, "sim", "worlds", "inspection_vehicles_obstacles.json"))
    p.add_argument("--val", type=float, default=0.2, help="fraction of images for validation")
    p.add_argument("--block", type=int, default=40, help="consecutive images kept together in one split")
    p.add_argument("--max-tilt", type=float, default=15.0,
                   help="skip images taken while tilted more (only images without Gazebo's true pose)")
    p.add_argument("--min-visible", type=float, default=0.3, help="label objects with this much inside the image")
    p.add_argument("--min-px", type=float, default=6.0, help="smallest box side, pixels")
    p.add_argument("--cam-height-offset", type=float, default=0.15,
                   help="camera height above the ground when landed (relative altitude 0), m")
    p.add_argument("--background", type=float, default=0.1, help="max fraction of images with no object")
    p.add_argument("--preview-every", type=int, default=10, help="draw the boxes on every Nth labelled image")
    a = p.parse_args()

    sessions = sorted(d for d in os.listdir(a.images) if os.path.isfile(os.path.join(a.images, d, "frames.jsonl"))) \
        if os.path.isdir(a.images) else []
    if not sessions:
        sys.exit(f"No saved sessions in {a.images} (run sim/scripts/collect_images.sh first)")
    obst = ObstacleMap.load(a.obstacles) if os.path.isfile(a.obstacles) else None
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val", "previews"):
        os.makedirs(os.path.join(a.out, sub))

    stats = {"sessions": {}, "images": {"train": 0, "val": 0}, "boxes": {"train": [0, 0], "val": [0, 0]},
             "background_images": 0, "skipped": {"tilted": 0, "background_over_cap": 0, "no_world": 0},
             "hidden_objects": 0, "pose_source": {"gazebo_true": 0, "px4_estimate": 0}}
    n_prev = 0
    for sname in sessions:
        folder = os.path.join(a.images, sname)
        session, frames = load_session(folder)
        world = session.get("world")
        if not world:
            stats["skipped"]["no_world"] += len(frames)
            print(f"{sname}: no object list in session.json (saved without --save-objects): skipped")
            continue
        c = session["camera"]
        cam = CameraModel(width=c["width"], height=c["height"], hfov_deg=c["hfov_deg"],
                          mount_pitch_deg=c["mount_pitch_deg"])
        om_local = ObstacleMap(world["origin"]["lat"], world["origin"]["lon"])
        objects = world["objects"]
        labelled, background = [], []
        for i, m in enumerate(frames):
            if not m.get("gz_pose") and max(abs(m["pitch_deg"]), abs(m["roll_deg"])) > a.max_tilt:
                stats["skipped"]["tilted"] += 1
                continue
            stats["pose_source"]["gazebo_true" if m.get("gz_pose") else "px4_estimate"] += 1
            boxes, hidden = label_frame(m, objects, cam, om_local, obst, a.cam_height_offset,
                                        a.min_visible, a.min_px, c.get("up_m", 0.10), c.get("fwd_m", 0.0))
            stats["hidden_objects"] += hidden
            (labelled if boxes else background).append((i, m, boxes))
        # keep a few background images (helps against false alarms), evenly spread
        cap = int(a.background * (len(labelled) + len(background)))
        if len(background) > cap:
            keep = set(np.linspace(0, len(background) - 1, cap).astype(int).tolist()) if cap else set()
            stats["skipped"]["background_over_cap"] += len(background) - len(keep)
            background = [b for k, b in enumerate(background) if k in keep]
        stats["background_images"] += len(background)
        per = {"images": 0, "vehicle_boxes": 0, "decoy_boxes": 0}
        val_every = max(1, round(1 / a.val)) if a.val > 0 else 0
        for i, m, boxes in sorted(labelled + background, key=lambda x: x[0]):
            split = "val" if val_every and (i // a.block) % val_every == val_every - 1 else "train"
            stem = f"{sname}_{m['file'][:-4]}"
            src = os.path.join(folder, "frames", m["file"])
            dst = os.path.join(a.out, "images", split, stem + ".jpg")
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            with open(os.path.join(a.out, "labels", split, stem + ".txt"), "w") as f:
                for cls, x1, y1, x2, y2 in boxes:
                    f.write(f"{cls} {(x1 + x2) / 2 / cam.width:.6f} {(y1 + y2) / 2 / cam.height:.6f} "
                            f"{(x2 - x1) / cam.width:.6f} {(y2 - y1) / cam.height:.6f}\n")
                    stats["boxes"][split][cls] += 1
                    per["vehicle_boxes" if cls == 0 else "decoy_boxes"] += 1
            stats["images"][split] += 1
            per["images"] += 1
            if boxes and (per["images"] % a.preview_every == 0):
                img = cv2.imread(src)
                for cls, x1, y1, x2, y2 in boxes:
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), COLOURS[cls], 2)
                    cv2.putText(img, ["vehicle", "decoy"][cls], (int(x1), max(12, int(y1) - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOURS[cls], 1, cv2.LINE_AA)
                cv2.putText(img, f"{stem}  alt {m['rel_alt_m']:.1f} m  yaw {m['yaw_deg']:.0f}  {m.get('phase', '')}",
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imwrite(os.path.join(a.out, "previews", stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                n_prev += 1
        stats["sessions"][sname] = per
        print(f"{sname}: {per['images']} images, {per['vehicle_boxes']} vehicle + {per['decoy_boxes']} decoy boxes")

    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write("# YOLO dataset made by tools/auto_label.py from the leader's images (saved_images/)\n"
                f"path: \"{a.out}\"\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n  1: decoy\n")
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    b = stats["boxes"]
    print(f"\nDATASET {os.path.relpath(a.out, REPO)}: train {stats['images']['train']} images "
          f"({b['train'][0]} vehicle, {b['train'][1]} decoy boxes), val {stats['images']['val']} images "
          f"({b['val'][0]} vehicle, {b['val'][1]} decoy boxes); {stats['background_images']} background images")
    print(f"skipped: {stats['skipped']}; objects hidden by trees/buildings: {stats['hidden_objects']}; "
          f"pose: {stats['pose_source']}")
    print(f"check the boxes: {os.path.relpath(os.path.join(a.out, 'previews'), REPO)}/ ({n_prev} images)")


if __name__ == "__main__":
    main()
