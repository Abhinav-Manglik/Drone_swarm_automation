#!/usr/bin/env python3
"""Generate the "town" world: inspection_multi + buildings, trees and a lamp post.

One source of truth for three files (run again after editing OBSTACLES):
    sim/worlds/inspection_town.sdf             Gazebo world (targets identical to inspection_multi)
    sim/worlds/inspection_town_obstacles.json  obstacle map used by the drones for avoidance
    sim/worlds/inspection_town_targets.json    ground truth (copy of inspection_multi's)

Run:  .venv/bin/python sim/worlds/make_town.py

Layout (metres East/North of the leader's home; followers start at (0, 3), (0, 6)):
  * buildings stand ON the straight lines from home to the targets, so followers cruising
    at 15 m / 20 m must fly around them (all stay below the leader's 25 m survey height);
  * trees and a lamp post stand next to targets, inside the 6 m inspection circle + margin,
    so some low inspection viewpoints must be skipped;
  * nothing is red (the target detector looks for red).
"""

from __future__ import annotations

import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_WORLD = "inspection_multi"
NAME = "inspection_town"

# kind, name, east, north, size / radius, height, yaw(deg), colour (r, g, b)
OBSTACLES = [
    # Buildings: boxes (size_e x size_n), roof = height.
    {"kind": "box", "name": "office_block", "e": 15.0, "n": 18.0, "size_e": 10.0, "size_n": 8.0,
     "height": 20.0, "yaw_deg": 0.0, "rgb": [0.62, 0.64, 0.68]},          # blocks home -> target_pair
    {"kind": "box", "name": "warehouse", "e": 45.0, "n": -15.0, "size_e": 16.0, "size_n": 10.0,
     "height": 14.0, "yaw_deg": 0.0, "rgb": [0.78, 0.74, 0.62]},          # target_red -> target_far
    {"kind": "box", "name": "apartments", "e": -15.0, "n": -20.0, "size_e": 8.0, "size_n": 8.0,
     "height": 18.0, "yaw_deg": 20.0, "rgb": [0.55, 0.60, 0.70]},         # home -> target_west
    # Trees: trunk + round canopy; the obstacle is the canopy cylinder from the ground up.
    {"kind": "tree", "name": "tree_red_east", "e": 37.5, "n": 11.0, "radius": 2.5, "height": 10.0},
    {"kind": "tree", "name": "tree_west", "e": -36.0, "n": -40.0, "radius": 2.5, "height": 9.0},
    {"kind": "tree", "name": "tree_park_1", "e": 8.0, "n": -12.0, "radius": 3.0, "height": 11.0},
    {"kind": "tree", "name": "tree_park_2", "e": -12.0, "n": 34.0, "radius": 2.5, "height": 10.0},
    {"kind": "tree", "name": "tree_far_north", "e": 64.0, "n": -33.0, "radius": 2.5, "height": 9.0},
    # Lamp post (thin, tall) next to target_pair.
    {"kind": "pole", "name": "lamp_post", "e": 46.0, "n": 27.0, "radius": 0.25, "height": 12.0},
]


def _material(rgb) -> str:
    r, g, b = rgb
    return (f"<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>"
            f"<specular>0.1 0.1 0.1 1</specular></material>")


def sdf_model(o: dict) -> str:
    n, e, h = o["n"], o["e"], o["height"]
    if o["kind"] == "box":
        yaw = math.radians(o.get("yaw_deg", 0.0))
        sx, sy = o["size_e"], o["size_n"]
        roof = _material([0.35, 0.36, 0.38])
        win = _material([0.25, 0.32, 0.42])
        # Body + darker roof slab + a band of "windows" on each long side (visual only).
        return f"""
    <model name="{o['name']}">
      <static>true</static>
      <pose>{e} {n} 0 0 0 {yaw:.4f}</pose>
      <link name="link">
        <collision name="c"><pose>0 0 {h / 2} 0 0 0</pose><geometry><box><size>{sx} {sy} {h}</size></box></geometry></collision>
        <visual name="body"><pose>0 0 {h / 2} 0 0 0</pose><geometry><box><size>{sx} {sy} {h}</size></box></geometry>{_material(o['rgb'])}</visual>
        <visual name="roof"><pose>0 0 {h + 0.15} 0 0 0</pose><geometry><box><size>{sx + 0.4} {sy + 0.4} 0.3</size></box></geometry>{roof}</visual>
        <visual name="win_n"><pose>0 {sy / 2 + 0.02} {h * 0.6} 0 0 0</pose><geometry><box><size>{sx * 0.8} 0.05 {h * 0.5}</size></box></geometry>{win}</visual>
        <visual name="win_s"><pose>0 {-sy / 2 - 0.02} {h * 0.6} 0 0 0</pose><geometry><box><size>{sx * 0.8} 0.05 {h * 0.5}</size></box></geometry>{win}</visual>
      </link>
    </model>"""
    if o["kind"] == "tree":
        r = o["radius"]
        trunk_h = h * 0.45
        return f"""
    <model name="{o['name']}">
      <static>true</static>
      <pose>{e} {n} 0 0 0 0</pose>
      <link name="link">
        <collision name="trunk_c"><pose>0 0 {trunk_h / 2} 0 0 0</pose><geometry><cylinder><radius>0.3</radius><length>{trunk_h}</length></cylinder></geometry></collision>
        <collision name="canopy_c"><pose>0 0 {h - r} 0 0 0</pose><geometry><sphere><radius>{r}</radius></sphere></geometry></collision>
        <visual name="trunk"><pose>0 0 {trunk_h / 2} 0 0 0</pose><geometry><cylinder><radius>0.3</radius><length>{trunk_h}</length></cylinder></geometry>{_material([0.33, 0.30, 0.24])}</visual>
        <visual name="canopy"><pose>0 0 {h - r} 0 0 0</pose><geometry><sphere><radius>{r}</radius></sphere></geometry>{_material([0.13, 0.33, 0.12])}</visual>
        <visual name="canopy2"><pose>0 0 {h - 1.6 * r} 0 0 0</pose><geometry><sphere><radius>{r * 0.85}</radius></sphere></geometry>{_material([0.16, 0.38, 0.14])}</visual>
      </link>
    </model>"""
    if o["kind"] == "pole":
        r = o["radius"]
        return f"""
    <model name="{o['name']}">
      <static>true</static>
      <pose>{e} {n} 0 0 0 0</pose>
      <link name="link">
        <collision name="c"><pose>0 0 {h / 2} 0 0 0</pose><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry></collision>
        <visual name="pole"><pose>0 0 {h / 2} 0 0 0</pose><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>{_material([0.45, 0.45, 0.47])}</visual>
        <visual name="lamp"><pose>0.8 0 {h - 0.2} 0 0 0</pose><geometry><box><size>1.8 0.4 0.3</size></box></geometry>{_material([0.3, 0.3, 0.32])}</visual>
      </link>
    </model>"""
    raise ValueError(o["kind"])


def obstacle_record(o: dict) -> dict:
    """What the drones' planner needs (geometry only). Trees: the canopy cylinder."""
    rec = {"name": o["name"], "kind": o["kind"], "e": o["e"], "n": o["n"], "height": o["height"]}
    if o["kind"] == "box":
        rec.update(shape="box", size_e=o["size_e"], size_n=o["size_n"], yaw_deg=o.get("yaw_deg", 0.0))
    else:
        rec.update(shape="cylinder", radius=o["radius"])
    return rec


def main() -> None:
    base = open(os.path.join(HERE, f"{BASE_WORLD}.sdf")).read()
    sdf = base.replace(f'<world name="{BASE_WORLD}">', f'<world name="{NAME}">')
    sdf = re.sub(r"<!--\n  inspection_multi\.sdf — ", f"<!--\n  {NAME}.sdf (GENERATED by make_town.py, do not edit) — ", sdf, count=1)
    models = "\n    <!-- ===== Town obstacles (generated by sim/worlds/make_town.py) ===== -->" + \
        "".join(sdf_model(o) for o in OBSTACLES) + "\n"
    sdf = sdf.replace("  </world>", models + "  </world>")
    with open(os.path.join(HERE, f"{NAME}.sdf"), "w") as f:
        f.write(sdf)

    targets = json.load(open(os.path.join(HERE, f"{BASE_WORLD}_targets.json")))
    targets["_comment"] = f"Ground truth for {NAME}.sdf (same targets as {BASE_WORLD}). ENU: x=east, y=north."
    with open(os.path.join(HERE, f"{NAME}_targets.json"), "w") as f:
        json.dump(targets, f, indent=2)

    obst = {"_comment": f"Obstacle map for {NAME}.sdf (generated by make_town.py). Metres East/North of "
                        "the origin; height = top above ground. Trees: canopy cylinder from the ground up.",
            "origin": targets["origin"], "obstacles": [obstacle_record(o) for o in OBSTACLES]}
    with open(os.path.join(HERE, f"{NAME}_obstacles.json"), "w") as f:
        json.dump(obst, f, indent=2)
    print(f"wrote {NAME}.sdf, {NAME}_obstacles.json, {NAME}_targets.json ({len(OBSTACLES)} obstacles)")


if __name__ == "__main__":
    main()
