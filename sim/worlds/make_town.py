#!/usr/bin/env python3
"""Generate the "town" and "city" worlds: inspection_multi + real-world objects.

  inspection_town  buildings, trees and a lamp post (OBSTACLES)
  inspection_city  the town + roads with lane markings, hills (terrain), houses with pitched
                   roofs, more trees, a car park and a pond (OBSTACLES + CITY_EXTRA + CITY_GROUND)

One source of truth for three files per world (run again after editing the lists):
    sim/worlds/<world>.sdf             Gazebo world (targets identical to inspection_multi)
    sim/worlds/<world>_obstacles.json  obstacle map used by the drones for avoidance
                                       (+ "ground": flat features such as roads, for the map page)
    sim/worlds/<world>_targets.json    ground truth (copy of inspection_multi's)

Run:  .venv/bin/python sim/worlds/make_town.py

Layout (metres East/North of the leader's home; followers start at (0, 3), (0, 6)):
  * buildings stand ON the straight lines from home to the targets, so followers cruising
    at 15 m / 20 m must fly around them (all stay below the leader's 25 m survey height);
  * trees and a lamp post stand next to targets, inside the 6 m inspection circle + margin,
    so some low inspection viewpoints must be skipped;
  * nothing is red (the target detector looks for red): roofs are slate grey, not terracotta.
City additions keep clear of the targets and the homes: roads, car park and pond are flat
(visual only, nothing to avoid); hills are domes the drones treat as a cylinder of their
height (they fly over them at cruise altitude); everything stays below the 25 m survey.
"""

from __future__ import annotations

import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_WORLD = "inspection_multi"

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


# Extra obstacles in the city world.
CITY_EXTRA = [
    # Houses: walls + pitched roof (ridge along East); height = ridge height.
    {"kind": "house", "name": "house_1", "e": 20.0, "n": -16.0, "size_e": 7.0, "size_n": 6.0,
     "height": 7.0, "wall": 4.5, "rgb": [0.86, 0.82, 0.70]},
    {"kind": "house", "name": "house_2", "e": 30.0, "n": -17.0, "size_e": 6.0, "size_n": 6.0,
     "height": 6.5, "wall": 4.0, "rgb": [0.80, 0.84, 0.86]},
    {"kind": "house", "name": "house_3", "e": -28.0, "n": -14.0, "size_e": 6.0, "size_n": 7.0,
     "height": 7.0, "wall": 4.5, "rgb": [0.84, 0.80, 0.74]},
    {"kind": "house", "name": "house_4", "e": 5.0, "n": 30.0, "size_e": 6.0, "size_n": 6.0,
     "height": 6.5, "wall": 4.0, "rgb": [0.78, 0.82, 0.74]},
    # Street trees along the west and east roads.
    {"kind": "tree", "name": "tree_street_w1", "e": -11.0, "n": 8.0, "radius": 2.0, "height": 8.0},
    {"kind": "tree", "name": "tree_street_w2", "e": -11.0, "n": 16.0, "radius": 2.0, "height": 8.0},
    {"kind": "tree", "name": "tree_street_e1", "e": 58.0, "n": 6.0, "radius": 2.0, "height": 8.0},
    {"kind": "tree", "name": "tree_street_e2", "e": 58.0, "n": 18.0, "radius": 2.0, "height": 8.0},
    {"kind": "tree", "name": "tree_car_park", "e": 49.0, "n": -36.0, "radius": 2.0, "height": 8.0},
    # Terrain: grassy hills (half ellipsoids); obstacle = cylinder of the hill's height.
    {"kind": "hill", "name": "hill_west", "e": -30.0, "n": 10.0, "radius_e": 9.0, "radius_n": 7.0,
     "height": 6.0},
    {"kind": "hill", "name": "hill_south", "e": 20.0, "n": -48.0, "radius_e": 12.0, "radius_n": 7.0,
     "height": 7.0},
]

# Flat ground features of the city (no collision; drawn on the map page).
# Roads are axis-aligned segments (e1, n1) -> (e2, n2) with a width.
CITY_GROUND = [
    {"kind": "road", "name": "main_road", "e1": -40.0, "n1": -5.0, "e2": 80.0, "n2": -5.0, "width": 6.0},
    {"kind": "road", "name": "west_road", "e1": -5.0, "n1": -60.0, "e2": -5.0, "n2": 50.0, "width": 6.0},
    {"kind": "road", "name": "north_road", "e1": -40.0, "n1": 42.0, "e2": 80.0, "n2": 42.0, "width": 6.0},
    {"kind": "road", "name": "east_road", "e1": 52.0, "n1": -5.0, "e2": 52.0, "n2": 42.0, "width": 6.0},
    {"kind": "car_park", "name": "car_park", "e": 40.0, "n": -30.0, "size_e": 14.0, "size_n": 8.0},
    {"kind": "pond", "name": "pond", "e": -15.0, "n": -38.0, "radius": 4.0},
]

WORLDS = {
    "inspection_town": {"obstacles": OBSTACLES, "ground": []},
    "inspection_city": {"obstacles": OBSTACLES + CITY_EXTRA, "ground": CITY_GROUND},
}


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
    if o["kind"] == "house":
        sx, sy, hw = o["size_e"], o["size_n"], o["wall"]
        rise = h - hw
        half = sy / 2
        pitch = math.atan2(rise, half)
        slab = math.hypot(half, rise) + 0.35                       # roof overhang
        roof = _material([0.28, 0.30, 0.34])                       # slate grey (not red!)
        gable = "".join(
            f'<visual name="gable_{i}_{k}"><pose>{side * (sx / 2 - 0.05)} 0 {hw + rise * (k + 0.5) / 4} 0 0 0</pose>'
            f'<geometry><box><size>0.1 {sy * (1 - (k + 0.5) / 4)} {rise / 4}</size></box></geometry>{_material(o["rgb"])}</visual>'
            for i, side in enumerate((-1, 1)) for k in range(4))
        return f"""
    <model name="{o['name']}">
      <static>true</static>
      <pose>{e} {n} 0 0 0 0</pose>
      <link name="link">
        <collision name="c"><pose>0 0 {h / 2} 0 0 0</pose><geometry><box><size>{sx} {sy} {h}</size></box></geometry></collision>
        <visual name="walls"><pose>0 0 {hw / 2} 0 0 0</pose><geometry><box><size>{sx} {sy} {hw}</size></box></geometry>{_material(o['rgb'])}</visual>
        <visual name="roof_n"><pose>0 {half / 2} {hw + rise / 2} {-pitch:.4f} 0 0</pose><geometry><box><size>{sx + 0.6} {slab} 0.2</size></box></geometry>{roof}</visual>
        <visual name="roof_s"><pose>0 {-half / 2} {hw + rise / 2} {pitch:.4f} 0 0</pose><geometry><box><size>{sx + 0.6} {slab} 0.2</size></box></geometry>{roof}</visual>{gable}
        <visual name="door"><pose>0 {-half - 0.02} 1.0 0 0 0</pose><geometry><box><size>1.0 0.05 2.0</size></box></geometry>{_material([0.30, 0.26, 0.22])}</visual>
        <visual name="win"><pose>0 {half + 0.02} {hw * 0.55} 0 0 0</pose><geometry><box><size>{sx * 0.6} 0.05 1.2</size></box></geometry>{_material([0.25, 0.32, 0.42])}</visual>
      </link>
    </model>"""
    if o["kind"] == "hill":
        ra, rb = o["radius_e"], o["radius_n"]
        grass = _material([0.33, 0.46, 0.24])
        return f"""
    <model name="{o['name']}">
      <static>true</static>
      <pose>{e} {n} 0 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><ellipsoid><radii>{ra} {rb} {h}</radii></ellipsoid></geometry></collision>
        <visual name="dome"><geometry><ellipsoid><radii>{ra} {rb} {h}</radii></ellipsoid></geometry>{grass}</visual>
        <visual name="top"><pose>{ra * 0.1} {rb * 0.1} {h * 0.55} 0 0 0</pose><geometry><ellipsoid><radii>{ra * 0.55} {rb * 0.55} {h * 0.47}</radii></ellipsoid></geometry>{_material([0.38, 0.50, 0.27])}</visual>
      </link>
    </model>"""
    raise ValueError(o["kind"])


def _roads_cross(a: dict, b: dict):
    """Crossing point of two axis-aligned roads, or None."""
    ah, bh = a["n1"] == a["n2"], b["n1"] == b["n2"]
    if ah == bh:
        return None
    h, v = (a, b) if ah else (b, a)
    e, n = v["e1"], h["n1"]
    if min(h["e1"], h["e2"]) - 0.1 <= e <= max(h["e1"], h["e2"]) + 0.1 and \
            min(v["n1"], v["n2"]) - 0.1 <= n <= max(v["n1"], v["n2"]) + 0.1:
        return e, n
    return None


def sdf_ground(g: dict, roads: list) -> str:
    """Flat feature: thin slab just above the ground (below the 2 cm target pads), no collision."""
    if g["kind"] == "road":
        e1, n1, e2, n2, w = g["e1"], g["n1"], g["e2"], g["n2"], g["width"]
        length = math.hypot(e2 - e1, n2 - n1)
        yaw = math.atan2(n2 - n1, e2 - e1)
        ce, cn = (e1 + e2) / 2, (n1 + n2) / 2
        crossings = [c for r in roads if r is not g for c in [_roads_cross(g, r)] if c]
        dashes, s = [], 1.5
        while s + 3.0 <= length - 1.5:                              # 3 m dash, 3 m gap
            de, dn = e1 + (e2 - e1) * (s + 1.5) / length, n1 + (n2 - n1) * (s + 1.5) / length
            if all(math.hypot(de - c[0], dn - c[1]) > 6.0 for c in crossings):
                x = s + 1.5 - length / 2
                dashes.append(f'<visual name="dash_{len(dashes)}"><pose>{x:.2f} 0 0.0115 0 0 0</pose>'
                              f'<geometry><box><size>3 0.15 0.003</size></box></geometry>{_material([0.92, 0.92, 0.90])}</visual>')
            s += 6.0
        edges = "".join(
            f'<visual name="edge_{k}"><pose>0 {side * (w / 2 - 0.25)} 0.0112 0 0 0</pose>'
            f'<geometry><box><size>{length} 0.12 0.002</size></box></geometry>{_material([0.80, 0.80, 0.78])}</visual>'
            for k, side in enumerate((-1, 1)))
        return f"""
    <model name="{g['name']}">
      <static>true</static>
      <pose>{ce} {cn} 0 0 0 {yaw:.4f}</pose>
      <link name="link">
        <visual name="asphalt"><pose>0 0 0.005 0 0 0</pose><geometry><box><size>{length} {w} 0.01</size></box></geometry>{_material([0.20, 0.20, 0.22])}</visual>{edges}{''.join(dashes)}
      </link>
    </model>"""
    if g["kind"] == "car_park":
        sx, sy = g["size_e"], g["size_n"]
        lines = "".join(
            f'<visual name="bay_{i}"><pose>{-sx / 2 + 0.5 + i * 2.6:.2f} {-sy / 4} 0.0112 0 0 0</pose>'
            f'<geometry><box><size>0.12 {sy / 2 - 0.4} 0.002</size></box></geometry>{_material([0.92, 0.92, 0.90])}</visual>'
            for i in range(int((sx - 1) / 2.6) + 1))
        return f"""
    <model name="{g['name']}">
      <static>true</static>
      <pose>{g['e']} {g['n']} 0 0 0 0</pose>
      <link name="link">
        <visual name="concrete"><pose>0 0 0.004 0 0 0</pose><geometry><box><size>{sx} {sy} 0.008</size></box></geometry>{_material([0.52, 0.53, 0.55])}</visual>{lines}
      </link>
    </model>"""
    if g["kind"] == "pond":
        return f"""
    <model name="{g['name']}">
      <static>true</static>
      <pose>{g['e']} {g['n']} 0 0 0 0</pose>
      <link name="link">
        <visual name="bank"><pose>0 0 0.003 0 0 0</pose><geometry><cylinder><radius>{g['radius'] + 0.6}</radius><length>0.006</length></cylinder></geometry>{_material([0.45, 0.42, 0.33])}</visual>
        <visual name="water"><pose>0 0 0.007 0 0 0</pose><geometry><cylinder><radius>{g['radius']}</radius><length>0.006</length></cylinder></geometry>{_material([0.16, 0.30, 0.40])}</visual>
      </link>
    </model>"""
    raise ValueError(g["kind"])


def obstacle_record(o: dict) -> dict:
    """What the drones' planner needs (geometry only). Trees: the canopy cylinder."""
    rec = {"name": o["name"], "kind": o["kind"], "e": o["e"], "n": o["n"], "height": o["height"]}
    if o["kind"] in ("box", "house"):
        rec.update(shape="box", size_e=o["size_e"], size_n=o["size_n"], yaw_deg=o.get("yaw_deg", 0.0))
    elif o["kind"] == "hill":
        rec.update(shape="cylinder", radius=max(o["radius_e"], o["radius_n"]))
    else:
        rec.update(shape="cylinder", radius=o["radius"])
    return rec


def build(name: str, obstacles: list, ground: list) -> None:
    base = open(os.path.join(HERE, f"{BASE_WORLD}.sdf")).read()
    sdf = base.replace(f'<world name="{BASE_WORLD}">', f'<world name="{name}">')
    sdf = re.sub(r"<!--\n  inspection_multi\.sdf — ", f"<!--\n  {name}.sdf (GENERATED by make_town.py, do not edit) — ", sdf, count=1)
    roads = [g for g in ground if g["kind"] == "road"]
    models = ""
    if ground:
        models += "\n    <!-- ===== Roads and flat ground features (generated by sim/worlds/make_town.py) ===== -->" + \
            "".join(sdf_ground(g, roads) for g in ground)
    models += "\n    <!-- ===== Town obstacles (generated by sim/worlds/make_town.py) ===== -->" + \
        "".join(sdf_model(o) for o in obstacles) + "\n"
    sdf = sdf.replace("  </world>", models + "  </world>")
    with open(os.path.join(HERE, f"{name}.sdf"), "w") as f:
        f.write(sdf)

    targets = json.load(open(os.path.join(HERE, f"{BASE_WORLD}_targets.json")))
    targets["_comment"] = f"Ground truth for {name}.sdf (same targets as {BASE_WORLD}). ENU: x=east, y=north."
    with open(os.path.join(HERE, f"{name}_targets.json"), "w") as f:
        json.dump(targets, f, indent=2)

    obst = {"_comment": f"Obstacle map for {name}.sdf (generated by make_town.py). Metres East/North of "
                        "the origin; height = top above ground. Trees: canopy cylinder from the ground up.",
            "origin": targets["origin"], "obstacles": [obstacle_record(o) for o in obstacles]}
    if ground:
        obst["ground"] = ground          # flat features (roads...): not obstacles, drawn on the map page
    with open(os.path.join(HERE, f"{name}_obstacles.json"), "w") as f:
        json.dump(obst, f, indent=2)
    print(f"wrote {name}.sdf, {name}_obstacles.json, {name}_targets.json "
          f"({len(obstacles)} obstacles, {len(ground)} ground features)")


def main() -> None:
    for name, spec in WORLDS.items():
        build(name, spec["obstacles"], spec["ground"])


if __name__ == "__main__":
    main()
