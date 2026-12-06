#!/usr/bin/env python3
"""Generate the "vehicles" world for the YOLO dataset: the city, with PARKED VEHICLES as the
targets and FAKE TARGETS (look-alikes that are not targets) around them.

    .venv/bin/python sim/worlds/make_vehicles.py --seed 3          # new random layout
    .venv/bin/python sim/worlds/make_vehicles.py --seed 3 --vehicles 12 --decoys 8

Writes (all regenerated for every seed):
    sim/worlds/inspection_vehicles.sdf              Gazebo world (city + vehicles + fake targets)
    sim/worlds/inspection_vehicles_objects.json     EXACT 3-D box of every vehicle / fake target:
                                                    the ground truth the auto-labeller projects
                                                    into each camera image (tools/auto_label.py)
    sim/worlds/inspection_vehicles_obstacles.json   obstacle map (the city's; vehicles are low)
    sim/worlds/inspection_vehicles_targets.json     vehicle positions (leader's error log)

Classes (YOLO ids):  0 vehicle  = hatchback, blue hatchback, pickup (Gazebo Fuel models, see
                                  sim/models/VEHICLE_MODELS_CREDITS.md), sedan, SUV, van
                     1 decoy    = shipping container, dumpster, car-shaped tarp, flatbed trailer
The red pads of the other worlds are removed: the only targets here are vehicles.
Each seed also changes the vehicle colours, headings and the sun direction (shadows).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from common.geo import enu_to_gps  # noqa: E402
from common.obstacles import ObstacleMap, inside  # noqa: E402
from make_town import (BASE_WORLD, CITY_EXTRA, CITY_GROUND, OBSTACLES, _material,  # noqa: E402
                       obstacle_record, sdf_ground, sdf_model)

NAME = "inspection_vehicles"
CLASSES = ["vehicle", "decoy"]
SEARCH_AREA = (-40.0, -60.0, 80.0, 50.0)
HOMES = [(0.0, 0.0), (0.0, 3.0), (0.0, 6.0)]

# Box of each kind in its own frame (x forward = length, y left, z up): length, width, height and
# the box centre's offset along x (mesh models are not centred). Measured from the meshes.
KINDS = {
    # class 0: vehicles (targets)
    "hatchback": dict(cls=0, length=4.00, width=2.14, height=1.56, cx=0.34),
    "hatchback_blue": dict(cls=0, length=4.00, width=2.14, height=1.56, cx=0.34),
    "pickup": dict(cls=0, length=5.66, width=2.47, height=1.86, cx=-0.12),
    "sedan": dict(cls=0, length=4.60, width=1.80, height=1.45, cx=0.0),
    "suv": dict(cls=0, length=4.80, width=1.95, height=1.80, cx=0.0),
    "van": dict(cls=0, length=5.20, width=2.00, height=2.25, cx=0.0),
    # class 1: fake targets
    "container": dict(cls=1, length=6.06, width=2.44, height=2.59, cx=0.0),
    "dumpster": dict(cls=1, length=2.00, width=1.40, height=1.30, cx=0.0),
    "tarp": dict(cls=1, length=4.40, width=1.90, height=0.05, cx=0.0),
    "trailer": dict(cls=1, length=4.60, width=2.00, height=0.75, cx=0.0),
}
VEHICLE_KINDS = [k for k, v in KINDS.items() if v["cls"] == 0]
DECOY_KINDS = [k for k, v in KINDS.items() if v["cls"] == 1]
CAR_COLOURS = {"white": [0.92, 0.92, 0.92], "silver": [0.66, 0.68, 0.70], "black": [0.08, 0.08, 0.09],
               "dark_blue": [0.10, 0.18, 0.42], "red": [0.70, 0.08, 0.08], "green": [0.12, 0.38, 0.20],
               "yellow": [0.90, 0.75, 0.15], "beige": [0.78, 0.70, 0.55]}
DECOY_COLOURS = {"blue": [0.15, 0.30, 0.60], "green": [0.18, 0.45, 0.25], "rust": [0.55, 0.30, 0.18],
                 "grey": [0.50, 0.52, 0.55], "orange": [0.85, 0.45, 0.10], "white": [0.90, 0.90, 0.88]}


# ---- SDF for each kind ------------------------------------------------------------------------
def _box(name, x, y, z, sx, sy, sz, rgb, coll=False, rpy=(0, 0, 0)):
    pose = f"<pose>{x:.3f} {y:.3f} {z:.3f} {rpy[0]:.4f} {rpy[1]:.4f} {rpy[2]:.4f}</pose>"
    geo = f"<geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
    out = f'<visual name="{name}">{pose}{geo}{_material(rgb)}</visual>'
    if coll:
        out += f'<collision name="{name}_c">{pose}{geo}</collision>'
    return out


def _wheels(length, width, r=0.33, xs=None):
    xs = xs or (length / 2 - 0.85, -length / 2 + 0.85)
    out = ""
    for i, x in enumerate(xs):
        for j, y in enumerate((width / 2 - 0.12, -width / 2 + 0.12)):
            out += (f'<visual name="wheel_{i}{j}"><pose>{x:.3f} {y:.3f} {r:.3f} 1.5708 0 0</pose>'
                    f'<geometry><cylinder><radius>{r}</radius><length>0.24</length></cylinder></geometry>'
                    f'{_material([0.05, 0.05, 0.05])}</visual>')
    return out


GLASS = [0.12, 0.16, 0.22]


def _car(kind: str, rgb) -> str:
    k = KINDS[kind]
    L, W, H = k["length"], k["width"], k["height"]
    if kind == "van":
        return (_box("body", 0, 0, 0.35 + (H - 0.35) / 2, L, W, H - 0.35, rgb, coll=True)
                + _box("windshield", L / 2 + 0.01, 0, H * 0.72, 0.02, W * 0.85, H * 0.30, GLASS)
                + _box("side_win_l", L * 0.30, W / 2 + 0.01, H * 0.72, L * 0.25, 0.02, H * 0.25, GLASS)
                + _box("side_win_r", L * 0.30, -W / 2 - 0.01, H * 0.72, L * 0.25, 0.02, H * 0.25, GLASS)
                + _wheels(L, W))
    body_top = 1.0 if kind == "sedan" else 1.15
    cab_l = 2.4 if kind == "sedan" else 2.9
    cab_x = -0.2 if kind == "sedan" else -0.35
    return (_box("body", 0, 0, 0.30 + (body_top - 0.30) / 2, L, W, body_top - 0.30, rgb, coll=True)
            + _box("cabin", cab_x, 0, body_top + (H - body_top) / 2, cab_l, W * 0.88, H - body_top, rgb, coll=True)
            + _box("glass_f", cab_x + cab_l / 2 + 0.01, 0, body_top + (H - body_top) * 0.5, 0.02, W * 0.8,
                   (H - body_top) * 0.75, GLASS)
            + _box("glass_r", cab_x - cab_l / 2 - 0.01, 0, body_top + (H - body_top) * 0.5, 0.02, W * 0.8,
                   (H - body_top) * 0.7, GLASS)
            + _box("glass_l", cab_x, W * 0.44 + 0.01, body_top + (H - body_top) * 0.5, cab_l * 0.85, 0.02,
                   (H - body_top) * 0.7, GLASS)
            + _box("glass_r2", cab_x, -W * 0.44 - 0.01, body_top + (H - body_top) * 0.5, cab_l * 0.85, 0.02,
                   (H - body_top) * 0.7, GLASS)
            + _wheels(L, W))


def _decoy(kind: str, rgb) -> str:
    k = KINDS[kind]
    L, W, H = k["length"], k["width"], k["height"]
    if kind == "container":
        ribs = "".join(_box(f"rib_{s}_{i}", -L / 2 + 0.3 + i * (L - 0.6) / 11, s * (W / 2 + 0.02), H / 2,
                            0.08, 0.04, H * 0.92, [c * 0.8 for c in rgb])
                       for s in (-1, 1) for i in range(12))
        return _box("box", 0, 0, H / 2, L, W, H, rgb, coll=True) + ribs
    if kind == "dumpster":
        return (_box("bin", 0, 0, 0.15 + (H - 0.25) / 2, L, W, H - 0.25, rgb, coll=True)
                + _box("lid", 0, 0, H - 0.05, L + 0.1, W + 0.05, 0.1, [c * 0.7 for c in rgb])
                + _wheels(L, W, r=0.15, xs=(L / 2 - 0.25, -L / 2 + 0.25)))
    if kind == "tarp":   # a flat car-sized sheet with a darker "roof" on it: a car seen from above
        return (_box("sheet", 0, 0, 0.015, L, W, 0.03, rgb)
                + _box("roof", -0.2, 0, 0.035, 2.3, W * 0.8, 0.01, [c * 0.55 for c in rgb]))
    if kind == "trailer":
        return (_box("deck", 0.2, 0, 0.62, L - 0.6, W, 0.12, rgb, coll=True)
                + _box("bar", -L / 2 + 0.35, 0, 0.45, 0.7, 0.12, 0.1, [0.2, 0.2, 0.2])
                + _box("rail_l", 0.2, W / 2 - 0.05, 0.73, L - 0.6, 0.06, 0.12, [c * 0.8 for c in rgb])
                + _box("rail_r", 0.2, -W / 2 + 0.05, 0.73, L - 0.6, 0.06, 0.12, [c * 0.8 for c in rgb])
                + _wheels(L, W, r=0.3, xs=(0.4,)))
    raise ValueError(kind)


def sdf_object(o: dict) -> str:
    yaw = math.radians(o["yaw_deg"])
    pose = f"<pose>{o['e']:.3f} {o['n']:.3f} 0 0 0 {yaw:.4f}</pose>"
    if o["kind"] in ("hatchback", "hatchback_blue", "pickup"):          # Gazebo Fuel meshes
        return (f'\n    <include><uri>model://{o["kind"]}</uri><name>{o["name"]}</name>'
                f'<static>true</static>{pose}</include>')
    body = _car(o["kind"], o["rgb"]) if o["cls"] == 0 else _decoy(o["kind"], o["rgb"])
    return (f'\n    <model name="{o["name"]}"><static>true</static>{pose}'
            f'<link name="link">{body}</link></model>')


# ---- random layout ----------------------------------------------------------------------------
def _clear(e, n, half, om: ObstacleMap, placed, area) -> bool:
    a = area
    if not (a[0] + half + 2 <= e <= a[2] - half - 2 and a[1] + half + 2 <= n <= a[3] - half - 2):
        return False
    if any(math.hypot(e - he, n - hn) < 9.0 for he, hn in HOMES):
        return False
    for o in om.obstacles:                          # buildings, trees, poles, hills (+2 m)
        if inside((e, n), o.polygon(half + 2.0)):
            return False
    for g in CITY_GROUND:
        if g["kind"] == "pond" and math.hypot(e - g["e"], n - g["n"]) < g["radius"] + half + 1.5:
            return False
    return all(math.hypot(e - p["e"], n - p["n"]) > half + p["half"] + 1.5 for p in placed)


def _road_spot(rng: random.Random):
    """Random parking spot on a road: in a lane, pointing along the road."""
    roads = [g for g in CITY_GROUND if g["kind"] == "road"]
    r = rng.choice(roads)
    s = rng.random()
    e = r["e1"] + s * (r["e2"] - r["e1"])
    n = r["n1"] + s * (r["n2"] - r["n1"])
    lane = rng.choice((-1, 1)) * (r["width"] / 4)
    along = math.degrees(math.atan2(r["n2"] - r["n1"], r["e2"] - r["e1"]))
    if r["n1"] == r["n2"]:
        n += lane
    else:
        e += lane
    return e, n, (along + (0 if lane > 0 else 180)) % 360


def _car_park_spot(rng: random.Random):
    cp = next(g for g in CITY_GROUND if g["kind"] == "car_park")
    bays = int((cp["size_e"] - 1) / 2.6)
    i = rng.randrange(bays)
    e = cp["e"] - cp["size_e"] / 2 + 0.5 + (i + 0.5) * 2.6
    n = cp["n"] - cp["size_n"] / 4
    return e, n, rng.choice((90.0, 270.0))


def layout(seed: int, n_vehicles: int, n_decoys: int, om: ObstacleMap, car_coloured: float = 0.0):
    rng = random.Random(seed)
    placed = []
    kinds = [rng.choice(VEHICLE_KINDS) for _ in range(n_vehicles)] + \
            [rng.choice(DECOY_KINDS) for _ in range(n_decoys)]
    # every kind at least once when there is room
    for i, k in enumerate(VEHICLE_KINDS[:n_vehicles]):
        kinds[i] = k
    for i, k in enumerate(DECOY_KINDS[:n_decoys]):
        kinds[n_vehicles + i] = k
    for idx, kind in enumerate(kinds):
        spec = KINDS[kind]
        half = math.hypot(spec["length"], spec["width"]) / 2
        for _ in range(400):
            where = rng.random()
            if spec["cls"] == 0 and where < 0.45:
                e, n, yaw = _road_spot(rng)
            elif spec["cls"] == 0 and where < 0.6 and kind not in ("van", "pickup"):
                e, n, yaw = _car_park_spot(rng)
            elif spec["cls"] == 1 and where < 0.3:
                e, n, yaw = _road_spot(rng)                 # fake targets also by the roadside
            else:
                e = rng.uniform(SEARCH_AREA[0], SEARCH_AREA[2])
                n = rng.uniform(SEARCH_AREA[1], SEARCH_AREA[3])
                yaw = rng.uniform(0, 360)
            if _clear(e, n, half, om, placed, SEARCH_AREA):
                break
        else:
            print(f"  (no room for a {kind}: skipped)")
            continue
        colours = CAR_COLOURS if spec["cls"] == 0 else DECOY_COLOURS
        cname = "factory" if kind in ("hatchback", "hatchback_blue", "pickup") else rng.choice(list(colours))
        # Fake targets painted like cars (white, silver, black, ...): colour then says nothing
        # about the class, so a detector trained on these must learn the SHAPE. Own random
        # generator: the layout (positions, other colours) of a seed stays the same.
        if spec["cls"] == 1 and car_coloured > 0:
            crng = random.Random(seed * 7919 + idx)
            if crng.random() < car_coloured:     # mostly the colours most cars have
                cname = crng.choice(["white", "silver", "black", "grey"] if crng.random() < 0.75
                                    else list(CAR_COLOURS))
                colours = {**DECOY_COLOURS, **CAR_COLOURS}
        placed.append({
            "name": f"{CLASSES[spec['cls']]}_{idx:02d}_{kind}", "kind": kind, "cls": spec["cls"],
            "class_name": CLASSES[spec["cls"]], "e": round(e, 3), "n": round(n, 3),
            "yaw_deg": round(yaw % 360, 2), "length": spec["length"], "width": spec["width"],
            "height": spec["height"], "cx": spec["cx"], "colour": cname,
            "rgb": colours.get(cname, [0.5, 0.5, 0.5]), "half": half})
    # sun: random azimuth, elevation 35-80 deg (changes shadows between seeds)
    az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(35, 80))
    sun = [round(-math.cos(el) * math.cos(az), 3), round(-math.cos(el) * math.sin(az), 3), round(-math.sin(el), 3)]
    return placed, sun


# ---- build ------------------------------------------------------------------------------------
def build(seed: int, n_vehicles: int, n_decoys: int, out_dir: str = HERE, car_coloured: float = 0.0) -> dict:
    obstacles = OBSTACLES + CITY_EXTRA
    base = open(os.path.join(HERE, f"{BASE_WORLD}.sdf")).read()
    sdf = base.replace(f'<world name="{BASE_WORLD}">', f'<world name="{NAME}">')
    sdf = re.sub(r"<!--\n  inspection_multi\.sdf — ",
                 f"<!--\n  {NAME}.sdf (GENERATED by make_vehicles.py, seed {seed}, do not edit) — ", sdf, count=1)
    # the red pads and the blue decoy go: the targets here are vehicles
    sdf, n_removed = re.subn(r'\n?\s*<model name="(target_[a-z_]+|decoy_blue)">.*?</model>', "", sdf, flags=re.S)
    assert n_removed == 5, n_removed

    targets = json.load(open(os.path.join(HERE, f"{BASE_WORLD}_targets.json")))
    origin = targets["origin"]
    obst = {"_comment": f"Obstacle map for {NAME}.sdf (the city's; generated by make_vehicles.py).",
            "origin": origin, "obstacles": [obstacle_record(o) for o in obstacles], "ground": CITY_GROUND}
    with open(os.path.join(out_dir, f"{NAME}_obstacles.json"), "w") as f:
        json.dump(obst, f, indent=2)
    om = ObstacleMap.load(os.path.join(out_dir, f"{NAME}_obstacles.json"))

    objs, sun = layout(seed, n_vehicles, n_decoys, om, car_coloured)
    sdf = re.sub(r"(<light name=\"sun\".*?<direction>)[^<]*(</direction>)",
                 lambda m: f"{m.group(1)}{sun[0]} {sun[1]} {sun[2]}{m.group(2)}", sdf, count=1, flags=re.S)
    roads = [g for g in CITY_GROUND if g["kind"] == "road"]
    models = ("\n    <!-- ===== Roads and flat ground features ===== -->" + "".join(sdf_ground(g, roads) for g in CITY_GROUND)
              + "\n    <!-- ===== City obstacles ===== -->" + "".join(sdf_model(o) for o in obstacles)
              + f"\n    <!-- ===== Vehicles (targets) and fake targets, seed {seed} ===== -->"
              + "".join(sdf_object(o) for o in objs) + "\n")
    sdf = sdf.replace("  </world>", models + "  </world>")
    with open(os.path.join(out_dir, f"{NAME}.sdf"), "w") as f:
        f.write(sdf)

    out_objs = [{k: v for k, v in o.items() if k not in ("half", "rgb")} for o in objs]
    with open(os.path.join(out_dir, f"{NAME}_objects.json"), "w") as f:
        json.dump({"_comment": "Ground truth for the YOLO auto-labeller: every object's 3-D box. e/n = "
                               "model origin, metres East/North of the origin; box centre = origin + cx "
                               "along the heading; yaw_deg counter-clockwise from East (Gazebo).",
                   "world": NAME, "seed": seed, "origin": origin, "classes": CLASSES, "sun_direction": sun,
                   "objects": out_objs}, f, indent=2)
    tl = []
    for o in objs:
        if o["cls"] == 0:
            lat, lon = enu_to_gps(origin["lat"], origin["lon"], o["e"], o["n"])
            tl.append({"name": o["name"], "east_m": o["e"], "north_m": o["n"], "lat": lat, "lon": lon})
    with open(os.path.join(out_dir, f"{NAME}_targets.json"), "w") as f:
        json.dump({"_comment": f"Vehicles (targets) in {NAME}.sdf, seed {seed}.", "origin": origin, "targets": tl},
                  f, indent=2)
    nv = sum(o["cls"] == 0 for o in objs)
    print(f"wrote {NAME}.sdf (seed {seed}): {nv} vehicles, {len(objs) - nv} fake targets, "
          f"sun {sun}; {NAME}_objects.json")
    return {"objects": out_objs, "sun": sun}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--vehicles", type=int, default=10, help="number of vehicles (targets)")
    p.add_argument("--decoys", type=int, default=7, help="number of fake targets")
    p.add_argument("--car-coloured-decoys", type=float, default=0.0, metavar="FRACTION",
                   help="paint this fraction of the fake targets in car colours (training data)")
    a = p.parse_args()
    build(a.seed, a.vehicles, a.decoys, car_coloured=a.car_coloured_decoys)


if __name__ == "__main__":
    main()
