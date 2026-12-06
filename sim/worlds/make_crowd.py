#!/usr/bin/env python3
"""Generate the CROWD world: the city with groups of people, parked vehicles and driving vehicles.

Used by the surveillance modes (surveillance/): people detection + crowd analysis and moving-vehicle
detection. Built on the vehicles world generator (make_vehicles.py, imported, not changed):
same city, same origin, same obstacle map.

    .venv/bin/python sim/worlds/make_crowd.py --seed 1
    .venv/bin/python sim/worlds/make_crowd.py --seed 3 --crowds 60,25,12 --singles 15 --movers 4

People are simple figures made of boxes and a sphere (legs, body, arms, head; random clothes,
skin and hair colours, heights 1.55-1.95 m, standing or walking pose). They stand in groups
(crowds) of a chosen size and density, plus single people scattered around.

Writes (all new files, sim/worlds/):
    inspection_crowd.sdf               the world (WORLD=inspection_crowd)
    inspection_crowd_objects.json      every PERSON's 3-D box (class 0 person) for the
                                       auto-labeller (tools/auto_label.py), crowds listed too
    inspection_crowd_movers.json       driving vehicles: name + road path + speed
                                       (sim/scripts/move_objects.py drives them)
    inspection_crowd_targets.json      crowd centres (ground truth for logs)
    inspection_crowd_obstacles.json    the city's obstacle map (same as the vehicles world)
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import make_vehicles as mv  # noqa: E402  (reused, not modified)
from common.geo import enu_to_gps  # noqa: E402
from common.obstacles import ObstacleMap, inside  # noqa: E402
from make_town import (BASE_WORLD, CITY_EXTRA, CITY_GROUND, OBSTACLES, _material,  # noqa: E402
                       obstacle_record, sdf_ground, sdf_model)

NAME = "inspection_crowd"
CLASSES = ["person"]
SEARCH_AREA = mv.SEARCH_AREA
PERSON_BOX = {"length": 0.40, "width": 0.60}          # labelling box footprint (shoulders x depth)
SHIRTS = [[0.80, 0.10, 0.10], [0.10, 0.25, 0.65], [0.90, 0.90, 0.88], [0.10, 0.10, 0.10], [0.95, 0.75, 0.10],
          [0.15, 0.50, 0.20], [0.55, 0.20, 0.55], [0.95, 0.45, 0.10], [0.50, 0.50, 0.52], [0.40, 0.70, 0.85],
          [0.85, 0.55, 0.65], [0.30, 0.20, 0.12]]
TROUSERS = [[0.10, 0.12, 0.25], [0.08, 0.08, 0.08], [0.35, 0.30, 0.22], [0.45, 0.45, 0.48], [0.20, 0.25, 0.40],
            [0.60, 0.55, 0.45]]
SKIN = [[0.96, 0.80, 0.69], [0.87, 0.67, 0.52], [0.72, 0.52, 0.38], [0.55, 0.38, 0.26], [0.36, 0.24, 0.16]]
HAIR = [[0.08, 0.06, 0.05], [0.30, 0.18, 0.08], [0.60, 0.45, 0.20], [0.55, 0.55, 0.55], [0.85, 0.75, 0.50]]
MOVER_KINDS = ["sedan", "suv", "van"]


# ---- one person -------------------------------------------------------------------------------
def _part(name, x, y, z, geo, rgb, rpy=(0, 0, 0)):
    pose = f"<pose>{x:.3f} {y:.3f} {z:.3f} {rpy[0]:.3f} {rpy[1]:.3f} {rpy[2]:.3f}</pose>"
    return f'<visual name="{name}">{pose}<geometry>{geo}</geometry>{_material(rgb)}</visual>'


def _bx(sx, sy, sz):
    return f"<box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box>"


def person_sdf(p: dict) -> str:
    """Person figure; x = facing direction, origin on the ground between the feet."""
    H, s = p["height"], p["height"] / 1.75
    leg, body, head_r = 0.85 * s, 0.58 * s, 0.11 * s
    stride = 0.25 if p["pose"] == "walking" else 0.0
    out = ""
    for side, y in (("l", 0.10 * s), ("r", -0.10 * s)):
        a = stride if side == "l" else -stride
        out += _part(f"leg_{side}", 0.5 * leg * math.sin(a), y, leg / 2, _bx(0.14 * s, 0.14 * s, leg),
                     p["trousers"], (0, a, 0))
        out += _part(f"arm_{side}", -0.5 * 0.6 * s * math.sin(a), 2.15 * y, leg + body - 0.30 * s,
                     _bx(0.10 * s, 0.10 * s, 0.60 * s), p["shirt"] if p["sleeves"] else p["skin"], (0, -a, 0))
    out += _part("body", 0, 0, leg + body / 2, _bx(0.24 * s, 0.42 * s, body), p["shirt"])
    out += _part("head", 0, 0, H - head_r, f"<sphere><radius>{head_r:.3f}</radius></sphere>", p["skin"])
    out += _part("hair", -0.01, 0, H - 0.45 * head_r, _bx(0.20 * s, 0.20 * s, 0.10 * s), p["hair"])
    pose = f"<pose>{p['e']:.3f} {p['n']:.3f} 0 0 0 {math.radians(p['yaw_deg']):.4f}</pose>"
    return f'\n    <model name="{p["name"]}"><static>true</static>{pose}<link name="link">{out}</link></model>'


def _new_person(rng: random.Random, idx: int, e: float, n: float, group: str) -> dict:
    return {"name": f"person_{idx:03d}", "kind": "person", "cls": 0, "class_name": "person", "group": group,
            "e": round(e, 3), "n": round(n, 3), "yaw_deg": round(rng.uniform(0, 360), 1),
            "length": PERSON_BOX["length"], "width": PERSON_BOX["width"], "height": round(rng.uniform(1.55, 1.95), 2),
            "cx": 0.0, "pose": rng.choice(["standing", "standing", "walking"]), "shirt": rng.choice(SHIRTS),
            "trousers": rng.choice(TROUSERS), "skin": rng.choice(SKIN), "hair": rng.choice(HAIR),
            "sleeves": rng.random() < 0.6}


# ---- placement --------------------------------------------------------------------------------
def _seg_dist(e, n, a, b):
    (x1, y1), (x2, y2) = a, b
    dx, dy = x2 - x1, y2 - y1
    t = max(0.0, min(1.0, ((e - x1) * dx + (n - y1) * dy) / (dx * dx + dy * dy)))
    return math.hypot(e - (x1 + t * dx), n - (y1 + t * dy))


def _free(e, n, r, om: ObstacleMap, lanes, taken) -> bool:
    a = SEARCH_AREA
    if not (a[0] + r + 2 <= e <= a[2] - r - 2 and a[1] + r + 2 <= n <= a[3] - r - 2):
        return False
    if any(math.hypot(e - he, n - hn) < 9.0 + r for he, hn in mv.HOMES):
        return False
    for o in om.obstacles:
        if inside((e, n), o.polygon(r + 1.0)):
            return False
    for g in CITY_GROUND:
        if g["kind"] == "pond" and math.hypot(e - g["e"], n - g["n"]) < g["radius"] + r + 1.0:
            return False
    if any(_seg_dist(e, n, s, t) < r + 3.5 for s, t in lanes):       # keep off the driving lanes
        return False
    return all(math.hypot(e - te, n - tn) > r + tr + 2.0 for te, tn, tr in taken)


def movers(rng: random.Random, n_movers: int):
    """Driving vehicles: each on a road lane, back and forth, 3-7 m/s."""
    roads = [g for g in CITY_GROUND if g["kind"] == "road"]
    out, lanes = [], []
    for i in range(n_movers):
        r = roads[i % len(roads)]
        lane = (1 if (i // len(roads)) % 2 == 0 else -1) * r["width"] / 4
        horiz = r["n1"] == r["n2"]
        a = (r["e1"] + 6, r["n1"] + lane) if horiz else (r["e1"] + lane, r["n1"] + 6)
        b = (r["e2"] - 6, r["n2"] + lane) if horiz else (r["e2"] + lane, r["n2"] - 6)
        kind = rng.choice(MOVER_KINDS)
        k = mv.KINDS[kind]
        out.append({"name": f"mover_{i:02d}_{kind}", "kind": kind, "cls": 0, "class_name": "vehicle",
                    "start": [round(a[0], 2), round(a[1], 2)], "end": [round(b[0], 2), round(b[1], 2)],
                    "speed_mps": round(rng.uniform(3.0, 7.0), 1), "phase": round(rng.random(), 3),
                    "length": k["length"], "width": k["width"], "height": k["height"],
                    "colour": (c := rng.choice(list(mv.CAR_COLOURS))), "rgb": mv.CAR_COLOURS[c]})
        lanes.append((a, b))
    return out, lanes


def layout(seed: int, crowds, singles: int, n_movers: int, n_parked: int, om: ObstacleMap):
    rng = random.Random(seed * 104729 + 17)
    mov, lanes = movers(rng, n_movers)
    people, taken, groups = [], [], []
    for gi, size in enumerate(crowds):
        density = rng.uniform(0.35, 1.3)                         # people per m2
        r = max(1.2, math.sqrt(size / (math.pi * density)))
        for _ in range(500):
            e, n = rng.uniform(SEARCH_AREA[0], SEARCH_AREA[2]), rng.uniform(SEARCH_AREA[1], SEARCH_AREA[3])
            if _free(e, n, r, om, lanes, taken):
                break
        else:
            print(f"  (no room for a crowd of {size}: skipped)")
            continue
        taken.append((e, n, r))
        pts = []
        for _ in range(size * 60):
            if len(pts) == size:
                break
            rr, aa = r * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
            x, y = e + rr * math.cos(aa), n + rr * math.sin(aa)
            if all(math.hypot(x - px, y - py) >= 0.62 for px, py in pts):
                pts.append((x, y))
        name = f"crowd_{gi}"
        for x, y in pts:
            people.append(_new_person(rng, len(people), x, y, name))
        groups.append({"name": name, "e": round(e, 2), "n": round(n, 2), "radius_m": round(r, 2),
                       "people": len(pts), "density_per_m2": round(len(pts) / (math.pi * r * r), 2)})
    for _ in range(singles):
        for _ in range(300):
            e, n = rng.uniform(SEARCH_AREA[0], SEARCH_AREA[2]), rng.uniform(SEARCH_AREA[1], SEARCH_AREA[3])
            if _free(e, n, 0.5, om, lanes, taken):
                break
        else:
            continue
        taken.append((e, n, 0.5))
        people.append(_new_person(rng, len(people), e, n, "single"))
    # parked vehicles (stationary, for the moving-vehicles mode): the vehicles world's own layout,
    # minus anything on a driving lane or among the people
    parked, _ = mv.layout(seed + 5000, n_parked, 0, om)
    parked = [o for o in parked if all(_seg_dist(o["e"], o["n"], s, t) > 3.5 for s, t in lanes)
              and all(math.hypot(o["e"] - te, o["n"] - tn) > tr + o["half"] + 1.0 for te, tn, tr in taken)]
    for o in parked:
        o["name"] = "parked_" + o["name"]
    return people, groups, mov, parked


# ---- build ------------------------------------------------------------------------------------
def mover_sdf(m: dict) -> str:
    (x1, y1), (x2, y2) = m["start"], m["end"]
    yaw = math.atan2(y2 - y1, x2 - x1)
    pose = f"<pose>{x1:.3f} {y1:.3f} 0 0 0 {yaw:.4f}</pose>"
    return (f'\n    <model name="{m["name"]}"><static>true</static>{pose}'
            f'<link name="link">{mv._car(m["kind"], m["rgb"])}</link></model>')


def build(seed: int, crowds, singles: int, n_movers: int, n_parked: int, out_dir: str = HERE) -> dict:
    obstacles = OBSTACLES + CITY_EXTRA
    base = open(os.path.join(HERE, f"{BASE_WORLD}.sdf")).read()
    sdf = base.replace(f'<world name="{BASE_WORLD}">', f'<world name="{NAME}">')
    sdf = re.sub(r"<!--\n  inspection_multi\.sdf — ",
                 f"<!--\n  {NAME}.sdf (GENERATED by make_crowd.py, seed {seed}, do not edit) — ", sdf, count=1)
    sdf, n_removed = re.subn(r'\n?\s*<model name="(target_[a-z_]+|decoy_blue)">.*?</model>', "", sdf, flags=re.S)
    assert n_removed == 5, n_removed
    targets = json.load(open(os.path.join(HERE, f"{BASE_WORLD}_targets.json")))
    origin = targets["origin"]
    obst = {"_comment": f"Obstacle map for {NAME}.sdf (the city's; generated by make_crowd.py).",
            "origin": origin, "obstacles": [obstacle_record(o) for o in obstacles], "ground": CITY_GROUND}
    with open(os.path.join(out_dir, f"{NAME}_obstacles.json"), "w") as f:
        json.dump(obst, f, indent=2)
    om = ObstacleMap.load(os.path.join(out_dir, f"{NAME}_obstacles.json"))

    people, groups, mov, parked = layout(seed, crowds, singles, n_movers, n_parked, om)
    rng = random.Random(seed)
    az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(35, 80))
    sun = [round(-math.cos(el) * math.cos(az), 3), round(-math.cos(el) * math.sin(az), 3), round(-math.sin(el), 3)]
    sdf = re.sub(r"(<light name=\"sun\".*?<direction>)[^<]*(</direction>)",
                 lambda m: f"{m.group(1)}{sun[0]} {sun[1]} {sun[2]}{m.group(2)}", sdf, count=1, flags=re.S)
    roads = [g for g in CITY_GROUND if g["kind"] == "road"]
    models = ("\n    <!-- ===== Roads and flat ground features ===== -->" + "".join(sdf_ground(g, roads) for g in CITY_GROUND)
              + "\n    <!-- ===== City obstacles ===== -->" + "".join(sdf_model(o) for o in obstacles)
              + f"\n    <!-- ===== People, seed {seed} ===== -->" + "".join(person_sdf(p) for p in people)
              + "\n    <!-- ===== Parked vehicles ===== -->" + "".join(mv.sdf_object(o) for o in parked)
              + "\n    <!-- ===== Driving vehicles (moved by sim/scripts/move_objects.py) ===== -->"
              + "".join(mover_sdf(m) for m in mov) + "\n")
    sdf = sdf.replace("  </world>", models + "  </world>")
    with open(os.path.join(out_dir, f"{NAME}.sdf"), "w") as f:
        f.write(sdf)

    keep = ("name", "kind", "cls", "class_name", "group", "e", "n", "yaw_deg", "length", "width", "height", "cx")
    with open(os.path.join(out_dir, f"{NAME}_objects.json"), "w") as f:
        json.dump({"_comment": "Ground truth for the YOLO auto-labeller (tools/auto_label.py): every PERSON's "
                               "3-D box (class 0). e/n = metres East/North of the origin. Generated by "
                               "make_crowd.py.", "world": NAME, "seed": seed, "origin": origin,
                   "classes": CLASSES, "sun_direction": sun, "crowds": groups,
                   "objects": [{k: p[k] for k in keep} for p in people]}, f, indent=2)
    with open(os.path.join(out_dir, f"{NAME}_movers.json"), "w") as f:
        json.dump({"_comment": "Driving vehicles of inspection_crowd.sdf: back and forth between start and end "
                               "(metres East/North) at speed_mps; sim/scripts/move_objects.py.",
                   "world": NAME, "origin": origin,
                   "movers": [{k: v for k, v in m.items() if k != "rgb"} for m in mov],
                   "parked": [{"name": o["name"], "e": o["e"], "n": o["n"]} for o in parked]}, f, indent=2)
    tl = []
    for g in groups:
        lat, lon = enu_to_gps(origin["lat"], origin["lon"], g["e"], g["n"])
        tl.append({"name": g["name"], "east_m": g["e"], "north_m": g["n"], "lat": lat, "lon": lon,
                   "people": g["people"]})
    with open(os.path.join(out_dir, f"{NAME}_targets.json"), "w") as f:
        json.dump({"_comment": f"Crowd centres in {NAME}.sdf, seed {seed}.", "origin": origin, "targets": tl},
                  f, indent=2)
    print(f"wrote {NAME}.sdf (seed {seed}): {len(people)} people in {len(groups)} crowds "
          f"{[g['people'] for g in groups]} + singles, {len(mov)} driving + {len(parked)} parked vehicles")
    return {"people": people, "crowds": groups, "movers": mov, "parked": parked}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--crowds", default="", help="crowd sizes, e.g. 60,25,8 (default: random per seed)")
    p.add_argument("--singles", type=int, default=12, help="single people scattered around")
    p.add_argument("--movers", type=int, default=4, help="driving vehicles")
    p.add_argument("--parked", type=int, default=10, help="parked vehicles")
    a = p.parse_args()
    if a.crowds:
        crowds = [int(x) for x in a.crowds.split(",") if x.strip()]
    else:
        r = random.Random(a.seed)
        crowds = [r.randint(35, 90), r.randint(12, 30), r.randint(4, 10), r.randint(2, 5)]
    build(a.seed, crowds, a.singles, a.movers, a.parked)


if __name__ == "__main__":
    main()
