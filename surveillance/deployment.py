"""Drone deployment RECOMMENDATION from the crowd condition (no drone is commanded here).

    needed by level    = min_drones_by_level[level]                (e.g. low 1, medium 2, high 4)
    needed by people   = ceil(people / people_per_drone)
    needed by coverage = ceil(crowd area / coverage_m2_per_drone)  (crowd area: hull of the people
                                                                    + crowd_margin_m all round)
    recommended        = max of the three, never more than the fleet (capped flag set when cut)
    additional needed  = recommended - drones deployed now

The fleet (size and drones in the air) comes from the live ground station; without it the fleet
size is fleet_size_without_gs and 0 deployed. "Deployed" is what the ground station reports as
flying: it is never set by this module. A new recommendation is committed only after it held for
dwell_s, and the change is reported once (no repeated deployment commands / popups).
"""

from __future__ import annotations

import math
from typing import Optional

from surveillance.crowd import Hysteresis


class DeploymentEngine:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.state = Hysteresis(cfg.get("dwell_s", 10.0), initial=None)

    def raw(self, level: str, people: int, crowd_area_m2: float, fleet_size: int) -> dict:
        c = self.cfg
        by_level = int(c["min_drones_by_level"].get(level, 1))
        by_people = math.ceil(people / c["people_per_drone"]) if people else 0
        by_area = math.ceil(crowd_area_m2 / c["coverage_m2_per_drone"]) if crowd_area_m2 else 0
        need = max(by_level, by_people, by_area)
        return {"by_level": by_level, "by_people": by_people, "by_coverage": by_area, "uncapped": need,
                "recommended": min(need, fleet_size) if fleet_size > 0 else need,
                "capped": fleet_size > 0 and need > fleet_size}

    def update(self, t: float, level: str, people: int, crowd_area_m2: float, fleet: dict) -> dict:
        r = self.raw(level, people, crowd_area_m2, fleet["size"])
        changed = self.state.update(t, r["recommended"])
        rec = self.state.value
        return {**r, "recommended": rec, "pending": self.state.pending, "changed": changed,
                "deployed": fleet["deployed"], "fleet_size": fleet["size"], "fleet_source": fleet["source"],
                "additional_needed": max(0, rec - fleet["deployed"]),
                "mode": "recommendation (simulation): no drone command is sent"}


def fleet_from_gs(frame: Optional[dict], fallback_size: int) -> dict:
    """Fleet size and drones in the air from the ground station's live frame (/api/state)."""
    if not frame or not frame.get("drones"):
        return {"size": fallback_size, "deployed": 0, "available": fallback_size,
                "source": "config (no live ground station)", "drones": []}
    drones = frame["drones"]
    flying = [d for d in drones if d.get("state") not in ("landed", None) and (d.get("alt") or 0) > 0.5]
    idle = [d for d in flying if d.get("state") == "idle"]
    return {"size": len(drones), "deployed": len(flying), "available": len(idle),
            "source": "ground station (simulated followers)",
            "drones": [{"name": d.get("name"), "state": d.get("state"), "alt": d.get("alt")} for d in drones]}
