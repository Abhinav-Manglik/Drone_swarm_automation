"""Popup notifications for crowd-level / drone-recommendation changes.

A notification is made only when the committed (crowd level, recommended drones) pair changes, so
the same condition never pops up twice in a row. The page shows unacknowledged ones as popups;
Dismiss acknowledges one. Newer ones supersede older unacknowledged ones (marked "superseded").
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import List, Optional

SEVERITY = {"low": "info", "medium": "warning", "high": "critical"}


class NotificationManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.items = deque(maxlen=cfg.get("keep", 50))
        self.last_key = None
        self._id = 0
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self.last_key = None

    def consider(self, mode_label: str, crowd: dict, deploy: dict, when: Optional[float] = None) -> Optional[dict]:
        key = (crowd["level"], deploy["recommended"])
        with self._lock:
            if key == self.last_key:
                return None
            if self.last_key is None and crowd["people"] == 0:
                return None                               # nothing seen yet: no popup
            self.last_key = key
            for it in self.items:
                if not it["acked"]:
                    it["superseded"] = True
            self._id += 1
            lvl = crowd["level"]
            n = {"id": self._id, "ts": when or time.time(), "mode": mode_label, "level": lvl,
                 "severity": SEVERITY.get(lvl, "info"), "people": crowd["people"],
                 "people_in_view": crowd["visible"], "density_per_100m2": crowd["density_per_100m2"],
                 "recommended": deploy["recommended"], "deployed": deploy["deployed"],
                 "additional_needed": deploy["additional_needed"], "capped": deploy["capped"],
                 "action": self.cfg.get("actions", {}).get(lvl, ""),
                 "note": deploy["mode"], "acked": False, "superseded": False}
            live_fleet = deploy.get("fleet_source", "").startswith("ground station")
            if not live_fleet:
                n["action"] += " (Drones deployed: unknown, the ground station is offline.)"
            elif deploy["additional_needed"] > 0:
                n["action"] += f" Recommended: {deploy['additional_needed']} more drone(s)."
            if deploy["capped"]:
                n["action"] += f" Needs {deploy['uncapped']}, but the fleet has only {deploy['fleet_size']}."
            self.items.append(n)
            return n

    def ack(self, nid: int) -> bool:
        with self._lock:
            for it in self.items:
                if it["id"] == nid:
                    it["acked"] = True
                    return True
        return False

    def list(self) -> List[dict]:
        with self._lock:
            return [dict(it) for it in self.items]
