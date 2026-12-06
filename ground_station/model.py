"""Ground-station state: everything the live map shows, as plain JSON-able dicts.

``GroundStation`` lives in the leader process (the leader is the mission commander and knows
every drone through the heartbeats). The leader calls ``update`` a few times a second with its
own telemetry, the ``MissionControl`` (followers, targets, failures) and the target map; the
web server (``ground_station/server.py``) serves ``live_state()`` to the browser page.

Everything is in metres East/North of the leader's home (``origin``), like the obstacle map.

Recording: with ``record_path`` every update (2 Hz) is appended to a JSON-lines file
(``sim/logs/mission_track.jsonl``), so a finished mission can be replayed in the browser:
    {"k": "static", ...}   origin, obstacles, ground truth, search area, survey path
    {"k": "frame",  ...}   time, leader, drones, targets, mission status
    {"k": "event",  ...}   a failure / recovery event (MissionControl)
    {"k": "log",    ...}   a log line of the leader process
``load_track`` turns such a file back into {static, frames, events, log}.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from common.obstacles import ObstacleMap

NAN = float("nan")
LEADER = -1


def _num(x: float, k: int = 2) -> Optional[float]:
    """Rounded number, or None for NaN/inf (JSON has no NaN)."""
    return None if x is None or not math.isfinite(x) else round(float(x), k)


class LogBuffer(logging.Handler):
    """Keeps the newest log lines of this process (shown in the page's log panel)."""

    def __init__(self, maxlen: int = 300, level: int = logging.INFO):
        super().__init__(level)
        self.lines: deque = deque(maxlen=maxlen)
        self.n = 0

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001 - a bad log call must not break the mission
            return
        if record.name == "leader" and msg.startswith("map: "):
            return   # periodic target-map dump: too chatty for the panel
        self.n += 1
        self.lines.append({"i": self.n, "t": record.created, "level": record.levelname,
                           "src": record.name, "msg": msg})


class GroundStation:
    def __init__(self, origin_lat: float, origin_lon: float, obstacles: Optional[ObstacleMap] = None,
                 truth: Sequence[Tuple[str, float, float]] = (), search_area: Optional[Sequence[float]] = None,
                 photo_dir: Optional[str] = None, record_path: Optional[str] = None,
                 log_buffer: Optional[LogBuffer] = None, t0: Optional[float] = None, record_hz: float = 2.0):
        self.frame = ObstacleMap(origin_lat, origin_lon)      # only for lat/lon <-> metres
        self.t0 = time.time() if t0 is None else t0
        self.photo_dir = photo_dir
        self.logs = log_buffer
        self.static: Dict[str, Any] = {
            "origin": {"lat": origin_lat, "lon": origin_lon},
            "obstacles": self._obstacles(obstacles), "ground": self._ground(obstacles), "truth": [], "search_area": None, "survey": [],
            "homes": {}}
        for name, lat, lon in truth:
            e, n = self.frame.to_local(lat, lon)
            self.static["truth"].append({"name": name, "e": round(e, 2), "n": round(n, 2)})
        if search_area is not None:
            self.static["search_area"] = [float(v) for v in search_area]
        self.static_version = 1
        self.state: Dict[str, Any] = {"t": 0.0, "leader": None, "drones": [], "targets": [],
                                      "mission": {"phase": "starting"}}
        self.trails: Dict[int, List[List[float]]] = {}
        self.events: List[Dict[str, Any]] = []
        self._n_events_src = 0
        # recording
        self.record_path = record_path
        self._rec = None
        self._rec_period = 1.0 / record_hz if record_hz > 0 else 0.0
        self._t_rec = 0.0
        self._rec_static = 0
        self._rec_log = 0
        self._rec_events = 0
        if record_path:
            os.makedirs(os.path.dirname(os.path.abspath(record_path)), exist_ok=True)
            self._rec = open(record_path, "w")

    # ---- static parts -------------------------------------------------------------------
    def _obstacles(self, om: Optional[ObstacleMap]) -> List[Dict[str, Any]]:
        if om is None:
            return []
        # obstacle map origin -> our origin (normally the same point: the leader's home)
        lat0, lon0 = om.lat0, om.lon0
        de, dn = self.frame.to_local(lat0, lon0)
        out = []
        for o in om.obstacles:
            out.append({"name": o.name, "kind": o.kind, "shape": o.shape, "e": round(o.e + de, 2),
                        "n": round(o.n + dn, 2), "height": o.height, "size_e": o.size_e,
                        "size_n": o.size_n, "yaw_deg": o.yaw_deg, "radius": o.radius})
        return out

    def _ground(self, om: Optional[ObstacleMap]) -> List[Dict[str, Any]]:
        """Roads, car parks, ponds: shifted to our origin like the obstacles."""
        if om is None:
            return []
        de, dn = self.frame.to_local(om.lat0, om.lon0)
        out = []
        for g in getattr(om, "ground", []):
            g = dict(g)
            for k in ("e", "e1", "e2"):
                if k in g:
                    g[k] = round(g[k] + de, 2)
            for k in ("n", "n1", "n2"):
                if k in g:
                    g[k] = round(g[k] + dn, 2)
            out.append(g)
        return out

    def set_survey(self, waypoints_ne: Iterable[Tuple[float, float]]) -> None:
        self.static["survey"] = [[round(e, 2), round(n, 2)] for e, n in waypoints_ne]
        self.static_version += 1

    def _home(self, key: str, lat: float, lon: float) -> None:
        if key not in self.static["homes"] and lat == lat and lon == lon:
            e, n = self.frame.to_local(lat, lon)
            self.static["homes"][key] = [round(e, 2), round(n, 2)]
            self.static_version += 1

    # ---- live update ----------------------------------------------------------------------
    def _trail(self, key: int, e: float, n: float, alt: float) -> None:
        tr = self.trails.setdefault(key, [])
        if not tr or math.hypot(e - tr[-1][0], n - tr[-1][1]) >= 1.0 or abs(alt - tr[-1][2]) >= 1.0:
            tr.append([round(e, 1), round(n, 1), round(alt, 1)])
            if len(tr) > 6000:
                del tr[: len(tr) - 6000]

    def update(self, now: float, leader: Optional[Tuple[float, ...]] = None, leader_state: str = "",
               mc=None, tmap=None, search_done: bool = False, leader_home: Optional[Tuple[float, float]] = None
               ) -> None:
        """``leader`` = (lat, lon, rel_alt, ve, vn, vu) or None; ``mc`` = MissionControl or None."""
        t = now - self.t0
        if leader_home is not None:
            self._home("leader", *leader_home)
        lead = None
        if leader is not None and leader[0] == leader[0]:
            lat, lon, alt, ve, vn, vu = leader
            e, n = self.frame.to_local(lat, lon)
            lead = {"e": round(e, 2), "n": round(n, 2), "alt": _num(alt, 1), "ve": _num(ve), "vn": _num(vn),
                    "speed": _num(math.hypot(ve, vn), 1), "state": leader_state}
            self._trail(LEADER, e, n, alt)

        drones = []
        for m in (mc.team() if mc is not None else []):
            if m.lat != m.lat:
                continue
            e, n = self.frame.to_local(m.lat, m.lon)
            ve, vn, _vu = m.vel
            self._home(m.name, m.home_lat, m.home_lon)
            drones.append({"id": m.index, "name": m.name, "e": round(e, 2), "n": round(n, 2),
                           "alt": _num(m.rel_alt, 1), "ve": _num(ve), "vn": _num(vn),
                           "speed": _num(math.hypot(ve, vn), 1), "state": m.state,
                           "target": m.target_id if m.target_id >= 0 else None, "battery": _num(m.battery, 0),
                           "lost": bool(m.lost), "age": _num(now - m.last_heard, 1),
                           "yields": int(m.n_yield), "detours": int(m.n_detour),
                           "dist": _num(m.dist_m, 0), "inspected": int(m.n_inspected)})
            if not m.lost:
                self._trail(m.index, e, n, m.rel_alt if m.rel_alt == m.rel_alt else 0.0)

        targets = []
        if mc is not None and mc.coord.tasks:
            for task in sorted(mc.coord.tasks.values(), key=lambda x: x.target_id):
                e, n = self.frame.to_local(task.pkt.lat, task.pkt.lon)
                fol = None if task.follower is None else f"F{task.follower}"
                targets.append({"id": task.target_id, "label": task.pkt.label, "e": round(e, 2),
                                "n": round(n, 2), "state": task.state, "follower": fol,
                                "offset": _num(task.final_offset_m), "photos": int(task.photos),
                                "seen": int(task.seen), "note": task.note, "reassigned": int(task.reassigned),
                                "found": _num(task.t_found - self.t0, 1), "sheet": self._sheet(task)})
        elif tmap is not None:
            for mt in sorted(tmap.targets.values(), key=lambda x: x.target_id):
                e, n = self.frame.to_local(mt.lat, mt.lon)
                targets.append({"id": mt.target_id, "label": mt.label, "e": round(e, 2), "n": round(n, 2),
                                "state": "found", "follower": None, "offset": None, "photos": 0, "seen": 0,
                                "note": "", "reassigned": 0, "found": None, "sheet": None})

        mission: Dict[str, Any] = {"phase": leader_state or "?", "search_done": bool(search_done),
                                   "n_found": len(targets)}
        if mc is not None:
            real = [x for x in targets if x["state"] != "duplicate"]
            mission.update(ending=mc.ending, done=bool(mc.done), progress=mc.coord.progress(),
                           inspected=sum(x["state"] == "done" for x in real), total=len(real),
                           safety=mc.safety_summary())
            if mc.link is not None and mc.link.p > 0:
                mission["radio"] = mc.link.stats()
            for ts, text in mc.coord.events[self._n_events_src:]:
                self.events.append({"t": round(ts - self.t0, 1), "text": text})
            self._n_events_src = len(mc.coord.events)
        self.state = {"t": round(t, 2), "leader": lead, "drones": drones, "targets": targets, "mission": mission}
        self._record(now)

    def _sheet(self, task) -> Optional[str]:
        """File name of the follower's contact sheet for this target, if it exists."""
        if not self.photo_dir or task.state != "done" or task.follower is None:
            return None
        name = f"target{task.target_id}_F{task.follower}_sheet.jpg"
        return name if os.path.exists(os.path.join(self.photo_dir, name)) else None

    # ---- outputs --------------------------------------------------------------------------
    def log_lines(self, last: int = 80) -> List[Dict[str, Any]]:
        if self.logs is None:
            return []
        return [dict(x, t=round(x["t"] - self.t0, 1)) for x in list(self.logs.lines)[-last:]]

    def live_state(self) -> Dict[str, Any]:
        return {"mode": "live", "static": self.static, "static_version": self.static_version,
                "frame": self.state, "events": self.events, "log": self.log_lines(),
                "trails": {str(k): v for k, v in self.trails.items()}}

    def _write(self, obj: Dict[str, Any]) -> None:
        self._rec.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def _record(self, now: float) -> None:
        if self._rec is None:
            return
        if self._rec_static != self.static_version:
            self._rec_static = self.static_version
            self._write(dict(self.static, k="static"))
        for ev in self.events[self._rec_events:]:
            self._write(dict(ev, k="event"))
        self._rec_events = len(self.events)
        if self.logs is not None:
            for x in list(self.logs.lines):
                if x["i"] > self._rec_log:
                    self._write({"k": "log", "t": round(x["t"] - self.t0, 1), "level": x["level"],
                                 "src": x["src"], "msg": x["msg"]})
                    self._rec_log = x["i"]
        if now - self._t_rec >= self._rec_period:
            self._t_rec = now
            self._write(dict(self.state, k="frame"))
            self._rec.flush()

    def close(self) -> None:
        if self._rec is not None:
            self._write(dict(self.state, k="frame"))   # final state
            self._rec.close()
            self._rec = None


def load_track(path: str) -> Dict[str, Any]:
    """A recorded mission -> {"static", "frames", "events", "log"} (for the replay page)."""
    static: Dict[str, Any] = {}
    frames, events, logs = [], [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue   # e.g. the last line of a recording cut short
            k = obj.pop("k", None)
            if k == "static":
                static = obj           # the newest static part has everything (survey path, homes)
            elif k == "frame":
                frames.append(obj)
            elif k == "event":
                events.append(obj)
            elif k == "log":
                logs.append(obj)
    if not frames:
        raise ValueError(f"{path}: no frames recorded")
    return {"mode": "replay", "static": static, "frames": frames, "events": events, "log": logs}
