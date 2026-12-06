"""Detection manager: the active mode and what happens to each frame in it.

    Selected mode -> model (ModelManager) -> YOLO detection -> ground position (geometry) ->
    tracking (GroundTracker) -> counting -> crowd level / moving state -> drone recommendation ->
    notifications -> result for the dashboard (+ annotated frame)

Modes (surveillance/config/surveillance.json "modes"; "kind" says which processing):
    existing  PADS: the running mission's own detector, unchanged; shown from the ground station
    moving    vehicles with a ground speed; moving / stopped
    people    people, unique count, density, crowd level, drone recommendation, popups
A new category = a new entry in "modes" with an existing kind (e.g. "moving" with other classes),
or a new kind handled in _process below.
Switching mode resets the tracker and counters (the models stay loaded): no restart needed.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from common.geo import enu_to_gps
from common.yolo_util import REPO
from surveillance import geometry
from surveillance.crowd import CrowdLevel, UniqueCounter
from surveillance.deployment import DeploymentEngine, fleet_from_gs
from surveillance.model_manager import ModelManager
from surveillance.notifications import NotificationManager
from surveillance.tracking import GroundTracker

LEVEL_BGR = {"low": (235, 160, 60), "medium": (40, 170, 255), "high": (60, 60, 235)}


def default_origin() -> Tuple[float, float]:
    """Gazebo world origin (all project worlds share it): lat/lon of x = y = 0."""
    with open(os.path.join(REPO, "sim", "worlds", "inspection_multi_targets.json")) as f:
        o = json.load(f)["origin"]
    return o["lat"], o["lon"]


class DetectionManager:
    def __init__(self, cfg: dict, models: ModelManager, notifications: NotificationManager):
        self.cfg, self.models, self.notes = cfg, models, notifications
        self.mode = "pads"
        self.conf: Dict[str, float] = {k: m.get("conf", 0.35) for k, m in cfg["modes"].items()}
        self.origin = default_origin()
        self._lock = threading.RLock()
        self._reset()

    # ---- mode -------------------------------------------------------------------------------------
    def modes(self) -> List[dict]:
        return [{"key": k, "label": m["label"], "kind": m["kind"], "about": m.get("about", ""),
                 "conf": self.conf.get(k)} for k, m in self.cfg["modes"].items()]

    def set_mode(self, mode: str) -> None:
        if mode not in self.cfg["modes"]:
            raise ValueError(f"unknown mode {mode}")
        with self._lock:
            self.mode = mode
            self._reset()

    def set_conf(self, mode: str, conf: float) -> None:
        with self._lock:
            self.conf[mode] = min(0.95, max(0.05, float(conf)))

    def _reset(self) -> None:
        m = self.cfg["modes"][self.mode]
        tr = m.get("tracking", {})
        self.tracker = GroundTracker(gate_m=tr.get("gate_m", 2.0), min_hits=tr.get("min_hits", 3),
                                     max_missed_s=tr.get("max_missed_s", 2.0),
                                     speed_window_s=m.get("speed_window_s", 1.0),
                                     moving_above_mps=m.get("moving_above_mps", 1.0),
                                     stopped_below_mps=m.get("stopped_below_mps", 0.5))
        u = m.get("unique", {})
        self.counter = UniqueCounter(u.get("merge_m", 1.0), u.get("reid_window_s", 300.0))
        self.level = CrowdLevel(self.cfg["crowd"]["levels"], self.cfg["crowd"]["dwell_s"])
        self.deploy = DeploymentEngine(self.cfg["deployment"])
        self.notes.reset()
        self.ever_moving: set = set()
        self.ever_vehicles: set = set()
        self.t_start: Optional[float] = None
        self.frames = 0

    # ---- one frame -----------------------------------------------------------------------------------
    def process(self, frame: np.ndarray, meta: Optional[dict], t: float, src_name: str, src_kind: str,
                src_cfg: Optional[dict], gs: dict) -> Tuple[dict, np.ndarray]:
        with self._lock:
            mcfg = self.cfg["modes"][self.mode]
            if self.t_start is None:
                self.t_start = t
            self.frames += 1
            if mcfg["kind"] == "existing":
                return self._pads(frame, gs)
            return self._detect(frame, meta, t, src_name, src_kind, src_cfg, gs, mcfg)

    def _pads(self, frame, gs) -> Tuple[dict, np.ndarray]:
        fr = (gs or {}).get("frame") or {}
        targets = [{"id": x.get("id"), "label": x.get("label"), "state": x.get("state"),
                    "follower": x.get("follower"), "e": x.get("e"), "n": x.get("n")} for x in fr.get("targets", [])]
        for x in targets:
            if x["e"] is not None:
                x["lat"], x["lon"] = (round(v, 7) for v in enu_to_gps(*self._gs_origin(gs), x["e"], x["n"]))
        res = {"mode": self.mode, "kind": "existing", "mission_live": bool(fr),
               "mission": fr.get("mission"), "targets": targets,
               "note": "The mission's own detector is used, unchanged; this page runs no detection in PADS mode."}
        img = frame.copy()
        _banner(img, "PADS: existing mission detector (unchanged)  |  live map http://127.0.0.1:8080/")
        return res, img

    def _gs_origin(self, gs) -> Tuple[float, float]:
        o = ((gs or {}).get("static") or {}).get("origin")
        if isinstance(o, dict) and "lat" in o:
            return o["lat"], o["lon"]
        if isinstance(o, (list, tuple)) and len(o) >= 2:
            return o[0], o[1]
        return self.origin

    def _detect(self, frame, meta, t, src_name, src_kind, src_cfg, gs, mcfg) -> Tuple[dict, np.ndarray]:
        h, w = frame.shape[:2]
        key, warning = self.models.resolve(mcfg, src_kind)
        res = {"mode": self.mode, "kind": mcfg["kind"], "model": None, "warning": warning, "t": round(t, 2)}
        if key is None:
            img = frame.copy()
            _banner(img, f"{mcfg['label']}: no model available")
            return res, img
        keep = mcfg.get("classes", {}).get(key, [])
        conf = self.conf[self.mode]
        dets = self.models.detect(key, frame, conf, keep)
        res.update(model=self.models.cfg[key]["weights"], classes_used=keep, conf=conf)

        # ground positions
        georef = bool(meta and src_cfg)
        if georef:
            cam = geometry.camera(src_cfg)
            centre, r = geometry.camera_pose(meta, src_cfg)
            fp = geometry.footprint(centre, r, cam, max_range_m=60.0)
            view_area = geometry.polygon_area(fp)
            z = mcfg.get("object_height_m", 0.0)
            for d in dets:
                x1, y1, x2, y2 = d["box"]
                d["xy"] = geometry.pixel_to_ground((x1 + x2) / 2, (y1 + y2) / 2, centre, r, cam, z)
            res["drone_alt_m"] = round(float(centre[2]), 1)
        else:
            mpp = self.cfg["video_defaults"]["metres_per_pixel"]
            view_area = w * h * mpp * mpp
            for d in dets:
                x1, y1, x2, y2 = d["box"]
                d["xy"] = ((x1 + x2) / 2 * mpp, -(y1 + y2) / 2 * mpp)
        dets = [d for d in dets if d["xy"] is not None]
        ids = self.tracker.update(t, dets)
        for d, tid in zip(dets, ids):
            d["track"] = tid
        res.update(georeferenced=georef, view_area_m2=round(view_area, 1), detections_raw=len(dets))
        if georef:
            res["position_note"] = "ground positions from the drone's true pose (drone motion removed)"
        else:
            res["position_note"] = (f"no drone pose: positions = pixels x {self.cfg['video_defaults']['metres_per_pixel']} m "
                                    f"(fixed camera assumed)")

        if mcfg["kind"] == "moving":
            out = self._moving(t, res, georef)
        else:
            out = self._people(t, res, view_area, georef, gs, mcfg)
        img = self._draw(frame, dets, mcfg, out)
        return out, img

    def _gps(self, x, y, georef):
        if not georef:
            return None, None
        la, lo = enu_to_gps(self.origin[0], self.origin[1], x, y)
        return round(la, 7), round(lo, 7)

    def _moving(self, t, res, georef) -> dict:
        tracks = []
        for tr in self.tracker.visible():
            self.ever_vehicles.add(tr.id)
            if tr.moving:
                self.ever_moving.add(tr.id)
            la, lo = self._gps(*tr.xy, georef)
            tracks.append({"id": tr.id, "cls": tr.cls, "moving": tr.moving, "measured": tr.measured,
                           "speed_mps": round(tr.speed, 2),
                           "speed_kmh": round(tr.speed * 3.6, 1),
                           "heading_deg": None if tr.heading_deg is None else round(tr.heading_deg),
                           "e": round(tr.xy[0], 2), "n": round(tr.xy[1], 2), "lat": la, "lon": lo,
                           "conf": tr.conf, "box": tr.box})
        tracks.sort(key=lambda x: (not x["moving"], -x["speed_mps"]))
        truth = self._movers_truth(tracks) if georef else None
        res.update(tracks=tracks, moving_now=sum(x["moving"] for x in tracks),
                   stopped_now=sum(x["measured"] and not x["moving"] for x in tracks),
                   measuring_now=sum(not x["measured"] for x in tracks),
                   unique_vehicles=len(self.ever_vehicles), unique_moving=len(self.ever_moving), truth=truth,
                   rule=(f"moving above {self.cfg['modes'][self.mode].get('moving_above_mps')} m/s, stopped again "
                         f"below {self.cfg['modes'][self.mode].get('stopped_below_mps')} m/s"))
        return res

    def _movers_truth(self, tracks) -> Optional[dict]:
        """Compare with the simulator's true vehicle speeds (sim/logs/movers_truth.json), if fresh."""
        p = os.path.join(REPO, "sim", "logs", "movers_truth.json")
        try:
            if time.time() - os.path.getmtime(p) > 5:
                return None
            vs = json.load(open(p))["vehicles"]
        except (OSError, ValueError, KeyError):
            return None
        right = 0
        for x in tracks:
            best = min(vs, key=lambda v: math.hypot(v["e"] - x["e"], v["n"] - x["n"]), default=None)
            if best is None or math.hypot(best["e"] - x["e"], best["n"] - x["n"]) > 4.0:
                x["truth"] = None
                continue
            x["truth"] = {"name": best["name"], "moving": best["moving"], "speed_mps": best["speed_mps"]}
            right += x["measured"] and best["moving"] == x["moving"]
        matched = sum(1 for x in tracks if x.get("truth") and x["measured"])
        return {"matched": matched, "state_correct": right}

    def _people(self, t, res, view_area, georef, gs, mcfg) -> dict:
        ccfg = self.cfg["crowd"]
        vis = self.tracker.visible()
        self.counter.update(t, [(tr.id, tr.xy[0], tr.xy[1]) for tr in vis])
        recent = self.counter.recent(t, ccfg["window_s"])
        people = len(recent)
        density = 100.0 * len(vis) / view_area if view_area > 0 else 0.0
        level, cand, _ = self.level.update(t, people, density)
        area = geometry.hull_area_with_margin([(r_["x"], r_["y"]) for r_ in recent],
                                              self.cfg["deployment"]["crowd_margin_m"])
        fleet = fleet_from_gs((gs or {}).get("frame"), self.cfg["deployment"]["fleet_size_without_gs"])
        dep = self.deploy.update(t, level, people, area, fleet)
        crowd = {"visible": len(vis), "people": people, "unique_total": self.counter.total(),
                 "window_s": ccfg["window_s"], "density_per_100m2": round(density, 2),
                 "density_area_per_100m2": round(100.0 * people / area, 2) if area else 0.0,
                 "view_area_m2": round(view_area, 1), "crowd_area_m2": round(area, 1), "level": level,
                 "candidate": cand, "pending_since_s": None, "raw_detections": res["detections_raw"]}
        if self.level.state.pending is not None:
            crowd["pending_since_s"] = round(t - self.level.state.since, 1)
        note = self.notes.consider(mcfg["label"], crowd, dep)
        people_list = []
        for tr in vis:
            la, lo = self._gps(*tr.xy, georef)
            people_list.append({"track": tr.id, "uid": self.counter.track_to_uid.get(tr.id),
                                "e": round(tr.xy[0], 2), "n": round(tr.xy[1], 2), "lat": la, "lon": lo,
                                "conf": tr.conf})
        res.update(crowd=crowd, deployment=dep, fleet=fleet, people=people_list,
                   new_notification=note["id"] if note else None,
                   thresholds={"levels": ccfg["levels"], "dwell_s": ccfg["dwell_s"]})
        return res

    # ---- drawing ------------------------------------------------------------------------------------------
    def _draw(self, frame, dets, mcfg, out) -> np.ndarray:
        img = frame.copy()
        tracks = self.tracker.tracks
        for d in dets:
            tr = tracks.get(d["track"])
            x1, y1, x2, y2 = (int(v) for v in d["box"])
            confirmed = tr is not None and tr.hits >= self.tracker.min_hits
            if mcfg["kind"] == "moving":
                col = (40, 40, 235) if tr and tr.moving else (200, 170, 60) if tr and tr.measured else (160, 160, 160)
                state = ("MOVING" if tr.moving else "stopped") if tr and tr.measured else "measuring"
                txt = f"#{d['track']} {state} {tr.speed:.1f} m/s" if tr else ""
            else:
                uid = self.counter.track_to_uid.get(d["track"])
                col = (60, 210, 60)
                txt = f"P{uid}" if uid else ""
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 if confirmed else 1)
            if txt and confirmed:
                cv2.putText(img, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        if mcfg["kind"] == "moving":
            _banner(img, f"{mcfg['label']}: {out['moving_now']} moving, {out['stopped_now']} stopped  "
                         f"(tracks so far: {out['unique_vehicles']}, {out['unique_moving']} moving)")
        else:
            c = out["crowd"]
            _banner(img, f"{mcfg['label']}: {c['visible']} in view, {c['people']} unique (last {c['window_s']} s), "
                         f"{c['density_per_100m2']:.2f}/100 m2  ->  {c['level'].upper()}, "
                         f"recommend {out['deployment']['recommended']} drone(s)", LEVEL_BGR.get(c["level"]))
        return img


def _banner(img, text, colour=(40, 40, 40)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), colour, -1)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
