#!/usr/bin/env python3
"""YOLO detection dashboard for the FOLLOWER drones' cameras (separate from the ground station).

    .venv/bin/python -m follower_dashboard --open          # http://127.0.0.1:8090/

Start it next to a mission (sim/scripts/run_mission.sh) in a second terminal, or on its own to
look at the photos of the last mission. It only READS: nothing in the mission changes.

Images (two sources, both the followers' existing camera system):
  live     every follower's camera stream from the camera bridge (tcp://127.0.0.1:5602, 5603, ...),
           as an extra viewer (the bridge serves each client separately; the follower keeps its
           own stream). One frame per follower every --every-s seconds, the raw image.
  photos   the inspection photos the followers save (sim/logs/inspections/target<ID>_F<i>_<k>.jpg),
           picked up as soon as they are written. These already carry the follower's own overlay
           (its box, the yellow aim cross, the caption strip).
Detection: the project's trained YOLO model (models/vehicles_yolo11n.pt, classes taken from the
model itself), on every image. The target = the target-class object at the follower's aim point:
for live frames from the live ground station (which target each follower is inspecting, its
height and distance, http://127.0.0.1:8080/api/state, if the mission runs), for photos from the
inspection geometry (follower i circles at --inspect-alt + i * --alt-sep, --orbit-radius away).

HTTP (GET only, 127.0.0.1):
  /                     the page (follower_dashboard/static/index.html)
  /api/info             model, its classes, target classes, sources, status
  /api/pipeline         how the follower finds each target, step by step (live mission, else the last one)
  /api/captures?since=N new captures after id N (metadata + detections), newest last
  /api/capture/<id>     one capture
  /img/<id>.jpg         the image of a capture (no boxes drawn: the page draws them)
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import os
import re
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Deque, Dict, List, Optional, Tuple

import cv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from follower_dashboard.detection import Detector, aim_point, assign_roles  # noqa: E402

log = logging.getLogger("follower_dashboard")
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "static", "index.html")
PHOTO_RE = re.compile(r"^target(\d{1,4})_F(\d{1,2})_(\d{1,2})\.jpg$")
PHOTO_CAPTION_PX = 26                          # black caption strip PhotoSet.add draws at the bottom
CAM_UP_M, TARGET_HEIGHT_M = 0.22, 0.8          # as in follower/inspection_camera.py, follower_nav.py


class LiveCamera:
    """Newest frame of one follower's camera, read in a thread (reconnects on its own)."""

    def __init__(self, index: int, port: int):
        from leader.leader_vision_nav import TcpFrameSource      # the followers' own frame reader
        self.index, self.port = index, port
        self.source = TcpFrameSource(port=port)
        self.frame = None
        self.t = 0.0
        self.n = 0
        self._lock = threading.Lock()
        threading.Thread(target=self._run, name=f"camera F{index}", daemon=True).start()

    def _run(self) -> None:
        while True:
            f = self.source.read()
            if f is not None:
                with self._lock:
                    self.frame, self.t = f, time.time()
                    self.n += 1

    def latest(self):
        with self._lock:
            return (None, 0.0) if self.frame is None else (self.frame.copy(), self.t)

    @property
    def connected(self) -> bool:
        return time.time() - self.t < 3.0


class Dashboard:
    def __init__(self, args, detector: Detector):
        self.a, self.det = args, detector
        # kept separately: live frames come every second and must not push the photos out
        self.store: Dict[str, Deque[dict]] = {"live": collections.deque(maxlen=args.keep),
                                              "photo": collections.deque(maxlen=args.keep)}
        self.images: Dict[int, bytes] = {}
        self._next = 1
        self._lock = threading.Lock()
        self.cams = [LiveCamera(i, args.camera_base + i) for i in range(args.followers)] if args.live else []
        self.gs: Optional[dict] = None          # last ground-station frame (drones, targets)
        self.gs_t = 0.0
        self.gs_static: Optional[dict] = None    # ground-station static data (world origin, homes)
        self._truth: Tuple[float, list] = (0.0, [])
        self.seen_photos: Dict[str, float] = {}
        self.started = time.time()
        self.n_live = self.n_photos = 0
        self.infer_ms: Deque[float] = collections.deque(maxlen=20)

    # ---- capture ---------------------------------------------------------------------------
    def _add(self, img, meta: dict, mask_bottom: int = 0) -> dict:
        t0 = time.time()
        if mask_bottom:                  # the follower's caption strip: text, not part of the scene
            work = img.copy()
            work[-mask_bottom:] = 0
            dets = self.det(work)
        else:
            dets = self.det(img)
        self.infer_ms.append(1000 * (time.time() - t0))
        h, w = img.shape[:2]
        ti = assign_roles(dets, w, self.a.target_labels, tuple(meta["aim"]) if meta.get("aim") else None,
                          self.a.max_off)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        counts = collections.Counter(d["name"] for d in dets)
        with self._lock:
            cid = self._next
            self._next += 1
            cap = {"id": cid, "t": round(time.time(), 2), "w": w, "h": h, "detections": dets,
                   "target_index": ti, "counts": dict(counts), "infer_ms": round(self.infer_ms[-1], 1), **meta}
            q = self.store[meta["source"]]
            if len(q) == q.maxlen:
                self.images.pop(q[0]["id"], None)
            q.append(cap)
            self.images[cid] = jpg.tobytes()
        return cap

    def _gs_poll(self) -> None:
        if not self.a.gs_url or time.time() - self.gs_t < 1.0:
            return
        self.gs_t = time.time()
        try:
            with urllib.request.urlopen(self.a.gs_url.rstrip("/") + "/api/state", timeout=0.4) as r:
                data = json.loads(r.read())
            self.gs = data.get("frame")
            self.gs_static = data.get("static") or self.gs_static
        except Exception:
            self.gs = None

    def _live_meta(self, cam: LiveCamera, w: int, h: int) -> dict:
        meta = {"source": "live", "follower": f"F{cam.index}", "aim": None, "target_id": None,
                "drone_state": None, "alt": None, "dist_m": None}
        drones = (self.gs or {}).get("drones", [])
        d = next((x for x in drones if x.get("id") == cam.index), None)
        if d is None:
            return meta
        meta.update(drone_state=d.get("state"), alt=d.get("alt"), target_id=d.get("target"))
        tgt = next((x for x in (self.gs or {}).get("targets", []) if x.get("id") == d.get("target")), None)
        if tgt is not None and d.get("alt") is not None:
            dist = math.hypot(d["e"] - tgt["e"], d["n"] - tgt["n"])
            meta["dist_m"] = round(dist, 1)
            if abs(dist - self.a.orbit_radius) <= self.a.ring_m:   # on its inspection circle: camera on target
                meta["aim"] = list(aim_point(w, h, dist, d["alt"] + CAM_UP_M - TARGET_HEIGHT_M))
        return meta

    def _photo_meta(self, name: str, w: int, h: int) -> dict:
        m = PHOTO_RE.match(name)
        tid, fi, k = int(m.group(1)), int(m.group(2)), int(m.group(3))
        alt = self.a.inspect_alt + fi * self.a.alt_sep
        try:
            mtime = os.path.getmtime(os.path.join(self.a.photo_dir, name))
        except OSError:
            mtime = time.time()
        return {"source": "photo", "follower": f"F{fi}", "file": name, "view": k, "target_id": tid, "mtime": mtime,
                "aim": list(aim_point(w, h, self.a.orbit_radius, alt + CAM_UP_M - TARGET_HEIGHT_M)),
                "alt": alt, "dist_m": self.a.orbit_radius, "drone_state": "inspecting"}

    def _scan_photos(self) -> None:
        d = self.a.photo_dir
        if not os.path.isdir(d):
            return
        new = []
        for name in os.listdir(d):
            if not PHOTO_RE.match(name):
                continue
            p = os.path.join(d, name)
            try:
                mt = os.path.getmtime(p)
            except OSError:
                continue
            if self.seen_photos.get(name) != mt and time.time() - mt > 0.5:   # fully written
                new.append((mt, name))
        for mt, name in sorted(new):
            img = cv2.imread(os.path.join(d, name))
            self.seen_photos[name] = mt
            if img is None:
                continue
            self._add(img, self._photo_meta(name, img.shape[1], img.shape[0]), mask_bottom=PHOTO_CAPTION_PX)
            self.n_photos += 1

    def worker(self) -> None:
        last = {c.index: 0.0 for c in self.cams}
        while True:
            try:
                self._gs_poll()
                self._scan_photos()
                for cam in self.cams:
                    frame, t = cam.latest()
                    if frame is None or t <= last[cam.index] or time.time() - last[cam.index] < self.a.every_s:
                        continue
                    last[cam.index] = time.time()
                    self._add(frame, self._live_meta(cam, frame.shape[1], frame.shape[0]))
                    self.n_live += 1
            except Exception as exc:                 # keep the dashboard up whatever happens
                log.warning("worker: %r", exc)
            time.sleep(0.1)

    # ---- API ------------------------------------------------------------------------------
    def info(self) -> dict:
        names = self.det.names
        return {
            "model": os.path.relpath(self.det.weights, REPO) if os.path.isabs(self.det.weights) else self.det.weights,
            "classes": [{"id": k, "name": v, "target": v in self.a.target_labels} for k, v in sorted(names.items())],
            "target_labels": list(self.a.target_labels), "conf": self.det.conf, "imgsz": self.det.imgsz,
            "max_off": self.a.max_off, "photo_dir": os.path.relpath(self.a.photo_dir, REPO),
            "cameras": [{"follower": f"F{c.index}", "port": c.port, "connected": c.connected, "frames": c.n}
                        for c in self.cams],
            "ground_station": bool(self.gs), "gs_url": self.a.gs_url,
            "mission": (self.gs or {}).get("mission"),
            "n_live": self.n_live, "n_photos": self.n_photos, "kept": sum(len(q) for q in self.store.values()),
            "infer_ms": round(sum(self.infer_ms) / len(self.infer_ms), 1) if self.infer_ms else None,
            "uptime_s": round(time.time() - self.started)}

    def _yolo_per_target(self, t_from: float, t_to: float) -> Dict[int, dict]:
        """Our YOLO check of each target's inspection photos taken between t_from and t_to (one
        mission: the file names repeat in every mission)."""
        with self._lock:
            latest: Dict[str, dict] = {}
            for c in self.store["photo"]:
                if t_from <= c.get("mtime", c["t"]) <= t_to:
                    latest[c["file"]] = c
        out: Dict[int, dict] = {}
        for c in latest.values():
            r = out.setdefault(c["target_id"], {"photos": 0, "identified": 0, "classes": collections.Counter(),
                                                "conf": [], "follower": c["follower"]})
            r["photos"] += 1
            if c["target_index"] is not None:
                r["identified"] += 1
                r["conf"].append(c["detections"][c["target_index"]]["conf"])
            else:                                     # what YOLO saw at the aim point instead
                near = [d for d in c["detections"] if d.get("aim_off") is not None and d["aim_off"] <= 100 * self.a.max_off]
                if near:
                    r["classes"][min(near, key=lambda d: d["aim_off"])["name"]] += 1
        for r in out.values():
            r["mean_conf"] = round(sum(r["conf"]) / len(r["conf"]), 3) if r["conf"] else None
            r["instead"] = dict(r.pop("classes"))
            del r["conf"]
        return out

    def _last_mission(self) -> Optional[dict]:
        """The last finished mission, from the summary files run_mission.sh leaves in sim/logs/."""
        logs = os.path.dirname(os.path.abspath(self.a.photo_dir))
        try:
            with open(os.path.join(logs, "mission_summary.json")) as f:
                m = json.load(f)
            mtime = os.path.getmtime(os.path.join(logs, "mission_summary.json"))
        except (OSError, ValueError):
            return None
        search = {}
        try:
            with open(os.path.join(logs, "search_summary.json")) as f:
                srch = json.load(f)
            search = {t["target_id"]: t for t in srch.get("targets", [])}
        except (OSError, ValueError):
            srch = {}
        targets = []
        for t in m.get("targets", []):
            st = search.get(t["target_id"], {})
            targets.append({"id": t["target_id"], "lat": t.get("lat"), "lon": t.get("lon"),
                            "label": t.get("label"), "state": t.get("state"),
                            "follower": t.get("follower"), "found": t.get("found_at_s"), "wait": t.get("wait_s"),
                            "flight": t.get("flight_s"), "inspect": t.get("inspect_s"), "offset": t.get("offset_m"),
                            "photos": t.get("photos"), "seen": t.get("seen"), "reassigned": t.get("reassigned", 0),
                            "sightings": st.get("n_obs"), "error_m": st.get("error_m"), "truth": st.get("truth")})
        drones = [{"name": f["name"], "state": "landed" if f.get("landed") else ("lost" if f.get("lost") else "?"),
                   "target": None, "inspected": f.get("inspected"), "dist": f.get("distance_m")}
                  for f in m.get("followers", [])]
        return {"source": "last", "when": time.strftime("%H:%M:%S", time.localtime(mtime)),
                "t_from": mtime - (m.get("mission_time_s") or 0) - 60, "t_to": mtime + 5,
                "leader": {"state": "landed", "search_done": m.get("search_done"),
                           "search_s": srch.get("search_time_s")},
                "mission": {"phase": m.get("result"), "inspected": m.get("inspected"), "total": m.get("targets_total"),
                            "time_s": m.get("mission_time_s"), "reassignments": m.get("reassignments")},
                "targets": targets, "drones": drones}

    def pipeline(self) -> dict:
        """The 4 steps (leader finds -> assigns -> follower flies -> photographs) per target."""
        g = self.gs
        if g:
            ms = g.get("mission") or {}
            lead = g.get("leader") or {}
            tgts = {t["id"]: t for t in g.get("targets", [])}
            drones = []
            for d in g.get("drones", []):
                t = tgts.get(d.get("target"))
                dist = round(math.hypot(d["e"] - t["e"], d["n"] - t["n"]), 1) if t else None
                drones.append({"name": d["name"], "e": d.get("e"), "n": d.get("n"),
                               "state": d.get("state"), "target": d.get("target"),
                               "alt": d.get("alt"), "speed": d.get("speed"), "dist_to_target": dist,
                               "inspected": d.get("inspected"), "dist": d.get("dist"),
                               "on_circle": dist is not None and abs(dist - self.a.orbit_radius) <= self.a.ring_m})
            out = {"source": "live", "t_from": time.time() - (g.get("t") or 0) - 5, "t_to": time.time() + 5,
                   "leader": {"state": lead.get("state") or ms.get("phase"), "alt": lead.get("alt"),
                                                 "speed": lead.get("speed"), "search_done": ms.get("search_done")},
                   "mission": {"phase": ms.get("phase"), "inspected": ms.get("inspected"), "total": ms.get("total"),
                               "time_s": g.get("t"), "done": ms.get("done")},
                   "targets": [{"id": t["id"], "e": t.get("e"), "n": t.get("n"), "label": t.get("label"),
                                "state": t.get("state"),
                                "follower": t.get("follower"), "found": t.get("found"), "offset": t.get("offset"),
                                "photos": t.get("photos"), "seen": t.get("seen"), "reassigned": t.get("reassigned", 0),
                                "note": t.get("note")} for t in g.get("targets", [])],
                   "drones": drones}
        else:
            out = self._last_mission() or {"source": "none", "targets": [], "drones": [], "t_from": 0, "t_to": 0}
        yolo = self._yolo_per_target(out.pop("t_from"), out.pop("t_to"))
        for t in out["targets"]:
            t["yolo"] = yolo.get(t["id"])
        self._add_geo(out)
        return out

    # ---- GPS + calculation ------------------------------------------------------------------
    def _origin(self):
        """World origin (lat, lon): from the live ground station, else from the world's files."""
        o = (self.gs_static or {}).get("origin")
        if o:
            return o["lat"], o["lon"]
        for path in (self.a.truth_file, self.a.obstacles):
            try:
                with open(path) as f:
                    o = json.load(f).get("origin")
                if o:
                    return o["lat"], o["lon"]
            except (OSError, ValueError):
                pass
        return None

    def _truth_list(self) -> list:
        try:
            mt = os.path.getmtime(self.a.truth_file)
        except OSError:
            return []
        if mt != self._truth[0]:
            from leader.leader_vision_nav import load_truth
            try:
                self._truth = (mt, load_truth(self.a.truth_file, None, None))
            except (OSError, ValueError, KeyError):
                self._truth = (mt, [])
        return self._truth[1]

    def _add_geo(self, out: dict) -> None:
        from common.obstacles import ObstacleMap
        from follower_dashboard.geometry import nearest_truth, target_calc
        org = self._origin()
        if org is None:
            return
        frame = ObstacleMap(*org)
        out["origin"] = {"lat": org[0], "lon": org[1]}
        homes = (self.gs_static or {}).get("homes") or {}
        truth = self._truth_list()
        for d in out["drones"]:
            if d.get("e") is not None:
                d["lat"], d["lon"] = (round(v, 7) for v in frame.to_gps(d["e"], d["n"]))
        for t in out["targets"]:
            if t.get("lat") is None and t.get("e") is not None:
                t["lat"], t["lon"] = frame.to_gps(t["e"], t["n"])
            if t.get("lat") is None:
                continue
            t["lat"], t["lon"] = round(t["lat"], 7), round(t["lon"], 7)
            tr = nearest_truth(truth, t["lat"], t["lon"])
            if tr is not None and (t.get("error_m") is None or abs(tr["error_m"] - t["error_m"]) < 0.5):
                t["truth_gps"] = tr                  # (skipped if the world file changed since)
                t["error_m"] = tr["error_m"]
            fol = t.get("follower")
            pos, alt = None, None
            if fol and re.fullmatch(r"F\d+", fol):
                i = int(fol[1:])
                alt = self.a.inspect_alt + i * self.a.alt_sep
                dr = next((d for d in out["drones"] if d["name"] == fol and d.get("target") == t["id"]
                           and d.get("lat") is not None), None)
                if dr is not None and t.get("state") != "done":
                    pos = (dr["lat"], dr["lon"], f"{fol} now")
                elif fol in homes:
                    pos = (*frame.to_gps(*homes[fol]), f"{fol} home")
                else:                                # launch position: 3 m apart northwards
                    pos = (*frame.to_gps(0.0, (i + 1) * self.a.spacing), f"{fol} home")
            t["calc"] = target_calc(t, pos, alt, self.a.leader_alt, self.a.orbit_radius, self.a.views)

    def since(self, cid: int, limit: int = 200) -> List[dict]:
        with self._lock:
            new = sorted((c for q in self.store.values() for c in q if c["id"] > cid), key=lambda c: c["id"])
        return new[-limit:]

    def get(self, cid: int) -> Optional[dict]:
        with self._lock:
            return next((c for q in self.store.values() for c in q if c["id"] == cid), None)


def make_handler(dash: Dashboard):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):                   # quiet
            pass

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj) -> None:
            self._send(200, "application/json", json.dumps(obj, separators=(",", ":")).encode())

        def do_GET(self) -> None:
            path, _, query = self.path.partition("?")
            try:
                if path in ("/", "/index.html"):
                    with open(PAGE, "rb") as f:
                        return self._send(200, "text/html; charset=utf-8", f.read())
                if path == "/api/info":
                    return self._json(dash.info())
                if path == "/api/pipeline":
                    return self._json(dash.pipeline())
                if path == "/api/captures":
                    q = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
                    return self._json(dash.since(int(q.get("since", "0") or 0), int(q.get("limit", "200") or 200)))
                m = re.fullmatch(r"/api/capture/(\d+)", path)
                if m:
                    c = dash.get(int(m.group(1)))
                    return self._json(c) if c else self._send(404, "text/plain", b"not found")
                m = re.fullmatch(r"/img/(\d+)\.jpg", path)
                if m and int(m.group(1)) in dash.images:
                    return self._send(200, "image/jpeg", dash.images[int(m.group(1))])
                self._send(404, "text/plain", b"not found")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except ValueError:
                self._send(400, "text/plain", b"bad request")

    return Handler


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.path.join(REPO, "models", "vehicles_yolo11n.pt"),
                   help="the existing trained YOLO weights")
    p.add_argument("--conf", type=float, default=0.25, help="min confidence of a detection shown")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default=None, help="cpu or mps (default: Ultralytics' choice)")
    p.add_argument("--target-labels", nargs="+", default=["vehicle"], help="classes that are targets")
    p.add_argument("--max-off", type=float, default=0.3,
                   help="target = target-class box within this fraction of half the image width of the aim point")
    p.add_argument("--followers", type=int, default=2, help="live cameras F0..F(n-1)")
    p.add_argument("--camera-base", type=int, default=5602, help="camera bridge port of F0 (F_i: +i)")
    p.add_argument("--no-live", dest="live", action="store_false", help="inspection photos only")
    p.add_argument("--every-s", type=float, default=1.0, help="one live frame per follower this often, s")
    p.add_argument("--photo-dir", default=os.path.join(REPO, "sim", "logs", "inspections"))
    p.add_argument("--gs-url", default="http://127.0.0.1:8080", help="live ground station ('' = none)")
    p.add_argument("--ring-m", type=float, default=2.0,
                   help="live frames: aim point used when the follower is within this of its inspection "
                        "circle (--orbit-radius from the target), i.e. while it photographs the target")
    p.add_argument("--inspect-alt", type=float, default=8.0, help="as follower_nav --inspect-alt")
    p.add_argument("--alt-sep", type=float, default=5.0, help="as follower_nav --alt-sep")
    p.add_argument("--orbit-radius", type=float, default=6.0, help="as follower_nav --orbit-radius")
    p.add_argument("--truth-file", default=os.path.join(REPO, "sim", "worlds", "inspection_vehicles_targets.json"),
                   help="real vehicle positions in the simulator (to show each target's GPS error)")
    p.add_argument("--obstacles", default=os.path.join(REPO, "sim", "worlds", "inspection_vehicles_obstacles.json"),
                   help="world file with the GPS origin (used when no mission runs)")
    p.add_argument("--leader-alt", type=float, default=25.0, help="leader survey height (run_mission ALTITUDE)")
    p.add_argument("--views", type=int, default=8, help="photos per inspection circle (follower --orbit-points)")
    p.add_argument("--spacing", type=float, default=3.0, help="launch spacing of the drones (launch_dual_sitl)")
    p.add_argument("--keep", type=int, default=300, help="live frames, and photos, kept in memory (each)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--open", action="store_true", help="open the page in the browser")
    return p


def main() -> None:
    a = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    det = Detector(a.model, a.conf, a.imgsz, a.device)
    log.info("model %s, classes %s, targets %s", a.model, det.names, a.target_labels)
    dash = Dashboard(a, det)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(dash))
    threading.Thread(target=dash.worker, name="worker", daemon=True).start()
    url = f"http://{a.host}:{a.port}/"
    log.info("follower YOLO dashboard: %s  (photos: %s, live cameras: %s)", url, a.photo_dir,
             ", ".join(f"F{c.index}=tcp:{c.port}" for c in dash.cams) or "off")
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
