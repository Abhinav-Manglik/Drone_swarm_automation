"""Surveillance page: detection-mode dropdown, live annotated camera, crowd analysis, drone
recommendation and popup notifications. Its own process and port (8095); reads the existing
camera bridges and the ground station, changes nothing in the mission.

    .venv/bin/python -m surveillance --open                       # http://127.0.0.1:8095/
    .venv/bin/python -m surveillance --video crowd.mp4 --source video0 --mode people
    .venv/bin/python -m surveillance --photos some/folder --source photos0

Endpoints:
    GET  /                    the page
    GET  /api/state           mode, modes, sources, models, result, notifications (JSON)
    GET  /frame.jpg           newest annotated frame
    POST /api/mode            {"mode": "pads" | "moving_vehicles" | "people"}
    POST /api/source          {"source": "leader" | "follower0" | ... }
    POST /api/conf            {"mode": "...", "conf": 0.4}
    POST /api/ack             {"id": 3}            dismiss a notification
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

log = logging.getLogger("surveillance")


def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def make_handler(pipe):
    page = os.path.join(HERE, "static", "index.html")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, "application/json", json.dumps(obj, separators=(",", ":"), default=str).encode())

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                with open(page, "rb") as f:
                    return self._send(200, "text/html; charset=utf-8", f.read())
            if path == "/api/state":
                return self._json(pipe.state())
            if path == "/frame.jpg":
                img = pipe.image()
                return self._send(200, "image/jpeg", img) if img else self._send(404, "text/plain", b"no frame")
            self._send(404, "text/plain", b"not found")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 10000:
                return self._json({"error": "too large"}, 413)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/mode":
                    pipe.manager.set_mode(str(body["mode"]))
                elif self.path == "/api/source":
                    pipe.set_source(str(body["source"]))
                elif self.path == "/api/conf":
                    pipe.manager.set_conf(str(body.get("mode", pipe.manager.mode)), float(body["conf"]))
                elif self.path == "/api/ack":
                    pipe.manager.notes.ack(int(body["id"]))
                else:
                    return self._json({"error": "not found"}, 404)
            except (KeyError, ValueError, TypeError) as exc:
                return self._json({"error": str(exc)}, 400)
            self._json({"ok": True, "mode": pipe.manager.mode, "source": pipe.active})

    return H


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(HERE, "config", "surveillance.json"))
    p.add_argument("--mode", default="pads", help="mode at start (pads, moving_vehicles, people)")
    p.add_argument("--source", default="leader", help="source at start (leader, follower0, video0, photos0...)")
    p.add_argument("--video", action="append", default=[], help="video file to offer as a source (repeatable)")
    p.add_argument("--photos", action="append", default=[], help="photo folder to offer as a source (repeatable)")
    p.add_argument("--gs-url", default=None, help="ground station URL ('' = none; default from the config)")
    p.add_argument("--device", default=None, help="mps, cpu, ... (default: Ultralytics' choice)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--open", action="store_true", help="open the page in the browser")
    return p


def build(a):
    from surveillance.model_manager import ModelManager
    from surveillance.modes import DetectionManager
    from surveillance.notifications import NotificationManager
    from surveillance.pipeline import Pipeline
    cfg = load_config(a.config)
    if a.gs_url is not None:
        cfg["pipeline"]["gs_url"] = a.gs_url
    mm = ModelManager(cfg["models"], a.device)
    dm = DetectionManager(cfg, mm, NotificationManager(cfg["notifications"]))
    dm.set_mode(a.mode)
    return Pipeline(cfg, dm, videos=a.video, image_dirs=a.photos, source=a.source)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    a = build_parser().parse_args()
    pipe = build(a).start()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(pipe))
    url = f"http://{a.host}:{srv.server_address[1]}/"
    log.info("surveillance page: %s  (mode %s, source %s)", url, pipe.manager.mode, pipe.active)
    if a.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
