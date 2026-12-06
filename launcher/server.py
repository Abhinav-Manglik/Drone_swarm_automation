"""Mission launcher page: pick the TARGETS from a dropdown, press Start, press Stop.

    .venv/bin/python -m launcher --open          # http://127.0.0.1:8070/

Start runs the existing one-command scripts (they are not changed):
    red pads / vehicles   ->  sim/scripts/run_mission.sh       (TARGETS / WORLD chosen here)
    crowd surveillance    ->  sim/scripts/run_surveillance.sh
Stop sends Ctrl-C to that script (it cleans up by itself), then runs sim/scripts/stop_all.sh.
The target type is fixed for a run because each target type is its own Gazebo world: changing
it means stop + start, which the page does with one click ("Restart with this choice").

API (JSON, localhost only):
    GET  /api/options    the dropdown entries and the extra settings
    GET  /api/status     running?, choice, elapsed, phase, last log lines, which pages are up
    POST /api/start      {"target": "vehicles", "followers": 2, "packet_loss": 0, "seed": 0, "gui": false, "cameras": true}
    POST /api/stop       {}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
LOG_NAME = os.path.join("sim", "logs", "launcher", "run.log")   # own folder: the mission scripts delete sim/logs/*.log

# Every dropdown entry -> which script and which environment settings. Only these can be run.
TARGETS: List[dict] = [
    {"key": "pads", "label": "Red landing pads (colour detector)", "group": "Mission",
     "script": "sim/scripts/run_mission.sh", "env": {"TARGETS": "pads"},
     "about": "Simple world with red pads and decoys. The leader finds the pads with the colour detector."},
    {"key": "pads_multi", "label": "Red landing pads, 4 pads", "group": "Mission",
     "script": "sim/scripts/run_mission.sh", "env": {"TARGETS": "pads", "WORLD": "inspection_multi"},
     "about": "Four red pads: more targets for the followers to share."},
    {"key": "pads_town", "label": "Red landing pads in a town (obstacles)", "group": "Mission",
     "script": "sim/scripts/run_mission.sh", "env": {"TARGETS": "pads", "WORLD": "inspection_town"},
     "about": "Buildings, trees and a lamp post: followers plan routes around them."},
    {"key": "pads_city", "label": "Red landing pads in a city (roads, hills, pond)", "group": "Mission",
     "script": "sim/scripts/run_mission.sh", "env": {"TARGETS": "pads", "WORLD": "inspection_city"},
     "about": "The largest obstacle world."},
    {"key": "vehicles", "label": "Parked vehicles (YOLO vehicle model)", "group": "Mission",
     "script": "sim/scripts/run_mission.sh", "env": {"TARGETS": "vehicles"}, "seed_var": "SEED",
     "about": "Parked cars, pickups, vans and SUVs found by models/vehicles_yolo11n.pt; look-alike decoys are ignored."},
    {"key": "crowd", "label": "Crowd surveillance: people + moving vehicles", "group": "Surveillance",
     "script": "sim/scripts/run_surveillance.sh", "env": {}, "seed_var": "SEED", "surveillance": True,
     "about": "Crowds, pedestrians and driving vehicles. The leader finds the people with the people model; "
              "each crowd becomes a target and a follower flies there and circles it. Use the surveillance "
              "page (8095) to switch between People and Moving vehicles."},
]
BY_KEY = {t["key"]: t for t in TARGETS}
PAGES = [
    {"name": "Ground station (live map)", "port": 8080},
    {"name": "Follower YOLO dashboard", "port": 8090},
    {"name": "Surveillance (people / moving vehicles)", "port": 8095},
]
PHASES = [  # (text in the script output, phase shown on the page)
    ("All up", "simulator and drones started"),
    ("Taking off to", "leader taking off; followers hover at their altitudes and wait for targets"),
    ("SEARCH: lane", "leader searching; followers wait until a target is assigned to them"),
    ("assign target", "followers flying to / inspecting the targets found"),
    ("SEARCH COMPLETE", "search finished, inspections finishing"),
    ("MISSION SUMMARY", "mission summary written"),
    ("Survey finished", "survey finished"),
    ("Stopping everything", "stopping"),
    ("Done.", "finished"),
]
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def build_env(target: str, followers: int = 2, packet_loss: float = 0.0, seed: int = 0, gui: bool = False,
              cameras: bool = True,
              base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Environment for the script of a dropdown entry. Raises ValueError for anything not offered."""
    if target not in BY_KEY:
        raise ValueError(f"unknown target {target!r}")
    followers, packet_loss, seed = int(followers), float(packet_loss), int(seed)
    if not 1 <= followers <= 3:
        raise ValueError("followers must be 1, 2 or 3")
    if not 0.0 <= packet_loss <= 0.5:
        raise ValueError("packet loss must be between 0 and 0.5")
    if not 0 <= seed <= 9999:
        raise ValueError("seed must be 0..9999 (0 = the script's default layout)")
    t = BY_KEY[target]
    env = dict(os.environ if base is None else base)
    env.update(t["env"])
    env.update({"N_FOLLOWERS": str(followers), "HEADLESS": "0" if gui else "1"})
    if t.get("surveillance"):
        env.update({"OPEN": "0", "SHOW": "1" if cameras else "0"})   # page linked from the launcher
    else:
        # SHOW=1: the leader's and every follower's live camera window (OpenCV), as when run_mission.sh
        # is started by hand. The map opens from this page's links, not by itself.
        env.update({"SHOW": "1" if cameras else "0", "GS_OPEN": "0", "PACKET_LOSS": f"{packet_loss:g}"})
    if seed and t.get("seed_var"):
        env[t["seed_var"]] = str(seed)
    return env


def port_up(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


class Runner:
    """Runs at most one mission script at a time."""

    def __init__(self, repo: str = REPO, stop_script: str = "sim/scripts/stop_all.sh"):
        self.repo, self.stop_script = repo, stop_script
        self.proc: Optional[subprocess.Popen] = None
        self.choice: Optional[dict] = None
        self.t_start = 0.0
        self.t_end: Optional[float] = None
        self.stopping = False
        self.lock = threading.Lock()
        self.log_path = os.path.join(repo, LOG_NAME)

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def other_running(self) -> bool:
        """Something left from another run (not started by this page)?"""
        path = os.path.join(self.repo, self.stop_script)
        if not os.path.isfile(path):
            return False
        try:
            out = subprocess.run(["bash", path, "--list"], cwd=self.repo, capture_output=True, text=True,
                                 timeout=20, env={**os.environ, "FROM_MISSION": "1"}).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return False
        return bool(out) and out != "Nothing running."

    def start(self, target: str, followers: int = 2, packet_loss: float = 0.0, seed: int = 0,
              gui: bool = False, cameras: bool = True) -> dict:
        with self.lock:
            if self.running():
                raise RuntimeError("a mission is already running: stop it first")
            env = build_env(target, followers, packet_loss, seed, gui, cameras)
            if self.other_running():
                raise RuntimeError("simulator processes from another run are still running: press Stop "
                                   "(it runs sim/scripts/stop_all.sh) and start again")
            t = BY_KEY[target]
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            log = open(self.log_path, "w")
            self.proc = subprocess.Popen(["bash", os.path.join(self.repo, t["script"])], cwd=self.repo, env=env,
                                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True)
            log.close()
            self.choice = {"target": target, "label": t["label"], "followers": int(followers),
                           "packet_loss": float(packet_loss), "seed": int(seed), "gui": bool(gui), "cameras": bool(cameras),
                           "script": t["script"]}
            self.t_start, self.t_end, self.stopping = time.time(), None, False
            return self.status()

    def stop(self, wait_s: float = 40.0) -> dict:
        with self.lock:
            self.stopping = True
            if self.running():
                try:
                    os.killpg(self.proc.pid, signal.SIGINT)        # the script's own Ctrl-C clean-up
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=wait_s)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self.proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            path = os.path.join(self.repo, self.stop_script)
            if os.path.isfile(path):                               # anything left over
                subprocess.run(["bash", path], cwd=self.repo, capture_output=True, timeout=60,
                               env={**os.environ, "FROM_MISSION": "1"})
            self.stopping = False
            return self.status()

    def log_tail(self, n: int = 14) -> List[str]:
        try:
            with open(self.log_path, errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            return []
        lines = [ANSI.sub("", ln).rstrip() for ln in lines]
        return [ln for ln in lines if ln.strip()][-n:]

    def phase(self) -> str:
        try:
            with open(self.log_path, errors="replace") as f:
                text = ANSI.sub("", f.read())
        except OSError:
            return ""
        last, pos = "starting simulator…", -1
        for key, name in PHASES:
            i = text.rfind(key)
            if i > pos:
                last, pos = name, i
        return last

    def status(self) -> dict:
        run = self.running()
        if self.proc is not None and not run and self.t_end is None:
            self.t_end = time.time()
        end = time.time() if run else (self.t_end or time.time())
        return {"running": run, "stopping": self.stopping, "choice": self.choice,
                "elapsed_s": round(end - self.t_start, 1) if self.choice else 0.0,
                "exit_code": None if (run or self.proc is None) else self.proc.returncode,
                "phase": self.phase() if self.choice else "",
                "log": self.log_tail() if self.choice else [],
                "pages": [{**p, "up": port_up(p["port"])} for p in PAGES]}


def make_server(port: int, runner: Runner) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(os.path.join(STATIC, "index.html"), "rb") as f:
                    b = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif self.path == "/api/options":
                self._json({"targets": [{k: t[k] for k in ("key", "label", "group", "about", "script")}
                                        | {"seed": bool(t.get("seed_var")), "packet_loss": not t.get("surveillance")}
                                        for t in TARGETS],
                            "followers": [1, 2, 3], "packet_loss": [0, 0.1, 0.2, 0.3]})
            elif self.path == "/api/status":
                self._json(runner.status())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 10000:
                return self._json({"error": "too large"}, 413)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/start":
                    return self._json(runner.start(str(body.get("target", "")), body.get("followers", 2),
                                                   body.get("packet_loss", 0), body.get("seed", 0),
                                                   bool(body.get("gui", False)), bool(body.get("cameras", True))))
                if self.path == "/api/stop":            # stopping takes up to a minute: in the background
                    runner.stopping = True
                    threading.Thread(target=runner.stop, daemon=True).start()
                    return self._json(runner.status())
                return self._json({"error": "not found"}, 404)
            except (ValueError, RuntimeError, TypeError) as exc:
                return self._json({"error": str(exc)}, 400)

    return ThreadingHTTPServer(("127.0.0.1", port), H)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8070)
    p.add_argument("--open", action="store_true", help="open the page in the browser")
    a = p.parse_args()
    runner = Runner()
    url = f"http://127.0.0.1:{a.port}/"
    try:
        srv = make_server(a.port, runner)
    except OSError:
        if port_up(a.port):
            print(f"Port {a.port} is already in use: the launcher is probably already running at {url}"
                  + (" (opening it)" if a.open else "") +
                  f"\nTo start a fresh one, stop the old one first:  pkill -f 'python -m launcher'"
                  f"\nor use another port:  .venv/bin/python -m launcher --port {a.port + 1} --open")
            if a.open:
                webbrowser.open(url)
            return
        raise
    print(f"Mission launcher: {url}   (Ctrl-C quits; a running mission is stopped too)")
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if runner.running():
            print("Stopping the running mission…")
            runner.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
