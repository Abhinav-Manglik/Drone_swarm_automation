"""Offline tests of the mission launcher page (launcher/), no simulator needed.

    .venv/bin/python -m tests.test_launcher

A fake project folder with stand-in scripts replaces run_mission.sh / stop_all.sh, so nothing
real is started.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import urllib.request

from launcher.server import BY_KEY, TARGETS, Runner, build_env, make_server

FAKE_MISSION = """#!/usr/bin/env bash
trap 'echo "Stopping everything..."; echo "Done."; exit 130' INT
echo "TARGETS=$TARGETS WORLD=${WORLD:-} N=$N_FOLLOWERS LOSS=${PACKET_LOSS:-} SEED=${SEED:-} HEADLESS=$HEADLESS"
echo "All up."
echo "SEARCH: lane 1/3"
for i in $(seq 1 200); do sleep 0.1; done
echo "Done."
"""
FAKE_STOP = """#!/usr/bin/env bash
[[ "${1:-}" == "--list" ]] && echo "Nothing running." && exit 0
echo stopped
"""


def test_build_env() -> None:
    e = build_env("vehicles", followers=3, packet_loss=0.2, seed=7, gui=False, base={})
    assert e["TARGETS"] == "vehicles" and e["N_FOLLOWERS"] == "3" and e["PACKET_LOSS"] == "0.2"
    assert e["SEED"] == "7" and e["HEADLESS"] == "1" and e["SHOW"] == "1" and e["GS_OPEN"] == "0"
    assert build_env("pads", cameras=False, base={})["SHOW"] == "0"
    e = build_env("pads_town", base={})
    assert e["TARGETS"] == "pads" and e["WORLD"] == "inspection_town" and "SEED" not in e
    e = build_env("crowd", seed=3, gui=True, base={})
    assert e["OPEN"] == "0" and e["SEED"] == "3" and e["HEADLESS"] == "0" and "PACKET_LOSS" not in e
    for bad in (dict(target="rm -rf"), dict(target="pads", followers=9), dict(target="pads", packet_loss=0.9),
                dict(target="pads", seed=-1)):
        try:
            build_env(base={}, **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    assert all(os.path.isfile(os.path.join(os.path.dirname(os.path.dirname(__file__)), t["script"])) for t in TARGETS)
    print("build_env ok:", ", ".join(BY_KEY))


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_start_stop_api() -> None:
    with tempfile.TemporaryDirectory() as repo:
        os.makedirs(os.path.join(repo, "sim", "scripts"))
        for name, text in (("run_mission.sh", FAKE_MISSION), ("run_surveillance.sh", FAKE_MISSION),
                           ("stop_all.sh", FAKE_STOP)):
            with open(os.path.join(repo, "sim", "scripts", name), "w") as f:
                f.write(text)
        runner = Runner(repo=repo)
        srv = make_server(0, runner)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"
        try:
            opts = _get(base + "/api/options")
            assert [t["key"] for t in opts["targets"]] == [t["key"] for t in TARGETS]
            code, err = _post(base + "/api/start", {"target": "nonsense"})
            assert code == 400 and "unknown target" in err["error"]
            code, s = _post(base + "/api/start", {"target": "vehicles", "followers": 2, "packet_loss": 0.1, "seed": 5})
            assert code == 200 and s["running"] and s["choice"]["target"] == "vehicles", s
            code, err = _post(base + "/api/start", {"target": "pads"})
            assert code == 400 and "already running" in err["error"]
            for _ in range(50):
                s = _get(base + "/api/status")
                if s["phase"].startswith("leader searching"):
                    break
                time.sleep(0.1)
            assert s["phase"].startswith("leader searching"), s
            assert any("TARGETS=vehicles" in ln and "N=2" in ln and "LOSS=0.1" in ln and "SEED=5" in ln
                       for ln in s["log"]), s["log"]
            _post(base + "/api/stop", {})
            for _ in range(100):
                s = _get(base + "/api/status")
                if not s["running"] and not s["stopping"]:
                    break
                time.sleep(0.1)
            assert not s["running"] and s["phase"] == "finished", s
            # change the targets: start again with another choice
            code, s = _post(base + "/api/start", {"target": "pads_city", "followers": 1})
            assert code == 200 and s["choice"]["target"] == "pads_city"
            time.sleep(0.5)
            assert any("WORLD=inspection_city" in ln and "N=1" in ln for ln in _get(base + "/api/status")["log"])
            runner.stop()
            assert not runner.running()
            print("start / status / stop / restart API ok")
        finally:
            srv.shutdown()


if __name__ == "__main__":
    test_build_env()
    test_start_stop_api()
    print("LAUNCHER TESTS PASSED")
