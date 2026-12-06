"""Offline tests (no simulator / MAVSDK connection needed).

Run from the repo root with the venv active:   python -m tests.test_offline
"""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

from common import geo
from common.geo import CameraModel, haversine_m, offset_ne, pixel_to_gps
from common.protocol import TargetPacket
from follower.follower_nav import SafetyConfig, check_target, cruise_altitude
from leader.leader_vision_nav import ColorBlobDetector

ORIGIN = (47.397971057728974, 8.546163739800146)


def ground_to_pixel(north, east, alt, cam, yaw_deg):
    """Inverse of pixel_to_ned_offset for a nadir camera (test helper)."""
    yaw = math.radians(yaw_deg)
    # NED -> body (rotate by -yaw), nadir cam: image right = body y, image down = body -x
    bx = math.cos(yaw) * north + math.sin(yaw) * east
    by = -math.sin(yaw) * north + math.cos(yaw) * east
    return cam.cx + cam.fx * by / alt, cam.cy - cam.fy * bx / alt


def test_geo():
    subprocess.run([sys.executable, "-m", "common.geo"], check=True)


def test_detector_and_georef():
    cam = CameraModel(width=1280, height=960, hfov_deg=99.7, mount_pitch_deg=90.0)
    alt, yaw = 20.0, 37.0
    for n_off, e_off in [(0, 0), (10, 5), (-8, 12), (15, -9)]:
        u, v = ground_to_pixel(n_off, e_off, alt, cam, yaw)
        img = np.zeros((cam.height, cam.width, 3), np.uint8)
        img[:] = (70, 110, 80)
        half = int(2.0 * cam.fx / alt)  # 4 m pad
        cv2.rectangle(img, (int(u) - half, int(v) - half), (int(u) + half, int(v) + half), (20, 20, 230), -1)
        dets = ColorBlobDetector()(img)
        assert len(dets) == 1, dets
        cu, cv_ = geo.bbox_center(*dets[0].xyxy)
        lat, lon = pixel_to_gps(cu, cv_, cam, *ORIGIN, alt, yaw)
        truth = offset_ne(*ORIGIN, n_off, e_off)
        err = haversine_m(lat, lon, *truth)
        assert err < 0.3, (n_off, e_off, err)
    print("detector + georeferencing OK")


def test_protocol():
    p = TargetPacket(target_id=3, lat=47.4, lon=8.5, confidence=0.9)
    q = TargetPacket.from_bytes(p.to_bytes())
    assert q.target_id == 3 and q.lat == 47.4
    for bad in (b"nope", b"[]", b'{"version":1}', b'{"version":1,"target_id":1,"lat":200,"lon":0,"confidence":1}',
                b'{"version":9,"target_id":1,"lat":1,"lon":0,"confidence":1}'):
        try:
            TargetPacket.from_bytes(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad packet {bad!r}")
    print("protocol OK")


def test_safety():
    cfg = SafetyConfig()
    tlat, tlon = offset_ne(*ORIGIN, 30, 10)
    mk = lambda **kw: TargetPacket(target_id=1, lat=kw.pop("lat", tlat), lon=kw.pop("lon", tlon),
                                   confidence=kw.pop("conf", 0.9), leader_rel_alt_m=kw.pop("la", 20.0), **kw)
    ok, why, alt = check_target(mk(), *ORIGIN, *ORIGIN, 0, cfg, [])
    assert ok and alt == 15.0, (ok, why, alt)                       # 5 m below leader at 20
    ok, why, alt = check_target(mk(la=17.0), *ORIGIN, *ORIGIN, 0, cfg, [])
    assert ok and alt == 22.0, (why, alt)                           # bumped above leader
    assert not check_target(mk(conf=0.1), *ORIGIN, *ORIGIN, 0, cfg, [])[0]
    far = offset_ne(*ORIGIN, 500, 0)
    assert not check_target(mk(lat=far[0], lon=far[1]), *ORIGIN, *ORIGIN, 0, cfg, [])[0]       # geofence
    assert not check_target(mk(), *ORIGIN, *ORIGIN, 0, cfg, [(tlat, tlon)])[0]                 # duplicate
    old = mk(); old.ts -= 60
    assert not check_target(old, *ORIGIN, *ORIGIN, 0, cfg, [])[0]                               # stale
    assert cruise_altitude(1, None, cfg) == 20.0
    assert cruise_altitude(1, 24.9, cfg) == 20.0   # leader wobble around 25 m: keep the 20 m layer
    assert cruise_altitude(1, 23.0, cfg) == 28.0   # real conflict (3 m): moved 5 m above the leader
    print("safety checks OK")


def test_leader_cli_end_to_end():
    """Run the real leader CLI on a synthetic image with mock telemetry; read its UDP packet."""
    cam = CameraModel(mount_pitch_deg=90.0)
    alt, yaw = 20.0, 0.0
    n_off, e_off = 10.0, 5.0
    u, v = ground_to_pixel(n_off, e_off, alt, cam, yaw)
    img = np.full((cam.height, cam.width, 3), (70, 110, 80), np.uint8)
    half = int(2.0 * cam.fx / alt)
    cv2.rectangle(img, (int(u) - half, int(v) - half), (int(u) + half, int(v) + half), (20, 20, 230), -1)
    path = os.path.join(tempfile.mkdtemp(), "pad.png")
    cv2.imwrite(path, img)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(20)
    port = sock.getsockname()[1]
    truth = offset_ne(*ORIGIN, n_off, e_off)
    proc = subprocess.Popen(
        [sys.executable, "-m", "leader.leader_vision_nav", "--source", f"image:{path}", "--detector", "color",
         "--mock-telemetry", f"{ORIGIN[0]},{ORIGIN[1]},{alt},{yaw}", "--mount-pitch", "90",
         "--dest", f"127.0.0.1:{port}", "--min-hits", "3", "--max-fps", "30",
         "--truth-lat", str(truth[0]), "--truth-lon", str(truth[1])],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    from common.protocol import decode
    try:
        while True:  # the leader also sends StatusPackets; wait for the first target
            pkt = decode(sock.recvfrom(4096)[0])
            if isinstance(pkt, TargetPacket):
                break
    finally:
        proc.terminate()
        out = proc.communicate(timeout=10)[0]
    err = haversine_m(pkt.lat, pkt.lon, *truth)
    assert err < 0.3, err
    assert "err=" in out, out
    print(f"leader CLI end-to-end OK (packet error {err:.3f} m)")


def test_tcp_frame_source():
    """TcpFrameSource must decode the gz_camera_bridge wire format (RGB -> BGR)."""
    import struct
    import threading

    from leader.leader_vision_nav import TcpFrameSource

    w, h = 64, 48
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = 255  # pure red in RGB
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def serve():
        conn, _ = srv.accept()
        conn.sendall(struct.pack(">4sIIII", b"GZIM", w, h, 3, rgb.nbytes) + rgb.tobytes())
        time.sleep(0.5)
        conn.close()

    threading.Thread(target=serve, daemon=True).start()
    src = TcpFrameSource("127.0.0.1", port)
    frame = None
    for _ in range(5):
        frame = src.read()
        if frame is not None:
            break
    src.close()
    srv.close()
    assert frame is not None and frame.shape == (h, w, 3)
    assert tuple(frame[0, 0]) == (0, 0, 255), frame[0, 0]  # red in BGR
    print("tcp frame source OK")


def test_survey_plan():
    """Lawnmower lanes cover the whole area and every target in inspection_world."""
    from common.survey import SearchArea, covers, ground_footprint_m, lawnmower_ne, plan_survey

    across, along = ground_footprint_m(25.0, math.degrees(1.74), 1280, 960)
    assert abs(across - 59.4) < 0.5 and abs(along - 44.6) < 0.5, (across, along)
    area = SearchArea(-40, -60, 80, 50)
    plan = plan_survey(*ORIGIN, area, 25.0, math.degrees(1.74), 1280, 960, overlap=0.3)
    assert plan.n_lanes == 3 and len(plan.waypoints) == 6, plan.summary()
    assert plan.spacing_m <= across * 0.7 + 1e-6  # at least the requested overlap
    # lanes alternate direction (lawnmower), all at the area's North/South edges
    ns = [n for _, n in plan.waypoints_ne]
    assert ns == [-60, 50, 50, -60, -60, 50], ns
    # every point of the area is seen by some lane
    for e in range(-40, 81, 5):
        for n in range(-60, 51, 5):
            assert covers(plan, e, n), (e, n)
    # waypoints are converted to GPS consistently
    lat, lon = plan.waypoints[0]
    e0, n0 = plan.waypoints_ne[0]
    assert abs(haversine_m(*ORIGIN, lat, lon) - math.hypot(e0, n0)) < 0.05
    assert lawnmower_ne(SearchArea(0, 0, 10, 10), 40.0) == [(5.0, 0.0), (5.0, 10.0)]  # 1 lane min
    try:
        SearchArea.parse("1,2,3")
        raise AssertionError("bad area accepted")
    except ValueError:
        pass
    print(f"survey plan OK ({plan.summary()})")


def test_target_map():
    """Tracks of the same physical target merge; distinct targets get distinct IDs."""
    from leader.leader_vision_nav import TargetAggregator, TargetMap, touches_border

    agg, tmap = TargetAggregator(min_hits=3, resend_s=2.0, outlier_m=15.0), TargetMap(merge_m=8.0)
    red = offset_ne(*ORIGIN, 10, 30)
    far = offset_ne(*ORIGIN, -40, 60)
    news = []
    # track 1 and 7 = red pad seen on two different lanes (0.5 m apart), track 3 = far pad
    for tid, (lat, lon) in [(1, red), (3, far), (7, offset_ne(*red, 0.5, 0))]:
        for _ in range(4):
            st = agg.update(tid, "red_target", 0.9, lat, lon)
            if st is not None:
                t, is_new = tmap.update(tid, st)
                news.append(is_new)
    assert sorted(tmap.targets) == [1, 2], tmap.targets
    t1 = tmap.targets[1]
    assert set(t1.members) == {1, 7} and t1.n == 8, t1
    assert haversine_m(t1.lat, t1.lon, *red) < 0.3
    assert news.count(True) == 2
    assert touches_border((0, 10, 50, 60), 1280, 960, 3) and not touches_border((10, 10, 50, 60), 1280, 960, 3)
    print("target map OK")


def test_telemetry_history():
    """Telemetry.at() returns the interpolated pose at a past time (latency compensation)."""
    from leader.leader_vision_nav import Telemetry

    tel = Telemetry()
    for k in range(11):  # drone flies north at 4 m/s, samples every 0.1 s
        tel.lat, tel.lon = offset_ne(*ORIGIN, 0.4 * k, 0.0)
        tel.rel_alt_m, tel.abs_alt_m, tel.yaw_deg, tel.pitch_deg = 25.0, 513.0, 0.0, -2.0 * k / 10
        tel.updated = 100.0 + 0.1 * k
        tel.record()
    past = tel.at(100.62)  # between samples 6 and 7 -> 2.48 m north of origin
    assert abs(haversine_m(*ORIGIN, past.lat, past.lon) - 2.48) < 0.01, past
    assert abs(past.pitch_deg - (-1.24)) < 1e-6, past.pitch_deg
    now = tel.at(200.0)  # in the future -> latest pose
    assert (now.lat, now.lon) == (tel.lat, tel.lon)
    assert len(tel.snapshot().history) == 0  # snapshots don't copy the history
    print("telemetry history OK")


def test_allocation():
    """Optimal assignment beats nearest-first, respects forbidden pairs, handles uneven teams."""
    from follower.allocation import assign, assign_greedy, total_cost

    inf = math.inf
    cost = [[10, 20], [11, 100]]
    best = assign(cost)
    assert best == [(0, 1), (1, 0)] and total_cost(cost, best) == 31, best  # nearest-first: 110 m
    assert assign([[inf, 5], [3, inf], [1, 1]]) == [(1, 0), (2, 1)]  # 3 followers, 2 targets
    assert assign([[4, 2, 9]]) == [(0, 1)]                             # 1 follower, 3 targets
    assert assign([[inf, inf]]) == [] and assign([]) == []
    assert assign([[1, inf], [2, inf]]) == [(0, 0)]                     # max pairs, then min cost
    big = [[abs(i - j) + 1.0 for j in range(10)] for i in range(10)]   # > EXACT_MAX -> greedy
    assert len(assign(big)) == 10 and assign(big) == assign_greedy(big)
    print("allocation OK")


def test_coordinator():
    """Shared registry: parallel assignment, no double inspection, duplicates, retries, re-aim data."""
    from follower.follower_nav import (ASSIGNED, DONE, DUPLICATE, REJECTED, WAITING,
                                       Coordinator, FollowerAgent, SafetyConfig)

    now = time.time()
    cfg = SafetyConfig(min_sep_m=5.0)
    coord = Coordinator(cfg)
    home = ORIGIN
    f0 = FollowerAgent(0, "x", 0, lat=home[0], lon=home[1], home_lat=home[0], home_lon=home[1])
    f1 = FollowerAgent(1, "x", 0, *offset_ne(*home, 80, 60), home_lat=home[0], home_lon=home[1])
    team = [f0, f1]

    def pkt(tid, n, e, conf=0.9, ts=None):
        lat, lon = offset_ne(*home, n, e)
        return TargetPacket(target_id=tid, lat=lat, lon=lon, confidence=conf, label="red_target",
                            ts=now if ts is None else ts, leader_rel_alt_m=25.0)

    # Two targets: #1 near F0, #2 near F1 -> both assigned at once, each to the closer drone.
    coord.on_packet(pkt(1, 10, 30), now)
    coord.on_packet(pkt(2, 70, 60), now)
    starts = coord.plan(team, now)
    assert sorted((a.index, t.target_id) for a, t, _ in starts) == [(0, 1), (1, 2)], starts
    assert all(t.state == ASSIGNED for _, t, _ in starts) and f0.busy and f1.busy
    alts = {a.index: alt for a, _, alt in starts}
    assert alts == {0: 15.0, 1: 20.0}, alts  # altitude layers, >= 5 m below the 25 m leader
    assert coord.plan(team, now) == []       # everyone busy

    # Better estimate for an assigned target updates the task (the follower re-aims from it).
    coord.on_packet(pkt(1, 10.8, 30), now + 1)
    assert abs(haversine_m(*offset_ne(*home, 10.8, 30), coord.tasks[1].pkt.lat, coord.tasks[1].pkt.lon)) < 0.01

    # Same physical place under a new ID (e.g. leader restarted) -> duplicate, never assigned.
    assert coord.on_packet(pkt(9, 10.5, 30.5), now).state == DUPLICATE
    # Outside the geofence -> rejected for everyone.
    coord.on_packet(pkt(3, 400, 0), now)
    f0.busy = False
    assert coord.plan([f0], now) == [] and coord.tasks[3].state == REJECTED

    # Finish #1; re-broadcasts of #1 must not be re-assigned to the now idle F0.
    coord.on_result(coord.tasks[1], f0, True, now + 20, 0.1, team)
    assert coord.tasks[1].state == DONE
    coord.on_packet(pkt(1, 10.8, 30), now + 21)
    assert coord.plan([f0], now + 21) == []

    # A failed attempt goes back to waiting once, then is given up.
    t2 = coord.tasks[2]
    coord.on_result(t2, f1, False, now + 30, agents=team)
    assert t2.state == WAITING and t2.follower is None
    f1.busy = False
    coord.on_packet(pkt(2, 70, 60, ts=now + 31), now + 31)
    again = coord.plan(team, now + 31)
    assert [t.target_id for _, t, _ in again] == [2] and t2.attempts == 2
    coord.on_result(t2, again[0][0], False, now + 40, agents=team)
    assert t2.state == "failed"
    assert "1/3 inspected" in coord.progress(team), coord.progress(team)  # #9 duplicate not counted
    print("coordinator OK")


def test_mission_cycle():
    """Status packets, orbit geometry, mission-complete decision and the JSON summary."""
    import json as _json

    from common.protocol import StatusPacket, decode
    from follower.follower_nav import (DONE, Coordinator, FollowerAgent, SafetyConfig, log_summary,
                                       orbit_waypoints)

    # protocol: both kinds through decode(); a status packet is never taken for a target
    st = decode(StatusPacket(search_done=True, n_targets=2, leader_state="landing").to_bytes())
    assert isinstance(st, StatusPacket) and st.search_done and st.n_targets == 2
    assert isinstance(decode(TargetPacket(1, 47.0, 8.0, 0.9).to_bytes()), TargetPacket)
    for bad in (b'{"kind":"status","version":1,"search_done":"yes","n_targets":1}', b"[1,2]", b"\xff"):
        try:
            decode(bad)
            raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass

    # orbit: n+1 points (closed loop), all on the circle, each facing the centre
    c = offset_ne(*ORIGIN, 10, 30)
    pts = orbit_waypoints(*c, 6.0, 8)
    assert len(pts) == 9 and pts[0] == pts[-1]
    from common.geo import bearing_deg
    for lat, lon, yaw in pts:
        assert abs(haversine_m(lat, lon, *c) - 6.0) < 0.01
        assert abs((bearing_deg(lat, lon, *c) - yaw + 180) % 360 - 180) < 0.5
    bearings = [round(bearing_deg(*c, lat, lon)) % 360 for lat, lon, _ in pts[:-1]]
    assert bearings == [180, 225, 270, 315, 0, 45, 90, 135], bearings  # clockwise from South

    # mission complete only when: search done, all reported targets known, none open, nobody busy
    now = time.time()
    coord = Coordinator(SafetyConfig())
    f0 = FollowerAgent(0, "x", 0, lat=ORIGIN[0], lon=ORIGIN[1], home_lat=ORIGIN[0], home_lon=ORIGIN[1])
    f0.t_takeoff = now - 100
    assert not coord.mission_complete([f0])                      # search still running
    coord.on_status(StatusPacket(search_done=True, n_targets=2))
    lat, lon = offset_ne(*ORIGIN, 10, 30)
    coord.on_packet(TargetPacket(1, lat, lon, 0.9, ts=now, leader_rel_alt_m=25.0), now)
    assert not coord.mission_complete([f0])                      # target #1 waiting, #2 not heard yet
    (a, task, alt), = coord.plan([f0], now)
    f0.busy = False  # (FollowerAgent.inspect clears busy before reporting)
    coord.on_result(task, f0, True, now + 30, 0.2, [f0], arrived=now + 20, inspect_s=10.0)
    assert task.state == DONE and f0.n_inspected == 1
    assert not coord.mission_complete([f0])                      # leader said 2 targets, only 1 known
    lat2, lon2 = offset_ne(*ORIGIN, -40, 60)
    coord.on_packet(TargetPacket(2, lat2, lon2, 0.9, ts=now + 31, leader_rel_alt_m=25.0), now + 31)
    (a, task2, alt), = coord.plan([f0], now + 31)
    assert not coord.mission_complete([f0])                      # F0 busy flying to #2
    f0.busy = False
    coord.on_result(task2, f0, True, now + 60, 0.3, [f0], arrived=now + 50, inspect_s=8.0)
    assert coord.mission_complete([f0])

    summ = coord.summary([f0], now - 100, now + 90, "complete")
    _json.dumps(summ)                                            # JSON-serialisable (no NaN)
    assert summ["inspected"] == 2 and summ["targets_total"] == 2 and summ["result"] == "complete"
    t1 = summ["targets"][0]
    assert t1["flight_s"] == 20.0 and t1["inspect_s"] == 10.0 and t1["offset_m"] == 0.2, t1
    assert summ["followers"][0]["inspected"] == 2 and summ["followers"][0]["landed"] is False
    log_summary(summ)
    print("mission cycle OK")


def test_mission_messages():
    from common.protocol import encode_msg, parse_msg
    kind, m = parse_msg(encode_msg("ack", follower=1, target_id=3, seq=7))
    assert kind == "ack" and m["follower"] == 1 and m["seq"] == 7
    kind, m = parse_msg(encode_msg("result", follower=0, rid=1, target_id=2, ok=False, reason="refused: x",
                                   offset_m=float("nan"), flight_s=0.0, inspect_s=0.0, photos=0, seen=0))
    assert kind == "result" and m["ok"] is False and m["offset_m"] != m["offset_m"]
    for bad in (b'{"kind":"ack","version":1,"follower":true,"target_id":1,"seq":1}',   # bool is not int
                b'{"kind":"zzz","version":1}', b'{"kind":"ack","version":1,"follower":1}',
                b'{"kind":"heartbeat","version":1,"follower":0,"port":1,"state":"idle","target_id":-1,'
                b'"lat":95,"lon":0,"rel_alt_m":1,"home_lat":0,"home_lon":0,"dist_m":0,"air_s":0}'):
        try:
            parse_msg(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad message {bad!r}")
    try:
        encode_msg("ack", follower=1)
        raise AssertionError("encode_msg accepted missing fields")
    except ValueError:
        pass
    print("mission messages OK")


def test_mission_control():
    """Leader-side MissionControl: assign / ack / result, and re-assignment on silence, refusal, no ack."""
    from common.coordination import ASSIGNED, DONE, FAILED, WAITING
    from common.geo import enu_to_gps
    from common.protocol import encode_msg, parse_msg
    from common.safety import SafetyConfig
    from leader.mission import MissionControl

    home = (47.397971, 8.546164)
    sent = []                                  # (follower index, kind, msg)
    mc = MissionControl(SafetyConfig(), send=lambda m, d: sent.append((m.index, *parse_msg(d))),
                        hb_timeout_s=5, ack_timeout_s=4, resend_s=1)
    now = 1000.0

    def beat(i, t, state="idle", target=-1, east=0.0):
        lat, lon = enu_to_gps(home[0], home[1], east, 0.0)
        mc.handle(*parse_msg(encode_msg("heartbeat", follower=i, port=14620 + i, state=state, target_id=target,
                                        lat=lat, lon=lon, rel_alt_m=15.0 + 5 * i, home_lat=lat, home_lon=lon,
                                        dist_m=0.0, air_s=10.0, ve=0.0, vn=0.0, vu=0.0, n_yield=0,
                                        n_detour=0, battery=80.0)), t, ("127.0.0.1", 5000))

    def reply(i, kind, t, **f):
        mc.handle(*parse_msg(encode_msg(kind, follower=i, **f)), t)

    def target(tid, east, north, t):
        lat, lon = enu_to_gps(home[0], home[1], east, north)
        return TargetPacket(target_id=tid, lat=lat, lon=lon, confidence=0.9, ts=t, leader_rel_alt_m=25.0)

    def assigns():
        out = [(i, m["target_id"]) for i, k, m in sent if k == "assign"]
        sent.clear()
        return out

    beat(0, now, east=0.0)
    beat(1, now, east=50.0)
    mc.sync_targets([target(1, 45.0, 10.0, now), target(2, 5.0, 10.0, now)], now)
    mc.tick(now)
    a = assigns()
    assert sorted(a) == [(0, 2), (1, 1)], a                  # optimal: each takes the near one
    assert mc.members[1].addr == ("127.0.0.1", 14621)

    # F0 acknowledges and finishes target 2; F1 never acknowledges target 1.
    reply(0, "ack", now + 0.5, target_id=2, seq=mc.out[2].seq)
    for k in range(1, 4):
        t = now + k
        beat(0, t, "busy", 2); beat(1, t, "idle")
        mc.sync_targets([target(1, 45.0, 10.0, t), target(2, 5.0, 10.0, t)], t)
        mc.tick(t)
    assert assigns().count((1, 1)) >= 2                       # unacknowledged -> repeated
    reply(0, "result", now + 4, rid=1, target_id=2, ok=True, reason="inspected", offset_m=0.1,
          flight_s=3.0, inspect_s=30.0, photos=8, seen=7)
    reply(0, "result", now + 4.1, rid=1, target_id=2, ok=True, reason="inspected", offset_m=0.1,
          flight_s=3.0, inspect_s=30.0, photos=8, seen=7)                         # repeat: confirmed again, counted once
    assert sum(k == "result_ack" for _, k, _ in sent) == 2 and mc.members[0].n_inspected == 1
    assert mc.coord.tasks[2].state == DONE and mc.coord.tasks[2].seen == 7
    t = now + 5
    beat(0, t); beat(1, t, east=50.0)
    mc.sync_targets([target(1, 45.0, 10.0, t), target(2, 5.0, 10.0, t)], t)
    mc.tick(t)              # ack timeout for F1 -> back in the queue, NOT barred: F1 (nearest) gets it again
    assert any(k == "cancel" and i == 1 for i, k, _ in sent), sent
    assert assigns() == [(1, 1)] and 1 not in mc.coord.tasks[1].refused_by
    assert any("taken back from F1 (no ack" in e for _, e in mc.coord.events)
    # This time F1 answers with a refusal (own safety check) -> barred for F1, F0 gets it.
    reply(1, "result", t + 0.2, rid=5, target_id=1, ok=False, reason="refused: too far", offset_m=float("nan"),
          flight_s=0.0, inspect_s=0.0, photos=0, seen=0)
    assert 1 in mc.coord.tasks[1].refused_by
    t += 0.5
    beat(0, t); beat(1, t, east=50.0)
    mc.tick(t)
    assert assigns() == [(0, 1)]

    # F0 accepts target 1 then goes silent -> lost, target back in the queue; F1 refused it before,
    # so nobody is left -> target fails instead of waiting forever.
    reply(0, "ack", t + 0.2, target_id=1, seq=mc.out[1].seq)
    for k in range(1, 8):
        tt = t + k
        beat(1, tt)
        mc.sync_targets([target(1, 45.0, 10.0, tt)], tt)
        mc.tick(tt)
    assert mc.members[0].lost and mc.coord.tasks[1].state == FAILED, mc.coord.tasks[1]

    # New target 3: F1 refuses it (own safety check) -> blocked for F1; F0 comes back and gets it.
    sent.clear()
    tt = t + 9
    beat(1, tt)
    mc.sync_targets([target(3, 20.0, -20.0, tt)], tt)
    mc.tick(tt)
    assert assigns() == [(1, 3)]
    reply(1, "result", tt + 0.3, rid=7, target_id=3, ok=False, reason="refused: too far", offset_m=float("nan"),
          flight_s=0.0, inspect_s=0.0, photos=0, seen=0)
    assert mc.coord.tasks[3].state == WAITING and 1 in mc.coord.tasks[3].refused_by
    beat(0, tt + 1); beat(1, tt + 1)
    assert not mc.members[0].lost                               # back in contact
    mc.sync_targets([target(3, 20.0, -20.0, tt + 1)], tt + 1)
    mc.tick(tt + 1)
    assert assigns() == [(0, 3)]
    # Better estimate while flying -> the update is sent as another assign (new seq).
    mc.sync_targets([target(3, 21.5, -20.0, tt + 1.5)], tt + 1.5)
    assert assigns() == [(0, 3)]
    reply(0, "ack", tt + 2, target_id=3, seq=mc.out[3].seq)
    reply(0, "result", tt + 20, rid=2, target_id=3, ok=True, reason="inspected", offset_m=0.2,
          flight_s=8.0, inspect_s=30.0, photos=8, seen=8)

    # Search over -> end until everybody has landed -> done + summary.
    mc.on_status(True, 3, "landed")
    tt += 21
    beat(0, tt); beat(1, tt)
    mc.tick(tt)
    assert mc.ending == "complete" and {i for i, k, _ in sent if k == "end"} == {0, 1}
    beat(0, tt + 1, "landed"); beat(1, tt + 1, "landed")
    mc.tick(tt + 2)
    assert mc.done and mc.summary["result"] == "complete"
    s = mc.summary
    assert s["inspected"] == 2 and s["reassignments"] >= 3, s
    assert all(f["landed"] for f in s["followers"]), s["followers"]
    mc.log_summary()
    print("mission control OK")


def test_follower_node_decisions():
    """Follower side: refuses unsafe / unavailable assignments, acks accepted ones, cuts radio in tests."""
    import asyncio
    from argparse import Namespace
    from common.geo import enu_to_gps
    from common.protocol import encode_msg, parse_msg
    from follower.follower_nav import FollowerAgent, FollowerNode, SafetyConfig

    home = (47.397971, 8.546164)

    class FakeTransport:
        def __init__(self):
            self.out = []

        def sendto(self, data, addr):
            self.out.append(parse_msg(data))

    async def scenario():
        agent = FollowerAgent(index=0, address="x", grpc_port=0, lat=home[0], lon=home[1], rel_alt=15.0,
                              home_lat=home[0], home_lon=home[1], home_abs_alt=488.0)
        args = Namespace(fence_center=None, radio_fail_on_assign=1, radio_fail_at=0.0, listen_port=14620,
                         link_timeout=20.0, wait_leader_s=600.0, linger_s=0.0, battery_accept_pct=40.0,
                         battery_return_pct=30.0, die_on_assign=0, battery_fail_on_assign=0)
        node = FollowerNode(agent, SafetyConfig(max_range_m=100.0), args, ("127.0.0.1", 14610))
        node.transport = tr = FakeTransport()
        started = []

        async def fake_task(task, alt):
            started.append((task.target_id, alt))
        node._do_task = fake_task

        def assign(tid, east, north, seq):
            lat, lon = enu_to_gps(home[0], home[1], east, north)
            node.on_datagram(encode_msg("assign", follower=0, target_id=tid, seq=seq, lat=lat, lon=lon,
                                        label="red", leader_rel_alt_m=25.0), None)

        assign(1, 10, 10, 1)                                    # still taking off -> refuse
        assert tr.out[-1][0] == "result" and tr.out[-1][1]["reason"].startswith("refused: not available")
        node.state = "idle"
        assign(1, 10, 10, 2)                                    # refused once: not re-decided
        assert len(tr.out) == 1
        assign(2, 300, 0, 3)                                    # outside the 150 m geofence -> refuse
        assert "outside geofence" in tr.out[-1][1]["reason"]
        node.on_datagram(encode_msg("assign", follower=1, target_id=9, seq=4, lat=home[0], lon=home[1],
                                    label="red", leader_rel_alt_m=25.0), None)   # for F1: ignored
        assert len(tr.out) == 2
        assign(3, 20, 20, 5)                                    # fine -> ack + start, then radio test cuts
        await asyncio.sleep(0)
        assert tr.out[-1][0] == "ack" and tr.out[-1][1]["target_id"] == 3 and started == [(3, 15.0)], (tr.out[-1], started)
        assert node.radio_down and node.state == "busy"
        n = len(tr.out)
        node.tx("heartbeat", follower=0, port=1, state="busy", target_id=3, lat=1.0, lon=1.0, rel_alt_m=1.0,
                home_lat=1.0, home_lon=1.0, dist_m=0.0, air_s=0.0, ve=0.0, vn=0.0, vu=0.0, n_yield=0, n_detour=0,
                battery=80.0)
        assert len(tr.out) == n                                 # radio down: nothing goes out

    asyncio.run(scenario())
    print("follower node decisions OK")


def test_inspection_photos():
    """Follower photos: red target found / not found, files + contact sheet written."""
    from follower.inspection_camera import PhotoSet, find_target
    img = np.full((480, 640, 3), (80, 110, 90), np.uint8)
    empty = img.copy()
    cv2.rectangle(img, (300, 220), (360, 280), (0, 0, 220), -1)      # red pad (BGR)
    box = find_target(img)
    assert box is not None and abs((box[0] + box[2]) / 2 - 330) < 3, box
    assert find_target(empty) is None
    with tempfile.TemporaryDirectory() as d:
        ps = PhotoSet(d, 4, "F1")
        assert ps.add(img, 1, 0.0) and not ps.add(empty, 2, 45.0) and ps.add(img, 3, 90.0)
        sheet = ps.contact_sheet()
        assert ps.n == 3 and ps.seen == 2 and os.path.exists(sheet)
        assert sorted(os.listdir(d)) == ["target4_F1_1.jpg", "target4_F1_2.jpg", "target4_F1_3.jpg",
                                         "target4_F1_sheet.jpg"]
        assert cv2.imread(sheet).shape[1] == 4 * 320
    print("inspection photos OK")


def test_obstacle_map():
    """Town obstacle map: planner goes around tall buildings, over low trees; blocked points; clearance."""
    from common.obstacles import Obstacle, ObstacleMap, path_length, segment_hits
    sq = [(0, 0), (2, 0), (2, 2), (0, 2)]
    assert segment_hits((-1, 1), (3, 1), sq) and not segment_hits((-1, 3), (3, 3), sq)
    assert not segment_hits((-1, 0), (3, 0), sq)              # grazing an edge is fine
    wall = Obstacle("wall", "box", 10.0, 0.0, 20.0, size_e=2.0, size_n=10.0)
    m = ObstacleMap(47.397971, 8.546164, [wall], h_margin=3.0, v_margin=3.0)
    path = m.plan((0, 0), (20, 0), 15.0)
    assert path is not None and len(path) >= 2 and path[-1] == (20, 0)
    assert path_length([(0, 0)] + path) > 20.0
    for a, b in zip([(0, 0)] + path, path):
        assert m.segment_clear(a, b, 15.0) is None
    assert m.plan((0, 0), (20, 0), 25.0) == [(20, 0)]           # above roof + margin: straight
    assert m.point_clear((10, 0), 15.0) == "wall" and m.point_clear((10, 0), 25.0) is None
    assert m.plan((0, 0), (10, 0), 15.0) is None                # goal inside the building
    d, name = m.clearance(10.0, 8.0, 10.0)
    assert name == "wall" and abs(d - 3.0) < 1e-6, d
    # the generated town map: buildings block the straight lines; targets themselves are reachable
    here = os.path.dirname(os.path.abspath(__file__))
    town = ObstacleMap.load(os.path.join(here, "..", "sim", "worlds", "inspection_town_obstacles.json"))
    tg = json.load(open(os.path.join(here, "..", "sim", "worlds", "inspection_town_targets.json")))
    for t in tg["targets"]:
        e, n = float(t["east_m"]), float(t["north_m"])
        assert town.point_clear((e, n), 15.0) is None, t
        p = town.plan((0.0, 3.0), (e, n), 15.0)
        assert p is not None
        pts = [(0.0, 3.0)] + p
        assert all(town.segment_clear(a, b, 15.0) is None for a, b in zip(pts, pts[1:]))
    assert town.max_height < 25.0 - 3.0                         # leader survey height stays clear
    print("obstacle map OK")


def test_town_world():
    """make_town output: same targets as inspection_multi, obstacle json matches the sdf models, nothing red."""
    import xml.etree.ElementTree as ET
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim", "worlds")
    a = json.load(open(os.path.join(here, "inspection_multi_targets.json")))
    b = json.load(open(os.path.join(here, "inspection_town_targets.json")))
    assert a["targets"] == b["targets"] and a["origin"] == b["origin"]
    obs = json.load(open(os.path.join(here, "inspection_town_obstacles.json")))
    world = ET.parse(os.path.join(here, "inspection_town.sdf")).getroot().find("world")
    assert world.get("name") == "inspection_town"
    models = {m.get("name"): m for m in world.findall("model")}
    base = {m.get("name") for m in ET.parse(os.path.join(here, "inspection_multi.sdf")).getroot()
            .find("world").findall("model")}
    assert base <= set(models)                                  # all original models (targets) kept
    for o in obs["obstacles"]:
        m = models[o["name"]]
        x, y = map(float, m.find("pose").text.split()[:2])
        assert abs(x - o["e"]) < 1e-6 and abs(y - o["n"]) < 1e-6, o["name"]
        for amb in m.iter("ambient"):
            r, g, bb = map(float, amb.text.split()[:3])
            assert not (r > 0.5 and g < 0.3 and bb < 0.3), f"{o['name']} is red"
    print("town world OK")


def test_city_world():
    """inspection_city: town + roads/hills/houses; models match the json, nothing red, targets clear."""
    import xml.etree.ElementTree as ET
    from common.obstacles import ObstacleMap, inside
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim", "worlds")
    a = json.load(open(os.path.join(here, "inspection_multi_targets.json")))
    b = json.load(open(os.path.join(here, "inspection_city_targets.json")))
    assert a["targets"] == b["targets"] and a["origin"] == b["origin"]
    town = json.load(open(os.path.join(here, "inspection_town_obstacles.json")))
    obs = json.load(open(os.path.join(here, "inspection_city_obstacles.json")))
    assert town["obstacles"] == obs["obstacles"][:len(town["obstacles"])]       # city = town + more
    kinds = {o["kind"] for o in obs["obstacles"]}
    assert {"box", "house", "tree", "pole", "hill"} <= kinds, kinds
    assert {g["kind"] for g in obs["ground"]} == {"road", "car_park", "pond"}
    world = ET.parse(os.path.join(here, "inspection_city.sdf")).getroot().find("world")
    assert world.get("name") == "inspection_city"
    models = {m.get("name"): m for m in world.findall("model")}
    for o in obs["obstacles"] + obs["ground"]:
        m = models[o["name"]]
        assert m.find("static").text == "true"
        for amb in m.iter("ambient"):
            r, g, bb = map(float, amb.text.split()[:3])
            assert not (r > 0.5 and g < 0.3 and bb < 0.3), f"{o['name']} is red"
    for g in obs["ground"]:                                        # flat: no collision, under the pads
        m = models[g["name"]]
        assert m.find(".//collision") is None, g["name"]
    om = ObstacleMap.load(os.path.join(here, "inspection_city_obstacles.json"))
    assert len(om.ground) == len(obs["ground"]) and om.max_height < 22.0       # below the 25 m survey
    for t in b["targets"] + [{"name": "home", "east_m": 0, "north_m": 0}]:
        for o in om.obstacles:                                     # every target/home outside obstacles
            assert not inside((t["east_m"], t["north_m"]), o.polygon(1.0)), (t["name"], o.name)
        for g in obs["ground"]:                                    # no road/car park/pond under a target
            if g["kind"] != "road" or t["name"] == "home":
                continue
            horiz = g["n1"] == g["n2"]
            e0, e1 = sorted((g["e1"], g["e2"])); n0, n1 = sorted((g["n1"], g["n2"]))
            w = g["width"] / 2 + 2.0
            e0, e1 = (e0, e1) if horiz else (e0 - w, e1 + w)
            n0, n1 = (n0 - w, n1 + w) if horiz else (n0, n1)
            assert not (e0 <= t["east_m"] <= e1 and n0 <= t["north_m"] <= n1), (t["name"], g["name"])
    # a route across the city at a low altitude must go around houses/hills, at cruise it is clear
    assert om.plan((0.0, 3.0), (60.0, -40.0), 15.0) is not None
    print(f"city world OK ({len(obs['obstacles'])} obstacles, {len(obs['ground'])} ground features)")


def test_vehicles_world_and_auto_label():
    """make_vehicles layout is valid; auto-labeller boxes land exactly on the objects."""
    import tempfile
    import xml.etree.ElementTree as ET
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim", "worlds"))
    import make_vehicles
    from common.geo import CameraModel
    from common.obstacles import ObstacleMap, inside
    from tools.auto_label import box_corners, camera_from_gazebo, label_frame, project
    tmp = tempfile.mkdtemp()
    w = make_vehicles.build(11, 10, 7, out_dir=tmp)
    objs = w["objects"]
    assert sum(o["cls"] == 0 for o in objs) == 10 and sum(o["cls"] == 1 for o in objs) == 7
    assert {o["kind"] for o in objs} >= set(make_vehicles.VEHICLE_KINDS) | set(make_vehicles.DECOY_KINDS)
    world = ET.parse(os.path.join(tmp, "inspection_vehicles.sdf")).getroot().find("world")
    names = {m.get("name") for m in world.findall("model")} | {i.find("name").text for i in world.findall("include")}
    assert all(o["name"] in names for o in objs)
    assert not any(n.startswith("target_") or n == "decoy_blue" for n in names)      # no red pads
    om = ObstacleMap.load(os.path.join(tmp, "inspection_vehicles_obstacles.json"))
    for o in objs:                                     # nothing inside a building / tree / hill
        for c in box_corners(o):
            assert not any(inside((c[0], c[1]), ob.polygon(0.0)) for ob in om.obstacles), o["name"]
        assert all(math.hypot(o["e"] - he, o["n"] - hn) >= 9 for he, hn in make_vehicles.HOMES)
    # same seed -> same layout
    w2 = make_vehicles.build(11, 10, 7, out_dir=tempfile.mkdtemp())
    assert w2["objects"] == objs
    # car-coloured fake targets (training data): same layout, only fake-target colours change
    w3 = make_vehicles.build(11, 10, 7, out_dir=tempfile.mkdtemp(), car_coloured=1.0)
    strip = lambda os_: [{k: v for k, v in o.items() if k not in ("colour", "rgb")} for o in os_]
    assert strip(w3["objects"]) == strip(objs)
    assert all(o["colour"] in make_vehicles.CAR_COLOURS or o["colour"] == "grey"
               for o in w3["objects"] if o["cls"] == 1)
    assert [o["colour"] for o in w3["objects"] if o["cls"] == 0] == [o["colour"] for o in objs if o["cls"] == 0]
    # a camera 25 m straight above one vehicle, heading East (FLU x = East): it is centred,
    # its length runs across the image (image up = body forward = East... rotate: yaw 0 ENU)
    cam = CameraModel(1280, 960, 99.7, 90.0)
    car = dict(next(o for o in objs if o["kind"] == "sedan"), yaw_deg=0.0, cx=0.0)
    g = {"x": car["e"], "y": car["n"], "z": 25.0 - 0.10, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}
    meta = {"gz_pose": g, "pitch_deg": 0, "roll_deg": 0}
    boxes, hidden = label_frame(meta, [car], cam, om, None, 0.15, 0.3, 6.0)
    assert len(boxes) == 1 and hidden == 0
    cls, x1, y1, x2, y2 = boxes[0]
    assert cls == 0 and abs((x1 + x2) / 2 - cam.cx) < 1.0 and abs((y1 + y2) / 2 - cam.cy) < 1.0
    # length 4.6 m along East = up in the image (body forward) -> tall box; seen at 25 m
    px_per_m = cam.fx / 25.0
    assert abs((y2 - y1) - 4.6 * px_per_m) < 0.12 * 4.6 * px_per_m      # roof corners a bit bigger
    assert (y2 - y1) > (x2 - x1)
    # far away -> not in the image
    far = dict(car, e=car["e"] + 200.0)
    assert label_frame(meta, [far], cam, om, None, 0.15, 0.3, 6.0)[0] == []
    # under a tree -> hidden
    tree = next(ob for ob in om.obstacles if ob.kind == "tree")
    under = dict(car, e=tree.e, n=tree.n, length=1.0, width=1.0)
    g2 = dict(g, x=tree.e + 0.5, y=tree.n)
    assert label_frame({"gz_pose": g2}, [under], cam, om, om, 0.15, 0.3, 6.0) == ([], 1)
    print("vehicles world + auto-label OK")


def test_simple_tracker():
    """Frame-to-frame ids for YOLO boxes (replaces ByteTrack, no extra package)."""
    from common.yolo_util import SimpleTracker, iou
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9 and iou((0, 0, 1, 1), (5, 5, 6, 6)) == 0
    t = SimpleTracker(max_age=2)
    a = t.update([((100, 100, 160, 140), 0), ((400, 300, 450, 380), 0)])
    b = t.update([((404, 296, 454, 376), 0), ((103, 101, 163, 141), 0)])      # moved a little, swapped order
    assert b == [a[1], a[0]]
    c = t.update([((106, 102, 166, 142), 1)])                                  # other class: new id
    assert c[0] not in a
    for _ in range(3):
        t.update([])
    assert t.update([((100, 100, 160, 140), 0)])[0] not in a                   # forgotten after max_age
    print("simple tracker OK")


def test_class_vote_and_oblique_camera():
    """Leader: a track is a target only if most detections say "vehicle". Follower camera:
    auto-label projection (45 deg tilted camera) agrees with the photo check's expected spot."""
    import math
    from common.geo import CameraModel
    from follower.inspection_camera import CAM_UP_M, expected_pixel
    from leader.leader_vision_nav import TargetAggregator
    from tools.auto_label import camera_from_gazebo, project

    agg = TargetAggregator(min_hits=5, resend_s=2.0, outlier_m=15.0, target_labels=["vehicle"], vote_frac=0.6)
    lat, lon = 47.3977, 8.5456
    out = [agg.update(1, "vehicle" if k % 4 == 0 else "decoy", 0.6, lat, lon) for k in range(20)]
    assert all(o is None for o in out), "container called 'vehicle' in 1 of 4 frames must not become a target"
    assert agg.tracks[1].label == "decoy" and agg.tracks[1].ignored
    out = [agg.update(2, "decoy" if k == 1 else "vehicle", 0.8, lat, lon) for k in range(6)]
    assert out[3] is None and out[4] is not None and out[5].label == "vehicle"   # 5 hits, 4/5 vehicle
    plain = TargetAggregator(min_hits=3, resend_s=2.0, outlier_m=15.0)        # no --target-labels: as before
    assert [plain.update(3, "red", 0.9, lat, lon) is not None for _ in range(3)] == [False, False, True]

    # follower 6 m west of an object, 13 m up, facing east (identity quaternion = body x east)
    cam = CameraModel(width=640, height=480, hfov_deg=math.degrees(1.74), mount_pitch_deg=45.0)
    g = {"x": -6.0, "y": 0.0, "z": 13.0, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}
    centre, r = camera_from_gazebo(g, cam_up=CAM_UP_M, cam_fwd=0.12, pitch_deg=45.0)
    px, z = project(np.array([[0.0, 0.0, 0.8]]), centre, r, cam)
    ex, ey = expected_pixel(640, 480, 6.0 - 0.12, 13.0 + CAM_UP_M - 0.8)
    assert z[0] > 0 and abs(px[0, 0] - ex) < 1.5 and abs(px[0, 1] - ey) < 1.5, (px, ex, ey)
    px, _ = project(np.array([[0.0, 2.0, 0.8]]), centre, r, cam)                 # 2 m north = to the LEFT
    assert ex - 50 < px[0, 0] < ex - 30                                        # f 270 px * 2 m / 12.9 m
    # the nadir case is unchanged: an object straight below is at the image centre
    centre, r = camera_from_gazebo({**g, "x": 0.0}, cam_up=0.10)
    px, _ = project(np.array([[0.0, 0.0, 0.0]]), centre, r, CameraModel(1280, 960, 99.7, 90.0))
    assert abs(px[0, 0] - 640) < 1 and abs(px[0, 1] - 480) < 1
    print("class vote + oblique camera OK")


def test_traffic():
    """Drone-drone conflict prediction, right of way, traffic message, separation log."""
    from common.protocol import encode_msg, parse_msg
    from common.traffic import SeparationLog, Track, conflict, has_priority, must_yield
    # head-on at the same altitude, 20 m apart, 3 m/s each -> conflict in ~3.3 s
    c = conflict((0, 0, 15), (3, 0, 0), (20, 0, 15), (-3, 0, 0), lookahead_s=4.0)
    assert c is not None and 3.0 < c[0] < 3.6, c
    assert conflict((0, 0, 15), (3, 0, 0), (20, 0, 20), (-3, 0, 0)) is None      # 5 m altitude gap
    assert conflict((0, 0, 15), (3, 0, 0), (40, 0, 15), (-3, 0, 0)) is None      # too far for 4 s
    assert conflict((0, 0, 15), (0, 3, 0), (20, 0, 15), (0, 3, 0)) is None       # parallel
    assert conflict((0, 0, 10), (0, 0, 2), (1, 0, 13), (0, 0, 0)) is not None    # climbing into it
    assert has_priority(-1, 0) and has_priority(0, 1) and not has_priority(1, 0)
    others = [Track(-1, (20, 0, 15), (-3, 0, 0), 99.9), Track(1, (0, 3, 15), (0, -3, 0), 100.0)]
    y = must_yield(0, (0, 0, 15), (3, 0, 0), others, 100.0)
    assert y is not None and y[0].drone_id == -1                # F0 gives way to the leader only
    assert must_yield(-1, (20, 0, 15), (-3, 0, 0), [Track(0, (0, 0, 15), (3, 0, 0), 100)], 100) is None
    assert must_yield(0, (0, 0, 15), (3, 0, 0), [Track(-1, (20, 0, 15), (-3, 0, 0), 90.0)], 100.0) is None  # stale
    kind, m = parse_msg(encode_msg("traffic", drones=[[-1, 47.39, 8.54, 25.0, 1.0, 0.0, 0.0],
                                                      [0, 47.39, 8.54, 15.0, 0.0, 2.0, 0.0]]))
    assert kind == "traffic" and len(m["drones"]) == 2
    for bad in ([[0, 95.0, 8.5, 1, 0, 0, 0]], [[0, 47.0, 8.5, 1, 0, 0]], [[0, 47.0, 8.5, 1, 0, 0, float("nan")]]):
        try:
            parse_msg(json.dumps({"kind": "traffic", "version": 1, "drones": bad}).encode())
        except ValueError:
            continue
        raise AssertionError(f"accepted bad traffic {bad}")
    log = SeparationLog()
    log.update({-1: (0, 0, 25), 0: (10, 0, 15), 1: (10, 3, 15)}, 1.0)
    log.update({-1: (0, 0, 25), 0: (10, 0, 15), 1: (10, 6, 15)}, 2.0)
    (pair, (d3, dh, dv, t)) = log.closest()
    assert pair == (0, 1) and abs(d3 - 3.0) < 1e-9 and t == 1.0
    print("traffic OK")


def test_crossing_sim():
    """Kinematic crossing: two drones on a collision course at the same height; F1 yields to F0
    using must_yield every 0.1 s, and they never come closer than the separation minimum."""
    from common.traffic import Track, must_yield
    dt, sep = 0.1, 2.5
    p0, p1 = [0.0, -20.0, 15.0], [-20.0, 0.0, 15.0]          # F0 flies north, F1 flies east
    v = 3.0
    closest, yielded = 1e9, 0
    for k in range(300):
        t = k * dt
        v0 = (0.0, v, 0.0)
        y = must_yield(1, tuple(p1), (v, 0.0, 0.0), [Track(0, tuple(p0), v0, t)], t, sep_h=sep, lookahead_s=4.0)
        v1 = (0.0, 0.0, 0.0) if y is not None else (v, 0.0, 0.0)
        yielded += y is not None
        p0 = [a + b * dt for a, b in zip(p0, v0)]
        p1 = [a + b * dt for a, b in zip(p1, v1)]
        closest = min(closest, ((p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2) ** 0.5)
    assert yielded > 0 and closest >= sep * 0.9, (yielded, closest)
    assert p1[0] > 20.0                                        # F1 got going again afterwards
    print(f"crossing sim OK (F1 waited {yielded * dt:.1f} s, closest {closest:.1f} m)")


def test_lossy_link():
    from common.lossy import LossyLink
    perfect = LossyLink(0.0)
    assert all(perfect.send_ok() and perfect.recv_ok() for _ in range(100))
    link = LossyLink(0.3, seed=1)
    sent = sum(link.send_ok() for _ in range(10000))
    assert 6700 < sent < 7300 and link.sent_dropped == 10000 - sent, sent
    assert "dropped" in link.describe()
    try:
        LossyLink(1.0)
        raise AssertionError("accepted 100% loss")
    except ValueError:
        pass
    print("lossy link OK")


def _fake_team_run(p_loss: float, seed: int, n_targets: int = 4, battery_abort: int = -1,
                   die: int = -1, t_end: float = 600.0, on_tick=None):
    """Leader MissionControl (real) + 2 simulated followers over a lossy link, simulated clock.

    Followers: heartbeat every 0.25 s (state + target), ack every assign, 20 s per target, result
    repeated every 1 s until result_ack. ``battery_abort``: F1 aborts its first target after 5 s
    and goes home; ``die``: F1 goes silent 5 s after accepting its first target.
    """
    from common.geo import enu_to_gps
    from common.lossy import LossyLink
    from common.protocol import StatusPacket, encode_msg, parse_msg
    from common.safety import SafetyConfig
    from leader.mission import MissionControl

    home = (47.397971, 8.546164)
    link = LossyLink(p_loss, seed=seed)
    inbox = {0: [], 1: []}
    mc = MissionControl(SafetyConfig(), send=lambda m, d: link.send_ok() and inbox[m.index].append(d),
                        hb_timeout_s=5, ack_timeout_s=4, resend_s=1, link=link)
    fol = {i: {"state": "idle", "task": None, "t_task": 0.0, "pending": {}, "rid": 0, "dead": False,
               "done": [], "battery": 80.0, "accepted": 0} for i in (0, 1)}
    dt, now = 0.05, 1000.0
    targets = [enu_to_gps(home[0], home[1], 20.0 * (k + 1), 10.0 * k) for k in range(n_targets)]

    def up(i, kind, **f):
        if link.send_ok() and link.recv_ok():
            mc.handle(*parse_msg(encode_msg(kind, follower=i, **f)), now, ("127.0.0.1", 5000))

    k = 0
    while now < 1000.0 + t_end and not mc.done:
        now += dt
        k += 1
        # the leader finds one target every 10 s, search over after the last one
        found = [TargetPacket(target_id=j + 1, lat=la, lon=lo, confidence=0.9, ts=now, leader_rel_alt_m=25.0)
                 for j, (la, lo) in enumerate(targets) if now - 1000.0 > 10.0 * j]
        mc.sync_targets(found, now)
        mc.on_status(len(found) == n_targets, len(found), "search" if len(found) < n_targets else "landed")
        mc.tick(now)
        if on_tick is not None:
            on_tick(mc, now)
        for i, f in fol.items():
            if f["dead"]:
                inbox[i].clear()
                continue
            for d in inbox[i]:
                kind, msg = parse_msg(d)
                if not link.recv_ok() or msg.get("follower", i) != i:
                    continue
                if kind == "assign":
                    if f["task"] == msg["target_id"]:
                        up(i, "ack", target_id=msg["target_id"], seq=msg["seq"])
                    elif f["state"] == "idle" and f["task"] is None:
                        f["task"], f["t_task"], f["state"] = msg["target_id"], now, "busy"
                        f["accepted"] += 1
                        up(i, "ack", target_id=msg["target_id"], seq=msg["seq"])
                elif kind == "cancel" and f["task"] == msg["target_id"]:
                    f["task"], f["state"] = None, "idle"
                elif kind == "result_ack":
                    f["pending"].pop(msg["rid"], None)
                elif kind == "end" and f["state"] in ("idle", "busy"):
                    f["state"] = "landed"
            inbox[i].clear()

            def result(ok, reason):
                f["rid"] += 1
                f["pending"][f["rid"]] = dict(rid=f["rid"], target_id=f["task"], ok=ok, reason=reason,
                                              offset_m=0.1, flight_s=10.0, inspect_s=10.0, photos=8, seen=8)

            if i == 1 and f["task"] is not None and f["accepted"] == 1 and now - f["t_task"] > 5.0:
                if die == 1:
                    f["dead"] = True
                    continue
                if battery_abort == 1:
                    f["battery"] = 25.0
                    result(False, "aborted: low battery (25%)")
                    f["task"], f["state"] = None, "returning"
            if f["task"] is not None and now - f["t_task"] > 20.0:
                f["done"].append(f["task"])
                result(True, "inspected")
                f["task"], f["state"] = None, "idle"
            if f["state"] == "returning" and f["battery"] < 30 and not f["pending"]:
                f["state"] = "landed"
            if k % 5 == 0:
                lat, lon = home[0], home[1] + 0.00004 * i
                up(i, "heartbeat", port=14620 + i, state=f["state"], target_id=f["task"] if f["task"] else -1,
                   lat=lat, lon=lon, rel_alt_m=15.0 + 5 * i, home_lat=lat, home_lon=lon, dist_m=0.0, air_s=10.0,
                   ve=0.0, vn=0.0, vu=0.0, n_yield=0, n_detour=0, battery=f["battery"])
            if k % 20 == 0:
                for r in list(f["pending"].values()):
                    up(i, "result", **r)
    return mc, fol


def test_failure_recovery():
    """Item 7 offline: packet loss, a follower dying, a low-battery abort -> the mission completes."""
    import logging
    logging.getLogger("mission").setLevel(logging.ERROR)
    logging.getLogger("coordination").setLevel(logging.ERROR)
    for seed in range(5):                                   # 30% loss each way
        mc, fol = _fake_team_run(0.3, seed)
        s = mc.summary
        assert s is not None and s["result"] == "complete" and s["inspected"] == 4, (seed, s and s["inspected"])
        done = fol[0]["done"] + fol[1]["done"]
        assert sorted(done) == [1, 2, 3, 4], (seed, done)          # every target exactly once
        assert s["radio"]["sent_dropped"] > 0
    mc, fol = _fake_team_run(0.0, 0, die=1)                 # F1 dies with its first target
    s = mc.summary
    assert s["inspected"] == 4 and s["reassignments"] >= 1, s
    ev = [e["event"] for e in s["events"]]
    assert any("F1 LOST" in e for e in ev) and any("RECOVERED" in e for e in ev), ev
    assert next(f for f in s["followers"] if f["name"] == "F1")["lost"]
    mc, fol = _fake_team_run(0.0, 0, battery_abort=1)       # F1 aborts on low battery
    s = mc.summary
    assert s["inspected"] == 4 and s["reassignments"] >= 1, s
    ev = [e["event"] for e in s["events"]]
    assert any("aborted: low battery" in e for e in ev) and any("RECOVERED" in e for e in ev), ev
    f1 = next(f for f in s["followers"] if f["name"] == "F1")
    assert f1["min_battery_pct"] == 25 and f1["landed"] and not f1["lost"]
    assert all(t["state"] == "done" for t in s["targets"])
    logging.getLogger("mission").setLevel(logging.INFO)
    logging.getLogger("coordination").setLevel(logging.INFO)
    print("failure recovery OK (30% packet loss x5, drone failure, low-battery abort)")


def test_follower_battery_rule():
    """Follower refuses targets on a low battery and aborts its target + goes home on a very low one."""
    import asyncio
    from argparse import Namespace
    from common.geo import enu_to_gps
    from common.protocol import encode_msg, parse_msg
    from follower.follower_nav import FollowerAgent, FollowerNode, SafetyConfig
    home = (47.397971, 8.546164)

    class FakeTransport:
        def __init__(self):
            self.out = []

        def sendto(self, data, addr):
            self.out.append(parse_msg(data))

    async def scenario():
        agent = FollowerAgent(index=0, address="x", grpc_port=0, lat=home[0], lon=home[1], rel_alt=15.0,
                              home_lat=home[0], home_lon=home[1], home_abs_alt=488.0, battery=35.0)
        args = Namespace(fence_center=None, radio_fail_on_assign=0, radio_fail_at=0.0, listen_port=14620,
                         link_timeout=20.0, wait_leader_s=600.0, linger_s=0.0, battery_accept_pct=40.0,
                         battery_return_pct=30.0, die_on_assign=0, battery_fail_on_assign=0)
        node = FollowerNode(agent, SafetyConfig(max_range_m=100.0), args, ("127.0.0.1", 14610))
        node.transport = tr = FakeTransport()
        node.state = "idle"
        gone_home = []

        async def fake_task(task, alt):
            await asyncio.sleep(100)
        node._do_task = fake_task

        async def fake_return():
            gone_home.append(node.state)
        node._return_and_land = fake_return
        lat, lon = enu_to_gps(home[0], home[1], 20, 20)
        node.on_datagram(encode_msg("assign", follower=0, target_id=1, seq=1, lat=lat, lon=lon, label="red",
                                    leader_rel_alt_m=25.0), None)
        assert tr.out[-1][0] == "result" and "battery low (35% < 40%)" in tr.out[-1][1]["reason"], tr.out[-1]
        agent.battery = 60.0
        node.on_datagram(encode_msg("assign", follower=0, target_id=2, seq=2, lat=lat, lon=lon, label="red",
                                    leader_rel_alt_m=25.0), None)
        assert tr.out[-1][0] == "ack" and node.state == "busy"
        node.check_battery()
        assert node.ending is None                           # 60%: fine
        agent.battery = 28.0
        node.check_battery()
        await asyncio.sleep(0)
        r = [m for k, m in tr.out if k == "result" and m["target_id"] == 2]
        assert r and not r[-1]["ok"] and r[-1]["reason"] == "aborted: low battery (28%)", r
        assert node.ending == "low battery 28%" and gone_home == ["returning"]
        node._stop_job()

    asyncio.run(scenario())
    print("follower battery rule OK")


def test_ground_station():
    """Item 8: map state from a (simulated) mission, strict JSON, recording -> replay, HTTP routes."""
    import asyncio
    import logging
    from common.obstacles import ObstacleMap
    from ground_station.model import GroundStation, LogBuffer, load_track
    from ground_station.server import GroundStationServer
    here = os.path.dirname(os.path.abspath(__file__))
    om = ObstacleMap.load(os.path.join(here, "..", "sim", "worlds", "inspection_town_obstacles.json"))
    home = (47.397971, 8.546164)
    logging.getLogger("mission").setLevel(logging.INFO)
    with tempfile.TemporaryDirectory() as d:
        photos = os.path.join(d, "inspections")
        os.makedirs(photos)
        open(os.path.join(photos, "target1_F0_sheet.jpg"), "wb").write(b"\xff\xd8jpeg")
        buf = LogBuffer()
        logging.getLogger().addHandler(buf)
        track = os.path.join(d, "mission_track.jsonl")
        gs = GroundStation(home[0], home[1], obstacles=om, truth=[("target_red", 47.39806099, 8.54656232)],
                           search_area=(-40, -60, 80, 50), photo_dir=photos, record_path=track,
                           log_buffer=buf, t0=1000.0)
        gs.set_survey([(-20, -60), (-20, 50), (20, 50)])
        k = [0]

        def tick(mc, now):
            k[0] += 1
            if k[0] % 5 == 0:   # 4 Hz like the leader
                gs.update(now, (home[0] + 1e-5 * (now - 1000) / 10, home[1], 25.0, 1.0, 0.5, 0.0), "search", mc,
                          None, mc.status.search_done, leader_home=home)
        try:
            mc, fol = _fake_team_run(0.0, 0, die=1, on_tick=tick)
        finally:
            logging.getLogger().removeHandler(buf)
        gs.update(2000.0, (home[0], home[1], 0.0, 0.0, 0.0, 0.0), "landed", mc, None, True,
                  leader_home=home)                          # the leader's last update on exit
        gs.close()
        st = gs.live_state()
        json.dumps(st, allow_nan=False)                     # the browser's JSON.parse rejects NaN
        fr = st["frame"]
        assert len(st["static"]["obstacles"]) == 9 and st["static"]["survey"][0] == [-20, -60]
        assert abs(st["static"]["truth"][0]["e"] - 30.0) < 0.5 and abs(st["static"]["truth"][0]["n"] - 10.0) < 0.5
        assert {x["name"] for x in fr["drones"]} == {"F0", "F1"} and fr["leader"] is not None
        assert next(x for x in fr["drones"] if x["name"] == "F1")["lost"]
        assert fr["mission"]["inspected"] == 4 and fr["mission"]["done"]
        t1 = next(t for t in fr["targets"] if t["id"] == 1)
        assert t1["state"] == "done" and (t1["sheet"] == "target1_F0_sheet.jpg") == (t1["follower"] == "F0")
        assert any("F1 LOST" in e["text"] for e in st["events"]) and any("RECOVERED" in e["text"] for e in st["events"])
        assert len(st["trails"]["-1"]) > 3 and any(x["msg"].startswith("assign target") for x in st["log"])
        rec = load_track(track)
        assert rec["static"]["survey"] and len(rec["frames"]) > 20 and rec["frames"][-1]["mission"]["done"]
        assert [e["text"] for e in rec["events"]] == [e["text"] for e in st["events"]]
        assert any("assign target" in x["msg"] for x in rec["log"])
        assert any(f["leader"] and f["leader"]["alt"] == 25.0 for f in rec["frames"])
        ts = [f["t"] for f in rec["frames"]]
        assert ts == sorted(ts)

        # HTTP routes (pure) + a real socket round trip
        srv = GroundStationServer(state_fn=gs.live_state, photo_dir=photos, port=0)
        code, ctype, body = srv.route("GET", "/")
        assert code == 200 and b"Ground Station" in body and ctype.startswith("text/html")
        code, _, body = srv.route("GET", "/api/state?x=1")
        assert code == 200 and json.loads(body)["mode"] == "live"
        assert srv.route("GET", "/photos/target1_F0_sheet.jpg")[0] == 200
        for bad in ("/photos/../model.py", "/photos/%2e%2e/x.jpg", "/photos/target1_F0_sheet.jpg/../../x",
                    "/api/track", "/etc/passwd", "/photos/x.jpg"):
            assert srv.route("GET", bad)[0] == 404, bad
        assert srv.route("POST", "/api/state")[0] == 405
        assert json.loads(srv.route("GET", "/api/mode")[2]) == {"mode": "live"}
        rsrv = GroundStationServer(track=rec, photo_dir=photos, port=0)
        assert json.loads(rsrv.route("GET", "/api/track")[2])["mode"] == "replay"
        assert rsrv.route("GET", "/api/state")[0] == 404
        assert json.loads(rsrv.route("GET", "/api/mode")[2]) == {"mode": "replay"}

        async def roundtrip():
            await srv.start()
            r, w = await asyncio.open_connection("127.0.0.1", srv.port)
            w.write(b"GET /api/state HTTP/1.1\r\nHost: x\r\n\r\n")
            data = await r.read()
            w.close()
            await srv.close()
            return data
        data = asyncio.run(roundtrip())
        head, _, body = data.partition(b"\r\n\r\n")
        assert head.startswith(b"HTTP/1.1 200") and json.loads(body)["frame"]["mission"]["done"]
    print(f"ground station OK ({len(rec['frames'])} frames recorded, {len(rec['log'])} log lines)")


if __name__ == "__main__":
    test_tcp_frame_source()
    test_geo()
    test_detector_and_georef()
    test_protocol()
    test_safety()
    test_survey_plan()
    test_target_map()
    test_telemetry_history()
    test_allocation()
    test_coordinator()
    test_mission_cycle()
    test_mission_messages()
    test_mission_control()
    test_follower_node_decisions()
    test_inspection_photos()
    test_obstacle_map()
    test_town_world()
    test_city_world()
    test_vehicles_world_and_auto_label()
    test_simple_tracker()
    test_class_vote_and_oblique_camera()
    test_traffic()
    test_crossing_sim()
    test_lossy_link()
    test_failure_recovery()
    test_follower_battery_rule()
    test_ground_station()
    test_leader_cli_end_to_end()
    print("ALL OFFLINE TESTS PASSED")
