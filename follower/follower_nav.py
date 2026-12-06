#!/usr/bin/env python3
"""One follower drone = one program. Talks to the leader (mission commander) both ways.

Flow
----
1. Connect to this follower's PX4 (``--follower 14541``: PX4 instance N listens on 14540+N),
   take off to its own altitude layer (``--base-alt + id * --alt-sep``).
2. Send a ``heartbeat`` to the leader every second (``--leader``, default 127.0.0.1:14610):
   position, state (idle / busy / returning / landed), current target, distance flown.
3. ``assign`` from the leader: check it with this drone's OWN safety rules
   (``common/safety.py``: geofence, range, altitude separation from the leader). Accepted ->
   ``ack`` and fly there; not safe -> refuse (``result`` "refused: ..."), the leader then
   picks another follower. A repeated ``assign`` with a better position re-aims the drone.
4. At the target: descend to this follower's inspection height, circle the target facing
   it, climb back (``--inspect orbit``). Report a ``result`` (repeated until the leader
   confirms it with ``result_ack``).
5. ``cancel``: stop that target and wait at the cruise layer. ``end``: fly home in its own
   layer, land, report "landed", exit.
6. LOST LINK failsafe: no message from the leader for ``--link-timeout`` s (after first
   contact) -> stop whatever it is doing, fly home and land on its own.

Testing a radio failure: ``--radio-fail-at S`` cuts this follower's radio (nothing in or
out) S seconds after first contact with the leader; ``--radio-fail-on-assign`` cuts it right
after it accepts its first target. The leader should give the target to another follower.

Other failure tests (item 7):
  * ``--packet-loss P``: drop a fraction P of all mission datagrams, each way (``common/lossy.py``).
  * ``--die-on-assign N``: ``--die-delay-s`` after accepting its N-th target the drone's motors
    stop (``action.kill``: it falls) and this program exits; the leader must notice the silence.
  * ``--battery-fail-on-assign N``: after accepting its N-th target the simulated battery
    starts draining (PX4 SITL ``SIM_BAT_DRAIN`` / ``SIM_BAT_MIN_PCT``). The drone's own
    battery rule (always on): below ``--battery-return-pct`` abort the target ("aborted: low
    battery", the leader re-assigns it), fly home and land; below ``--battery-accept-pct``
    refuse new targets.

Example:
    python -m follower.follower_nav --follower 14541 --id 0 --takeoff
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from common.geo import bearing_deg, destination_point, haversine_m
from common.lossy import LossyLink
from common.obstacles import ObstacleMap, drone_obstacle, path_length
from common.traffic import Track, must_yield, name_of
from common.protocol import FOLLOWER_PORT_BASE, LEADER_PORT, TargetPacket, encode_msg, parse_msg
# Shared with the leader (re-exported here so older imports keep working).
from common.safety import SafetyConfig, check_target, cruise_altitude  # noqa: F401
from common.coordination import (ASSIGNED, DONE, DUPLICATE, FAILED, GLOBAL_REJECTS, REJECTED,  # noqa: F401
                                 WAITING, Coordinator, TargetTask, log_summary)

log = logging.getLogger("follower")
NAN = float("nan")


class Blocked(Exception):
    """A higher-priority drone has been in the way for too long: re-plan around it."""

    def __init__(self, track: Track):
        super().__init__(name_of(track.drone_id))
        self.track = track


@dataclass
class AvoidConfig:
    """Collision avoidance settings (see common/traffic.py and common/obstacles.py)."""

    enabled: bool = True
    sep_h: float = 2.5            # protected radius around a drone, horizontal, m
    sep_v: float = 2.0            # ... vertical, m
    lookahead_s: float = 4.0      # predict conflicts this far ahead, s
    yield_max_s: float = 8.0      # give way at most this long, then re-plan around the other drone
    escape_up_m: float = 4.0      # climb this much when stopping alone would not avoid a conflict


def orbit_waypoints(lat: float, lon: float, radius_m: float, n: int,
                    start_bearing_deg: float = 180.0) -> List[Tuple[float, float, float]]:
    """``n`` points on a circle around (lat, lon), clockwise, closing the loop.

    Returns (lat, lon, yaw_deg) with yaw pointing at the centre, so a camera on the
    follower would look at the target from every side.
    """
    if n < 3 or radius_m <= 0:
        raise ValueError("orbit needs n >= 3 points and radius > 0")
    pts = []
    for k in range(n + 1):  # +1: back to the first point
        brg = (start_bearing_deg + 360.0 * k / n) % 360.0
        plat, plon = destination_point(lat, lon, brg, radius_m)
        pts.append((plat, plon, (brg + 180.0) % 360.0))
    return pts


# ==========================================================================
# One follower drone
# ==========================================================================
@dataclass
class FollowerAgent:
    index: int
    address: str
    grpc_port: int
    lat: float = float("nan")
    lon: float = float("nan")
    rel_alt: float = 0.0
    home_lat: float = float("nan")
    home_lon: float = float("nan")
    home_abs_alt: float = float("nan")
    busy: bool = False
    drone: object = None
    dist_m: float = 0.0               # horizontal distance flown (metric)
    n_inspected: int = 0
    t_takeoff: float = float("nan")
    t_landed: float = float("nan")
    camera: object = None             # inspection_camera.CameraFeed, or None (no camera)
    photo_dir: str = "sim/logs/inspections"
    photo_settle_s: float = 0.7       # wait after reaching a circle point before the photo
    target_height_m: float = 0.8      # centre of the target above the ground (vehicle ~0.8 m, pad 0)
    last_photos: Tuple[int, int] = (0, 0)   # (photos, target seen) of the last inspection
    flash: Tuple[str, float] = ("", 0.0)    # short message for the live view + its time
    # ---- collision avoidance ----
    obstacles: Optional[ObstacleMap] = None # obstacle map (None = open field)
    frame: Optional[ObstacleMap] = None     # shared local East/North frame for traffic
    avoid: AvoidConfig = field(default_factory=AvoidConfig)
    tracks: Dict[int, Track] = field(default_factory=dict)   # other drones (from the leader)
    vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)          # my velocity east, north, up m/s
    n_yield: int = 0
    n_detour: int = 0
    yielding_to: str = ""
    battery: float = float("nan")           # remaining %, from PX4 telemetry
    battery_min: float = float("nan")       # lowest % while flying (the sim battery refills on the ground)
    _anchor: Optional[Tuple[float, float]] = None

    @property
    def name(self) -> str:
        return f"F{self.index}"

    async def connect(self) -> None:
        from mavsdk import System  # lazy import

        # Each System() spawns its own mavsdk_server -> unique gRPC port per follower.
        self.drone = System(port=self.grpc_port)
        log.info("[%s] connecting to %s (gRPC %d)", self.name, self.address, self.grpc_port)
        await self.drone.connect(system_address=self.address)
        async for s in self.drone.core.connection_state():
            if s.is_connected:
                break
        async for h in self.drone.telemetry.health():
            if h.is_global_position_ok and h.is_home_position_ok:
                break
        async for hm in self.drone.telemetry.home():
            self.home_lat, self.home_lon = hm.latitude_deg, hm.longitude_deg
            self.home_abs_alt = hm.absolute_altitude_m
            break
        asyncio.create_task(self._watch_position())
        asyncio.create_task(self._watch_velocity())
        asyncio.create_task(self._watch_battery())
        if self.frame is None:   # traffic positions are compared in the map's frame (or a home frame)
            self.frame = self.obstacles or ObstacleMap(self.home_lat, self.home_lon)
        log.info("[%s] connected; home=(%.6f, %.6f) abs_alt=%.1f", self.name,
                 self.home_lat, self.home_lon, self.home_abs_alt)

    def _update_position(self, lat: float, lon: float, rel_alt: float) -> None:
        self.lat, self.lon, self.rel_alt = lat, lon, rel_alt
        # Distance flown: add up 1 m steps (ignores GPS jitter while hovering).
        if self._anchor is None:
            self._anchor = (lat, lon)
        step = haversine_m(self._anchor[0], self._anchor[1], lat, lon)
        if step >= 1.0:
            self.dist_m += step
            self._anchor = (lat, lon)

    async def _watch_position(self) -> None:
        async for p in self.drone.telemetry.position():
            self._update_position(p.latitude_deg, p.longitude_deg, p.relative_altitude_m)

    async def _watch_battery(self) -> None:
        async for b in self.drone.telemetry.battery():
            if b.remaining_percent == b.remaining_percent:      # MAVSDK 2+: 0..100 %
                self.battery = float(b.remaining_percent)
                flying = self.t_takeoff == self.t_takeoff and self.t_landed != self.t_landed
                if flying and not (self.battery >= self.battery_min):
                    self.battery_min = self.battery

    async def _watch_velocity(self) -> None:
        async for v in self.drone.telemetry.velocity_ned():
            self.vel = (v.east_m_s, v.north_m_s, -v.down_m_s)

    # ---- collision avoidance ------------------------------------------------------------
    def local(self) -> Tuple[float, float, float]:
        e, n = self.frame.to_local(self.lat, self.lon)
        return e, n, self.rel_alt

    def _conflict(self, vel=None):
        if not self.avoid.enabled or self.frame is None or not self.tracks:
            return None
        return must_yield(self.index, self.local(), self.vel if vel is None else vel,
                          self.tracks.values(), time.time(), self.avoid.sep_h, self.avoid.sep_v,
                          self.avoid.lookahead_s)

    async def _give_way(self) -> float:
        """If a higher-priority drone is on a collision course, give way until it has passed.

        Stop where we are if that is enough; if the other drone would still come too close to
        the stopped drone, climb out of its way. Returns the seconds spent (0 = no conflict).
        Raises Blocked after ``yield_max_s`` so the caller can re-plan around the other drone.
        """
        c = self._conflict()
        if c is None:
            return 0.0
        t0, track = time.time(), c[0]
        self.n_yield += 1
        self.yielding_to = name_of(track.drone_id)
        stop_ok = self._conflict(vel=(0.0, 0.0, 0.0)) is None
        alt = self.rel_alt + (0.0 if stop_ok else self.avoid.escape_up_m)
        log.warning("[%s] GIVE WAY to %s (predicted %.1f m apart, %.1f m vertical, in %.1f s): %s",
                    self.name, self.yielding_to, c[2], c[3], c[1],
                    "stopping" if stop_ok else f"climbing to {alt:.0f} m")
        await self.drone.action.goto_location(self.lat, self.lon, self.home_abs_alt + alt,
                                              bearing_deg(self.lat, self.lon, self.home_lat, self.home_lon))
        try:
            while self._conflict(vel=(0.0, 0.0, 0.0)) is not None or self._conflict() is not None:
                if time.time() - t0 > self.avoid.yield_max_s:
                    raise Blocked(track)
                await asyncio.sleep(0.2)
        finally:
            self.yielding_to = ""
        log.info("[%s] %s has passed (waited %.1f s); continuing", self.name, name_of(track.drone_id),
                 time.time() - t0)
        return time.time() - t0

    def route(self, lat: float, lon: float, alt: float, extra=()) -> List[Tuple[float, float]]:
        """Waypoints (lat, lon) from here to the goal around obstacles; the last one is the goal."""
        m = self.obstacles if self.obstacles is not None else (self.frame if extra else None)
        if m is None:
            return [(lat, lon)]
        p, q = m.to_local(self.lat, self.lon), m.to_local(lat, lon)
        # climbing/descending on the way: plan for the lower one (1 m tolerance: altitude hold wobbles
        # a little, and 12.9 m at a 13 m layer must not make a 10 m tree + 3 m margin "blocking")
        check_alt = min(self.rel_alt + 1.0, alt)
        pts = m.plan(p, q, check_alt, extra)
        if pts is None and check_alt < alt:
            check_alt = alt
            pts = m.plan(p, q, check_alt, extra)
        if pts is None:
            log.warning("[%s] no obstacle-free route at %.0f m to (%.7f, %.7f); flying direct", self.name,
                        check_alt, lat, lon)
            return [(lat, lon)]
        if len(pts) > 1:
            self.n_detour += 1
            hit = m.segment_clear(p, q, check_alt, extra)
            log.info("[%s] route around %s: %d legs, %.0f m (direct %.0f m)", self.name, hit, len(pts),
                     path_length([p] + pts), path_length([p, q]))
        return [m.to_gps(*w) for w in pts[:-1]] + [(lat, lon)]

    async def fly_path(self, lat: float, lon: float, alt: float, yaw: float, radius_m: float,
                       timeout_s: float, speed: float = 0.0) -> bool:
        """Fly to the goal around obstacles, giving way to other drones; re-plan if blocked."""
        extra = []
        for attempt in range(4):
            legs = self.route(lat, lon, alt, extra)
            try:
                ok = True
                for i, (wlat, wlon) in enumerate(legs):
                    last = i == len(legs) - 1
                    y = yaw if last else bearing_deg(self.lat, self.lon, wlat, wlon)
                    ok = await self._goto_wait(wlat, wlon, alt, y, radius_m if last else 2.5,
                                               timeout_s, speed)
                return ok
            except Blocked as b:
                e, n, a = b.track.at(time.time())
                extra.append(drone_obstacle(name_of(b.track.drone_id), e, n, a,
                                            self.avoid.sep_h + 2.0))
                log.warning("[%s] %s still in the way: re-planning around it", self.name,
                            name_of(b.track.drone_id))
        return False

    async def takeoff(self, rel_alt_m: float) -> None:
        await self.drone.action.set_takeoff_altitude(rel_alt_m)
        await self.drone.action.arm()
        await self.drone.action.takeoff()
        self.t_takeoff = time.time()
        log.info("[%s] taking off to %.1f m", self.name, rel_alt_m)
        while self.rel_alt < rel_alt_m * 0.9:
            await asyncio.sleep(0.5)

    async def _goto_wait(self, lat: float, lon: float, rel_alt_m: float, yaw: float, radius_m: float,
                         timeout_s: float, speed: float = 0.0) -> bool:
        """goto_location and wait until within radius_m horizontally and 1 m vertically.

        Gives way to higher-priority drones on the way (may raise Blocked).
        """
        async def go() -> None:
            await self.drone.action.goto_location(lat, lon, self.home_abs_alt + rel_alt_m, yaw)
            if speed:
                await self.drone.action.set_current_speed(speed)
        await go()
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if haversine_m(self.lat, self.lon, lat, lon) <= radius_m and abs(self.rel_alt - rel_alt_m) <= 1.0:
                return True
            waited = await self._give_way()
            if waited:
                deadline += waited
                await go()
            await asyncio.sleep(0.25)
        return False

    async def _inspection_pattern(self, task: TargetTask, cruise_alt: float, args) -> float:
        """Descend to this follower's inspection height, circle the target facing it, climb back.

        Returns the horizontal offset from the target measured after the descent.
        Each follower inspects at its own height (--inspect-alt + index * --alt-sep).
        """
        c_lat, c_lon = task.pkt.lat, task.pkt.lon  # latest estimate
        low = args.inspect_alt + self.index * args.alt_sep
        yaw = bearing_deg(self.lat, self.lon, c_lat, c_lon)
        log.info("[%s] inspecting target #%d: descend to %.0f m, %s", self.name, task.target_id, low,
                 f"orbit r={args.orbit_radius:.0f} m x{args.orbit_points}" if args.inspect == "orbit" else
                 f"hover {args.hold_s:.0f}s")
        if self.obstacles is not None:
            hit = self.obstacles.point_clear(self.obstacles.to_local(c_lat, c_lon), low)
            if hit:
                log.warning("[%s] cannot descend to %.0f m over target #%d (%s): inspecting from %.0f m",
                            self.name, low, task.target_id, hit, cruise_alt)
                low = cruise_alt
        await self._goto_wait(c_lat, c_lon, low, yaw, 1.0, 40.0, args.orbit_speed)
        offset = haversine_m(self.lat, self.lon, c_lat, c_lon)
        photos = None
        if self.camera is not None:
            from follower.inspection_camera import PhotoSet
            photos = PhotoSet(self.photo_dir, task.target_id, self.name)
        self.last_photos = (0, 0)
        if args.inspect == "orbit":
            pts = orbit_waypoints(c_lat, c_lon, args.orbit_radius, args.orbit_points)
            skipped = []
            for k, (plat, plon, pyaw) in enumerate(pts):
                if self.obstacles is not None:   # viewpoint too close to a tree / pole / wall?
                    hit = self.obstacles.point_clear(self.obstacles.to_local(plat, plon), low)
                    if hit:
                        if k < len(pts) - 1:
                            skipped.append(k + 1)
                            log.info("[%s] view %d from %03.0f deg skipped: too close to %s", self.name, k + 1,
                                     (pyaw + 180.0) % 360.0, hit)
                        continue
                if not await self.fly_path(plat, plon, low, pyaw, 1.5, 30.0, args.orbit_speed):
                    log.warning("[%s] orbit point %d not reached; continuing", self.name, k + 1)
                if photos is not None and k < len(pts) - 1:   # last point = first one again
                    await self._photo(photos, k + 1, (pyaw + 180.0) % 360.0, c_lat, c_lon)
            if skipped:
                log.info("[%s] target #%d: %d of %d views skipped (obstacles)", self.name, task.target_id,
                         len(skipped), len(pts) - 1)
        else:
            if photos is not None:
                await self._photo(photos, 1, (yaw + 180.0) % 360.0, c_lat, c_lon)
            await asyncio.sleep(args.hold_s)
        if photos is not None:
            sheet = photos.contact_sheet()
            self.last_photos = (photos.n, photos.seen)
            log.info("[%s] target #%d photos: target seen in %d/%d%s", self.name, task.target_id,
                     photos.seen, photos.n, f" -> {sheet}" if sheet else "")
        await self._goto_wait(c_lat, c_lon, cruise_alt, yaw, 2.0, 40.0)  # back up to the cruise layer
        return offset

    async def _photo(self, photos, k: int, from_bearing: float, t_lat: float, t_lon: float) -> None:
        """Let the drone settle, then take, check and save one inspection photo."""
        await asyncio.sleep(self.photo_settle_s)
        frame = await self.camera.wait_frame(newer_than=time.time() - 0.05)
        if frame is None:
            log.warning("[%s] no camera frame for photo %d (is the camera bridge running?)", self.name, k)
            return
        from follower.inspection_camera import CAM_UP_M, expected_pixel
        h, w = frame.shape[:2]
        expect = expected_pixel(w, h, haversine_m(self.lat, self.lon, t_lat, t_lon),
                                self.rel_alt + CAM_UP_M - self.target_height_m)
        seen = photos.add(frame, k, from_bearing, expect)
        self.flash = (f"PHOTO {k}: target {'SEEN' if seen else 'NOT seen'}", time.time())
        log.info("[%s] photo %d from %03.0f deg: target %s", self.name, k, from_bearing,
                 "seen" if seen else "NOT seen")

    async def return_and_land(self, cruise_alt: float) -> None:
        """Fly home in this follower's own altitude layer, then land and wait until on the ground."""
        try:
            log.info("[%s] returning home at %.0f m (own layer), then landing", self.name, cruise_alt)
            yaw = bearing_deg(self.lat, self.lon, self.home_lat, self.home_lon)
            if not await self.fly_path(self.home_lat, self.home_lon, cruise_alt, yaw, 2.0, 180.0):
                log.warning("[%s] home not reached in time; landing where it is", self.name)
            await self.drone.action.land()

            async def _down() -> None:
                async for in_air in self.drone.telemetry.in_air():
                    if not in_air:
                        return
            await asyncio.wait_for(_down(), 120.0)
            self.t_landed = time.time()
            log.info("[%s] LANDED at home (%.1f m from home point)", self.name,
                     haversine_m(self.lat, self.lon, self.home_lat, self.home_lon))
        except Exception as exc:
            log.error("[%s] return/land failed: %r", self.name, exc)

    async def fly_inspect(self, task: TargetTask, rel_alt_m: float, args) -> Tuple[bool, float, float, float]:
        """Fly to the target (re-aiming whenever ``task.pkt`` gets a better position), inspect it.

        Returns (ok, offset_m, t_arrived, inspect_s). Cancellation propagates to the caller.
        """
        ok, offset, arrived, inspect_s = False, NAN, NAN, NAN
        try:
            amsl = self.home_abs_alt + rel_alt_m  # goto_location wants AMSL
            goal = (task.pkt.lat, task.pkt.lon)
            yaw = bearing_deg(self.lat, self.lon, *goal)
            log.info("[%s] -> target #%d (%.7f, %.7f) at %.1f m rel (%.1f AMSL), yaw %.0f",
                     self.name, task.target_id, goal[0], goal[1], rel_alt_m, amsl, yaw)
            legs = self.route(goal[0], goal[1], rel_alt_m)
            for wlat, wlon in legs[:-1]:              # around obstacles first, then straight in
                await self.fly_path(wlat, wlon, rel_alt_m, bearing_deg(self.lat, self.lon, wlat, wlon),
                                    2.5, args.timeout_s, args.speed)
            yaw = bearing_deg(self.lat, self.lon, *goal)
            await self.drone.action.goto_location(goal[0], goal[1], amsl, yaw)
            if args.speed:
                await self.drone.action.set_current_speed(args.speed)
            deadline = time.time() + args.timeout_s
            while time.time() < deadline:
                try:
                    waited = await self._give_way()
                except Blocked as b:
                    log.warning("[%s] %s blocks the approach to target #%d; waiting", self.name,
                                name_of(b.track.drone_id), task.target_id)
                    waited = self.avoid.yield_max_s
                if waited:
                    deadline += waited
                    await self.drone.action.goto_location(goal[0], goal[1], amsl, yaw)
                est = (task.pkt.lat, task.pkt.lon)  # updated when the leader sends a better estimate
                moved = haversine_m(goal[0], goal[1], *est)
                if moved > args.retarget_m:
                    log.info("[%s] re-aim target #%d by %.2f m (better estimate)", self.name, task.target_id, moved)
                    goal = est
                    await self.drone.action.goto_location(goal[0], goal[1], amsl, yaw)
                d = haversine_m(self.lat, self.lon, *goal)
                if d <= args.arrive_m and abs(self.rel_alt - rel_alt_m) <= 2.0:
                    arrived = time.time()
                    log.info("[%s] arrived over target #%d", self.name, task.target_id)
                    if args.inspect == "none":
                        offset = haversine_m(self.lat, self.lon, task.pkt.lat, task.pkt.lon)
                    else:
                        offset = await self._inspection_pattern(task, rel_alt_m, args)
                    inspect_s = time.time() - arrived
                    ok = True
                    return ok, offset, arrived, inspect_s
                await asyncio.sleep(0.5)
            log.warning("[%s] timeout reaching target #%d; aborting", self.name, task.target_id)
            await self.drone.action.hold()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # any MAVSDK error: report a failed attempt
            log.error("[%s] inspect failed: %s", self.name, exc)
        return ok, offset, arrived, inspect_s

    async def inspect(self, task: TargetTask, rel_alt_m: float, args, coord: Coordinator, team=()) -> None:
        """Fly + inspect, then report straight to a local Coordinator (single-process use / tests)."""
        self.busy = True
        ok, offset, arrived, inspect_s = False, NAN, NAN, NAN
        try:
            ok, offset, arrived, inspect_s = await self.fly_inspect(task, rel_alt_m, args)
        except asyncio.CancelledError:
            log.warning("[%s] inspection of target #%d cancelled", self.name, task.target_id)
        finally:
            coord.on_result(task, self, ok, time.time(), offset, team, arrived, inspect_s)

    async def hold_layer(self, rel_alt_m: float) -> None:
        """Stop here and go to the cruise layer (after a cancelled inspection)."""
        try:
            yaw = bearing_deg(self.lat, self.lon, self.home_lat, self.home_lon)  # face home
            await self.drone.action.goto_location(self.lat, self.lon, self.home_abs_alt + rel_alt_m, yaw)
        except Exception as exc:
            log.warning("[%s] hold failed: %s", self.name, exc)


# ==========================================================================
# This follower's side of the two-way link with the leader
# ==========================================================================
class FollowerNode:
    """Messages with the leader + what this drone does about them."""

    def __init__(self, agent: FollowerAgent, cfg: SafetyConfig, args, leader: Tuple[str, int]):
        self.agent, self.cfg, self.args, self.leader = agent, cfg, args, leader
        self.cruise_alt = cfg.base_alt_m + agent.index * cfg.alt_sep_m
        self.state = "takeoff"
        self.task: Optional[TargetTask] = None
        self.task_seq = -1
        self.job: Optional[asyncio.Task] = None
        self.transport = None
        self.rid = 0
        self.pending: Dict[int, bytes] = {}           # results not yet confirmed by the leader
        self.refused: Dict[int, int] = {}             # target_id -> rid of our refusal
        self.first_contact = NAN
        self.last_leader = NAN
        self.radio_down = False
        self.n_accepted = 0
        self.ending: Optional[str] = None
        self.finished = asyncio.Event()
        self.t_start = time.time()
        self._t_resend = 0.0
        self.link = LossyLink(getattr(args, "packet_loss", 0.0))   # packet-loss test (0 = perfect)

    # ---- radio ---------------------------------------------------------------------
    def _send(self, data: bytes) -> None:
        if self.radio_down or self.transport is None:
            return
        if self.link.send_ok():
            self.transport.sendto(data, self.leader)

    def tx(self, kind: str, **fields) -> None:
        if self.radio_down or self.transport is None:
            return
        self._send(encode_msg(kind, **fields))

    def _send_result(self, target_id: int, ok: bool, reason: str, offset_m: float = NAN,
                     flight_s: float = 0.0, inspect_s: float = 0.0, photos: int = 0, seen: int = 0) -> int:
        self.rid += 1
        data = encode_msg("result", follower=self.agent.index, rid=self.rid, target_id=target_id, ok=ok,
                          reason=reason, offset_m=offset_m, flight_s=flight_s, inspect_s=inspect_s,
                          photos=photos, seen=seen)
        self.pending[self.rid] = data
        self._send(data)
        return self.rid

    def cut_radio(self, why: str) -> None:
        if not self.radio_down:
            self.radio_down = True
            log.warning("[%s] RADIO FAILURE (test, %s): nothing sent or received from now on",
                        self.agent.name, why)

    def on_datagram(self, data: bytes, addr) -> None:
        if self.radio_down or not self.link.recv_ok():
            return
        try:
            kind, msg = parse_msg(data)
        except ValueError as exc:
            log.debug("dropped bad message from %s: %s", addr, exc)
            return
        if "follower" in msg and msg["follower"] != self.agent.index:
            return
        now = time.time()
        if self.first_contact != self.first_contact:
            self.first_contact = now
            log.info("[%s] in contact with the leader", self.agent.name)
        self.last_leader = now
        if kind == "assign":
            self.on_assign(msg, now)
        elif kind == "cancel":
            if self.task is not None and self.task.target_id == msg["target_id"]:
                log.warning("[%s] leader cancelled target #%d", self.agent.name, msg["target_id"])
                self._stop_job()
        elif kind == "end":
            self.finish(f"leader: mission {msg['reason']}")
        elif kind == "result_ack":
            self.pending.pop(msg["rid"], None)
        elif kind == "traffic":
            self.on_traffic(msg["drones"], now)

    def on_traffic(self, drones, now: float) -> None:
        """Other drones' positions + velocities (relayed by the leader) for collision avoidance."""
        a = self.agent
        if a.frame is None:
            return
        for d_id, lat, lon, alt, ve, vn, vu in drones:
            d_id = int(d_id)
            if d_id == a.index:
                continue
            e, n = a.frame.to_local(lat, lon)
            if d_id not in a.tracks:
                log.info("[%s] traffic: now tracking %s (position + velocity relayed by the leader)",
                         a.name, name_of(d_id))
            a.tracks[d_id] = Track(d_id, (e, n, alt), (ve, vn, vu), now)

    # ---- decisions ---------------------------------------------------------------------
    def on_assign(self, msg: dict, now: float) -> None:
        a, tid = self.agent, msg["target_id"]
        alt_leader = msg["leader_rel_alt_m"] if msg["leader_rel_alt_m"] >= 0 else None
        if self.task is not None and self.task.target_id == tid:
            if msg["seq"] > self.task_seq:   # better position for the target we are flying to
                self.task_seq = msg["seq"]
                self.task.pkt.lat, self.task.pkt.lon = msg["lat"], msg["lon"]
            self.tx("ack", follower=a.index, target_id=tid, seq=msg["seq"])
            return
        if tid in self.refused:
            return  # already refused; the refusal is being repeated until confirmed
        pkt = TargetPacket(target_id=tid, lat=msg["lat"], lon=msg["lon"], confidence=1.0,
                           label=msg["label"], ts=now, leader_rel_alt_m=alt_leader)
        if self.ending or self.state != "idle":
            ok, reason, alt = False, f"not available ({self.state})", None
        elif a.battery < self.args.battery_accept_pct:   # NaN (unknown) compares False: accepted
            ok, reason, alt = False, f"battery low ({a.battery:.0f}% < {self.args.battery_accept_pct:.0f}%)", None
        elif self.task is not None:
            ok, reason, alt = False, f"busy with target #{self.task.target_id}", None
        else:
            f_lat, f_lon = self.args.fence_center or (a.home_lat, a.home_lon)
            ok, reason, alt = check_target(pkt, a.lat, a.lon, f_lat, f_lon, a.index, self.cfg, [], now=now)
        if not ok:
            log.warning("[%s] REFUSED target #%d: %s", a.name, tid, reason)
            self.refused[tid] = self._send_result(tid, False, f"refused: {reason}")
            return
        self.task = TargetTask(tid, pkt, t_found=now, state=ASSIGNED, follower=a.index, t_assigned=now)
        self.task_seq = msg["seq"]
        self.state = "busy"
        self.job = asyncio.get_running_loop().create_task(self._do_task(self.task, alt))
        log.info("[%s] accepted target #%d (own safety check ok, cruise %.0f m)", a.name, tid, alt)
        self.tx("ack", follower=a.index, target_id=tid, seq=msg["seq"])
        self.n_accepted += 1
        if self.args.radio_fail_on_assign and self.n_accepted == self.args.radio_fail_on_assign:
            self.cut_radio(f"right after accepting target #{tid}")
        if self.args.die_on_assign and self.n_accepted == self.args.die_on_assign:
            asyncio.get_running_loop().create_task(self._die(tid))
        if self.args.battery_fail_on_assign and self.n_accepted == self.args.battery_fail_on_assign:
            asyncio.get_running_loop().create_task(self._drain_battery(tid))

    # ---- failure tests ----------------------------------------------------------------
    async def _die(self, tid: int) -> None:
        """TEST: total failure in flight: motors off (the drone falls), this program ends."""
        a = self.agent
        await asyncio.sleep(self.args.die_delay_s)
        log.warning("[%s] DRONE FAILURE (test, %.0f s after accepting target #%d): motors off at %.1f m, "
                    "program ends", a.name, self.args.die_delay_s, tid, a.rel_alt)
        try:
            await asyncio.wait_for(a.drone.action.kill(), 3.0)
        except Exception as exc:   # noqa: BLE001 - the drone dies either way
            log.warning("[%s] kill command: %s", a.name, exc)
        sys.stdout.flush(); sys.stderr.flush()
        for h in logging.getLogger().handlers:
            h.flush()
        os._exit(3)

    async def _drain_battery(self, tid: int) -> None:
        """TEST: make PX4's simulated battery run down (real telemetry, real reaction)."""
        a = self.agent
        log.warning("[%s] BATTERY FAILURE (test, after accepting target #%d): battery %.0f%% now draining "
                    "(full discharge %.0f s, down to %.0f%%)", a.name, tid, a.battery,
                    self.args.battery_drain_s, self.args.battery_floor_pct)
        try:
            await a.drone.param.set_param_float("SIM_BAT_DRAIN", float(self.args.battery_drain_s))
            await a.drone.param.set_param_float("SIM_BAT_MIN_PCT", float(self.args.battery_floor_pct))
        except Exception as exc:   # noqa: BLE001
            log.error("[%s] could not change the simulated battery: %s", a.name, exc)

    def check_battery(self) -> None:
        """Own battery rule: too low to finish safely -> abort the target, go home, land."""
        a = self.agent
        if not (a.battery < self.args.battery_return_pct) or self.ending is not None \
                or self.state not in ("idle", "busy"):
            return
        log.warning("[%s] LOW BATTERY %.0f%% (< %.0f%%): %sreturning home to land", a.name, a.battery,
                    self.args.battery_return_pct,
                    f"aborting target #{self.task.target_id}, " if self.task is not None else "")
        if self.task is not None:
            self._send_result(self.task.target_id, False, f"aborted: low battery ({a.battery:.0f}%)",
                              flight_s=time.time() - self.task.t_assigned)
        self.finish(f"low battery {a.battery:.0f}%")

    async def _do_task(self, task: TargetTask, alt: float) -> None:
        a, t0 = self.agent, time.time()
        try:
            ok, offset, arrived, inspect_s = await a.fly_inspect(task, alt, self.args)
            if ok:
                a.n_inspected += 1
                log.info("[%s] target #%d inspected (flight %.1f s, inspection %.1f s, offset %.2f m)",
                         a.name, task.target_id, arrived - t0, inspect_s, offset)
            n_photos, n_seen = a.last_photos if ok else (0, 0)
            self._send_result(task.target_id, ok, "inspected" if ok else "not reached", offset,
                              (arrived - t0) if ok else time.time() - t0, inspect_s if ok else 0.0,
                              n_photos, n_seen)
        except asyncio.CancelledError:
            log.info("[%s] target #%d stopped", a.name, task.target_id)
            if not self.ending:
                await a.hold_layer(self.cruise_alt)
        finally:
            if self.task is task:
                self.task, self.job = None, None
                if self.state == "busy":
                    self.state = "idle"

    def _stop_job(self) -> None:
        if self.job is not None and not self.job.done():
            self.job.cancel()

    def finish(self, why: str) -> None:
        """Go home and land (mission end, or lost link)."""
        if self.ending is None:
            self.ending = why
            self.state = "returning"   # at once: never "idle" (assignable) while stopping the task
            log.info("[%s] %s -> return home and land", self.agent.name, why)
            asyncio.get_running_loop().create_task(self._return_and_land())

    async def _return_and_land(self) -> None:
        if self.job is not None:
            self._stop_job()
            await asyncio.gather(self.job, return_exceptions=True)
        self.state = "returning"
        await self.agent.return_and_land(self.cruise_alt)
        if self.agent.t_landed == self.agent.t_landed:
            self.state = "landed"
        await asyncio.sleep(self.args.linger_s)  # keep reporting "landed" so the leader sees it
        self.finished.set()

    # ---- 1 Hz: heartbeat, repeat unconfirmed results, failsafes -------------------------------
    async def heartbeat_loop(self) -> None:
        a = self.agent
        while not self.finished.is_set():
            now = time.time()
            contact = self.first_contact == self.first_contact
            if contact and not self.radio_down and self.args.radio_fail_at > 0 \
                    and now - self.first_contact >= self.args.radio_fail_at:
                self.cut_radio(f"{self.args.radio_fail_at:.0f} s after first contact")
            if a.lat == a.lat and a.home_lat == a.home_lat:
                self.tx("heartbeat", follower=a.index, port=self.args.listen_port, state=self.state,
                        target_id=self.task.target_id if self.task else -1, lat=a.lat, lon=a.lon,
                        rel_alt_m=float(a.rel_alt), home_lat=a.home_lat, home_lon=a.home_lon,
                        dist_m=a.dist_m, air_s=(now - a.t_takeoff) if a.t_takeoff == a.t_takeoff else 0.0,
                        ve=float(a.vel[0]), vn=float(a.vel[1]), vu=float(a.vel[2]),
                        n_yield=a.n_yield, n_detour=a.n_detour, battery=float(a.battery))
            if not self.radio_down and self.transport is not None and now - self._t_resend >= 1.0:
                self._t_resend = now
                for data in list(self.pending.values()):
                    self._send(data)
            self.check_battery()
            if self.ending is None and self.state in ("idle", "busy"):
                if contact and now - self.last_leader > self.args.link_timeout:
                    log.warning("[%s] LOST LINK: no message from the leader for %.0f s", a.name,
                                now - self.last_leader)
                    self.finish("lost link failsafe")
                elif not contact and now - self.t_start > self.args.wait_leader_s:
                    log.warning("[%s] no leader after %.0f s", a.name, self.args.wait_leader_s)
                    self.finish("no leader")
            await asyncio.sleep(self.args.hb_interval)   # fast: the leader relays positions for avoidance


class _Endpoint(asyncio.DatagramProtocol):
    def __init__(self, node: FollowerNode):
        self.node = node

    def datagram_received(self, data: bytes, addr) -> None:
        self.node.on_datagram(data, addr)


def _parse_hostport(s: str) -> Tuple[str, int]:
    host, _, port = s.rpartition(":")
    return (host or "127.0.0.1", int(port))


async def run(args) -> None:
    cfg = SafetyConfig(min_conf=args.min_conf, fence_radius_m=args.fence_radius,
                       max_range_m=args.max_range, base_alt_m=args.base_alt, alt_sep_m=args.alt_sep,
                       min_sep_m=args.min_sep, max_alt_m=args.max_alt)
    addr = args.follower if "://" in args.follower else f"udpin://0.0.0.0:{args.follower}"
    agent = FollowerAgent(index=args.id, address=addr, grpc_port=args.grpc_base + args.id,
                          photo_dir=args.photo_dir, photo_settle_s=args.photo_settle_s,
                          avoid=AvoidConfig(enabled=not args.no_avoid, sep_h=args.sep_h, sep_v=args.sep_v,
                                            lookahead_s=args.lookahead, yield_max_s=args.yield_max_s))
    if args.obstacles:
        agent.obstacles = ObstacleMap.load(args.obstacles, h_margin=args.h_margin, v_margin=args.v_margin)
        log.info("[%s] obstacle map: %d obstacles (tallest %.0f m), keeping %.0f m sideways / %.0f m above",
                 agent.name, len(agent.obstacles.obstacles), agent.obstacles.max_height,
                 args.h_margin, args.v_margin)
    if args.camera:
        from follower.inspection_camera import CameraFeed
        agent.camera = CameraFeed(args.camera)
        if args.target_model:
            from follower.inspection_camera import use_yolo
            use_yolo(args.target_model, args.target_conf, max_off=args.target_max_off)
        log.info("[%s] inspection camera: %s -> photos in %s", agent.name, args.camera, args.photo_dir)
    node = FollowerNode(agent, cfg, args, _parse_hostport(args.leader))
    loop = asyncio.get_running_loop()
    try:  # bind first: a busy port (old run still alive) fails before anything flies
        node.transport, _ = await loop.create_datagram_endpoint(
            lambda: _Endpoint(node), local_addr=("127.0.0.1", args.listen_port))
    except OSError as e:
        raise SystemExit(f"Cannot listen on UDP 127.0.0.1:{args.listen_port} ({e}). "
                         "Another follower is probably still running: run sim/scripts/stop_all.sh")
    await agent.connect()
    hb = asyncio.create_task(node.heartbeat_loop())
    if args.takeoff:
        await agent.takeoff(node.cruise_alt)
    log.info("[%s] Listening for the leader on UDP %d (leader %s:%d)%s", agent.name, args.listen_port,
             *node.leader, "".join(f"  [{t} test armed]" for t, on in (
                 ("radio-failure", args.radio_fail_at or args.radio_fail_on_assign),
                 ("drone-failure", args.die_on_assign), ("battery-failure", args.battery_fail_on_assign),
                 (f"{100 * args.packet_loss:.0f}% packet-loss", args.packet_loss)) if on))
    if args.takeoff and args.cross_test:   # state stays "takeoff": the leader assigns nothing yet,
        await cross_test(agent, node.cruise_alt, args.cross_test)   # but relays the traffic
    node.state = "idle"
    if args.show and agent.camera is not None:
        from follower.inspection_camera import live_view

        def status():
            tgt = f"target #{node.task.target_id}" if node.task else "no target"
            text = f"{agent.name} camera | {node.state} | {tgt} | alt {agent.rel_alt:.1f} m"
            if agent.yielding_to:
                return text, f"GIVE WAY to {agent.yielding_to}"
            msg, t = agent.flash
            return text, (msg if time.time() - t < 1.5 else "")
        # Follower i's window: below the leader's, side by side.
        await live_view(agent.camera, f"follower {agent.name} camera", status, node.finished.is_set,
                        pos=(40 + 660 * agent.index, 560))
    await node.finished.wait()
    hb.cancel()
    node.transport.close()
    air = (agent.t_landed if agent.t_landed == agent.t_landed else time.time()) - agent.t_takeoff
    log.info("[%s] done (%s): inspected %d target(s), flew %.0f m, air time %.0f s, lowest battery %.0f%%, %s",
             agent.name, node.ending, agent.n_inspected, agent.dist_m, air, agent.battery_min,
             "LANDED" if agent.t_landed == agent.t_landed else "landing NOT confirmed")
    if node.link.p > 0:
        log.info("[%s] %s", agent.name, node.link.describe())


async def cross_test(agent: "FollowerAgent", alt: float, spec: str) -> None:
    """Drone-drone avoidance test (still in state "takeoff", so the leader assigns nothing yet):
    fly to START, wait there until every other follower also waits at its start, then all fly to
    their END at the same moment. Starts/ends are chosen so the paths cross (run_mission.sh
    CROSS_TEST=1); the lower-priority drone must give way."""
    (se, sn), (ee, en) = [tuple(float(v) for v in p.split(",")) for p in spec.split(";")]
    f = agent.frame
    s_lat, s_lon = f.to_gps(se, sn)
    e_lat, e_lon = f.to_gps(ee, en)
    log.info("[%s] CROSS TEST: to start (%.0f, %.0f) m, then across to (%.0f, %.0f) m at %.0f m",
             agent.name, se, sn, ee, en, alt)
    await agent.fly_path(s_lat, s_lon, alt, bearing_deg(s_lat, s_lon, e_lat, e_lon), 1.0, 60.0)
    t0 = time.time()
    while time.time() - t0 < 90.0:                 # the others: slow and away from me = at their start
        await asyncio.sleep(0.5)
        now = time.time()
        me = agent.local()
        others = [t for d, t in agent.tracks.items() if d >= 0 and now - t.t < 2.0]
        if others and time.time() - t0 > 3.0 and all(
                abs(t.vel[0]) + abs(t.vel[1]) < 0.4 and math.hypot(t.pos[0] - me[0], t.pos[1] - me[1]) > 15.0
                for t in others):
            break
    log.info("[%s] CROSS TEST: go (waited %.0f s for the others)", agent.name, time.time() - t0)
    n0 = agent.n_yield
    t1 = time.time()
    await agent.fly_path(e_lat, e_lon, alt, bearing_deg(s_lat, s_lon, e_lat, e_lon), 1.0, 90.0)
    log.info("[%s] CROSS TEST: done in %.0f s, gave way %d time(s)", agent.name, time.time() - t1,
             agent.n_yield - n0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--follower", required=True, metavar="PORT|ADDR",
                   help="this follower's MAVSDK UDP port (PX4 instance N: 14540+N) or address")
    p.add_argument("--id", type=int, default=0, help="follower index 0, 1, ... (altitude layer, ports)")
    p.add_argument("--grpc-base", type=int, default=50061, help="mavsdk_server gRPC port = this + id")
    p.add_argument("--leader", default=f"127.0.0.1:{LEADER_PORT}", help="leader mission port host:port")
    p.add_argument("--listen-port", type=int, help=f"UDP port for leader messages (default {FOLLOWER_PORT_BASE}+id)")
    p.add_argument("--takeoff", action="store_true", help="arm + take off to this follower's altitude layer")
    g = p.add_argument_group("Own safety checks (a failed check = refuse the target)")
    g.add_argument("--base-alt", type=float, default=15.0, help="follower 0 cruise altitude, m relative")
    g.add_argument("--alt-sep", type=float, default=5.0, help="extra altitude per follower index, m")
    g.add_argument("--min-sep", type=float, default=5.0, help="min vertical separation from leader, m")
    g.add_argument("--max-alt", type=float, default=60.0)
    g.add_argument("--fence-radius", type=float, default=150.0, help="geofence radius, m")
    g.add_argument("--fence-center", metavar="LAT,LON", help="fence centre (default: this follower's home)")
    g.add_argument("--max-range", type=float, default=200.0, help="max follower->target distance, m")
    g.add_argument("--min-conf", type=float, default=0.5)
    g = p.add_argument_group("Flight + inspection")
    g.add_argument("--arrive-m", type=float, default=2.5, help="arrival radius, m")
    g.add_argument("--hold-s", type=float, default=5.0, help="hover time over target (--inspect hover)")
    g.add_argument("--timeout-s", type=float, default=90.0, help="give up reaching a target after this long")
    g.add_argument("--speed", type=float, default=0.0, help="max speed m/s (0 = leave PX4 default)")
    g.add_argument("--retarget-m", type=float, default=0.5, help="re-aim if the target estimate moves more, m")
    g.add_argument("--inspect", choices=["orbit", "hover", "none"], default="orbit",
                   help="at the target: descend and circle it (default), descend and hover --hold-s, or nothing")
    g.add_argument("--inspect-alt", type=float, default=8.0,
                   help="inspection height of follower 0, m (follower i: + i * --alt-sep)")
    g.add_argument("--orbit-radius", type=float, default=6.0, help="circle radius around the target, m")
    g.add_argument("--orbit-points", type=int, default=8, help="waypoints on the circle")
    g.add_argument("--orbit-speed", type=float, default=2.0, help="speed during inspection, m/s")
    g.add_argument("--camera", metavar="SPEC",
                   help="inspection camera, e.g. tcp:5602 (gz_camera_bridge of this follower); none = no photos")
    g.add_argument("--photo-dir", default="sim/logs/inspections", help="where inspection photos are saved")
    g.add_argument("--show", action="store_true", help="live window of this follower's camera (needs --camera)")
    g.add_argument("--target-model", default="", metavar="PT",
                   help="check inspection photos with this YOLO model (vehicles, class 0) instead of red")
    g.add_argument("--target-conf", type=float, default=0.35, help="min YOLO confidence in inspection photos")
    g.add_argument("--target-max-off", type=float, default=0.3,
                   help="YOLO photos: the vehicle box must be within this fraction of half the image width "
                        "of where the target should appear (other vehicles in view do not count)")
    g.add_argument("--photo-settle-s", type=float, default=0.7,
                   help="wait this long at each circle point before the photo, s")
    g = p.add_argument_group("Collision avoidance")
    g.add_argument("--obstacles", metavar="JSON", help="obstacle map (sim/worlds/<world>_obstacles.json)")
    g.add_argument("--h-margin", type=float, default=3.0, help="keep this far from obstacles sideways, m")
    g.add_argument("--v-margin", type=float, default=3.0, help="fly over obstacles only with this much room, m")
    g.add_argument("--sep-h", type=float, default=2.5, help="drone-drone protected radius (horizontal), m")
    g.add_argument("--sep-v", type=float, default=2.0, help="drone-drone protected height (vertical), m")
    g.add_argument("--lookahead", type=float, default=4.0, help="predict drone-drone conflicts this far ahead, s")
    g.add_argument("--yield-max-s", type=float, default=8.0, help="give way at most this long, then re-plan, s")
    g.add_argument("--cross-test", default="", metavar="E,N;E,N",
                   help="after takeoff fly START -> (wait for the others) -> END, metres in the map frame")
    g.add_argument("--no-avoid", action="store_true", help="disable drone-drone avoidance (tests)")
    g = p.add_argument_group("Link")
    g.add_argument("--hb-interval", type=float, default=0.25, help="heartbeat interval, s")
    g.add_argument("--link-timeout", type=float, default=20.0,
                   help="no leader message for this long (after first contact) -> return home and land, s")
    g.add_argument("--wait-leader-s", type=float, default=600.0,
                   help="no leader at all for this long after start -> land, s")
    g.add_argument("--linger-s", type=float, default=5.0, help="keep reporting 'landed' this long before exiting")
    g.add_argument("--radio-fail-at", type=float, default=0.0,
                   help="TEST: cut this follower's radio this many s after first contact (0 = off)")
    g.add_argument("--radio-fail-on-assign", type=int, default=0, metavar="N",
                   help="TEST: cut the radio right after accepting the N-th target (0 = off)")
    g = p.add_argument_group("Battery + failure tests")
    g.add_argument("--battery-return-pct", type=float, default=30.0,
                   help="below this: abort the target, return home and land")
    g.add_argument("--battery-accept-pct", type=float, default=40.0, help="below this: refuse new targets")
    g.add_argument("--packet-loss", type=float, default=0.0, metavar="P",
                   help="TEST: drop this fraction (0-1) of mission datagrams each way")
    g.add_argument("--die-on-assign", type=int, default=0, metavar="N",
                   help="TEST: total drone failure (motors off, program ends) after accepting the N-th target")
    g.add_argument("--die-delay-s", type=float, default=8.0, help="... this many s after accepting it")
    g.add_argument("--battery-fail-on-assign", type=int, default=0, metavar="N",
                   help="TEST: simulated battery starts draining after accepting the N-th target")
    g.add_argument("--battery-drain-s", type=float, default=200.0,
                   help="TEST: SIM_BAT_DRAIN, s for 100%% -> 0%% (200 s = 0.5%%/s)")
    g.add_argument("--battery-floor-pct", type=float, default=20.0,
                   help="TEST: SIM_BAT_MIN_PCT (kept above PX4's own 15%% low-battery level)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.listen_port is None:
        args.listen_port = FOLLOWER_PORT_BASE + args.id
    args.fence_center = tuple(float(x) for x in args.fence_center.split(",")) if args.fence_center else None
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    code = 0
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
    except SystemExit as e:
        if e.code not in (None, 0):
            print(e.code if isinstance(e.code, str) else f"exit {e.code}", file=sys.stderr, flush=True)
            code = 1
    except BaseException:
        logging.getLogger().exception("fatal error")
        code = 1
    # Exit for real: MAVSDK's background helper would otherwise keep a crashed process
    # alive, holding its UDP ports and blocking the next run.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
