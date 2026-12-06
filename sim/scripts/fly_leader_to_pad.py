#!/usr/bin/env python3
"""Fly the leader to a viewing position near a ground pad and leave it hovering.

Used for the georeferencing accuracy test (docs/TARGET_PLACEMENT.md).

IMPORTANT: this script and leader_vision_nav both bind the leader's MAVSDK UDP port
(14540), so they cannot run at the same time. This script arms, takes off, flies to the
viewing point, faces the pad, prints the position, and EXITS. PX4 keeps the drone
hovering (Hold). Then start the leader WITHOUT --takeoff.

Viewing geometry
----------------
--camera forward (x500_mono_cam, default): the drone stands off from the pad so the pad
    appears --depression-deg below the horizon (must be well inside the vertical FOV,
    ~ +-41 deg for the default camera). standoff = altitude / tan(depression).
--camera nadir: the drone flies directly above the pad.

Example:
    python sim/scripts/fly_leader_to_pad.py --altitude 20
    python -m leader.leader_vision_nav --source gz --detector color \
        --truth-lat 47.39806099 --truth-lon 8.54656232
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common.geo import bearing_deg, destination_point, haversine_m  # noqa: E402

# target_red from sim/worlds/targets.json
PAD_LAT, PAD_LON = 47.39806099, 8.54656232


def viewing_point(pad_lat, pad_lon, altitude_m, camera, depression_deg, from_bearing_deg):
    """Return (lat, lon, yaw_deg, standoff_m): where to hover and which way to face."""
    if camera == "nadir":
        return pad_lat, pad_lon, from_bearing_deg % 360.0, 0.0
    if not 5.0 <= depression_deg <= 80.0:
        raise ValueError("--depression-deg must be within 5..80")
    standoff = altitude_m / math.tan(math.radians(depression_deg))
    lat, lon = destination_point(pad_lat, pad_lon, from_bearing_deg, standoff)
    return lat, lon, bearing_deg(lat, lon, pad_lat, pad_lon) % 360.0, standoff


async def main(args) -> None:
    from mavsdk import System

    lat, lon, yaw, standoff = viewing_point(args.pad_lat, args.pad_lon, args.altitude,
                                            args.camera, args.depression_deg, args.from_bearing)
    print(f"Plan: hover at ({lat:.7f}, {lon:.7f}) {args.altitude:.0f} m, yaw {yaw:.0f} deg, "
          f"standoff {standoff:.1f} m from pad")
    if args.dry_run:
        return

    drone = System(port=args.grpc_port)
    await drone.connect(system_address=args.mavsdk)
    async for s in drone.core.connection_state():
        if s.is_connected:
            break
    async for h in drone.telemetry.health():
        if h.is_global_position_ok and h.is_home_position_ok:
            break
    async for hm in drone.telemetry.home():
        home_abs = hm.absolute_altitude_m
        break

    await drone.action.set_takeoff_altitude(args.altitude)
    await drone.action.arm()
    await drone.action.takeoff()
    print("Armed; taking off...")

    async def wait_until(cond, timeout_s, what):
        """Watch position until cond(p) is true; print progress; fail loudly on timeout."""
        loop = asyncio.get_running_loop()
        t0 = last = loop.time()
        async for p in drone.telemetry.position():
            now = loop.time()
            if cond(p):
                return p
            if now - last >= 3.0:
                last = now
                d = haversine_m(p.latitude_deg, p.longitude_deg, lat, lon)
                print(f"  {what}: alt={p.relative_altitude_m:.1f} m, {d:.1f} m from viewing point")
            if now - t0 > timeout_s:
                raise SystemExit(f"FAILED: {what} not done after {timeout_s:.0f}s (drone still hovering; "
                                 "check sim/logs/px4_instance_0.log)")

    await wait_until(lambda p: p.relative_altitude_m >= args.altitude * 0.9, 60, "takeoff")
    print("Takeoff complete; flying to viewing point...")

    await drone.action.goto_location(lat, lon, home_abs + args.altitude, yaw)
    await wait_until(lambda p: haversine_m(p.latitude_deg, p.longitude_deg, lat, lon) <= 1.5
                     and abs(p.relative_altitude_m - args.altitude) <= 1.5, 120, "goto")
    # Let the yaw settle so the first frames are not blurred / mis-synced.
    await asyncio.sleep(args.settle_s)
    print("In position and hovering. Now run leader_vision_nav WITHOUT --takeoff.")
    print(f"Ground truth: --truth-lat {args.pad_lat} --truth-lon {args.pad_lon}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mavsdk", default="udpin://0.0.0.0:14540")
    ap.add_argument("--grpc-port", type=int, default=50051)
    ap.add_argument("--pad-lat", type=float, default=PAD_LAT)
    ap.add_argument("--pad-lon", type=float, default=PAD_LON)
    ap.add_argument("--altitude", type=float, default=20.0, help="m relative to home")
    ap.add_argument("--camera", choices=["forward", "nadir"], default="nadir",
                    help="nadir = x500_mono_cam_down (launcher default); forward = x500_mono_cam")
    ap.add_argument("--depression-deg", type=float, default=25.0,
                    help="forward camera: angle of the pad below the horizon")
    ap.add_argument("--from-bearing", type=float, default=180.0,
                    help="direction from the pad to the drone, deg from North (180 = drone south of pad)")
    ap.add_argument("--settle-s", type=float, default=4.0)
    ap.add_argument("--dry-run", action="store_true", help="print the plan only; no MAVSDK connection")
    asyncio.run(main(ap.parse_args()))
