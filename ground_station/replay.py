#!/usr/bin/env python3
"""Replay a recorded mission in the browser (no simulator needed).

Every mission run with the ground station records ``sim/logs/mission_track.jsonl``.

    .venv/bin/python -m ground_station.replay                       # the last mission
    .venv/bin/python -m ground_station.replay path/to/track.jsonl --port 8081

then open http://127.0.0.1:8080/ (``--open`` opens it for you). The page has play / pause,
speed and a time slider. Copy a recording (and sim/logs/inspections/) somewhere to keep it:
the next mission overwrites them.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import subprocess
import sys

from ground_station.model import load_track
from ground_station.server import GroundStationServer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("track", nargs="?", default=os.path.join(REPO, "sim", "logs", "mission_track.jsonl"))
    p.add_argument("--photos", default=None, help="inspection photo folder (default: next to the track: inspections/)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        track = load_track(args.track)
    except (OSError, ValueError) as exc:
        sys.exit(f"Cannot replay {args.track}: {exc}")
    photos = args.photos or os.path.join(os.path.dirname(os.path.abspath(args.track)), "inspections")
    srv = GroundStationServer(track=track, photo_dir=photos, port=args.port)
    f = track["frames"]
    print(f"Replaying {args.track}: {len(f)} frames, {f[-1]['t'] - f[0]['t']:.0f} s of mission, "
          f"{len(track['events'])} failure/recovery events", flush=True)

    async def serve() -> None:
        try:
            await srv.start()
        except OSError as exc:
            sys.exit(f"Port {args.port} is busy ({exc}); try --port 8081")
        print(f"Open {srv.url}  (Ctrl-C to stop)", flush=True)
        if args.open and sys.platform == "darwin":
            subprocess.Popen(["open", srv.url])
        await asyncio.Event().wait()

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
