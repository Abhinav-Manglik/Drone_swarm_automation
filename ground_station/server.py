"""Tiny HTTP server for the ground-station page (asyncio, standard library only).

Runs inside the leader's event loop (live) or in ``ground_station.replay`` (recorded mission).
Only GET, only on 127.0.0.1 by default, only these paths:

    /                  the page (ground_station/static/index.html)
    /api/mode          {"mode": "live" | "replay"}
    /api/state         live: current state (JSON)          [live mode]
    /api/track         replay: the whole recorded mission  [replay mode]
    /photos/<name>     inspection photos / contact sheets: target<ID>_F<i>_<k|sheet>.jpg
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Callable, Optional, Tuple

log = logging.getLogger("ground_station")
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "static", "index.html")
PHOTO_RE = re.compile(r"^target\d{1,4}_F\d{1,2}_(\d{1,2}|sheet)\.jpg$")
REASONS = {200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed"}


class GroundStationServer:
    def __init__(self, state_fn: Optional[Callable[[], dict]] = None, track: Optional[dict] = None,
                 photo_dir: Optional[str] = None, host: str = "127.0.0.1", port: int = 8080):
        self.state_fn, self.track, self.photo_dir = state_fn, track, photo_dir
        self.host, self.port = host, port
        self.server: Optional[asyncio.base_events.Server] = None
        self._track_json: Optional[bytes] = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._client, self.host, self.port)
        self.port = self.server.sockets[0].getsockname()[1]   # port 0 -> the one chosen
        log.info("GROUND STATION: open %s in a browser", self.url)

    async def close(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()

    # ---- request handling -------------------------------------------------------------------
    def route(self, method: str, path: str) -> Tuple[int, str, bytes]:
        """(status, content type, body) for one request (pure: unit-tested)."""
        if method != "GET":
            return 405, "text/plain", b"GET only"
        path = path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            with open(PAGE, "rb") as f:
                return 200, "text/html; charset=utf-8", f.read()
        if path == "/api/mode":
            return 200, "application/json", json.dumps({"mode": "live" if self.state_fn else "replay"}).encode()
        if path == "/api/state" and self.state_fn is not None:
            return 200, "application/json", json.dumps(self.state_fn(), separators=(",", ":")).encode()
        if path == "/api/track" and self.track is not None:
            if self._track_json is None:
                self._track_json = json.dumps(self.track, separators=(",", ":")).encode()
            return 200, "application/json", self._track_json
        if path.startswith("/photos/") and self.photo_dir:
            name = path[len("/photos/"):]
            if PHOTO_RE.match(name):
                p = os.path.join(self.photo_dir, name)
                if os.path.isfile(p):
                    with open(p, "rb") as f:
                        return 200, "image/jpeg", f.read()
        return 404, "text/plain", b"not found"

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5.0)
            parts = head.split(b"\r\n", 1)[0].decode("latin-1").split()
            if len(parts) != 3:
                status, ctype, body = 400, "text/plain", b"bad request"
            else:
                status, ctype, body = self.route(parts[0], parts[1])
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
                ConnectionError):
            writer.close()
            return
        except Exception as exc:  # noqa: BLE001 - never let the page break the leader
            log.debug("ground station request failed: %r", exc)
            status, ctype, body = 500, "text/plain", b"error"
        hdr = (f"HTTP/1.1 {status} {REASONS.get(status, 'Error')}\r\nContent-Type: {ctype}\r\n"
               f"Content-Length: {len(body)}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")
        try:
            writer.write(hdr.encode() + body)
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()
