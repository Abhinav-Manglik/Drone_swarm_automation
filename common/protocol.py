"""Leader -> Follower UDP packet format (JSON, one datagram per message).

Two message kinds share the port:
  * ``TargetPacket``  a georeferenced target (no "kind" field, for compatibility)
  * ``StatusPacket``  leader mission status, ``"kind": "status"``: is the search finished,
                      how many targets were found. Followers use it to know when the mission
                      is over (no more targets will come) -> return home and land.
Use ``decode(data)`` to get whichever one a datagram holds.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Union

PACKET_VERSION = 1
DEFAULT_TARGET_PORT = 14600


@dataclass
class TargetPacket:
    """A georeferenced detection broadcast by the leader."""

    target_id: int          # leader's tracker ID (stable per physical object)
    lat: float              # estimated target latitude  (deg)
    lon: float              # estimated target longitude (deg)
    confidence: float       # detector confidence 0..1
    label: str = "target"   # class name
    seq: int = 0            # monotonically increasing sequence number
    ts: float = field(default_factory=time.time)   # unix time at send
    leader_lat: Optional[float] = None
    leader_lon: Optional[float] = None
    leader_rel_alt_m: Optional[float] = None
    n_obs: int = 1          # observations averaged into this estimate
    version: int = PACKET_VERSION

    def to_bytes(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> "TargetPacket":
        """Parse + validate. Raises ValueError on any malformed packet."""
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"bad JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError("packet is not a JSON object")
        if obj.get("kind", "target") != "target":
            raise ValueError(f"not a target packet (kind={obj.get('kind')!r})")
        if obj.get("version") != PACKET_VERSION:
            raise ValueError(f"unsupported packet version {obj.get('version')!r}")
        try:
            pkt = cls(**{k: obj[k] for k in obj if k in cls.__dataclass_fields__})
        except TypeError as exc:
            raise ValueError(f"missing fields: {exc}") from exc
        for name in ("lat", "lon", "confidence"):
            val = getattr(pkt, name)
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite number")
        if not (-90.0 <= pkt.lat <= 90.0 and -180.0 <= pkt.lon <= 180.0):
            raise ValueError("lat/lon out of range")
        return pkt


@dataclass
class StatusPacket:
    """Leader mission status, broadcast with the targets every few seconds."""

    search_done: bool               # True once the survey is finished (no new targets coming)
    n_targets: int                  # targets the leader has found (followers wait for all of them)
    leader_state: str = "search"    # search | returning | landing | landed | hover
    seq: int = 0
    ts: float = field(default_factory=time.time)
    kind: str = "status"
    version: int = PACKET_VERSION

    def to_bytes(self) -> bytes:
        return json.dumps(asdict(self), separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> "StatusPacket":
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"bad JSON: {exc}") from exc
        if not isinstance(obj, dict) or obj.get("kind") != "status":
            raise ValueError("not a status packet")
        if obj.get("version") != PACKET_VERSION:
            raise ValueError(f"unsupported packet version {obj.get('version')!r}")
        try:
            pkt = cls(**{k: obj[k] for k in obj if k in cls.__dataclass_fields__})
        except TypeError as exc:
            raise ValueError(f"missing fields: {exc}") from exc
        if not isinstance(pkt.search_done, bool) or not isinstance(pkt.n_targets, int) or pkt.n_targets < 0:
            raise ValueError("bad status fields")
        return pkt


def decode(data: bytes) -> Union[TargetPacket, StatusPacket]:
    """Parse one datagram into a TargetPacket or StatusPacket (ValueError if malformed)."""
    try:
        kind = json.loads(data.decode("utf-8")).get("kind", "target")
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
        raise ValueError(f"bad JSON: {exc}") from exc
    return StatusPacket.from_bytes(data) if kind == "status" else TargetPacket.from_bytes(data)


# ==========================================================================
# Two-way mission messages (leader <-> each follower), item 5
# ==========================================================================
# Leader listens on LEADER_PORT; follower i listens on FOLLOWER_PORT_BASE + i.
# Every message is one JSON datagram: {"kind": ..., "version": 1, "ts": ..., <fields>}.
# UDP can lose datagrams, so important messages are repeated until confirmed:
#   assign -> until "ack";   result -> until "result_ack".
LEADER_PORT = 14610
FOLLOWER_PORT_BASE = 14620

_F, _I, _S, _B, _L = "float", "int", "str", "bool", "tracks"
MSG_FIELDS = {
    # leader -> follower
    "assign": {"follower": _I, "target_id": _I, "seq": _I, "lat": _F, "lon": _F, "label": _S,
               "leader_rel_alt_m": _F},                       # also sent again with a better position
    "cancel": {"follower": _I, "target_id": _I},
    "end": {"reason": _S},                                    # mission over: go home and land
    "leader": {"search_done": _B, "n_targets": _I, "leader_state": _S},   # leader heartbeat
    # every drone's position + velocity, relayed ~5x/s for collision avoidance:
    # drones = [[id, lat, lon, rel_alt_m, ve, vn, vu], ...]   (id -1 = leader)
    "traffic": {"drones": _L},
    # follower -> leader
    "heartbeat": {"follower": _I, "port": _I, "state": _S, "target_id": _I, "lat": _F, "lon": _F,
                  "rel_alt_m": _F, "home_lat": _F, "home_lon": _F, "dist_m": _F, "air_s": _F,
                  "ve": _F, "vn": _F, "vu": _F,                 # velocity m/s (east, north, up)
                  "n_yield": _I, "n_detour": _I,                # collision-avoidance counters
                  "battery": _F},                               # battery remaining % (NaN unknown)
    "ack": {"follower": _I, "target_id": _I, "seq": _I},
    "result": {"follower": _I, "rid": _I, "target_id": _I, "ok": _B, "reason": _S,
               "offset_m": _F, "flight_s": _F, "inspect_s": _F,
               "photos": _I, "seen": _I},                 # inspection photos taken / showing the target
    "result_ack": {"follower": _I, "rid": _I},
}
_GEO = {"lat": 90.0, "lon": 180.0, "home_lat": 90.0, "home_lon": 180.0}


def encode_msg(kind: str, **fields) -> bytes:
    """Build one mission message. Raises ValueError on an unknown kind or wrong fields."""
    spec = MSG_FIELDS.get(kind)
    if spec is None:
        raise ValueError(f"unknown message kind {kind!r}")
    if set(fields) != set(spec):
        raise ValueError(f"{kind}: fields {sorted(fields)} != {sorted(spec)}")
    obj = {"kind": kind, "version": PACKET_VERSION, "ts": time.time(), **fields}
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def parse_msg(data: bytes):
    """Parse + validate a mission message -> (kind, dict). Raises ValueError if malformed."""
    try:
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"bad JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("message is not a JSON object")
    kind = obj.get("kind")
    spec = MSG_FIELDS.get(kind)
    if spec is None:
        raise ValueError(f"unknown message kind {kind!r}")
    if obj.get("version") != PACKET_VERSION:
        raise ValueError(f"unsupported version {obj.get('version')!r}")
    for name, typ in spec.items():
        if name not in obj:
            raise ValueError(f"{kind}: missing field {name!r}")
        v = obj[name]
        num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
        ok = {"int": isinstance(v, int) and not isinstance(v, bool),
              "float": isinstance(v, (int, float)) and not isinstance(v, bool),
              "str": isinstance(v, str), "bool": isinstance(v, bool),
              "tracks": isinstance(v, list) and len(v) <= 64 and all(
                  isinstance(r, list) and len(r) == 7 and all(num(x) for x in r)
                  and abs(r[1]) <= 90 and abs(r[2]) <= 180 for r in v)}[typ]
        if not ok:
            raise ValueError(f"{kind}: field {name!r} must be {typ}")
        if name in _GEO and not (math.isfinite(v) and abs(v) <= _GEO[name]):
            raise ValueError(f"{kind}: {name} out of range")
    return kind, obj
