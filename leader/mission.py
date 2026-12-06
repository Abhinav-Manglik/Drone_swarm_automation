"""Leader as mission commander: two-way messaging with every follower (item 5).

``MissionControl`` holds no sockets and no clock: the leader feeds it messages
(``handle``), its target map (``sync_targets``) and the time (``tick``), and it sends
through the ``send(member, data)`` function it was given. That keeps it unit-testable.

What it does
------------
* Knows each follower from its 1 Hz ``heartbeat`` (position, state, current target).
* Assigns waiting targets to idle followers (optimal assignment, ``Coordinator.plan``)
  and sends ``assign``; repeats it every ``resend_s`` until the follower answers ``ack``.
  A better position estimate for an assigned target is sent as another ``assign``.
* Takes a target back and gives it to another follower when the follower
    - goes silent for ``hb_timeout_s`` (lost radio link),
    - does not acknowledge within ``ack_timeout_s`` (a heartbeat naming the target counts
      as an acknowledgement, so lost "ack" datagrams alone do not cause this),
    - refuses it (``result`` with reason "refused: ...", its own safety check failed).
* Records each ``result`` (and confirms it with ``result_ack``, so the follower stops
  repeating it).
* When the search is finished and every target is handled (or the mission time is up),
  sends ``end`` to everybody until every follower has landed or is lost, then builds the
  mission summary and sets ``done``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from common.coordination import ASSIGNED, Coordinator, Member, TargetTask, log_summary
from common.geo import haversine_m
from common.obstacles import ObstacleMap, path_length
from common.traffic import LEADER_ID, SeparationLog, name_of
from common.protocol import StatusPacket, TargetPacket, encode_msg
from common.safety import SafetyConfig

log = logging.getLogger("mission")
NAN = float("nan")


@dataclass
class Outgoing:
    """An assignment being delivered (resent until acknowledged)."""

    follower: int
    target_id: int
    seq: int
    lat: float
    lon: float
    t_first: float
    t_last: float
    acked: bool = False
    update: bool = False       # a better position for a target the follower already has


class MissionControl:
    def __init__(self, cfg: SafetyConfig, send: Callable[[Member, bytes], None],
                 hb_timeout_s: float = 5.0, ack_timeout_s: float = 4.0, resend_s: float = 1.0,
                 retarget_m: float = 0.5, mission_timeout_s: float = 900.0, end_timeout_s: float = 240.0,
                 fence: Optional[Tuple[float, float]] = None, obstacles: Optional[ObstacleMap] = None,
                 traffic_s: float = 0.2, link=None):
        self.cfg, self.send = cfg, send
        self.hb_timeout_s, self.ack_timeout_s, self.resend_s = hb_timeout_s, ack_timeout_s, resend_s
        self.retarget_m, self.mission_timeout_s, self.end_timeout_s = retarget_m, mission_timeout_s, end_timeout_s
        self.obstacles = obstacles
        self.link = link                              # common.lossy.LossyLink (packet-loss test) or None
        self.coord = Coordinator(cfg, fence, cost_fn=self._route_cost if obstacles else None)
        # Collision avoidance: relay every drone's position; measure separations + clearances.
        self.traffic_s, self.t_last_traffic = traffic_s, 0.0
        self.leader_state: Optional[Tuple[float, float, float, float, float, float]] = None
        self.frame: Optional[ObstacleMap] = obstacles
        self.seps = SeparationLog()
        self.clear: Dict[str, Tuple[float, str]] = {}      # drone -> (min clearance m, obstacle)
        self.collisions: List[str] = []
        self.members: Dict[int, Member] = {}
        self.out: Dict[int, Outgoing] = {}            # target_id -> assignment being delivered
        self.results_seen: Set[Tuple[int, int]] = set()
        self.seq = 0
        self.t_start: Optional[float] = None          # first follower heard
        self.t_last_beat = 0.0
        self.ending: Optional[str] = None             # "complete" | "timeout" once the end began
        self.t_end_sent = NAN
        self.done = False
        self.summary: Optional[dict] = None
        self.status = StatusPacket(search_done=False, n_targets=0, leader_state="search")

    # ---- collision avoidance support ------------------------------------------------------
    def _route_cost(self, m: Member, task: TargetTask, alt: float) -> float:
        """Flight distance around obstacles at the follower's cruise altitude (inf = no route)."""
        o = self.obstacles
        p, q = o.to_local(m.lat, m.lon), o.to_local(task.pkt.lat, task.pkt.lon)
        pts = o.plan(p, q, alt)
        return float("inf") if pts is None else path_length([p] + pts)

    def set_leader(self, lat: float, lon: float, rel_alt: float, vel=(0.0, 0.0, 0.0)) -> None:
        self.leader_state = (lat, lon, rel_alt, *vel)

    def _positions(self, now: float) -> Dict[int, Tuple[float, float, float, float, float, float, float]]:
        """id -> (lat, lon, alt, ve, vn, vu, t) of every drone with a fresh position."""
        out = {}
        if self.leader_state is not None and self.leader_state[0] == self.leader_state[0]:
            out[LEADER_ID] = (*self.leader_state, now)
        for m in self.team():
            if not m.lost and m.lat == m.lat and now - m.last_heard < 2.0:
                out[m.index] = (m.lat, m.lon, m.rel_alt, *m.vel, m.last_heard)
        return out

    def _safety(self, now: float) -> None:
        """Relay traffic to the followers; update the separation / clearance metrics."""
        pos = self._positions(now)
        if self.frame is None:
            anchor = next((m for m in self.team() if m.home_lat == m.home_lat), None)
            if anchor is None:
                return
            self.frame = ObstacleMap(anchor.home_lat, anchor.home_lon)
        if now - self.t_last_traffic >= self.traffic_s and len(pos) > 1:
            self.t_last_traffic = now
            data = encode_msg("traffic", drones=[[i, p[0], p[1], p[2], p[3], p[4], p[5]] for i, p in pos.items()])
            for m in self.team():
                if not m.lost:
                    self.send(m, data)
        airborne = {}
        for i, p in pos.items():
            if p[2] < 1.0:
                continue   # on the ground (homes are a few metres apart)
            e, n = self.frame.to_local(p[0], p[1])
            airborne[i] = (e, n, p[2])
            if self.obstacles is not None:
                d, name = self.obstacles.clearance(e, n, p[2])
                key = name_of(i)
                if key not in self.clear or d < self.clear[key][0]:
                    self.clear[key] = (d, name)
                if d < 0.5 and not any(c.startswith(key + " ") for c in self.collisions):
                    self.collisions.append(f"{key} within {d:.1f} m of {name} at {now - (self.t_start or now):.0f} s")
                    log.warning("SAFETY: %s only %.1f m from %s!", key, d, name)
        self.seps.update(airborne, now)

    def safety_summary(self) -> dict:
        out: dict = {"collisions": self.collisions}
        c = self.seps.closest()
        if c is not None:
            (a, b), (d3, dh, dv, t) = c
            out["closest_drones"] = {"pair": f"{name_of(a)}-{name_of(b)}", "distance_m": round(d3, 2),
                                     "horizontal_m": round(dh, 2), "vertical_m": round(dv, 2),
                                     "at_s": round(t - (self.t_start or t), 1)}
        if self.obstacles is not None:
            out["obstacle_clearance"] = {k: {"distance_m": round(v[0], 2), "obstacle": v[1]}
                                         for k, v in sorted(self.clear.items())}
        return out

    # ---- inputs -----------------------------------------------------------------------
    def team(self) -> List[Member]:
        return [self.members[k] for k in sorted(self.members)]

    def on_status(self, search_done: bool, n_targets: int, leader_state: str) -> None:
        self.status = StatusPacket(search_done=search_done, n_targets=n_targets, leader_state=leader_state)
        self.coord.on_status(self.status)

    def sync_targets(self, pkts: Iterable[TargetPacket], now: float) -> None:
        """Feed the leader's current target estimates (fresh packets)."""
        for pkt in pkts:
            task = self.coord.on_packet(pkt, now)
            o = self.out.get(task.target_id)
            if task.state == ASSIGNED and o is not None and \
                    haversine_m(o.lat, o.lon, pkt.lat, pkt.lon) > self.retarget_m:
                log.info("target #%d estimate moved %.2f m: sending the update to %s", task.target_id,
                         haversine_m(o.lat, o.lon, pkt.lat, pkt.lon), f"F{o.follower}")
                self._send_assign(self.members[o.follower], task, now, update=True)

    def handle(self, kind: str, msg: dict, now: float, addr: Optional[Tuple[str, int]] = None) -> None:
        """One parsed message from a follower."""
        idx = msg.get("follower")
        if not isinstance(idx, int):
            return
        m = self.members.get(idx)
        if kind == "heartbeat":
            if m is None:
                m = self.members[idx] = Member(index=idx)
                log.info("%s joined (state %s)", m.name, msg["state"])
                self.t_start = now if self.t_start is None else self.t_start
            if m.lost:
                log.warning("%s back in contact (state %s)", m.name, msg["state"])
                m.lost = False
            m.addr = ((addr[0] if addr else "127.0.0.1"), msg["port"])
            m.last_heard = now
            m.lat, m.lon, m.rel_alt = msg["lat"], msg["lon"], msg["rel_alt_m"]
            m.home_lat, m.home_lon = msg["home_lat"], msg["home_lon"]
            m.dist_m = max(m.dist_m, msg["dist_m"])
            m.vel = (msg["ve"], msg["vn"], msg["vu"])
            m.n_yield, m.n_detour = msg["n_yield"], msg["n_detour"]
            m.battery = msg["battery"]
            if msg["state"] != "landed" and m.battery == m.battery and not (m.battery >= m.battery_min):
                m.battery_min = m.battery   # PX4's simulated battery refills after landing: keep the low
            if msg["state"] != m.state and msg["state"] in ("returning", "landed"):
                log.info("%s is %s", m.name, msg["state"])
            m.state, m.target_id = msg["state"], msg["target_id"]
            if msg["air_s"] > 0 and m.t_takeoff != m.t_takeoff:
                m.t_takeoff = now - msg["air_s"]
            if m.state == "landed" and m.t_landed != m.t_landed:
                m.t_landed = now
            # Busy with a target this leader no longer gave it (e.g. after it was re-assigned)?
            if m.target_id >= 0:
                t = self.coord.tasks.get(m.target_id)
                if t is None or t.state != ASSIGNED or t.follower != idx:
                    self.send(m, encode_msg("cancel", follower=idx, target_id=m.target_id))
                else:
                    # Working on the target we assigned: that is an acknowledgement too (the
                    # "ack" datagram itself may have been lost; heartbeats come 4x a second).
                    o = self.out.get(m.target_id)
                    if o is not None and o.follower == idx and not o.acked and not o.update:
                        o.acked = True
                        log.info("%s acknowledged target #%d (%.1f s, via heartbeat: its ack was lost)",
                                 m.name, o.target_id, now - o.t_first)
            return
        if m is None:
            return
        m.last_heard = now
        if kind == "ack":
            o = self.out.get(msg["target_id"])
            if o is not None and o.follower == idx and o.seq == msg["seq"] and not o.acked:
                o.acked = True
                log.info("%s acknowledged target #%d (%.1f s)", m.name, o.target_id, now - o.t_first)
        elif kind == "result":
            self.send(m, encode_msg("result_ack", follower=idx, rid=msg["rid"]))
            key = (idx, msg["rid"])
            if key in self.results_seen:
                return  # a repeat: our result_ack was lost
            self.results_seen.add(key)
            t = self.coord.tasks.get(msg["target_id"])
            if t is None or t.state != ASSIGNED or t.follower != idx:
                log.info("%s result for target #%d ignored (no longer its task)", m.name, msg["target_id"])
                return
            self.out.pop(t.target_id, None)
            arrived = t.t_assigned + msg["flight_s"] if msg["ok"] else NAN
            if not msg["ok"]:
                log.warning("%s reports target #%d: %s", m.name, t.target_id, msg["reason"])
            self.coord.on_result(t, m, msg["ok"], now, msg["offset_m"], self.team(), arrived,
                                 msg["inspect_s"], msg["reason"], msg["photos"], msg["seen"])

    # ---- outputs ----------------------------------------------------------------------
    def _send_assign(self, m: Member, task: TargetTask, now: float, update: bool = False) -> None:
        self.seq += 1
        o = self.out.get(task.target_id)
        if o is None or not update:
            o = self.out[task.target_id] = Outgoing(m.index, task.target_id, self.seq, task.pkt.lat,
                                                    task.pkt.lon, now, now)
        else:
            o.seq, o.lat, o.lon, o.t_last, o.acked = self.seq, task.pkt.lat, task.pkt.lon, now, False
            o.t_first, o.update = now, True
        self._transmit(m, task, o)

    def _transmit(self, m: Member, task: TargetTask, o: Outgoing) -> None:
        alt = task.pkt.leader_rel_alt_m
        self.send(m, encode_msg("assign", follower=m.index, target_id=task.target_id, seq=o.seq,
                                lat=o.lat, lon=o.lon, label=task.pkt.label,
                                leader_rel_alt_m=float(alt) if alt is not None else -1.0))

    def tick(self, now: float) -> None:
        """Call a few times per second."""
        if self.done:
            return
        self._safety(now)
        beat = now - self.t_last_beat >= self.resend_s
        if beat:
            self.t_last_beat = now
            for m in self.team():
                self.send(m, encode_msg("leader", search_done=self.status.search_done,
                                        n_targets=self.status.n_targets, leader_state=self.status.leader_state))

        # Silent followers: their targets go back to the queue.
        for m in self.team():
            if not m.lost and m.state != "landed" and now - m.last_heard > self.hb_timeout_s:
                log.warning("%s LOST: no heartbeat for %.0f s", m.name, now - m.last_heard)
                for t in self.coord.on_member_lost(m, now):
                    self.out.pop(t.target_id, None)

        # Assignments not acknowledged: resend, then give up on that follower for this target.
        for tid, o in list(self.out.items()):
            task, m = self.coord.tasks.get(tid), self.members.get(o.follower)
            if task is None or m is None or task.state != ASSIGNED or task.follower != o.follower:
                self.out.pop(tid, None)
                continue
            if o.acked:
                continue
            if now - o.t_first > self.ack_timeout_s and o.update:
                # Only a position update went unconfirmed: the follower still has the target
                # (its heartbeats say so); it inspects around the older position. Stop resending.
                o.acked = True
                log.warning("%s did not confirm the position update for target #%d; keeping the assignment",
                            m.name, tid)
            elif now - o.t_first > self.ack_timeout_s:
                self.out.pop(tid, None)
                # Not barred from this target: under packet loss a healthy follower can miss an
                # assign; it may get it again (heartbeats already count as acks, so a follower
                # that is flying to it is never taken back here).
                self.coord.unassign(task, m, f"no ack in {self.ack_timeout_s:.0f} s", block=False, now=now)
                self.send(m, encode_msg("cancel", follower=m.index, target_id=tid))
            elif now - o.t_last >= self.resend_s:
                o.t_last = now
                self._transmit(m, task, o)

        if self.ending is None:
            for m, task, _alt in self.coord.plan(self.team(), now):
                log.info("assign target #%d -> %s (%.0f m away)", task.target_id, m.name,
                         haversine_m(m.lat, m.lon, task.pkt.lat, task.pkt.lon))
                self._send_assign(m, task, now)
            timed_out = (self.mission_timeout_s and self.t_start is not None
                         and now - self.t_start > self.mission_timeout_s)
            if self.coord.mission_complete(self.team()) and self.members:
                self.ending = "complete"
                log.info("MISSION COMPLETE: search finished and every target is handled (%s)",
                         self.coord.progress())
            elif timed_out:
                self.ending = "timeout"
                log.warning("MISSION TIMEOUT after %.0f s (%s)", self.mission_timeout_s, self.coord.progress())
            if self.ending:
                self.t_end_sent = now
                log.info("telling every follower to return home and land")

        if self.ending:
            if beat:
                for m in self.team():
                    if m.state != "landed":
                        self.send(m, encode_msg("end", reason=self.ending))
            settled = all(m.lost or m.state == "landed" for m in self.team())
            if settled or now - self.t_end_sent > self.end_timeout_s:
                if not settled:
                    log.warning("not every follower confirmed landing within %.0f s", self.end_timeout_s)
                self.summary = self.coord.summary(self.team(), self.t_start or now, now, self.ending)
                self.summary["safety"] = self.safety_summary()
                if self.link is not None and self.link.p > 0:
                    self.summary["radio"] = self.link.stats()
                self.done = True

    def log_summary(self) -> None:
        if self.summary:
            log_summary(self.summary)
