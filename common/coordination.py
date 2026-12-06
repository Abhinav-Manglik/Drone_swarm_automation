"""Target registry + allocation decisions for the follower team.

No drone I/O here (unit-tested in tests/test_offline.py). Since item 5 the leader runs the
``Coordinator`` as mission commander: it sees every follower through a ``Member`` record
(filled from the follower's heartbeats) and decides who inspects which target.

Members only need these attributes (``Member`` below has them all):
    index, name, lat, lon, home_lat, home_lon, busy, dist_m, n_inspected, t_takeoff, t_landed
and optionally ``lost`` (no heartbeat any more) and ``state`` (follower's own state: only
"idle" members get new targets).

Task life cycle: waiting -> assigned -> done, or failed / rejected / duplicate.
A task goes back to *waiting* (and another follower is chosen) when its follower:
    * refuses it (its own safety check failed)      -> never offered to that follower again
    * does not acknowledge the assignment in time   -> treated like a refusal
    * goes silent (lost radio link)                 -> ``on_member_lost``
    * reports that it could not reach it            -> retried up to ``max_attempts``
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from common.geo import haversine_m
from common.protocol import StatusPacket, TargetPacket
from common.safety import SafetyConfig, check_target

log = logging.getLogger("mission")

WAITING, ASSIGNED, DONE, FAILED, DUPLICATE, REJECTED = (
    "waiting", "assigned", "done", "failed", "duplicate", "rejected")
# Reasons that no other follower can fix: the target itself is unacceptable.
GLOBAL_REJECTS = ("outside geofence", "low confidence")
NAN = float("nan")


@dataclass
class TargetTask:
    """Life cycle of one target: waiting -> assigned -> done (or failed / rejected / duplicate)."""

    target_id: int
    pkt: TargetPacket                 # newest packet (estimate keeps improving)
    t_found: float
    state: str = WAITING
    follower: Optional[int] = None
    t_assigned: float = NAN
    t_arrived: float = NAN
    attempts: int = 0
    final_offset_m: float = NAN       # follower position over target vs. latest estimate
    inspect_s: float = NAN            # time spent on the inspection pattern
    note: str = ""
    refused_by: Set[int] = field(default_factory=set)   # followers that refused / never acked
    reassigned: int = 0               # times taken away from a follower (lost / no ack / refused)
    photos: int = 0                   # inspection photos taken
    seen: int = 0                     # ... of which show the target


@dataclass
class Member:
    """The leader's view of one follower, updated from its heartbeats."""

    index: int
    addr: Tuple[str, int] = ("127.0.0.1", 0)
    lat: float = NAN
    lon: float = NAN
    rel_alt: float = NAN
    home_lat: float = NAN
    home_lon: float = NAN
    state: str = "unknown"            # follower-reported: takeoff | idle | busy | returning | landed
    target_id: int = -1               # follower-reported current target
    busy: bool = False                # leader-side: has an assigned target
    lost: bool = False                # no heartbeat for the timeout
    dist_m: float = 0.0
    n_inspected: int = 0
    t_takeoff: float = NAN
    t_landed: float = NAN
    last_heard: float = NAN
    n_lost: int = 0                   # how often contact was lost
    vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # east, north, up m/s
    n_yield: int = 0                  # times it gave way to another drone
    n_detour: int = 0                 # routes planned around obstacles / drones
    battery: float = NAN              # battery remaining % (follower-reported)
    battery_min: float = NAN          # lowest battery % reported while not landed

    @property
    def name(self) -> str:
        return f"F{self.index}"


class Coordinator:
    """Shared view of all targets; decides which idle follower takes which target.

    One registry for the whole team, so a target is never inspected twice, and an
    optimal assignment (``follower.allocation.assign``) instead of nearest-first.
    """

    def __init__(self, cfg: SafetyConfig, fence: Optional[Tuple[float, float]] = None, max_attempts: int = 2,
                 cost_fn=None):
        self.cfg, self.fence, self.max_attempts = cfg, fence, max_attempts
        # cost_fn(agent, task, cruise_alt) -> metres of flight (e.g. around obstacles); default straight line
        self.cost_fn = cost_fn
        self.tasks: Dict[int, TargetTask] = {}
        self._said: set = set()
        self.t_first: Optional[float] = None
        self.all_done_logged = False
        # Failures and how the team recovered: (time, text), shown in the summary (item 7).
        self.events: List[Tuple[float, str]] = []
        # Leader status: is the search over, how many targets exist?
        self.search_done = False
        self.n_expected = 0
        self.leader_state = "unknown"

    def _say_once(self, key, msg, *a) -> None:
        if key not in self._said:
            self._said.add(key)
            log.info(msg, *a)

    # ---- packets ---------------------------------------------------------------
    def on_packet(self, pkt: TargetPacket, now: float) -> TargetTask:
        task = self.tasks.get(pkt.target_id)
        if task is None:
            task = TargetTask(pkt.target_id, pkt, t_found=now)
            self.tasks[pkt.target_id] = task
            self.t_first = now if self.t_first is None else self.t_first
            dup = next((t for t in self.tasks.values() if t is not task
                        and t.state not in (REJECTED, FAILED, DUPLICATE)
                        and haversine_m(pkt.lat, pkt.lon, t.pkt.lat, t.pkt.lon) < self.cfg.dedupe_m), None)
            if dup is not None:
                task.state, task.note = DUPLICATE, f"same place as #{dup.target_id}"
                log.info("target #%d ignored: duplicate of target #%d", pkt.target_id, dup.target_id)
            else:
                log.info("new target #%d %s at (%.7f, %.7f) conf %.2f", pkt.target_id, pkt.label,
                         pkt.lat, pkt.lon, pkt.confidence)
                self.all_done_logged = False
        elif task.state in (WAITING, ASSIGNED):
            task.pkt = pkt
        return task

    def on_status(self, st: StatusPacket) -> None:
        if st.search_done and not self.search_done:
            log.info("leader: search finished, %d target(s) found (leader is %s)", st.n_targets, st.leader_state)
        self.search_done = self.search_done or st.search_done
        self.n_expected = max(self.n_expected, st.n_targets)
        self.leader_state = st.leader_state

    def mission_complete(self, agents: Sequence = ()) -> bool:
        """Search over, every target the leader reported is known here, none open, nobody flying to one."""
        if not self.search_done or len(self.tasks) < self.n_expected:
            return False
        if any(t.state in (WAITING, ASSIGNED) for t in self.tasks.values()):
            return False
        return not any(a.busy for a in agents)

    # ---- assignment -------------------------------------------------------------
    @staticmethod
    def _available(a) -> bool:
        return (not a.busy and a.lat == a.lat and not getattr(a, "lost", False)  # lat == lat -> not NaN
                and getattr(a, "state", "idle") == "idle")

    def plan(self, agents: Sequence, now: float) -> List[Tuple[object, TargetTask, float]]:
        """Assign waiting targets to idle followers; returns (agent, task, cruise_alt) to start."""
        from follower.allocation import assign

        # A target every reachable follower has refused cannot be done by this team.
        alive = [a for a in agents if not getattr(a, "lost", False)]
        for t in self.tasks.values():
            if t.state == WAITING and alive and all(a.index in t.refused_by for a in alive):
                t.state, t.note = FAILED, "refused by every follower"
                log.warning("target #%d: refused by every follower; giving up", t.target_id)

        waiting = [t for t in self.tasks.values()
                   if t.state == WAITING and now - t.pkt.ts <= self.cfg.max_age_s]
        idle = [a for a in agents if self._available(a)]
        if not waiting or not idle:
            return []
        cost = [[math.inf] * len(waiting) for _ in idle]
        alts: Dict[Tuple[int, int], float] = {}
        for i, a in enumerate(idle):
            f_lat, f_lon = self.fence if self.fence else (a.home_lat, a.home_lon)
            for j, t in enumerate(waiting):
                if a.index in t.refused_by:
                    continue
                ok, reason, alt = check_target(t.pkt, a.lat, a.lon, f_lat, f_lon, a.index, self.cfg, [], now=now)
                if ok:
                    c = self.cost_fn(a, t, alt) if self.cost_fn else haversine_m(a.lat, a.lon, t.pkt.lat, t.pkt.lon)
                    if math.isfinite(c):
                        cost[i][j] = c
                        alts[(i, j)] = alt
                        continue
                    reason = "no obstacle-free route"
                short = reason.split(" (")[0]
                self._say_once((a.index, t.target_id, short), "[%s] cannot take target #%d: %s",
                               a.name, t.target_id, reason)
                if short.startswith(GLOBAL_REJECTS):
                    t.state, t.note = REJECTED, reason
        starts = []
        for i, j in assign(cost):
            a, t = idle[i], waiting[j]
            if t.state != WAITING:
                continue
            t.state, t.follower, t.t_assigned = ASSIGNED, a.index, now
            t.attempts += 1
            if t.reassigned:
                self.events.append((now, f"target #{t.target_id} re-assigned to {a.name}"))
            a.busy = True  # reserve now, before the flight starts
            starts.append((a, t, alts[(i, j)]))
        if len(starts) > 1 or (starts and len(waiting) > 1):
            log.info("assignment: " + ", ".join(
                f"{a.name}->#{t.target_id} ({haversine_m(a.lat, a.lon, t.pkt.lat, t.pkt.lon):.0f} m)"
                for a, t, _ in starts))
        return starts

    # ---- taking a target back ------------------------------------------------------
    def unassign(self, task: TargetTask, agent, why: str, block: bool = False, now: float = NAN) -> None:
        """Put an assigned target back in the queue (another follower will be chosen).

        ``block``: never offer it to this follower again (it refused / did not answer).
        Does not count as a failed attempt.
        """
        if task.state != ASSIGNED or task.follower != agent.index:
            return
        task.state, task.follower = WAITING, None
        task.attempts = max(0, task.attempts - 1)
        task.reassigned += 1
        task.note = f"re-assigned: {agent.name} {why}"
        task.t_assigned = NAN
        if block:
            task.refused_by.add(agent.index)
        agent.busy = False
        if now == now:
            self.events.append((now, f"target #{task.target_id} taken back from {agent.name} ({why})"))
        log.warning("target #%d taken back from %s (%s): back in the queue for another follower",
                    task.target_id, agent.name, why)

    def on_member_lost(self, agent, now: float) -> List[TargetTask]:
        """A follower went silent: whatever it was doing goes back to the queue."""
        agent.lost, agent.busy = True, False
        agent.n_lost = getattr(agent, "n_lost", 0) + 1
        self.events.append((now, f"{agent.name} LOST (no heartbeat)"))
        taken = [t for t in self.tasks.values() if t.state == ASSIGNED and t.follower == agent.index]
        for t in taken:
            self.unassign(t, agent, "lost contact", now=now)
        return taken

    # ---- results ------------------------------------------------------------------
    def on_result(self, task: TargetTask, agent, ok: bool, now: float,
                  offset_m: float = NAN, agents: Sequence = (),
                  arrived: float = NAN, inspect_s: float = NAN, reason: str = "",
                  photos: int = 0, seen: int = 0) -> None:
        agent.busy = False
        if ok:
            task.state, task.final_offset_m = DONE, offset_m
            task.photos, task.seen = photos, seen
            task.t_arrived = arrived if arrived == arrived else now
            task.inspect_s = inspect_s
            agent.n_inspected += 1
            log.info("target #%d inspected by %s: found->assigned %.1f s, flight %.1f s, "
                     "inspection %.1f s, offset over target %.2f m", task.target_id, agent.name,
                     task.t_assigned - task.t_found, task.t_arrived - task.t_assigned,
                     inspect_s if inspect_s == inspect_s else 0.0, offset_m)
            if photos:
                log.info("target #%d photos: seen in %d/%d", task.target_id, seen, photos)
            if task.reassigned:
                self.events.append((now, f"target #{task.target_id} RECOVERED: inspected by {agent.name}"))
        elif reason.startswith("refused") or reason.startswith("aborted"):
            # refused (its own safety check) or aborted (e.g. low battery): another follower takes
            # it; not counted as a failed attempt
            self.unassign(task, agent, reason, block=True, now=now)
        else:
            retry = task.attempts < self.max_attempts
            task.state, task.follower = (WAITING if retry else FAILED), None
            if reason:
                task.note = reason
            log.warning("target #%d not reached by %s%s; %s", task.target_id, agent.name,
                        f" ({reason})" if reason else "", "will retry" if retry else "giving up")
        log.info(self.progress(agents))
        open_tasks = [t for t in self.tasks.values() if t.state in (WAITING, ASSIGNED)]
        done = [t for t in self.tasks.values() if t.state == DONE]
        if done and not open_tasks and not self.all_done_logged:
            self.all_done_logged = True
            log.info("ALL KNOWN TARGETS INSPECTED: %d target(s), %.1f s from first detection",
                     len(done), now - (self.t_first or now))

    def progress(self, agents: Sequence = ()) -> str:
        real = [t for t in self.tasks.values() if t.state != DUPLICATE]
        count = lambda st: sum(t.state == st for t in real)
        msg = (f"progress: {count(DONE)}/{len(real)} inspected, {count(ASSIGNED)} in flight, "
               f"{count(WAITING)} waiting")
        if count(FAILED) or count(REJECTED):
            msg += f", {count(FAILED)} failed, {count(REJECTED)} rejected"
        if agents:
            msg += " | flown: " + ", ".join(
                f"{a.name} {a.dist_m:.0f} m" + (" (LOST)" if getattr(a, "lost", False) else "") for a in agents)
        return msg

    def summary(self, agents: Sequence, t_start: float, t_end: float, reason: str) -> dict:
        """Mission metrics as a dict (logged as a table and written as JSON)."""
        rnd = lambda x, k=1: None if x != x else round(x, k)  # NaN -> None (valid JSON)
        targets = []
        for t in sorted(self.tasks.values(), key=lambda t: t.target_id):
            targets.append({
                "target_id": t.target_id, "label": t.pkt.label, "state": t.state, "note": t.note,
                "lat": t.pkt.lat, "lon": t.pkt.lon, "follower": None if t.follower is None else f"F{t.follower}",
                "found_at_s": rnd(t.t_found - t_start), "wait_s": rnd(t.t_assigned - t.t_found),
                "flight_s": rnd(t.t_arrived - t.t_assigned), "inspect_s": rnd(t.inspect_s),
                "offset_m": rnd(t.final_offset_m, 2), "attempts": t.attempts, "reassigned": t.reassigned,
                "photos": t.photos, "seen": t.seen})
        followers = []
        for a in agents:
            lost = bool(getattr(a, "lost", False))
            heard = getattr(a, "last_heard", NAN)
            # Out of contact: we only know up to the last heartbeat (it lands by itself).
            t_last = a.t_landed if a.t_landed == a.t_landed else (heard if lost and heard == heard else t_end)
            followers.append({"name": a.name, "distance_m": round(a.dist_m, 1), "inspected": a.n_inspected,
                              "air_time_s": rnd(t_last - a.t_takeoff),
                              "landed": a.t_landed == a.t_landed, "lost": lost,
                              "lost_contact": int(getattr(a, "n_lost", 0)),
                              "gave_way": int(getattr(a, "n_yield", 0)),
                              "detours": int(getattr(a, "n_detour", 0)),
                              "min_battery_pct": rnd(getattr(a, "battery_min", NAN), 0),
                              "last_contact_s": rnd(heard - t_start) if lost and heard == heard else None})
        real = [t for t in self.tasks.values() if t.state != DUPLICATE]
        return {"result": reason, "mission_time_s": round(t_end - t_start, 1),
                "leader_reported_targets": self.n_expected, "search_done": self.search_done,
                "inspected": sum(t.state == DONE for t in real), "targets_total": len(real),
                "reassignments": sum(t.reassigned for t in real),
                "targets": targets, "followers": followers,
                "events": [{"t_s": round(t - t_start, 1), "event": e} for t, e in self.events]}


def log_summary(summ: dict, logger: logging.Logger = log) -> None:
    logger.info("=" * 78)
    logger.info("MISSION SUMMARY: %s, %.1f s, %d/%d targets inspected (leader reported %d), %d re-assignment(s)",
                summ["result"].upper(), summ["mission_time_s"], summ["inspected"], summ["targets_total"],
                summ["leader_reported_targets"], summ.get("reassignments", 0))
    logger.info("  target  follower  state      found@   wait  flight  inspect  offset   seen")
    f = lambda x, w, k=1: f"{x:>{w}.{k}f}" if isinstance(x, (int, float)) else f"{'-':>{w}}"
    for t in summ["targets"]:
        seen = f"{t['seen']}/{t['photos']}" if t.get("photos") else "-"
        logger.info("  #%-5d  %-8s  %-9s %s s %s s %s s %s s %s m  %5s%s", t["target_id"], t["follower"] or "-",
                    t["state"], f(t["found_at_s"], 6), f(t["wait_s"], 4), f(t["flight_s"], 5),
                    f(t["inspect_s"], 6), f(t["offset_m"], 5, 2), seen,
                    f"   ({t['note']})" if t.get("note") else "")
    for a in summ["followers"]:
        status = "landed" if a["landed"] else "NOT landed"
        if a.get("lost"):
            status = (f"NO CONTACT since {a['last_contact_s']:.0f} s (landing not confirmed; with only "
                      "a radio failure it returns and lands by itself, lost-link failsafe); figures up to that time"
                      if a.get("last_contact_s") is not None else "NO CONTACT")
        elif a.get("lost_contact"):
            status += f", lost contact {a['lost_contact']}x"
        avoid = ""
        if a.get("gave_way") or a.get("detours"):
            avoid = f", gave way {a.get('gave_way', 0)}x, {a.get('detours', 0)} detour(s)"
        bat = f", lowest battery {a['min_battery_pct']:.0f}%" if a.get("min_battery_pct") is not None else ""
        logger.info("  %s: flew %.0f m, air time %s s, inspected %d%s%s, %s", a["name"], a["distance_m"],
                    f(a["air_time_s"], 1).strip(), a["inspected"], avoid, bat, status)
    if summ.get("events"):
        logger.info("  FAILURES / RECOVERY:")
        for e in summ["events"]:
            logger.info("    %6.1f s  %s", e["t_s"], e["event"])
    if summ.get("radio"):
        r = summ["radio"]
        logger.info("  RADIO (leader): packet loss %.0f%%: sent %d (%d dropped), received %d (%d dropped)",
                    100 * r["packet_loss"], r["sent"], r["sent_dropped"], r["received"], r["received_dropped"])
    s = summ.get("safety")
    if s:
        if s.get("closest_drones"):
            c = s["closest_drones"]
            logger.info("  SAFETY: closest two drones came %.1f m (%s, %.1f m sideways, %.1f m vertical, at %.0f s)",
                        c["distance_m"], c["pair"], c["horizontal_m"], c["vertical_m"], c["at_s"])
        for name, c in (s.get("obstacle_clearance") or {}).items():
            logger.info("  SAFETY: %s closest to an obstacle: %.1f m (%s)", name, c["distance_m"], c["obstacle"])
        if s.get("collisions"):
            logger.warning("  SAFETY: %d possible collision(s): %s", len(s["collisions"]), s["collisions"])
    logger.info("=" * 78)
