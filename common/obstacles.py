"""Obstacle map + path planner (pure geometry, no I/O except loading the JSON map).

The map (``sim/worlds/<world>_obstacles.json``, made by ``sim/worlds/make_town.py``) lists
buildings (boxes) and trees / poles (cylinders) in metres East/North of a GPS origin, each
with its height above the ground.

Planning happens in a horizontal plane at the flight altitude:
  * an obstacle BLOCKS an altitude if its top + ``v_margin`` is above that altitude
    (so drones fly over low things and around high ones);
  * every blocking obstacle is grown by ``h_margin`` (drone size + position error) into a
    convex polygon (boxes: grown rectangle; cylinders: circumscribed octagon);
  * a straight line is used when it is clear; otherwise the shortest path through the
    corners of the grown polygons (visibility graph + Dijkstra). That path is optimal among
    paths around polygons and keeps ``h_margin`` from every obstacle.

``clearance`` measures the true 3D distance from a drone to the nearest obstacle surface
(used for the mission's safety metrics).
"""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from common.geo import enu_to_gps, haversine_m

Pt = Tuple[float, float]           # (east, north) metres
EPS = 1e-6


@dataclass(frozen=True)
class Obstacle:
    name: str
    kind: str                      # box | tree | pole | drone (temporary)
    e: float
    n: float
    height: float
    shape: str = "box"             # box | cylinder
    size_e: float = 0.0
    size_n: float = 0.0
    yaw_deg: float = 0.0
    radius: float = 0.0

    def polygon(self, grow: float = 0.0) -> List[Pt]:
        """Footprint grown by ``grow`` metres, counter-clockwise."""
        if self.shape == "box":
            hx, hy = self.size_e / 2 + grow, self.size_n / 2 + grow
            c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
            return [(self.e + x * c - y * s, self.n + x * s + y * c)
                    for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
        r = (self.radius + grow) / math.cos(math.pi / 8)   # octagon circumscribing the circle
        return [(self.e + r * math.cos(math.pi / 8 + k * math.pi / 4),
                 self.n + r * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]

    def horizontal_distance(self, e: float, n: float) -> float:
        """Distance from (e, n) to the (un-grown) footprint; 0 inside."""
        if self.shape == "cylinder":
            return max(0.0, math.hypot(e - self.e, n - self.n) - self.radius)
        c, s = math.cos(math.radians(-self.yaw_deg)), math.sin(math.radians(-self.yaw_deg))
        x, y = (e - self.e) * c - (n - self.n) * s, (e - self.e) * s + (n - self.n) * c
        dx = max(0.0, abs(x) - self.size_e / 2)
        dy = max(0.0, abs(y) - self.size_n / 2)
        return math.hypot(dx, dy)


# ---- 2D geometry ----------------------------------------------------------------------------
def _cross(o: Pt, a: Pt, b: Pt) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def inside(p: Pt, poly: Sequence[Pt]) -> bool:
    """Strictly inside a convex counter-clockwise polygon."""
    return all(_cross(poly[i], poly[(i + 1) % len(poly)], p) > EPS for i in range(len(poly)))


def segment_hits(p: Pt, q: Pt, poly: Sequence[Pt]) -> bool:
    """True if segment p-q passes through the polygon's interior (touching the edge is fine).

    Convex polygon clipping (Cyrus-Beck): the part of p-q inside every edge's half-plane.
    """
    t0, t1 = 0.0, 1.0
    d = (q[0] - p[0], q[1] - p[1])
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        # inside <=> cross(a, b, x) > 0 ; cross is linear in t
        f0 = _cross(a, b, p)
        df = (b[0] - a[0]) * d[1] - (b[1] - a[1]) * d[0]
        if abs(df) < 1e-12:
            if f0 <= EPS:
                return False          # parallel and outside (or on) this edge
            continue
        t = -f0 / df
        if df > 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 >= t1 - 1e-9:
            return False
    # p-q overlaps the polygon over (t0, t1); ignore grazing contacts
    seg_len = math.hypot(*d)
    return (t1 - t0) * seg_len > 1e-3


def path_length(points: Sequence[Pt]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


# ---- the map ---------------------------------------------------------------------------------
class ObstacleMap:
    def __init__(self, origin_lat: float, origin_lon: float, obstacles: Sequence[Obstacle] = (),
                 h_margin: float = 3.0, v_margin: float = 3.0):
        self.lat0, self.lon0 = origin_lat, origin_lon
        self.obstacles = list(obstacles)
        self.h_margin, self.v_margin = h_margin, v_margin
        self.ground: List[dict] = []                  # roads, car parks, ponds (map page only)
        # local metres per degree (flat-earth approximation, fine over a few hundred metres)
        self._m_lat = haversine_m(origin_lat, origin_lon, origin_lat + 0.001, origin_lon) / 0.001
        self._m_lon = haversine_m(origin_lat, origin_lon, origin_lat, origin_lon + 0.001) / 0.001

    @classmethod
    def load(cls, path: str, **kw) -> "ObstacleMap":
        with open(path) as f:
            data = json.load(f)
        obs = []
        for o in data["obstacles"]:
            obs.append(Obstacle(name=o["name"], kind=o.get("kind", o["shape"]), e=float(o["e"]), n=float(o["n"]),
                                height=float(o["height"]), shape=o["shape"],
                                size_e=float(o.get("size_e", 0)), size_n=float(o.get("size_n", 0)),
                                yaw_deg=float(o.get("yaw_deg", 0)), radius=float(o.get("radius", 0))))
        om = cls(data["origin"]["lat"], data["origin"]["lon"], obs, **kw)
        om.ground = list(data.get("ground", []))     # flat features (roads...): drawn, never avoided
        return om

    # coordinates
    def to_local(self, lat: float, lon: float) -> Pt:
        return ((lon - self.lon0) * self._m_lon, (lat - self.lat0) * self._m_lat)

    def to_gps(self, e: float, n: float) -> Tuple[float, float]:
        return enu_to_gps(self.lat0, self.lon0, e, n)

    @property
    def max_height(self) -> float:
        return max((o.height for o in self.obstacles), default=0.0)

    # queries
    def blocking(self, alt: float, extra: Sequence[Obstacle] = ()) -> List[Tuple[Obstacle, List[Pt]]]:
        """Obstacles (with grown footprints) that a drone at ``alt`` must go around."""
        return [(o, o.polygon(self.h_margin)) for o in list(self.obstacles) + list(extra)
                if o.height + self.v_margin > alt]

    def point_clear(self, p: Pt, alt: float, extra: Sequence[Obstacle] = ()) -> Optional[str]:
        """None if a drone may be at p at this altitude, else the obstacle's name."""
        for o, poly in self.blocking(alt, extra):
            if inside(p, poly):
                return o.name
        return None

    def segment_clear(self, p: Pt, q: Pt, alt: float, extra: Sequence[Obstacle] = ()) -> Optional[str]:
        for o, poly in self.blocking(alt, extra):
            if segment_hits(p, q, poly):
                return o.name
        return None

    def plan(self, p: Pt, q: Pt, alt: float, extra: Sequence[Obstacle] = ()) -> Optional[List[Pt]]:
        """Shortest obstacle-free path p -> q at ``alt``: list of points after p, ending at q.

        Polygons containing p are ignored (the drone is already there, e.g. hovering above an
        obstacle it is about to leave); None if q itself is blocked or nothing connects.
        """
        blocks = [(o, poly) for o, poly in self.blocking(alt, extra) if not inside(p, poly)]
        if any(inside(q, poly) for _, poly in blocks):
            return None
        polys = [poly for _, poly in blocks]

        def clear(a: Pt, b: Pt) -> bool:
            return not any(segment_hits(a, b, poly) for poly in polys)

        if clear(p, q):
            return [q]
        # Graph nodes: polygon corners pushed 0.3 m further out (so paths never graze an edge).
        nodes: List[Pt] = [p, q]
        for o, poly in blocks:
            for v in o.polygon(self.h_margin + 0.3):
                if not any(inside(v, pp) for pp in polys):
                    nodes.append(v)
        n = len(nodes)
        dist = [math.inf] * n
        prev = [-1] * n
        dist[0] = 0.0
        heap = [(0.0, 0)]
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i]:
                continue
            if i == 1:
                break
            for j in range(1, n):
                if j == i:
                    continue
                w = math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1])
                if d + w < dist[j] and clear(nodes[i], nodes[j]):
                    dist[j], prev[j] = d + w, i
                    heapq.heappush(heap, (d + w, j))
        if dist[1] == math.inf:
            return None
        out, k = [], 1
        while k != 0:
            out.append(nodes[k])
            k = prev[k]
        return out[::-1]

    def clearance(self, e: float, n: float, alt: float) -> Tuple[float, str]:
        """True 3D distance (m) from a point to the nearest obstacle surface, and its name."""
        best, name = math.inf, ""
        for o in self.obstacles:
            dh = o.horizontal_distance(e, n)
            dv = max(0.0, alt - o.height)
            d = math.hypot(dh, dv)
            if d < best:
                best, name = d, o.name
        return best, name


def drone_obstacle(name: str, e: float, n: float, alt: float, radius: float) -> Obstacle:
    """Another drone as a temporary cylinder (for re-planning around it)."""
    return Obstacle(name=name, kind="drone", e=e, n=n, height=alt + 3.0, shape="cylinder", radius=radius)
