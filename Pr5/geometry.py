from dataclasses import dataclass
from math import hypot

EPS = 1e-7
PARALLEL = 1e-12


@dataclass
class Rect:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def __post_init__(self) -> None:
        if self.xmin > self.xmax:
            self.xmin, self.xmax = self.xmax, self.xmin
        if self.ymin > self.ymax:
            self.ymin, self.ymax = self.ymax, self.ymin
        self.lx = self.xmin - EPS
        self.ly = self.ymin - EPS
        self.hx = self.xmax + EPS
        self.hy = self.ymax + EPS

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    def contains(self, x: float, y: float) -> bool:
        return self.lx <= x <= self.hx and self.ly <= y <= self.hy

    def corners(self) -> list:
        return [(self.xmin, self.ymin), (self.xmax, self.ymin), (self.xmax, self.ymax), (self.xmin, self.ymax)]


def cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def signed_area(ring: list) -> float:
    total = 0.0
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return total / 2.0


def ensure_ccw(ring: list) -> list:
    return list(ring) if signed_area(ring) >= 0 else list(reversed(ring))


def ensure_cw(ring: list) -> list:
    return list(ring) if signed_area(ring) <= 0 else list(reversed(ring))


def point_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    length2 = dx * dx + dy * dy
    if length2 == 0.0:
        return hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / length2
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return hypot(px - (ax + t * dx), py - (ay + t * dy))


def locate(px: float, py: float, ring: list) -> int:
    n = len(ring)
    for i in range(n):
        ax, ay = ring[i]
        bx, by = ring[(i + 1) % n]
        if point_segment_distance(px, py, ax, ay, bx, by) <= EPS:
            return 0
    inside = False
    for i in range(n):
        ax, ay = ring[i]
        bx, by = ring[(i + 1) % n]
        if (ay > py) != (by > py):
            x_cross = ax + (py - ay) * (bx - ax) / (by - ay)
            if x_cross > px:
                inside = not inside
    return 1 if inside else -1


def intersect_segments(a, b, c, d):
    rx = b[0] - a[0]
    ry = b[1] - a[1]
    sx = d[0] - c[0]
    sy = d[1] - c[1]
    rn = hypot(rx, ry)
    sn = hypot(sx, sy)
    if rn <= EPS or sn <= EPS:
        return None
    den = cross(rx, ry, sx, sy)
    if abs(den) <= PARALLEL * rn * sn:
        return None
    qx = c[0] - a[0]
    qy = c[1] - a[1]
    t = cross(qx, qy, sx, sy) / den
    u = cross(qx, qy, rx, ry) / den
    tol_t = EPS / rn
    tol_u = EPS / sn
    if abs(t) <= tol_t:
        t = 0.0
    elif abs(t - 1.0) <= tol_t:
        t = 1.0
    if abs(u) <= tol_u:
        u = 0.0
    elif abs(u - 1.0) <= tol_u:
        u = 1.0
    if t < 0.0 or t > 1.0 or u < 0.0 or u > 1.0:
        return None
    return t, u


def is_convex(ring: list) -> bool:
    n = len(ring)
    if n < 3 or abs(signed_area(ring)) <= EPS:
        return False
    pts = ensure_ccw(ring)
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        cx, cy = pts[(i + 2) % n]
        turn = cross(bx - ax, by - ay, cx - bx, cy - by)
        if turn < -EPS * max(1.0, hypot(bx - ax, by - ay)):
            return False
    return True
