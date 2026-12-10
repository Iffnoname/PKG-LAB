from dataclasses import dataclass

from geometry import EPS, Rect, ensure_ccw, is_convex

LEFT = 1
RIGHT = 2
BOTTOM = 4
TOP = 8


@dataclass
class OpCounter:
    mul: int = 0
    div: int = 0
    add: int = 0
    cmp: int = 0

    def total(self) -> int:
        return self.mul + self.div + self.add + self.cmp

    def merge(self, other: "OpCounter") -> None:
        self.mul += other.mul
        self.div += other.div
        self.add += other.add
        self.cmp += other.cmp


def outcode(x: float, y: float, win: Rect) -> int:
    code = 0
    if x < win.lx:
        code |= LEFT
    elif x > win.hx:
        code |= RIGHT
    if y < win.ly:
        code |= BOTTOM
    elif y > win.hy:
        code |= TOP
    return code


def cohen_sutherland(x1, y1, x2, y2, win: Rect, stats: OpCounter = None):
    ox = x1
    oy = y1
    dx = x2 - x1
    dy = y2 - y1
    c1 = outcode(x1, y1, win)
    c2 = outcode(x2, y2, win)
    if stats is not None:
        stats.add += 2
        stats.cmp += 8
    slope = None
    inv_slope = None
    for _ in range(8):
        if not (c1 | c2):
            return x1, y1, x2, y2
        if c1 & c2:
            return None
        code = c1 or c2
        if stats is not None:
            stats.cmp += 2
        if code & (TOP | BOTTOM):
            if abs(dy) <= EPS:
                return None
            if inv_slope is None:
                inv_slope = dx / dy
                if stats is not None:
                    stats.div += 1
            y = win.ymax if code & TOP else win.ymin
            x = ox + (y - oy) * inv_slope
        else:
            if abs(dx) <= EPS:
                return None
            if slope is None:
                slope = dy / dx
                if stats is not None:
                    stats.div += 1
            x = win.xmax if code & RIGHT else win.xmin
            y = oy + (x - ox) * slope
        if stats is not None:
            stats.mul += 1
            stats.add += 2
            stats.cmp += 6
        if c1:
            x1 = x
            y1 = y
            c1 = outcode(x, y, win)
        else:
            x2 = x
            y2 = y
            c2 = outcode(x, y, win)
    return None


def liang_barsky(x1, y1, x2, y2, win: Rect, stats: OpCounter = None):
    dx = x2 - x1
    dy = y2 - y1
    t0 = 0.0
    t1 = 1.0
    if stats is not None:
        stats.add += 2
    for p, q in ((-dx, x1 - win.xmin), (dx, win.xmax - x1), (-dy, y1 - win.ymin), (dy, win.ymax - y1)):
        if stats is not None:
            stats.add += 1
            stats.cmp += 1
        if -EPS <= p <= EPS:
            if stats is not None:
                stats.cmp += 1
            if q < -EPS:
                return None
            continue
        r = q / p
        if stats is not None:
            stats.div += 1
            stats.cmp += 2
        if p < 0:
            if r > t0:
                t0 = r
        elif r < t1:
            t1 = r
        if t0 > t1 + EPS:
            return None
    if stats is not None:
        stats.mul += 4
        stats.add += 4
    return x1 + t0 * dx, y1 + t0 * dy, x1 + t1 * dx, y1 + t1 * dy


class ConvexWindow:
    def __init__(self, vertices: list) -> None:
        if not is_convex(vertices):
            raise ValueError("window must be a convex polygon")
        self.vertices = ensure_ccw(vertices)
        n = len(self.vertices)
        self.px = []
        self.py = []
        self.nx = []
        self.ny = []
        for i in range(n):
            ax, ay = self.vertices[i]
            bx, by = self.vertices[(i + 1) % n]
            ex = bx - ax
            ey = by - ay
            length = (ex * ex + ey * ey) ** 0.5
            if length <= EPS:
                continue
            self.px.append(ax)
            self.py.append(ay)
            self.nx.append(-ey / length)
            self.ny.append(ex / length)

    @classmethod
    def from_rect(cls, rect: Rect) -> "ConvexWindow":
        return cls(rect.corners())


def cyrus_beck(x1, y1, x2, y2, win: ConvexWindow, stats: OpCounter = None):
    dx = x2 - x1
    dy = y2 - y1
    t0 = 0.0
    t1 = 1.0
    if stats is not None:
        stats.add += 2
    for i in range(len(win.px)):
        nx = win.nx[i]
        ny = win.ny[i]
        numer = nx * (x1 - win.px[i]) + ny * (y1 - win.py[i])
        denom = nx * dx + ny * dy
        if stats is not None:
            stats.mul += 4
            stats.add += 4
            stats.cmp += 1
        if -EPS <= denom <= EPS:
            if stats is not None:
                stats.cmp += 1
            if numer < -EPS:
                return None
            continue
        t = -numer / denom
        if stats is not None:
            stats.div += 1
            stats.cmp += 2
        if denom > 0:
            if t > t0:
                t0 = t
        elif t < t1:
            t1 = t
        if t0 > t1 + EPS:
            return None
    if stats is not None:
        stats.mul += 4
        stats.add += 4
    return x1 + t0 * dx, y1 + t0 * dy, x1 + t1 * dx, y1 + t1 * dy


ALGORITHMS = {
    "Сазерленд-Коэн": cohen_sutherland,
    "Лианг-Барски": liang_barsky,
}
