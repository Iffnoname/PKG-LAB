import numpy as np

from geometry import EPS, Rect

LEFT = 1
RIGHT = 2
BOTTOM = 4
TOP = 8


def outcodes(x: np.ndarray, y: np.ndarray, win: Rect) -> np.ndarray:
    code = (x < win.lx).astype(np.uint8)
    code |= (x > win.hx).astype(np.uint8) << 1
    code |= (y < win.ly).astype(np.uint8) << 2
    code |= (y > win.hy).astype(np.uint8) << 3
    return code


def liang_barsky_np(x1, y1, x2, y2, win: Rect):
    dx = x2 - x1
    dy = y2 - y1
    n = x1.shape[0]
    t0 = np.zeros(n)
    t1 = np.ones(n)
    ok = np.ones(n, dtype=bool)
    for p, q in ((-dx, x1 - win.xmin), (dx, win.xmax - x1), (-dy, y1 - win.ymin), (dy, win.ymax - y1)):
        parallel = np.abs(p) <= EPS
        ok &= ~(parallel & (q < -EPS))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = q / p
        t0 = np.where(p < -EPS, np.maximum(t0, r), t0)
        t1 = np.where(p > EPS, np.minimum(t1, r), t1)
    ok &= t0 <= t1 + EPS
    return (
        ok,
        (x1 + t0 * dx)[ok],
        (y1 + t0 * dy)[ok],
        (x1 + t1 * dx)[ok],
        (y1 + t1 * dy)[ok],
    )


def clip_arrays(x1, y1, x2, y2, win: Rect):
    c1 = outcodes(x1, y1, win)
    c2 = outcodes(x2, y2, win)
    rejected = (c1 & c2) != 0
    inside = (c1 | c2) == 0
    pending = ~(rejected | inside)
    parts = [(x1[inside], y1[inside], x2[inside], y2[inside])]
    if pending.any():
        _, ax, ay, bx, by = liang_barsky_np(x1[pending], y1[pending], x2[pending], y2[pending], win)
        parts.append((ax, ay, bx, by))
    out = tuple(np.concatenate([part[i] for part in parts]) for i in range(4))
    info = {
        "rejected": int(rejected.sum()),
        "accepted": int(inside.sum()),
        "clipped": int(pending.sum()),
    }
    return out, info
