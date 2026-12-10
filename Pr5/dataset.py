import re

import numpy as np

from geometry import Rect


def generate_segments(count: int, world: float = 10000.0, max_length: float = 40.0, seed: int = 1):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.0, world, count)
    y1 = rng.uniform(0.0, world, count)
    angle = rng.uniform(0.0, 2.0 * np.pi, count)
    length = max_length * rng.random(count) ** 2
    x2 = np.clip(x1 + length * np.cos(angle), 0.0, world)
    y2 = np.clip(y1 + length * np.sin(angle), 0.0, world)
    return x1, y1, x2, y2


def random_window(rng, world: float, width: float, height: float) -> Rect:
    x = rng.uniform(0.0, world - width)
    y = rng.uniform(0.0, world - height)
    return Rect(x, y, x + width, y + height)


def read_segments_file(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    text = re.sub(r"\*[^*]*\*", " ", text)
    tokens = text.replace(",", ".").split()
    values = [float(token) for token in tokens]
    count = int(values[0])
    need = 1 + 4 * count + 4
    if len(values) < need:
        raise ValueError("file is too short")
    segments = []
    for i in range(count):
        base = 1 + 4 * i
        segments.append(tuple(values[base : base + 4]))
    xmin, ymin, xmax, ymax = values[1 + 4 * count : need]
    return segments, Rect(xmin, ymin, xmax, ymax)


def write_segments_file(path: str, segments: list, win: Rect) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"{len(segments)}\n")
        for x1, y1, x2, y2 in segments:
            handle.write(f"{x1:g} {y1:g} {x2:g} {y2:g}\n")
        handle.write(f"{win.xmin:g} {win.ymin:g} {win.xmax:g} {win.ymax:g}\n")
