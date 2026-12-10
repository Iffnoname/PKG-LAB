import csv
import gc
from dataclasses import dataclass, field
from math import cos, pi, sin
from time import perf_counter
from typing import Callable, Optional

import numpy as np

from dataset import generate_segments
from geometry import Rect
from quadtree import SegmentQuadtree
from segment_clip import OpCounter, cohen_sutherland, cyrus_beck, ConvexWindow, liang_barsky
from vector_clip import clip_arrays, outcodes

ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], bool]


@dataclass
class ClipBenchConfig:
    segments: int = 500_000
    world: float = 10_000.0
    max_length: float = 40.0
    window_width: float = 1200.0
    window_height: float = 800.0
    depths: tuple = tuple(range(0, 13))
    densities: tuple = (50_000, 100_000, 250_000, 500_000, 1_000_000)
    queries: int = 200
    repeats: int = 3
    ops_segments: int = 100_000
    fixed_depth: int = 8
    frames: int = 600
    seed: int = 7


@dataclass
class ClipBenchReport:
    config: ClipBenchConfig
    depth_axis: list = field(default_factory=list)
    depth_series: dict = field(default_factory=dict)
    depth_build_ms: list = field(default_factory=list)
    depth_nodes: list = field(default_factory=list)
    density_axis: list = field(default_factory=list)
    density_series: dict = field(default_factory=dict)
    density_visible: list = field(default_factory=list)
    ops: dict = field(default_factory=dict)
    full_scan_ms: dict = field(default_factory=dict)
    fps: dict = field(default_factory=dict)


class Cancelled(Exception):
    pass


def random_windows(rng, count: int, config: ClipBenchConfig) -> list:
    windows = []
    for _ in range(count):
        x = rng.uniform(0.0, config.world - config.window_width)
        y = rng.uniform(0.0, config.world - config.window_height)
        windows.append(Rect(x, y, x + config.window_width, y + config.window_height))
    return windows


def best_of(repeats: int, function) -> float:
    best = None
    for _ in range(repeats):
        t0 = perf_counter()
        function()
        elapsed = perf_counter() - t0
        best = elapsed if best is None else min(best, elapsed)
    return best


def count_operations(segments: list, win: Rect) -> dict:
    result = {}
    cb_window = ConvexWindow.from_rect(win)
    algorithms = (
        ("Сазерленд-Коэн", lambda s, st: cohen_sutherland(s[0], s[1], s[2], s[3], win, st)),
        ("Лианг-Барски", lambda s, st: liang_barsky(s[0], s[1], s[2], s[3], win, st)),
        ("Сайрус-Бек", lambda s, st: cyrus_beck(s[0], s[1], s[2], s[3], cb_window, st)),
    )
    for name, function in algorithms:
        stats = OpCounter()
        visible = 0
        for seg in segments:
            if function(seg, stats) is not None:
                visible += 1
        t0 = perf_counter()
        for seg in segments:
            function(seg, None)
        elapsed = (perf_counter() - t0) * 1000.0
        n = len(segments)
        result[name] = {
            "mul": stats.mul / n,
            "div": stats.div / n,
            "add": stats.add / n,
            "cmp": stats.cmp / n,
            "total": stats.total() / n,
            "visible": visible,
            "time_ms": elapsed,
        }
    return result


def ops_dataset(count: int, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-100.0, 200.0, (count, 4))
    return [tuple(row) for row in pts.tolist()], Rect(0.0, 0.0, 100.0, 100.0)


def scalar_full_scan(x1, y1, x2, y2, win: Rect, mode: str) -> int:
    xs1 = x1.tolist()
    ys1 = y1.tolist()
    xs2 = x2.tolist()
    ys2 = y2.tolist()
    visible = 0
    if mode == "cs":
        for a, b, c, d in zip(xs1, ys1, xs2, ys2):
            if cohen_sutherland(a, b, c, d, win) is not None:
                visible += 1
    elif mode == "lb":
        for a, b, c, d in zip(xs1, ys1, xs2, ys2):
            if liang_barsky(a, b, c, d, win) is not None:
                visible += 1
    else:
        c1 = outcodes(x1, y1, win)
        c2 = outcodes(x2, y2, win)
        keep = np.nonzero((c1 & c2) == 0)[0].tolist()
        for i in keep:
            if liang_barsky(xs1[i], ys1[i], xs2[i], ys2[i], win) is not None:
                visible += 1
    return visible


def window_path(config: ClipBenchConfig, frames: int) -> list:
    path = []
    span_x = config.world - config.window_width
    span_y = config.world - config.window_height
    for i in range(frames):
        phase = 2.0 * pi * i / frames
        x = span_x * (0.5 + 0.5 * sin(3.0 * phase))
        y = span_y * (0.5 + 0.5 * cos(2.0 * phase + 0.7))
        path.append(Rect(x, y, x + config.window_width, y + config.window_height))
    return path


def run_clip_benchmark(
    config: ClipBenchConfig,
    progress: Optional[ProgressCallback] = None,
    cancelled: Optional[CancelCallback] = None,
) -> Optional[ClipBenchReport]:
    total_steps = len(config.depths) + len(config.densities) + 4
    state = {"done": 0}

    def tick(message: str) -> None:
        if cancelled is not None and cancelled():
            raise Cancelled
        if progress is not None:
            progress(state["done"] / total_steps, message)
        state["done"] += 1

    report = ClipBenchReport(config=config)
    rng = np.random.default_rng(config.seed)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        tick("Арифметические операции: Сазерленд-Коэн, Лианг-Барски, Сайрус-Бек")
        segs, win = ops_dataset(config.ops_segments, config.seed)
        report.ops = count_operations(segs, win)

        x1, y1, x2, y2 = generate_segments(config.segments, config.world, config.max_length, config.seed)
        windows = random_windows(rng, config.queries, config)
        brute_ms = best_of(config.repeats, lambda: [clip_arrays(x1, y1, x2, y2, w) for w in windows[:20]]) / 20 * 1000.0
        report.depth_axis = list(config.depths)
        report.depth_series = {"Квадродерево": [], "Полный перебор": []}
        for depth in config.depths:
            tick(f"Квадродерево, глубина {depth}")
            t0 = perf_counter()
            tree = SegmentQuadtree(x1, y1, x2, y2, depth, 32, (0.0, 0.0, config.world, config.world))
            report.depth_build_ms.append((perf_counter() - t0) * 1000.0)
            report.depth_nodes.append(tree.node_count)
            elapsed = best_of(config.repeats, lambda: [tree.query(w) for w in windows]) / len(windows) * 1000.0
            report.depth_series["Квадродерево"].append(elapsed)
            report.depth_series["Полный перебор"].append(brute_ms)

        report.density_axis = list(config.densities)
        report.density_series = {"Квадродерево": [], "Полный перебор": []}
        for count in config.densities:
            tick(f"Плотность: {count} отрезков")
            dx1, dy1, dx2, dy2 = generate_segments(count, config.world, config.max_length, config.seed + count)
            tree = SegmentQuadtree(dx1, dy1, dx2, dy2, config.fixed_depth, 32, (0.0, 0.0, config.world, config.world))
            sample = windows[: max(20, config.queries // 4)]
            t_tree = best_of(config.repeats, lambda: [tree.query(w) for w in sample]) / len(sample) * 1000.0
            t_brute = best_of(config.repeats, lambda: [clip_arrays(dx1, dy1, dx2, dy2, w) for w in sample[:20]]) / 20 * 1000.0
            report.density_series["Квадродерево"].append(t_tree)
            report.density_series["Полный перебор"].append(t_brute)
            out, _ = tree.query(sample[0])
            report.density_visible.append(int(out[0].shape[0]))

        tree = SegmentQuadtree(x1, y1, x2, y2, config.fixed_depth, 32, (0.0, 0.0, config.world, config.world))
        scan_window = windows[0]
        tick("Полный проход 500 000 отрезков: Сазерленд-Коэн")
        report.full_scan_ms["Сазерленд-Коэн (скаляр)"] = best_of(config.repeats, lambda: scalar_full_scan(x1, y1, x2, y2, scan_window, "cs")) * 1000.0
        tick("Полный проход 500 000 отрезков: Лианг-Барски")
        report.full_scan_ms["Лианг-Барски (скаляр)"] = best_of(config.repeats, lambda: scalar_full_scan(x1, y1, x2, y2, scan_window, "lb")) * 1000.0
        report.full_scan_ms["Лианг-Барски + AABB-маски"] = best_of(config.repeats, lambda: scalar_full_scan(x1, y1, x2, y2, scan_window, "lbp")) * 1000.0
        report.full_scan_ms["Векторный (numpy), полный перебор"] = best_of(config.repeats, lambda: clip_arrays(x1, y1, x2, y2, scan_window)) * 1000.0
        report.full_scan_ms[f"Квадродерево (глубина {config.fixed_depth})"] = best_of(config.repeats, lambda: tree.query(scan_window)) * 1000.0

        tick("Имитация движения окна")
        path = window_path(config, config.frames)
        times = []
        for win_frame in path:
            t0 = perf_counter()
            tree.query(win_frame)
            times.append((perf_counter() - t0) * 1000.0)
        arr = np.array(times)
        report.fps = {
            "mean_ms": float(arr.mean()),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(arr.max()),
            "fps": float(1000.0 / arr.mean()),
            "under_16": float((arr <= 1000.0 / 60.0).mean() * 100.0),
        }
    except Cancelled:
        return None
    finally:
        if gc_was_enabled:
            gc.enable()
    if progress is not None:
        progress(1.0, "Готово")
    return report


def format_clip_report(report: ClipBenchReport) -> str:
    cfg = report.config
    lines = [f"Отрезков: {cfg.segments}, окно {cfg.window_width:g} × {cfg.window_height:g} в мире {cfg.world:g} × {cfg.world:g}", ""]
    lines.append(f"Операции на один отрезок ({cfg.ops_segments} случайных отрезков):")
    for name, row in report.ops.items():
        lines.append(
            f"{name}: умн. {row['mul']:.2f}, дел. {row['div']:.2f}, слож. {row['add']:.2f}, "
            f"сравн. {row['cmp']:.2f}, всего {row['total']:.2f}; время {row['time_ms']:.0f} мс"
        )
    lines.append("")
    lines.append("Одно окно, весь набор:")
    for name, value in report.full_scan_ms.items():
        lines.append(f"{name}: {value:.2f} мс")
    if report.fps:
        lines.append("")
        lines.append(
            f"Движение окна ({cfg.frames} кадров): среднее {report.fps['mean_ms']:.2f} мс, "
            f"95-й процентиль {report.fps['p95_ms']:.2f} мс, максимум {report.fps['max_ms']:.2f} мс, "
            f"{report.fps['fps']:.0f} запросов/с, в бюджет 16,7 мс: {report.fps['under_16']:.1f} %"
        )
    return "\n".join(lines)


def save_clip_csv(report: ClipBenchReport, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(["Глубина", "Квадродерево, мс", "Полный перебор, мс", "Построение, мс", "Узлов"])
        for i, depth in enumerate(report.depth_axis):
            writer.writerow([
                depth,
                f"{report.depth_series['Квадродерево'][i]:.4f}",
                f"{report.depth_series['Полный перебор'][i]:.4f}",
                f"{report.depth_build_ms[i]:.1f}",
                report.depth_nodes[i],
            ])
        writer.writerow([])
        writer.writerow(["Отрезков", "Квадродерево, мс", "Полный перебор, мс", "Видимых в первом окне"])
        for i, count in enumerate(report.density_axis):
            writer.writerow([
                count,
                f"{report.density_series['Квадродерево'][i]:.4f}",
                f"{report.density_series['Полный перебор'][i]:.4f}",
                report.density_visible[i],
            ])
        writer.writerow([])
        writer.writerow(["Алгоритм", "Умн.", "Дел.", "Слож.", "Сравн.", "Всего", "Время, мс"])
        for name, row in report.ops.items():
            writer.writerow([name] + [f"{row[k]:.3f}" for k in ("mul", "div", "add", "cmp", "total")] + [f"{row['time_ms']:.1f}"])
