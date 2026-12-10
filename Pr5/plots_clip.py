import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_clip import ClipBenchReport

MARKERS = ["o", "s", "^", "D"]


def _line(path, title, x_label, xs, series, log_y=False):
    figure, axis = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for index, (name, values) in enumerate(series.items()):
        axis.plot(xs, values, marker=MARKERS[index % len(MARKERS)], linewidth=1.8, label=name)
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel("Время запроса, мс")
    if log_y:
        axis.set_yscale("log")
    axis.grid(True, alpha=0.35)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _bars(path, report: ClipBenchReport):
    names = list(report.ops)
    keys = [("mul", "Умножения"), ("div", "Деления"), ("add", "Сложения/вычитания"), ("cmp", "Сравнения")]
    figure, axis = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    width = 0.2
    for i, (key, label) in enumerate(keys):
        axis.bar([j + i * width for j in range(len(names))], [report.ops[n][key] for n in names], width, label=label)
    axis.set_xticks([j + 1.5 * width for j in range(len(names))])
    axis.set_xticklabels(names)
    axis.set_ylabel("Операций на отрезок")
    axis.set_title("Арифметические операции на один отрезок")
    axis.grid(True, axis="y", alpha=0.35)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def save_clip_charts(report: ClipBenchReport, directory: str) -> list:
    os.makedirs(directory, exist_ok=True)
    paths = [os.path.join(directory, name) for name in ("clip_depth.png", "clip_density.png", "clip_ops.png")]
    _line(paths[0], "Время запроса от глубины квадродерева", "Глубина дерева", report.depth_axis, report.depth_series)
    _line(paths[1], "Время запроса от числа отрезков (плотности)", "Число отрезков", report.density_axis, report.density_series)
    _bars(paths[2], report)
    return paths
