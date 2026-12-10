from collections import deque
from math import cos, pi, sin
from time import perf_counter

import numpy as np
from PySide6.QtCore import QLineF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from dataset import generate_segments
from geometry import Rect
from quadtree import SegmentQuadtree
from vector_clip import clip_arrays

WINDOW_COLOR = QColor(230, 126, 34)
VISIBLE_COLOR = QColor(20, 150, 70)
MAX_DRAW = 25000
MARGIN = 46


class BigCanvas(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.world = 10000.0
        self.data = None
        self.tree = None
        self.win = Rect(4000.0, 4000.0, 5200.0, 4800.0)
        self.use_tree = True
        self.visible = None
        self.info = {}
        self.query_ms = 0.0
        self._bg = None
        self._bg_buffer = b""
        self._bg_side = 0
        self._drag_offset = None
        self.setMinimumSize(560, 560)

    def set_data(self, data, tree, world: float) -> None:
        self.data = data
        self.tree = tree
        self.world = world
        self._bg = None
        self.update_query()
        self.update()

    def square(self) -> QRectF:
        side = max(50.0, min(self.width(), self.height()) - 2 * MARGIN)
        return QRectF(MARGIN, MARGIN * 0.5, side, side)

    def to_screen(self, x, y):
        sq = self.square()
        return sq.left() + x / self.world * sq.width(), sq.bottom() - y / self.world * sq.height()

    def to_world(self, sx, sy):
        sq = self.square()
        return (sx - sq.left()) / sq.width() * self.world, (sq.bottom() - sy) / sq.height() * self.world

    def update_query(self) -> None:
        if self.data is None:
            return
        t0 = perf_counter()
        if self.use_tree and self.tree is not None:
            self.visible, self.info = self.tree.query(self.win)
        else:
            self.visible, sub = clip_arrays(self.data[0], self.data[1], self.data[2], self.data[3], self.win)
            self.info = {
                "nodes": 0,
                "whole": sub["accepted"],
                "candidates": int(self.data[0].shape[0]),
                "visible": int(self.visible[0].shape[0]),
                "rejected": sub["rejected"],
                "clipped": sub["clipped"],
            }
        self.query_ms = (perf_counter() - t0) * 1000.0

    def move_window(self, x: float, y: float) -> None:
        w = self.win.width
        h = self.win.height
        x = min(max(x, 0.0), self.world - w)
        y = min(max(y, 0.0), self.world - h)
        self.win = Rect(x, y, x + w, y + h)

    def resize_window(self, factor: float) -> None:
        cx = (self.win.xmin + self.win.xmax) / 2.0
        cy = (self.win.ymin + self.win.ymax) / 2.0
        w = min(max(self.win.width * factor, self.world * 0.02), self.world * 0.9)
        h = min(max(self.win.height * factor, self.world * 0.02), self.world * 0.9)
        self.win = Rect(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        self.move_window(self.win.xmin, self.win.ymin)

    def _build_background(self) -> None:
        sq = self.square()
        side = int(sq.width())
        self._bg_side = side
        mx = (self.data[0] + self.data[2]) / 2.0
        my = (self.data[1] + self.data[3]) / 2.0
        ix = np.clip((mx / self.world * (side - 1)).astype(np.int64), 0, side - 1)
        iy = np.clip(side - 1 - (my / self.world * (side - 1)).astype(np.int64), 0, side - 1)
        counts = np.bincount(iy * side + ix, minlength=side * side).reshape(side, side)
        shade = np.clip(255 - counts * 40, 70, 255).astype(np.uint8)
        stride = (side + 3) // 4 * 4
        padded = np.full((side, stride), 255, dtype=np.uint8)
        padded[:, :side] = shade
        self._bg_buffer = padded.tobytes()
        self._bg = QImage(self._bg_buffer, side, side, stride, QImage.Format.Format_Grayscale8)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(0, 0, self.width(), self.height(), QColor(250, 250, 250))
        sq = self.square()
        if self.data is not None:
            if self._bg is None or self._bg_side != int(sq.width()):
                self._build_background()
            painter.drawImage(QRectF(sq.left(), sq.top(), self._bg_side, self._bg_side), self._bg)
        painter.setPen(QPen(QColor(60, 60, 60), 1))
        painter.drawRect(sq)
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)
        for k in range(6):
            value = self.world * k / 5.0
            sx, sy = self.to_screen(value, value)
            painter.drawText(QRectF(sx - 28, sq.bottom() + 3, 56, 16), Qt.AlignmentFlag.AlignCenter, f"{value:g}")
            painter.drawText(
                QRectF(0, sy - 8, sq.left() - 5, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{value:g}",
            )
        painter.setClipRect(sq)
        ax, ay = self.to_screen(self.win.xmin, self.win.ymax)
        bx, by = self.to_screen(self.win.xmax, self.win.ymin)
        painter.setBrush(QColor(230, 126, 34, 30))
        painter.setPen(QPen(WINDOW_COLOR, 2.5))
        painter.drawRect(QRectF(ax, ay, bx - ax, by - ay))
        if self.visible is not None and self.visible[0].shape[0]:
            count = min(MAX_DRAW, self.visible[0].shape[0])
            x1, y1, x2, y2 = (arr[:count] for arr in self.visible)
            k = sq.width() / self.world
            sx1 = (sq.left() + x1 * k).tolist()
            sy1 = (sq.bottom() - y1 * k).tolist()
            sx2 = (sq.left() + x2 * k).tolist()
            sy2 = (sq.bottom() - y2 * k).tolist()
            painter.setPen(QPen(VISIBLE_COLOR, 1.4))
            painter.drawLines([QLineF(a, b, c, d) for a, b, c, d in zip(sx1, sy1, sx2, sy2)])
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x, y = self.to_world(event.position().x(), event.position().y())
        if self.win.contains(x, y):
            self._drag_offset = (x - self.win.xmin, y - self.win.ymin)
        else:
            self._drag_offset = (self.win.width / 2.0, self.win.height / 2.0)
            self.move_window(x - self._drag_offset[0], y - self._drag_offset[1])
            self.update_query()
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is None:
            return
        x, y = self.to_world(event.position().x(), event.position().y())
        self.move_window(x - self._drag_offset[0], y - self._drag_offset[1])
        self.update_query()
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None

    def wheelEvent(self, event) -> None:
        self.resize_window(1.1 if event.angleDelta().y() > 0 else 1 / 1.1)
        self.update_query()
        self.update()


class BigDataTab(QWidget):
    def __init__(self, status: QLabel) -> None:
        super().__init__()
        self._status = status
        self.canvas = BigCanvas()
        self._frames = deque(maxlen=60)
        self._tick_index = 0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)

        self._count = QSpinBox()
        self._count.setRange(1000, 3_000_000)
        self._count.setSingleStep(50_000)
        self._count.setValue(500_000)
        self._length = QSpinBox()
        self._length.setRange(1, 2000)
        self._length.setValue(40)
        self._depth = QSpinBox()
        self._depth.setRange(0, 14)
        self._depth.setValue(8)
        form = QFormLayout()
        form.addRow("Число отрезков", self._count)
        form.addRow("Макс. длина отрезка", self._length)
        form.addRow("Глубина квадродерева", self._depth)

        build = QPushButton("Сгенерировать и построить")
        build.clicked.connect(self._build)
        self._use_tree = QCheckBox("Квадродерево (иначе полный перебор)")
        self._use_tree.setChecked(True)
        self._use_tree.toggled.connect(self._on_mode)
        self._auto = QCheckBox("Автодвижение окна (60 кадров/с)")
        self._auto.toggled.connect(self._on_auto)

        box = QGroupBox("Набор данных")
        box_layout = QVBoxLayout(box)
        box_layout.addLayout(form)
        box_layout.addWidget(build)
        box_layout.addWidget(self._use_tree)
        box_layout.addWidget(self._auto)

        self._stats = QLabel("Набор не построен")
        self._stats.setWordWrap(True)
        self._stats.setTextFormat(Qt.TextFormat.PlainText)
        hint = QLabel(
            "Левая кнопка — перенос окна, колесо — размер окна. "
            "Фон — плотность исходных отрезков, оранжевый — окно, зелёный — видимые части."
        )
        hint.setWordWrap(True)

        side = QVBoxLayout()
        side.addWidget(box)
        side.addWidget(hint)
        side.addWidget(self._stats)
        side.addStretch(1)
        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(380)

        layout = QHBoxLayout(self)
        layout.addWidget(side_widget)
        layout.addWidget(self.canvas, 1)

    def _build(self) -> None:
        world = 10000.0
        t0 = perf_counter()
        data = generate_segments(self._count.value(), world, float(self._length.value()), 1)
        t_gen = (perf_counter() - t0) * 1000.0
        t0 = perf_counter()
        tree = SegmentQuadtree(data[0], data[1], data[2], data[3], self._depth.value(), 32, (0.0, 0.0, world, world))
        t_build = (perf_counter() - t0) * 1000.0
        self._build_text = f"Генерация {t_gen:.0f} мс, построение дерева {t_build:.0f} мс, узлов {tree.node_count}"
        self.canvas.set_data(data, tree, world)
        self._refresh_stats()

    def _on_mode(self, checked: bool) -> None:
        self.canvas.use_tree = checked
        self.canvas.update_query()
        self.canvas.update()
        self._refresh_stats()

    def _on_auto(self, checked: bool) -> None:
        if checked:
            self._frames.clear()
            self._timer.start()
        else:
            self._timer.stop()

    def _on_tick(self) -> None:
        if self.canvas.data is None:
            return
        t0 = perf_counter()
        self._tick_index += 1
        phase = 2.0 * pi * self._tick_index / 600.0
        span_x = self.canvas.world - self.canvas.win.width
        span_y = self.canvas.world - self.canvas.win.height
        self.canvas.move_window(span_x * (0.5 + 0.5 * sin(3.0 * phase)), span_y * (0.5 + 0.5 * cos(2.0 * phase + 0.7)))
        self.canvas.update_query()
        self.canvas.repaint()
        self._frames.append(perf_counter() - t0)
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        canvas = self.canvas
        if canvas.data is None:
            return
        info = canvas.info
        lines = [
            getattr(self, "_build_text", ""),
            f"Режим: {'квадродерево' if canvas.use_tree else 'полный перебор'}",
            f"Запрос: {canvas.query_ms:.2f} мс",
            f"Видимых отрезков: {info.get('visible', 0)} (отрисовано не более {MAX_DRAW})",
            f"Принято целыми узлами: {info.get('whole', 0)}",
            f"Кандидатов на отсечение: {info.get('candidates', 0)}",
            f"Отброшено по маскам: {info.get('rejected', 0)}",
            f"Узлов дерева обойдено: {info.get('nodes', 0)}",
        ]
        if self._frames:
            mean = sum(self._frames) / len(self._frames)
            lines.append(f"Кадр (запрос и отрисовка): {mean * 1000.0:.1f} мс, до {1.0 / mean:.0f} кадров/с")
        self._stats.setText("\n".join(lines))
        self._status.setText(f"Видимых: {info.get('visible', 0)}, запрос {canvas.query_ms:.2f} мс")
