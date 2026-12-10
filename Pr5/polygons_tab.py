from math import cos, pi, sin

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from geometry import signed_area
from polygon_clip import normalize_rings, total_area, weiler_atherton
from polygon_io import read_polygons, write_polygons
from test_cases import POLYGON_CASES
from view_canvas import ViewCanvas

WINDOW_COLOR = QColor(230, 126, 34)
SUBJECT_COLOR = QColor(52, 120, 200)
RESULT_COLOR = QColor(30, 160, 80)

def star_ring(cx: float, cy: float, outer: float, inner: float, points: int) -> list:
    ring = []
    for i in range(2 * points):
        radius = outer if i % 2 == 0 else inner
        angle = i * pi / points
        ring.append((cx + radius * cos(angle), cy + radius * sin(angle)))
    return ring


EXTRA_PRESETS = {
    "Звезда и выпуклое окно": (
        [star_ring(5.0, 5.0, 9.0, 4.0, 5)],
        [(-1.0, 1.0), (6.0, -2.0), (12.0, 3.0), (10.0, 10.0), (3.0, 11.0)],
    ),
    "Вогнутое окно": (
        [[(-2.0, 2.0), (12.0, 2.0), (12.0, 8.0), (-2.0, 8.0)]],
        [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (5.0, 4.0), (0.0, 10.0)],
    ),
}


def presets() -> dict:
    result = {}
    for marker, title, rings, clip, area, pieces in POLYGON_CASES:
        result[f"{marker}: {title}"] = ([[tuple(p) for p in r] for r in rings], clip.corners())
    result.update({k: ([[tuple(p) for p in r] for r in v[0]], list(v[1])) for k, v in EXTRA_PRESETS.items()})
    return result


class PolygonCanvas(ViewCanvas):
    def __init__(self) -> None:
        super().__init__()
        self.subject = []
        self.clip = []
        self.result = []
        self.fit(-6.0, -6.0, 18.0, 18.0)

    def recompute(self) -> None:
        try:
            self.result = weiler_atherton([[tuple(p) for p in ring] for ring in self.subject], [tuple(p) for p in self.clip])
        except (ValueError, ZeroDivisionError, IndexError):
            self.result = []

    def handles(self) -> list:
        items = []
        for r, ring in enumerate(self.subject):
            for i, (x, y) in enumerate(ring):
                items.append((("s", r, i), x, y))
        for i, (x, y) in enumerate(self.clip):
            items.append((("c", i), x, y))
        return items

    def on_drag(self, key, x: float, y: float) -> None:
        if key[0] == "s":
            self.subject[key[1]][key[2]] = [x, y]
        else:
            self.clip[key[1]] = [x, y]
        self.recompute()

    def _path(self, rings: list) -> QPainterPath:
        path = QPainterPath()
        for ring in rings:
            if not ring:
                continue
            first = self.to_screen(ring[0][0], ring[0][1])
            path.moveTo(first)
            for x, y in ring[1:]:
                path.lineTo(self.to_screen(x, y))
            path.closeSubpath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        return path

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(0, 0, self.width(), self.height(), QColor(245, 245, 245))
        self.draw_axes(painter)
        painter.setClipRect(self.plot_rect())
        painter.setBrush(QColor(52, 120, 200, 40))
        painter.setPen(QPen(SUBJECT_COLOR, 1.8))
        painter.drawPath(self._path(self.subject))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(WINDOW_COLOR, 2.5))
        painter.drawPath(self._path([self.clip]))
        painter.setBrush(QColor(30, 160, 80, 150))
        painter.setPen(QPen(RESULT_COLOR, 2.5))
        painter.drawPath(self._path(self.result))
        painter.setPen(QPen(QColor(30, 30, 30), 1))
        painter.setBrush(QColor(255, 255, 255))
        for _, x, y in self.handles():
            painter.drawEllipse(self.to_screen(x, y), 4, 4)
        painter.end()


class PolygonsTab(QWidget):
    def __init__(self, status: QLabel) -> None:
        super().__init__()
        self._status = status
        self.canvas = PolygonCanvas()
        self.canvas.changed.connect(self._refresh)
        self._presets = presets()
        self._combo = QComboBox()
        self._combo.addItems(list(self._presets))
        self._combo.currentTextChanged.connect(self._load_preset)

        open_button = QPushButton("Открыть файл")
        open_button.clicked.connect(self._open)
        save_button = QPushButton("Сохранить файл")
        save_button.clicked.connect(self._save)
        fit_button = QPushButton("Показать всё")
        fit_button.clicked.connect(self._fit_all)

        box = QGroupBox("Многоугольники")
        box_layout = QVBoxLayout(box)
        box_layout.addWidget(QLabel("Пример"))
        box_layout.addWidget(self._combo)
        for button in (open_button, save_button, fit_button):
            box_layout.addWidget(button)

        hint = QLabel(
            "Алгоритм Уайлера-Атертона. Перетаскивайте вершины мышью. "
            "Синий — исходный многоугольник (с дырами и самопересечениями), оранжевый — окно, зелёный — результат."
        )
        hint.setWordWrap(True)
        self._info = QPlainTextEdit()
        self._info.setReadOnly(True)

        side = QVBoxLayout()
        side.addWidget(box)
        side.addWidget(hint)
        side.addWidget(QLabel("Результат"))
        side.addWidget(self._info, 1)
        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(380)

        layout = QHBoxLayout(self)
        layout.addWidget(side_widget)
        layout.addWidget(self.canvas, 1)
        self._load_preset(self._combo.currentText())

    def _load_preset(self, name: str) -> None:
        rings, clip = self._presets[name]
        self.canvas.subject = [[list(p) for p in ring] for ring in rings]
        self.canvas.clip = [list(p) for p in clip]
        self.canvas.recompute()
        self._fit_all()
        self._refresh()

    def _fit_all(self) -> None:
        pts = [p for ring in self.canvas.subject for p in ring] + list(self.canvas.clip)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.canvas.fit(min(xs), min(ys), max(xs), max(ys))

    def _open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Открыть файл", "", "Текстовые файлы (*.txt);;Все файлы (*)")
        if not path:
            return
        try:
            rings, clip = read_polygons(path)
        except (ValueError, IndexError, OSError) as error:
            QMessageBox.warning(self, "Ошибка чтения", str(error))
            return
        self.canvas.subject = [[list(p) for p in ring] for ring in rings]
        self.canvas.clip = [list(p) for p in clip]
        self.canvas.recompute()
        self._fit_all()
        self._refresh()

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить файл", "polygons.txt", "Текстовые файлы (*.txt)")
        if path:
            write_polygons(path, [[tuple(p) for p in ring] for ring in self.canvas.subject], [tuple(p) for p in self.canvas.clip])

    def _refresh(self) -> None:
        canvas = self.canvas
        rings = normalize_rings([[tuple(p) for p in ring] for ring in canvas.subject])
        lines = [
            f"Колец после разбора самопересечений: {len(rings)}",
            f"Колец результата: {len(canvas.result)}",
            f"Площадь результата: {total_area(canvas.result):.4f}",
            "",
        ]
        for i, ring in enumerate(canvas.result):
            kind = "внешнее" if signed_area(ring) > 0 else "дыра"
            lines.append(f"Кольцо {i + 1} ({kind}), вершин {len(ring)}, площадь {abs(signed_area(ring)):.4f}")
        self._info.setPlainText("\n".join(lines))
        self._status.setText(f"Уайлер-Атертон: колец результата {len(canvas.result)}, площадь {total_area(canvas.result):.3f}")
