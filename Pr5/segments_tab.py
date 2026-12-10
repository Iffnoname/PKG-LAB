import random

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from dataset import read_segments_file, write_segments_file
from geometry import Rect, is_convex, locate
from segment_clip import ConvexWindow, OpCounter, cohen_sutherland, cyrus_beck, liang_barsky
from test_cases import SEGMENT_CASES, WINDOW
from view_canvas import ViewCanvas

WINDOW_COLOR = QColor(230, 126, 34)
SEGMENT_COLOR = QColor(52, 120, 200)
VISIBLE_COLOR = QColor(30, 160, 80)

RECT_ALGORITHMS = ["Сазерленд-Коэн", "Лианг-Барски", "Сайрус-Бек"]
POLY_ALGORITHMS = ["Сайрус-Бек"]
DEFAULT_POLYGON = [(-4.0, -3.0), (4.0, -4.0), (7.0, 1.0), (3.0, 6.0), (-3.0, 5.0)]


def run_algorithm(name, seg, rect, poly_window, stats=None):
    x1, y1, x2, y2 = seg
    if name == "Сазерленд-Коэн":
        return cohen_sutherland(x1, y1, x2, y2, rect, stats)
    if name == "Лианг-Барски":
        return liang_barsky(x1, y1, x2, y2, rect, stats)
    return cyrus_beck(x1, y1, x2, y2, poly_window, stats)


class SegmentCanvas(ViewCanvas):
    def __init__(self) -> None:
        super().__init__()
        self.mode = "rect"
        self.win = Rect(0.0, 0.0, 10.0, 10.0)
        self.poly = [list(p) for p in DEFAULT_POLYGON]
        self.segments = []
        self.algorithm = "Сазерленд-Коэн"
        self.results = []
        self._last = (0.0, 0.0)
        self.fit(-5.0, -5.0, 16.0, 16.0)
        self.recompute()

    def poly_window(self):
        if self.mode == "poly":
            return ConvexWindow([tuple(p) for p in self.poly])
        return ConvexWindow.from_rect(self.win)

    def recompute(self) -> None:
        window = self.poly_window()
        self.results = [run_algorithm(self.algorithm, seg, self.win, window) for seg in self.segments]

    def handles(self) -> list:
        items = []
        for i, seg in enumerate(self.segments):
            items.append((("s", i, 0), seg[0], seg[1]))
            items.append((("s", i, 1), seg[2], seg[3]))
        if self.mode == "rect":
            for k, (x, y) in enumerate(self.win.corners()):
                items.append((("c", k), x, y))
        else:
            for k, (x, y) in enumerate(self.poly):
                items.append((("v", k), x, y))
        return items

    def body_hit(self, x: float, y: float):
        if self.mode == "rect" and self.win.contains(x, y):
            return ("wb",)
        if self.mode == "poly":
            ring = [tuple(p) for p in self.poly]
            if locate(x, y, ring) >= 0:
                return ("wb",)
        return None

    def on_press(self, key, x: float, y: float) -> None:
        self._last = (x, y)

    def on_drag(self, key, x: float, y: float) -> None:
        kind = key[0]
        if kind == "s":
            seg = self.segments[key[1]]
            seg[2 * key[2]] = x
            seg[2 * key[2] + 1] = y
        elif kind == "c":
            corners = self.win.corners()
            fixed = corners[(key[1] + 2) % 4]
            self.win = Rect(fixed[0], fixed[1], x, y)
        elif kind == "v":
            trial = [list(p) for p in self.poly]
            trial[key[1]] = [x, y]
            if is_convex([tuple(p) for p in trial]):
                self.poly = trial
        elif kind == "wb":
            dx = x - self._last[0]
            dy = y - self._last[1]
            if self.mode == "rect":
                self.win = Rect(self.win.xmin + dx, self.win.ymin + dy, self.win.xmax + dx, self.win.ymax + dy)
            else:
                self.poly = [[px + dx, py + dy] for px, py in self.poly]
            self._last = (x, y)
        self.recompute()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect_widget(), QColor(245, 245, 245))
        self.draw_axes(painter)
        painter.setClipRect(self.plot_rect())
        if self.mode == "rect":
            tl = self.to_screen(self.win.xmin, self.win.ymax)
            br = self.to_screen(self.win.xmax, self.win.ymin)
            painter.setBrush(QColor(230, 126, 34, 35))
            painter.setPen(QPen(WINDOW_COLOR, 2.5))
            painter.drawRect(QRectF(tl, br))
        else:
            painter.setBrush(QColor(230, 126, 34, 35))
            painter.setPen(QPen(WINDOW_COLOR, 2.5))
            painter.drawPolygon(QPolygonF([self.to_screen(x, y) for x, y in self.poly]))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(SEGMENT_COLOR, 1.5))
        for seg in self.segments:
            a = self.to_screen(seg[0], seg[1])
            b = self.to_screen(seg[2], seg[3])
            painter.drawLine(QLineF(a, b))
        painter.setPen(QPen(VISIBLE_COLOR, 4.0))
        for res in self.results:
            if res is None:
                continue
            a = self.to_screen(res[0], res[1])
            b = self.to_screen(res[2], res[3])
            if abs(a.x() - b.x()) < 1e-6 and abs(a.y() - b.y()) < 1e-6:
                painter.setBrush(VISIBLE_COLOR)
                painter.drawEllipse(a, 4, 4)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            else:
                painter.drawLine(QLineF(a, b))
        painter.setPen(QPen(QColor(30, 30, 30), 1))
        painter.setBrush(QColor(255, 255, 255))
        for _, x, y in self.handles():
            painter.drawEllipse(self.to_screen(x, y), 4, 4)
        painter.end()

    def rect_widget(self) -> QRectF:
        return QRectF(0, 0, self.width(), self.height())


class SegmentsTab(QWidget):
    def __init__(self, status: QLabel, mode: str) -> None:
        super().__init__()
        self._status = status
        self._mode = mode
        self.canvas = SegmentCanvas()
        self.canvas.mode = mode
        self.canvas.algorithm = RECT_ALGORITHMS[0] if mode == "rect" else POLY_ALGORITHMS[0]
        self.canvas.changed.connect(self._refresh_info)

        self._algorithm = QComboBox()
        self._algorithm.addItems(RECT_ALGORITHMS if mode == "rect" else POLY_ALGORITHMS)
        self._algorithm.currentTextChanged.connect(self._on_algorithm)

        self._count = QSpinBox()
        self._count.setRange(1, 5000)
        self._count.setValue(12)

        form = QFormLayout()
        form.addRow("Алгоритм", self._algorithm)
        form.addRow("Число отрезков", self._count)

        random_button = QPushButton("Случайные отрезки")
        random_button.clicked.connect(self._random)
        cases_button = QPushButton("Вырожденные тест-кейсы")
        cases_button.clicked.connect(self._load_cases)
        open_button = QPushButton("Открыть файл")
        open_button.clicked.connect(self._open)
        save_button = QPushButton("Сохранить файл")
        save_button.clicked.connect(self._save)
        fit_button = QPushButton("Показать всё")
        fit_button.clicked.connect(self._fit_all)

        box = QGroupBox("Данные")
        box_layout = QVBoxLayout(box)
        box_layout.addLayout(form)
        for button in (random_button, cases_button, open_button, save_button, fit_button):
            box_layout.addWidget(button)

        self._info = QPlainTextEdit()
        self._info.setReadOnly(True)
        font = self._info.font()
        font.setFamily("Consolas")
        self._info.setFont(font)

        hint = QLabel(
            "Перетаскивайте концы отрезков, углы и тело окна левой кнопкой. "
            "Колесо мыши — масштаб, правая кнопка — сдвиг. "
            "Оранжевый — окно, синий — исходные отрезки, зелёный — видимые части."
        )
        hint.setWordWrap(True)

        side = QVBoxLayout()
        side.addWidget(box)
        side.addWidget(hint)
        side.addWidget(QLabel("Результаты и операции"))
        side.addWidget(self._info, 1)
        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(380)

        layout = QHBoxLayout(self)
        layout.addWidget(side_widget)
        layout.addWidget(self.canvas, 1)
        self._random()

    def _on_algorithm(self, name: str) -> None:
        self.canvas.algorithm = name
        self.canvas.recompute()
        self.canvas.update()
        self._refresh_info()

    def _random(self) -> None:
        rnd = random.Random()
        canvas = self.canvas
        if canvas.mode == "rect":
            x0, y0, x1, y1 = canvas.win.xmin - 8, canvas.win.ymin - 8, canvas.win.xmax + 8, canvas.win.ymax + 8
        else:
            xs = [p[0] for p in canvas.poly]
            ys = [p[1] for p in canvas.poly]
            x0, y0, x1, y1 = min(xs) - 6, min(ys) - 6, max(xs) + 6, max(ys) + 6
        canvas.segments = [
            [round(rnd.uniform(x0, x1), 2), round(rnd.uniform(y0, y1), 2), round(rnd.uniform(x0, x1), 2), round(rnd.uniform(y0, y1), 2)]
            for _ in range(self._count.value())
        ]
        canvas.recompute()
        canvas.update()
        self._refresh_info()

    def _load_cases(self) -> None:
        if self.canvas.mode != "rect":
            QMessageBox.information(self, "Тест-кейсы", "Тест-кейсы заданы для окна (0, 0) – (10, 10). Откройте вкладку с прямоугольным окном.")
            return
        self.canvas.win = Rect(WINDOW.xmin, WINDOW.ymin, WINDOW.xmax, WINDOW.ymax)
        self.canvas.segments = [[float(v) for v in case[2]] for case in SEGMENT_CASES]
        self.canvas.recompute()
        self._fit_all()
        self._refresh_info()

    def _open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Открыть файл", "", "Текстовые файлы (*.txt);;Все файлы (*)")
        if not path:
            return
        try:
            segments, rect = read_segments_file(path)
        except (ValueError, IndexError, OSError) as error:
            QMessageBox.warning(self, "Ошибка чтения", str(error))
            return
        self.canvas.segments = [list(s) for s in segments]
        if self.canvas.mode == "rect":
            self.canvas.win = rect
        self.canvas.recompute()
        self._fit_all()
        self._refresh_info()

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить файл", "segments.txt", "Текстовые файлы (*.txt)")
        if path:
            write_segments_file(path, [tuple(s) for s in self.canvas.segments], self.canvas.win)

    def _fit_all(self) -> None:
        canvas = self.canvas
        xs = [p for s in canvas.segments for p in (s[0], s[2])]
        ys = [p for s in canvas.segments for p in (s[1], s[3])]
        if canvas.mode == "rect":
            xs += [canvas.win.xmin, canvas.win.xmax]
            ys += [canvas.win.ymin, canvas.win.ymax]
        else:
            xs += [p[0] for p in canvas.poly]
            ys += [p[1] for p in canvas.poly]
        canvas.fit(min(xs), min(ys), max(xs), max(ys))

    def _refresh_info(self) -> None:
        canvas = self.canvas
        stats = OpCounter()
        window = canvas.poly_window()
        lines = []
        for i, seg in enumerate(canvas.segments):
            res = run_algorithm(canvas.algorithm, seg, canvas.win, window, stats)
            if i < 60:
                text = "вне окна" if res is None else "(%.3f; %.3f) – (%.3f; %.3f)" % res
                lines.append(f"{i + 1}: ({seg[0]:.2f}; {seg[1]:.2f}) – ({seg[2]:.2f}; {seg[3]:.2f}) → {text}")
        if len(canvas.segments) > 60:
            lines.append(f"... показано 60 из {len(canvas.segments)}")
        visible = sum(1 for r in canvas.results if r is not None)
        lines.append("")
        lines.append(f"Видимых отрезков: {visible} из {len(canvas.segments)}")
        lines.append(f"Операции ({canvas.algorithm}): умн. {stats.mul}, дел. {stats.div}, слож. {stats.add}, сравн. {stats.cmp}")
        self._info.setPlainText("\n".join(lines))
        self._status.setText(f"{canvas.algorithm}: видимых отрезков {visible} из {len(canvas.segments)}")
