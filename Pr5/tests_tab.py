from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from polygon_clip import total_area, weiler_atherton
from segment_clip import ConvexWindow, cohen_sutherland, cyrus_beck, liang_barsky
from test_cases import POLYGON_CASES, SEGMENT_CASES, WINDOW

GOOD = QColor(200, 235, 205)
BAD = QColor(245, 200, 200)


def fmt(res) -> str:
    if res is None:
        return "вне окна"
    return "(%.3g; %.3g) – (%.3g; %.3g)" % tuple(res)


def same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return all(abs(p - q) <= 1e-6 for p, q in zip(a, b))


class TestsTab(QWidget):
    def __init__(self, status: QLabel) -> None:
        super().__init__()
        self._status = status
        self._segments = QTableWidget(0, 8)
        self._segments.setHorizontalHeaderLabels(
            ["Маркер", "Случай", "Отрезок", "Ожидание", "Сазерленд-Коэн", "Лианг-Барски", "Сайрус-Бек", "Итог"]
        )
        self._polygons = QTableWidget(0, 6)
        self._polygons.setHorizontalHeaderLabels(["Маркер", "Случай", "Ожидаемая площадь", "Получено", "Колец", "Итог"])
        for table in (self._segments, self._polygons):
            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        run = QPushButton("Запустить тест-кейсы")
        run.clicked.connect(self.run_all)
        layout = QVBoxLayout(self)
        layout.addWidget(run)
        layout.addWidget(QLabel("Отрезки, окно (0, 0) – (10, 10), ε = 1e-7"))
        layout.addWidget(self._segments, 3)
        layout.addWidget(QLabel("Многоугольники, алгоритм Уайлера-Атертона"))
        layout.addWidget(self._polygons, 2)
        self.run_all()

    def _put(self, table, row, col, text, color=None) -> None:
        item = QTableWidgetItem(text)
        if color is not None:
            item.setBackground(color)
        table.setItem(row, col, item)

    def run_all(self) -> None:
        window = ConvexWindow.from_rect(WINDOW)
        self._segments.setRowCount(len(SEGMENT_CASES))
        passed = 0
        for row, (marker, title, seg, expected) in enumerate(SEGMENT_CASES):
            results = [
                cohen_sutherland(*seg, WINDOW),
                liang_barsky(*seg, WINDOW),
                cyrus_beck(*seg, window),
            ]
            ok = all(same(r, expected) for r in results)
            passed += ok
            self._put(self._segments, row, 0, marker)
            self._put(self._segments, row, 1, title)
            self._put(self._segments, row, 2, fmt(seg))
            self._put(self._segments, row, 3, fmt(expected))
            for i, res in enumerate(results):
                self._put(self._segments, row, 4 + i, fmt(res), GOOD if same(res, expected) else BAD)
            self._put(self._segments, row, 7, "пройден" if ok else "ошибка", GOOD if ok else BAD)
        self._polygons.setRowCount(len(POLYGON_CASES))
        poly_passed = 0
        for row, (marker, title, rings, clip, area, pieces) in enumerate(POLYGON_CASES):
            result = weiler_atherton(rings, clip.corners())
            got = total_area(result)
            ok = abs(got - area) <= 1e-6 and len(result) == pieces
            poly_passed += ok
            self._put(self._polygons, row, 0, marker)
            self._put(self._polygons, row, 1, title)
            self._put(self._polygons, row, 2, f"{area:g}")
            self._put(self._polygons, row, 3, f"{got:.6g}")
            self._put(self._polygons, row, 4, f"{len(result)} (ожид. {pieces})")
            self._put(self._polygons, row, 5, "пройден" if ok else "ошибка", GOOD if ok else BAD)
        self._status.setText(
            f"Тест-кейсы: отрезки {passed}/{len(SEGMENT_CASES)}, многоугольники {poly_passed}/{len(POLYGON_CASES)}"
        )
