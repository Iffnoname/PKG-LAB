from PySide6.QtWidgets import QLabel, QMainWindow, QTabWidget

from bench_tab import BenchTab
from bigdata_tab import BigDataTab
from polygons_tab import PolygonsTab
from segments_tab import SegmentsTab
from tests_tab import TestsTab


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Лабораторная работа 5. Алгоритмы отсечения")
        self.resize(1400, 860)
        self._status = QLabel("Готово")
        self.statusBar().addWidget(self._status, 1)
        tabs = QTabWidget()
        tabs.addTab(SegmentsTab(self._status, "rect"), "Отрезки: прямоугольное окно")
        tabs.addTab(SegmentsTab(self._status, "poly"), "Отрезки: выпуклый многоугольник")
        tabs.addTab(PolygonsTab(self._status), "Многоугольники")
        tabs.addTab(BigDataTab(self._status), "Большие данные")
        tabs.addTab(BenchTab(), "Стресс-тест")
        tabs.addTab(TestsTab(self._status), "Тест-кейсы")
        self.setCentralWidget(tabs)
