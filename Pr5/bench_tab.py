from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from benchmark_clip import ClipBenchConfig, format_clip_report, run_clip_benchmark, save_clip_csv
from chart_widget import LineChart


class ClipWorker(QThread):
    progress = Signal(int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, config: ClipBenchConfig) -> None:
        super().__init__()
        self._config = config
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            report = run_clip_benchmark(
                self._config,
                lambda fraction, message: self.progress.emit(int(fraction * 100), message),
                lambda: self._cancel,
            )
        except Exception as error:
            self.failed.emit(str(error))
            return
        self.done.emit(report)


class BenchTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._worker = None
        self._report = None
        self._segments = QSpinBox()
        self._segments.setRange(10_000, 3_000_000)
        self._segments.setSingleStep(50_000)
        self._segments.setValue(500_000)
        self._repeats = QSpinBox()
        self._repeats.setRange(1, 10)
        self._repeats.setValue(3)
        self._start = QPushButton("Запустить")
        self._start.clicked.connect(self._on_start)
        self._cancel = QPushButton("Отмена")
        self._cancel.setEnabled(False)
        self._cancel.clicked.connect(self._on_cancel)
        self._save_csv = QPushButton("Сохранить CSV")
        self._save_csv.setEnabled(False)
        self._save_csv.clicked.connect(self._on_save_csv)
        self._save_png = QPushButton("Сохранить графики")
        self._save_png.setEnabled(False)
        self._save_png.clicked.connect(self._on_save_png)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Отрезков"))
        controls.addWidget(self._segments)
        controls.addWidget(QLabel("Прогонов"))
        controls.addWidget(self._repeats)
        controls.addWidget(self._start)
        controls.addWidget(self._cancel)
        controls.addWidget(self._save_csv)
        controls.addWidget(self._save_png)
        controls.addStretch(1)

        self._progress = QProgressBar()
        self._message = QLabel("Время отсечения окном 1200 × 800 по набору отрезков")
        self._chart_depth = LineChart()
        self._chart_density = LineChart()
        self._text = QPlainTextEdit()
        self._text.setReadOnly(True)

        grid = QGridLayout()
        grid.addWidget(self._chart_depth, 0, 0)
        grid.addWidget(self._chart_density, 0, 1)
        grid.addWidget(self._text, 1, 0, 1, 2)
        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self._progress)
        layout.addWidget(self._message)
        layout.addLayout(grid, 1)

    def _on_start(self) -> None:
        config = ClipBenchConfig(segments=self._segments.value(), repeats=self._repeats.value())
        self._worker = ClipWorker(config)
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._start.setEnabled(False)
        self._cancel.setEnabled(True)
        self._progress.setValue(0)
        self._text.clear()
        self._worker.start()

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def _on_progress(self, percent: int, message: str) -> None:
        self._progress.setValue(percent)
        self._message.setText(message)

    def _finish(self) -> None:
        self._start.setEnabled(True)
        self._cancel.setEnabled(False)
        if self._worker is not None:
            self._worker.wait()

    def _on_failed(self, message: str) -> None:
        self._finish()
        QMessageBox.critical(self, "Ошибка бенчмарка", message)

    def _on_done(self, report) -> None:
        self._finish()
        if report is None:
            self._message.setText("Остановлено")
            return
        self._report = report
        self._chart_depth.set_data("Время запроса от глубины квадродерева", "Глубина дерева", report.depth_axis, report.depth_series)
        self._chart_density.set_data("Время запроса от числа отрезков", "Число отрезков", report.density_axis, report.density_series)
        self._text.setPlainText(format_clip_report(report))
        self._save_csv.setEnabled(True)
        self._save_png.setEnabled(True)
        self._message.setText("Готово")

    def _on_save_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить CSV", "clip_benchmark.csv", "CSV (*.csv)")
        if path and self._report is not None:
            save_clip_csv(self._report, path)

    def _on_save_png(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Папка для графиков")
        if not directory:
            return
        self._chart_depth.grab().save(f"{directory}/clip_depth.png")
        self._chart_density.grab().save(f"{directory}/clip_density.png")
