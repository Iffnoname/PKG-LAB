import random

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from linalg import (
    identity,
    rotation_axis_rodrigues,
    rotation_x,
    rotation_y,
    rotation_z,
    scaling,
    translation,
)
from scene import DEFAULT_LIGHT, DEFAULT_P1, DEFAULT_P2, Scene
from views import MODES, OrthoView, PerspectiveView


def dspin(low, high, value, step=1.0, decimals=2):
    spin = QDoubleSpinBox()
    spin.setRange(low, high)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setValue(value)
    return spin


def row_of(*widgets):
    box = QHBoxLayout()
    for widget in widgets:
        box.addWidget(widget)
    return box


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Лабораторная работа 6. Процедурная 3D-деталь")
        self.resize(1500, 920)
        self.scene = Scene(1, 1)
        self._anim_matrix = None
        self._anim_frames = 0

        self.perspective = PerspectiveView(self.scene)
        self.front = OrthoView(self.scene, "xy", "Спереди (Oxy)")
        self.top = OrthoView(self.scene, "xz", "Сверху (Oxz)")
        self.side = OrthoView(self.scene, "yz", "Сбоку (Oyz)")
        self.perspective.camera_changed.connect(self._update_status)

        grid = QGridLayout()
        grid.addWidget(self.perspective, 0, 0)
        grid.addWidget(self.front, 0, 1)
        grid.addWidget(self.top, 1, 0)
        grid.addWidget(self.side, 1, 1)
        views = QWidget()
        views.setLayout(grid)

        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(self._build_generation())
        panel_layout.addWidget(self._build_transforms())
        panel_layout.addWidget(self._build_display())
        panel_layout.addWidget(self._build_matrix())
        panel_layout.addWidget(self._build_info())
        panel_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(430)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(scroll)
        layout.addWidget(views, 1)
        self.setCentralWidget(central)

        self._status = QLabel("")
        self.statusBar().addWidget(self._status, 1)
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)
        self._refresh()

    def _build_generation(self):
        box = QGroupBox("Генерация детали")
        form = QFormLayout(box)
        self._seed = QSpinBox()
        self._seed.setRange(0, 2147483647)
        self._seed.setValue(1)
        self._layers = QSpinBox()
        self._layers.setRange(1, 64)
        self._layers.setValue(1)
        generate = QPushButton("Сгенерировать")
        generate.clicked.connect(self._on_generate)
        random_seed = QPushButton("Случайный Seed")
        random_seed.clicked.connect(self._on_random_seed)
        form.addRow("Seed", self._seed)
        form.addRow("Слоёв по оси Z", self._layers)
        form.addRow(row_of(generate, random_seed))
        self._params = QLabel("")
        self._params.setWordWrap(True)
        form.addRow(self._params)
        return box

    def _build_transforms(self):
        box = QGroupBox("Преобразования (каждое умножается слева на текущую матрицу)")
        layout = QVBoxLayout(box)

        self._t = [dspin(-1000, 1000, v, 5.0) for v in (20.0, 0.0, 0.0)]
        apply_t = QPushButton("Перенос")
        apply_t.clicked.connect(self._apply_translation)
        layout.addLayout(row_of(QLabel("Δx Δy Δz"), *self._t, apply_t))

        self._s = [dspin(-20, 20, 1.0, 0.1, 3) for _ in range(3)]
        apply_s = QPushButton("Масштаб")
        apply_s.clicked.connect(self._apply_scaling)
        layout.addLayout(row_of(QLabel("Sx Sy Sz"), *self._s, apply_s))

        self._angle = dspin(-360, 360, 30.0, 5.0)
        buttons = []
        for axis in ("x", "y", "z"):
            button = QPushButton(f"Ось O{axis}")
            button.clicked.connect(lambda checked=False, a=axis: self._apply_axis_rotation(a))
            buttons.append(button)
        layout.addLayout(row_of(QLabel("Угол, °"), self._angle, *buttons))

        self._p1 = [dspin(-1000, 1000, v, 5.0) for v in DEFAULT_P1]
        self._p2 = [dspin(-1000, 1000, v, 5.0) for v in DEFAULT_P2]
        for spin in self._p1 + self._p2:
            spin.valueChanged.connect(self._on_axis_changed)
        layout.addLayout(row_of(QLabel("P1"), *self._p1))
        layout.addLayout(row_of(QLabel("P2"), *self._p2))
        self._theta = dspin(-360, 360, 30.0, 5.0)
        rotate = QPushButton("Повернуть вокруг P1P2")
        rotate.clicked.connect(self._apply_arbitrary_rotation)
        layout.addLayout(row_of(QLabel("θ, °"), self._theta, rotate))

        self._show_axis = QCheckBox("Показывать ось P1P2")
        self._show_axis.setChecked(True)
        self._show_axis.toggled.connect(self._on_show_axis)
        self._animate = QCheckBox("Вращать вокруг оси")
        self._animate.toggled.connect(self._on_animate)
        self._speed = dspin(-20, 20, 2.0, 0.5)
        layout.addLayout(row_of(self._show_axis, self._animate, QLabel("°/кадр"), self._speed))

        reset = QPushButton("Сброс преобразований")
        reset.clicked.connect(self._on_reset)
        layout.addWidget(reset)
        return box

    def _build_display(self):
        box = QGroupBox("Отображение и свет")
        form = QFormLayout(box)
        self._mode = QComboBox()
        self._mode.addItems(MODES)
        self._mode.setCurrentIndex(3)
        self._mode.currentIndexChanged.connect(self._on_mode)
        self._resolution = QComboBox()
        self._resolution.addItems(["100 %", "50 %", "25 %"])
        self._resolution.currentIndexChanged.connect(self._on_resolution)
        form.addRow("Режим", self._mode)
        form.addRow("Разрешение рендера", self._resolution)
        self._light = [dspin(-2000, 2000, v, 25.0, 0) for v in DEFAULT_LIGHT]
        for spin in self._light:
            spin.valueChanged.connect(self._on_light)
        form.addRow(row_of(QLabel("Свет X Y Z"), *self._light))
        hint = QLabel(
            "Мышь в перспективном окне: левая кнопка — облёт камеры, колесо — приближение, "
            "Ctrl + колесо — угол обзора."
        )
        hint.setWordWrap(True)
        form.addRow(hint)
        return box

    def _build_matrix(self):
        box = QGroupBox("Результирующая матрица модели M (4×4)")
        layout = QVBoxLayout(box)
        self._table = QTableWidget(4, 4)
        self._table.horizontalHeader().setVisible(False)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setFixedHeight(128)
        self._history = QListWidget()
        self._history.setFixedHeight(90)
        layout.addWidget(self._table)
        layout.addWidget(QLabel("Применённые преобразования (по порядку)"))
        layout.addWidget(self._history)
        return box

    def _build_info(self):
        box = QGroupBox("Информационная панель")
        layout = QVBoxLayout(box)
        self._info = QPlainTextEdit()
        self._info.setReadOnly(True)
        self._info.setFixedHeight(230)
        layout.addWidget(self._info)
        return box

    def _vec(self, spins):
        return tuple(spin.value() for spin in spins)

    def _on_generate(self) -> None:
        self._stop_animation()
        self.scene.generate(self._seed.value(), self._layers.value())
        self._refresh()

    def _on_random_seed(self) -> None:
        self._seed.setValue(random.randint(0, 2147483647))
        self._on_generate()

    def _apply_translation(self) -> None:
        dx, dy, dz = self._vec(self._t)
        self.scene.apply(f"Перенос ({dx:g}, {dy:g}, {dz:g})", translation(dx, dy, dz))
        self._refresh()

    def _apply_scaling(self) -> None:
        sx, sy, sz = self._vec(self._s)
        self.scene.apply(f"Масштаб ({sx:g}, {sy:g}, {sz:g})", scaling(sx, sy, sz))
        self._refresh()

    def _apply_axis_rotation(self, axis: str) -> None:
        angle = self._angle.value()
        matrix = {"x": rotation_x, "y": rotation_y, "z": rotation_z}[axis](angle)
        self.scene.apply(f"Поворот вокруг O{axis} на {angle:g}°", matrix)
        self._refresh()

    def _axis_points(self):
        return self._vec(self._p1), self._vec(self._p2)

    def _apply_arbitrary_rotation(self) -> None:
        p1, p2 = self._axis_points()
        theta = self._theta.value()
        try:
            matrix = rotation_axis_rodrigues(p1, p2, theta)
        except ValueError:
            QMessageBox.warning(self, "Ось", "Точки P1 и P2 совпадают")
            return
        self.scene.apply(f"Поворот вокруг P1P2 на {theta:g}°", matrix)
        self._refresh()

    def _on_axis_changed(self) -> None:
        self.scene.axis_p1, self.scene.axis_p2 = self._axis_points()
        self._update_views()

    def _on_show_axis(self, checked: bool) -> None:
        self.scene.show_axis = checked
        self._update_views()

    def _on_animate(self, checked: bool) -> None:
        if checked:
            p1, p2 = self._axis_points()
            if p1 == p2:
                self._animate.setChecked(False)
                QMessageBox.warning(self, "Ось", "Точки P1 и P2 совпадают")
                return
            self._anim_matrix = identity()
            self._anim_frames = 0
            self._timer.start()
        else:
            self._stop_animation()

    def _stop_animation(self) -> None:
        self._timer.stop()
        if self._animate.isChecked():
            self._animate.blockSignals(True)
            self._animate.setChecked(False)
            self._animate.blockSignals(False)
        if self._anim_matrix is not None and self._anim_frames > 0:
            self.scene.history.append((f"Анимация вокруг P1P2, кадров {self._anim_frames}", self._anim_matrix))
        self._anim_matrix = None
        self._anim_frames = 0
        self._refresh()

    def _on_tick(self) -> None:
        p1, p2 = self._axis_points()
        step = rotation_axis_rodrigues(p1, p2, self._speed.value())
        self.scene.model = step @ self.scene.model
        self.scene._world = None
        self._anim_matrix = step @ self._anim_matrix
        self._anim_frames += 1
        self._update_views()
        self._fill_matrix()
        if self._anim_frames % 8 == 0:
            self._fill_info()
        self._update_status()

    def _on_reset(self) -> None:
        self._stop_animation()
        self.scene.reset()
        self._refresh()

    def _on_mode(self, index: int) -> None:
        self.perspective.mode = index
        self.perspective.update()

    def _on_resolution(self, index: int) -> None:
        self.perspective.render_scale = (1.0, 0.5, 0.25)[index]
        self.perspective.update()

    def _on_light(self) -> None:
        self.scene.light = self._vec(self._light)
        self.perspective.update()

    def _update_views(self) -> None:
        for view in (self.perspective, self.front, self.top, self.side):
            view.update()

    def _fill_matrix(self) -> None:
        for i, row in enumerate(self.scene.model.m):
            for j, value in enumerate(row):
                item = QTableWidgetItem(f"{value:.4f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self._table.setItem(i, j, item)

    def _fill_info(self) -> None:
        info = self.scene.info()
        p = info["params"]
        c = info["center"]
        verdict = "выполняется" if info["euler"] == 0 else "НАРУШЕНА"
        lines = [
            f"V = {info['vertices']}, E = {info['edges']}, F = {info['faces']}",
            f"V − E + F = {info['vertices'] - info['edges'] + info['faces']}  (g = 1: ожидается 0, {verdict})",
            f"Поверхность замкнута и ориентирована: {'да' if info['closed'] else 'нет'}",
            f"Центр масс вершин: ({c[0]:.4f}; {c[1]:.4f}; {c[2]:.4f})",
            f"Площадь поверхности: {info['area']:.3f}",
        ]
        self._info.setPlainText("\n".join(lines))
        self._params.setText(
            f"N = {p.n}, M = {p.m}, Rout = {p.r_out:g}, Rin = {p.r_in:.2f}, rhole = {p.r_hole:.2f}, "
            f"Δ = ({p.dx:.2f}; {p.dy:.2f}), H = {p.height:.2f}, α = {p.twist_deg:.2f}°, k = {p.taper:.3f}"
        )

    def _refresh(self) -> None:
        self._history.clear()
        for label, _ in self.scene.history:
            self._history.addItem(label)
        self._fill_matrix()
        self._fill_info()
        self._update_views()
        self._update_status()

    def _update_status(self) -> None:
        cam = self.scene.camera
        self._status.setText(
            f"Seed {self.scene.seed}, кадр перспективы {self.perspective.last_frame_ms:.1f} мс; "
            f"камера: yaw {cam.yaw_deg:.0f}°, pitch {cam.pitch_deg:.0f}°, расстояние {cam.distance:.0f}, FOV {cam.fov_deg:.0f}°"
        )

    def closeEvent(self, event) -> None:
        self._timer.stop()
        event.accept()
