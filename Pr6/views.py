from math import ceil, floor, log10
from time import perf_counter

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from linalg import orthographic
from renderer import project_points, render_solid, visible_edges

AXIS_COLORS = {"x": QColor(214, 48, 49), "y": QColor(39, 174, 96), "z": QColor(41, 98, 255)}
AXIS_LENGTH = 160.0
MODES = [
    "Каркас (без отсечения)",
    "Каркас + Back-Face Culling",
    "Грани: только Back-Face Culling",
    "Грани: Z-буфер + Ламберт",
]


def nice_step(raw):
    if raw <= 0:
        return 1.0
    exponent = floor(log10(raw))
    base = 10.0 ** exponent
    for factor in (1.0, 2.0, 5.0, 10.0):
        if factor * base >= raw:
            return factor * base
    return 10.0 * base


class PerspectiveView(QWidget):
    camera_changed = Signal()

    def __init__(self, scene) -> None:
        super().__init__()
        self.scene = scene
        self.mode = 3
        self.render_scale = 1.0
        self.show_world_axes = True
        self.last_frame_ms = 0.0
        self.last_stats = {"drawn": 0, "culled": 0}
        self._buffer = b""
        self._last_pos = None
        self.setMinimumSize(320, 260)

    def _project_overlay(self, points, pv, w, h):
        return project_points(points, pv, w, h)

    def paintEvent(self, event) -> None:
        t0 = perf_counter()
        w = max(2, self.width())
        h = max(2, self.height())
        scene = self.scene
        camera = scene.camera
        world = scene.world()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self.mode >= 2:
            rw = max(2, int(w * self.render_scale))
            rh = max(2, int(h * self.render_scale))
            image, stats = render_solid(world, camera, scene.light, rw, rh, use_zbuffer=(self.mode == 3), cull=True)
            self.last_stats = stats
            self._buffer = image.tobytes()
            qimage = QImage(self._buffer, rw, rh, rw * 3, QImage.Format.Format_RGB888)
            painter.drawImage(QRectF(0, 0, w, h), qimage)
        else:
            painter.fillRect(0, 0, w, h, QColor(250, 250, 252))
            lines = visible_edges(world, camera, w, h, cull=(self.mode == 1))
            painter.setPen(QPen(QColor(30, 60, 120), 1.2))
            painter.drawLines([QLineF(a, b, c, d) for a, b, c, d in lines])
            self.last_stats = {"drawn": len(lines), "culled": 0}
        pv = camera.projection_matrix(w / float(h)) @ camera.view_matrix()
        if self.show_world_axes:
            origin = (0.0, 0.0, 0.0)
            tips = [(AXIS_LENGTH, 0.0, 0.0), (0.0, AXIS_LENGTH, 0.0), (0.0, 0.0, AXIS_LENGTH)]
            pts = self._project_overlay([origin] + tips, pv, w, h)
            if pts[0] is not None:
                for key, tip in zip("xyz", pts[1:]):
                    if tip is None:
                        continue
                    painter.setPen(QPen(AXIS_COLORS[key], 2.0))
                    painter.drawLine(QLineF(pts[0][0], pts[0][1], tip[0], tip[1]))
                    painter.drawText(QPointF(tip[0] + 4, tip[1] - 4), key.upper())
        if scene.show_axis:
            pts = self._project_overlay([scene.axis_p1, scene.axis_p2], pv, w, h)
            if pts[0] is not None and pts[1] is not None:
                dx = pts[1][0] - pts[0][0]
                dy = pts[1][1] - pts[0][1]
                norm = (dx * dx + dy * dy) ** 0.5 or 1.0
                ext = 40.0
                a = QPointF(pts[0][0] - dx / norm * ext, pts[0][1] - dy / norm * ext)
                b = QPointF(pts[1][0] + dx / norm * ext, pts[1][1] + dy / norm * ext)
                pen = QPen(QColor(200, 30, 160), 2.2)
                pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawLine(QLineF(a, b))
                painter.setPen(QPen(QColor(200, 30, 160), 1))
                painter.drawText(QPointF(pts[0][0] + 6, pts[0][1] - 6), "P1")
                painter.drawText(QPointF(pts[1][0] + 6, pts[1][1] - 6), "P2")
        light = self._project_overlay([scene.light], pv, w, h)[0]
        if light is not None:
            painter.setPen(QPen(QColor(230, 160, 0), 1.5))
            painter.setBrush(QColor(255, 220, 90))
            painter.drawEllipse(QPointF(light[0], light[1]), 5, 5)
        painter.setPen(QPen(QColor(40, 40, 40), 1))
        font = QFont()
        font.setPointSize(9)
        painter.setFont(font)
        painter.drawText(QPointF(8, 16), f"Перспектива: {MODES[self.mode]}")
        painter.drawText(QPointF(8, h - 8), f"Граней отрисовано {self.last_stats['drawn']}, отброшено {self.last_stats['culled']}")
        painter.end()
        self.last_frame_ms = (perf_counter() - t0) * 1000.0

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_pos = (event.position().x(), event.position().y())

    def mouseMoveEvent(self, event) -> None:
        if self._last_pos is None:
            return
        x = event.position().x()
        y = event.position().y()
        camera = self.scene.camera
        camera.yaw_deg -= (x - self._last_pos[0]) * 0.5
        camera.pitch_deg = max(-89.0, min(89.0, camera.pitch_deg + (y - self._last_pos[1]) * 0.5))
        self._last_pos = (x, y)
        self.camera_changed.emit()
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._last_pos = None

    def wheelEvent(self, event) -> None:
        camera = self.scene.camera
        step = 1 if event.angleDelta().y() > 0 else -1
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            camera.fov_deg = max(10.0, min(120.0, camera.fov_deg - 3.0 * step))
        else:
            camera.distance = max(60.0, min(3000.0, camera.distance * (0.9 if step > 0 else 1.1)))
        self.camera_changed.emit()
        self.update()


class OrthoView(QWidget):
    def __init__(self, scene, plane: str, title: str) -> None:
        super().__init__()
        self.scene = scene
        self.plane = plane
        self.title = title
        self.setMinimumSize(260, 220)

    def _axes(self):
        if self.plane == "xy":
            return "x", "y"
        if self.plane == "xz":
            return "x", "z"
        return "y", "z"

    def paintEvent(self, event) -> None:
        w = max(2, self.width())
        h = max(2, self.height())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(0, 0, w, h, QColor(252, 252, 253))
        scene = self.scene
        world = scene.world()
        proj = orthographic(self.plane)
        flat = [proj.apply(p[0], p[1], p[2]) for p in world.points]
        us = [p[0] for p in flat]
        vs = [p[1] for p in flat]
        margin = 34
        bw = max(max(us) - min(us), 1e-6)
        bh = max(max(vs) - min(vs), 1e-6)
        s = min((w - 2 * margin) / bw, (h - 2 * margin) / bh)
        cu = (max(us) + min(us)) / 2.0
        cv = (max(vs) + min(vs)) / 2.0

        def to_screen(u, v):
            return QPointF(w / 2.0 + (u - cu) * s, h / 2.0 - (v - cv) * s)

        step = nice_step(46.0 / s)
        u_min = cu - (w / 2.0) / s
        u_max = cu + (w / 2.0) / s
        v_min = cv - (h / 2.0) / s
        v_max = cv + (h / 2.0) / s
        painter.setPen(QPen(QColor(226, 226, 230), 1))
        k = ceil(u_min / step)
        while k * step <= u_max:
            p = to_screen(k * step, 0.0)
            painter.drawLine(QLineF(p.x(), 0, p.x(), h))
            k += 1
        k = ceil(v_min / step)
        while k * step <= v_max:
            p = to_screen(0.0, k * step)
            painter.drawLine(QLineF(0, p.y(), w, p.y()))
            k += 1
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(QPen(QColor(90, 90, 90), 1))
        k = ceil(u_min / step)
        while k * step <= u_max:
            p = to_screen(k * step, v_min)
            painter.drawText(QRectF(p.x() - 22, h - 16, 44, 14), Qt.AlignmentFlag.AlignCenter, f"{k * step:g}")
            k += 1
        k = ceil(v_min / step)
        while k * step <= v_max:
            p = to_screen(u_min, k * step)
            painter.drawText(QRectF(2, p.y() - 7, 36, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{k * step:g}")
            k += 1
        a_u, a_v = self._axes()
        if u_min <= 0.0 <= u_max:
            p = to_screen(0.0, 0.0)
            painter.setPen(QPen(AXIS_COLORS[a_v], 2.0))
            painter.drawLine(QLineF(p.x(), h - 18, p.x(), 6))
            painter.drawText(QPointF(p.x() + 6, 16), a_v.upper())
        if v_min <= 0.0 <= v_max:
            p = to_screen(0.0, 0.0)
            painter.setPen(QPen(AXIS_COLORS[a_u], 2.0))
            painter.drawLine(QLineF(38, p.y(), w - 6, p.y()))
            painter.drawText(QPointF(w - 18, p.y() - 6), a_u.upper())
        painter.setPen(QPen(QColor(30, 60, 120), 1.1))
        lines = []
        for a, b in world.edges:
            pa = to_screen(flat[a][0], flat[a][1])
            pb = to_screen(flat[b][0], flat[b][1])
            lines.append(QLineF(pa, pb))
        painter.drawLines(lines)
        if scene.show_axis:
            q1 = proj.apply(scene.axis_p1[0], scene.axis_p1[1], scene.axis_p1[2])
            q2 = proj.apply(scene.axis_p2[0], scene.axis_p2[1], scene.axis_p2[2])
            pen = QPen(QColor(200, 30, 160), 2.0)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawLine(QLineF(to_screen(q1[0], q1[1]), to_screen(q2[0], q2[1])))
        painter.setPen(QPen(QColor(40, 40, 40), 1))
        font.setPointSize(9)
        painter.setFont(font)
        painter.drawText(QPointF(8, 16), f"{self.title}, шаг сетки {step:g}")
        painter.setPen(QPen(QColor(60, 60, 60), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(0, 0, w - 1, h - 1))
        painter.end()

