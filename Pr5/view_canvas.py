from math import ceil, floor, log10

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

MARGIN_LEFT = 52
MARGIN_BOTTOM = 28
MARGIN_TOP = 10
MARGIN_RIGHT = 14
PICK_RADIUS = 9.0


def nice_step(raw: float) -> float:
    if raw <= 0:
        return 1.0
    exponent = floor(log10(raw))
    base = 10.0 ** exponent
    for factor in (1.0, 2.0, 5.0, 10.0):
        if factor * base >= raw:
            return factor * base
    return 10.0 * base


class ViewCanvas(QWidget):
    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.scale = 20.0
        self.origin_x = 0.0
        self.origin_y = 0.0
        self._pan_from = None
        self._drag = None
        self._fitted = False
        self.setMouseTracking(True)
        self.setMinimumSize(520, 420)

    def plot_rect(self) -> QRectF:
        return QRectF(MARGIN_LEFT, MARGIN_TOP, self.width() - MARGIN_LEFT - MARGIN_RIGHT, self.height() - MARGIN_TOP - MARGIN_BOTTOM)

    def to_screen(self, x: float, y: float) -> QPointF:
        return QPointF(self.origin_x + x * self.scale, self.origin_y - y * self.scale)

    def to_world(self, sx: float, sy: float):
        return (sx - self.origin_x) / self.scale, (self.origin_y - sy) / self.scale

    def fit(self, xmin: float, ymin: float, xmax: float, ymax: float) -> None:
        rect = self.plot_rect()
        width = max(xmax - xmin, 1e-6)
        height = max(ymax - ymin, 1e-6)
        self.scale = min(rect.width() / width, rect.height() / height) * 0.9
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        self.origin_x = rect.center().x() - cx * self.scale
        self.origin_y = rect.center().y() + cy * self.scale
        self._fitted = True
        self.update()

    def resizeEvent(self, event) -> None:
        if not self._fitted:
            rect = self.plot_rect()
            self.origin_x = rect.center().x()
            self.origin_y = rect.center().y()
        super().resizeEvent(event)

    def draw_axes(self, painter: QPainter) -> None:
        rect = self.plot_rect()
        painter.save()
        painter.setClipRect(rect)
        painter.fillRect(rect, QColor(255, 255, 255))
        x_left, y_top = self.to_world(rect.left(), rect.top())
        x_right, y_bottom = self.to_world(rect.right(), rect.bottom())
        step = nice_step(60.0 / self.scale)
        grid_pen = QPen(QColor(225, 225, 225), 1)
        painter.setPen(grid_pen)
        x = ceil(x_left / step) * step
        while x <= x_right:
            p = self.to_screen(x, 0.0)
            painter.drawLine(QPointF(p.x(), rect.top()), QPointF(p.x(), rect.bottom()))
            x += step
        y = ceil(y_bottom / step) * step
        while y <= y_top:
            p = self.to_screen(0.0, y)
            painter.drawLine(QPointF(rect.left(), p.y()), QPointF(rect.right(), p.y()))
            y += step
        painter.setPen(QPen(QColor(120, 120, 120), 1.6))
        origin = self.to_screen(0.0, 0.0)
        painter.drawLine(QPointF(rect.left(), origin.y()), QPointF(rect.right(), origin.y()))
        painter.drawLine(QPointF(origin.x(), rect.top()), QPointF(origin.x(), rect.bottom()))
        painter.restore()
        painter.setPen(QPen(QColor(60, 60, 60), 1))
        painter.drawRect(rect)
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)
        x = ceil(x_left / step) * step
        while x <= x_right:
            p = self.to_screen(x, 0.0)
            painter.drawText(QRectF(p.x() - 30, rect.bottom() + 4, 60, 16), Qt.AlignmentFlag.AlignCenter, f"{x:g}")
            x += step
        y = ceil(y_bottom / step) * step
        while y <= y_top:
            p = self.to_screen(0.0, y)
            painter.drawText(
                QRectF(0, p.y() - 8, MARGIN_LEFT - 6, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{y:g}",
            )
            y += step
        painter.setPen(QPen(QColor(120, 120, 120), 1))
        painter.drawText(QPointF(rect.right() - 12, rect.bottom() - 6), "X")
        painter.drawText(QPointF(rect.left() + 6, rect.top() + 14), "Y")

    def handles(self) -> list:
        return []

    def pick(self, sx: float, sy: float):
        best = None
        best_d = PICK_RADIUS
        for key, x, y in self.handles():
            p = self.to_screen(x, y)
            d = ((p.x() - sx) ** 2 + (p.y() - sy) ** 2) ** 0.5
            if d <= best_d:
                best = key
                best_d = d
        return best

    def on_press(self, key, x: float, y: float) -> None:
        pass

    def on_drag(self, key, x: float, y: float) -> None:
        pass

    def on_release(self) -> None:
        pass

    def mousePressEvent(self, event) -> None:
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            key = self.pick(pos.x(), pos.y())
            wx, wy = self.to_world(pos.x(), pos.y())
            if key is None:
                key = self.body_hit(wx, wy)
            if key is not None:
                self._drag = key
                self.on_press(key, wx, wy)
            else:
                self._pan_from = (pos.x(), pos.y())
        elif event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan_from = (pos.x(), pos.y())

    def body_hit(self, x: float, y: float):
        return None

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._drag is not None:
            wx, wy = self.to_world(pos.x(), pos.y())
            self.on_drag(self._drag, wx, wy)
            self.changed.emit()
            self.update()
        elif self._pan_from is not None:
            self.origin_x += pos.x() - self._pan_from[0]
            self.origin_y += pos.y() - self._pan_from[1]
            self._pan_from = (pos.x(), pos.y())
            self._fitted = True
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None:
            self.on_release()
            self.changed.emit()
        self._drag = None
        self._pan_from = None
        self.update()

    def wheelEvent(self, event) -> None:
        pos = event.position()
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        wx, wy = self.to_world(pos.x(), pos.y())
        self.scale = min(max(self.scale * factor, 1e-3), 1e6)
        self.origin_x = pos.x() - wx * self.scale
        self.origin_y = pos.y() + wy * self.scale
        self._fitted = True
        self.update()


def polygon_f(points: list, canvas: ViewCanvas) -> QPolygonF:
    return QPolygonF([canvas.to_screen(x, y) for x, y in points])
