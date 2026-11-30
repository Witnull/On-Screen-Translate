from PyQt6.QtCore import Qt, QRect, QPoint, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QPen, QBrush, QFont
from PyQt6.QtWidgets import QWidget, QApplication


class SnipOverlay(QWidget):
    """
    Glitch-free full virtual-desktop snip overlay.
    Uses 4 surrounding dimmed rects (never CompositionMode_Clear) so there is zero
    DWM flicker or click-through hole on Windows. Emits exact global logical QRect.
    """

    snippet_selected = pyqtSignal(QRect)
    snip_cancelled = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._start_local: QPoint | None = None
        self._end_local: QPoint | None = None
        self._dim_color = QColor(0, 0, 0, 95)
        self._border_pen = QPen(QColor(82, 154, 255, 240), 2)
        self._fill_brush = QBrush(QColor(82, 154, 255, 22))
        self._badge_brush = QBrush(QColor(18, 22, 32, 220))
        self._badge_font = QFont("Segoe UI", 9)

    def start_snip(self):
        vgeom = QApplication.primaryScreen().virtualGeometry()
        self.setGeometry(vgeom)
        self._start_local = None
        self._end_local = None
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()

    def _cancel(self):
        self._start_local = None
        self._end_local = None
        self.hide()
        self.snip_cancelled.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self._cancel()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._start_local = event.position().toPoint()
            self._end_local = self._start_local
            self.update()

    def mouseMoveEvent(self, event):
        if self._start_local is not None:
            self._end_local = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event):
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._start_local is not None
            and self._end_local is not None
        ):
            local_rect = QRect(self._start_local, self._end_local).normalized()
            # Map widget-local coordinates to exact global logical screen coordinates
            global_top_left = self.mapToGlobal(local_rect.topLeft())
            global_rect = QRect(global_top_left, local_rect.size())

            self._start_local = None
            self._end_local = None
            self.hide()

            if global_rect.width() > 10 and global_rect.height() > 10:
                # Let DWM finish hiding the dim overlay (1-2 frames) before grabbing pixels
                QTimer.singleShot(35, lambda r=global_rect: self.snippet_selected.emit(r))
            else:
                self.snip_cancelled.emit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self._cancel()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        w, h = self.width(), self.height()

        if self._start_local is None or self._end_local is None:
            painter.fillRect(0, 0, w, h, self._dim_color)
            painter.end()
            return

        rect = QRect(self._start_local, self._end_local).normalized()
        rx, ry, rw, rh = rect.x(), rect.y(), rect.width(), rect.height()

        # Paint 4 surrounding dimmed strips so the selected area stays 100% crisp & un-tinted
        painter.fillRect(0, 0, w, ry, self._dim_color)
        painter.fillRect(0, ry + rh, w, max(0, h - (ry + rh)), self._dim_color)
        painter.fillRect(0, ry, rx, rh, self._dim_color)
        painter.fillRect(rx + rw, ry, max(0, w - (rx + rw)), rh, self._dim_color)

        # Selection border
        painter.setPen(self._border_pen)
        painter.setBrush(self._fill_brush)
        painter.drawRect(rect)

        # Compact dimension badge above top-left corner
        if rw > 15 and rh > 15:
            badge_text = f"{rw} × {rh}"
            painter.setFont(self._badge_font)
            bx = rx
            by = ry - 22 if ry >= 26 else ry + 6
            badge_rect = QRect(bx, by, 76, 18)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._badge_brush)
            painter.drawRoundedRect(badge_rect, 4, 4)
            painter.setPen(QColor(225, 235, 255))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_text)

        painter.end()
