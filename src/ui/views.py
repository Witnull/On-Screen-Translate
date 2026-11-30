import ctypes
import sys
from typing import List, Optional, Tuple
from PyQt6.QtCore import Qt, QRect, QPoint, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QFont, QPen, QBrush, QCursor
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QApplication,
)

from models import DisplayMode, SnipResult
from ui.theme import (
    BG_BUBBLE_HOVER, BORDER_ACCENT, BORDER_HOVER,
    TEXT_PENDING, ACCENT_FILL, FontFitter,
)

_WDA_EXCLUDEFROMCAPTURE = 0x00000011


def _place_beside_rect(anchor: QRect, win_w: int, win_h: int) -> Tuple[int, int, str]:
    """
    Computes glitch-free placement beside `anchor` (right -> left -> below -> above),
    clamped strictly inside the anchor's screen availableGeometry.
    """
    screen = QApplication.screenAt(anchor.center()) or QApplication.primaryScreen()
    bounds = screen.availableGeometry()
    gap = 12

    if anchor.right() + gap + win_w <= bounds.right() - 6:
        x, y, side = anchor.right() + gap, anchor.top(), "←"
    elif anchor.left() - gap - win_w >= bounds.left() + 6:
        x, y, side = anchor.left() - gap - win_w, anchor.top(), "→"
    elif anchor.bottom() + gap + win_h <= bounds.bottom() - 6:
        x, y, side = anchor.left(), anchor.bottom() + gap, "↑"
    else:
        x, y, side = anchor.left(), anchor.top() - gap - win_h, "↓"

    x = max(bounds.left() + 6, min(x, bounds.right() - win_w - 6))
    y = max(bounds.top() + 6, min(y, bounds.bottom() - win_h - 6))
    return x, y, side


class OverlayView(QWidget):
    """
    Native Qt6 click-through virtual-desktop overlay.
    - Renders auto-fitted translated capsules at exact global logical coordinates
      with hover-to-bring-to-front support.
    - Or draws a clean dashed target frame around `snip_rect` in Pointer mode.
    """

    def __init__(self, config: dict):
        super().__init__()
        cfg = config.get("overlay", {})
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._fitter = FontFitter(
            family=cfg.get("font_family", "Segoe UI"),
            max_size=cfg.get("font_size", 13),
            min_size=8,
        )
        bg = cfg.get("bg_color", [18, 22, 30, 228])
        fg = cfg.get("text_color", [255, 255, 255, 255])
        bd = cfg.get("border_color", [78, 138, 248, 195])

        self._bg_brush = QBrush(QColor(*bg))
        self._hover_bg_brush = QBrush(BG_BUBBLE_HOVER)
        self._border_pen = QPen(QColor(*bd), 1)
        self._hover_border_pen = QPen(BORDER_HOVER, 1.5)
        self._text_pen = QPen(QColor(*fg))
        self._pending_pen = QPen(TEXT_PENDING)
        self._highlight_pen = QPen(BORDER_ACCENT, 2, Qt.PenStyle.DashLine)
        self._highlight_brush = QBrush(ACCENT_FILL)
        self._live_zone_pen = QPen(QColor(95, 225, 140, 145), 1, Qt.PenStyle.DashLine)
        self._radius = cfg.get("border_radius", 6)
        self._pad = cfg.get("padding", 4)

        self._capsules: List[Tuple[QRect, QRect, QFont, str, bool, int]] = []
        self._highlight_rect: Optional[QRect] = None
        self._live_zone_rect: Optional[QRect] = None
        self._hovered_idx: int = -1
        self._capture_excluded = False

        self._hover_timer = QTimer(self)
        self._hover_timer.setInterval(40)
        self._hover_timer.timeout.connect(self._poll_hover)

    def showEvent(self, event):
        super().showEvent(event)
        # Hide overlay from OS screen capture so Live Watch captures pure underlying manga/video!
        if sys.platform == "win32" and not self._capture_excluded:
            try:
                ok = ctypes.windll.user32.SetWindowDisplayAffinity(
                    int(self.winId()), _WDA_EXCLUDEFROMCAPTURE
                )
                if ok:
                    self._capture_excluded = True
            except Exception:
                pass

    def set_live_zone(self, global_rect: Optional[QRect]):
        self._sync_geometry()
        self._live_zone_rect = (
            global_rect.translated(-self.x(), -self.y()) if global_rect is not None else None
        )
        if self._live_zone_rect is not None and not self.isVisible():
            self.show()
        self.update()

    def clear_bubbles_only(self):
        """Clears translated capsules while keeping the Live watch-zone border visible."""
        self._capsules = []
        self._hovered_idx = -1
        self._hover_timer.stop()
        self.update()

    def _sync_geometry(self):
        vgeom = QApplication.primaryScreen().virtualGeometry()
        if self.geometry() != vgeom:
            self.setGeometry(vgeom)

    def _poll_hover(self):
        if not self.isVisible() or not self._capsules:
            self._hover_timer.stop()
            return
        local_pt = self.mapFromGlobal(QCursor.pos())
        found = -1
        for idx in range(len(self._capsules) - 1, -1, -1):
            if self._capsules[idx][0].contains(local_pt):
                found = idx
                break
        if found != self._hovered_idx:
            self._hovered_idx = found
            self.update()

    def render_bubbles(self, result: SnipResult):
        self._sync_geometry()
        self._highlight_rect = None
        self._hovered_idx = -1
        ox, oy = self.x(), self.y()
        vw, vh = self.width(), self.height()
        pad = self._pad

        compiled: List[Tuple[QRect, QRect, QFont, str, bool, int]] = []
        for b in result.bubbles:
            text = b.translated or "..."
            is_pending = not b.done and not b.translated
            sr = b.screen_rect.translated(-ox, -oy)

            is_row_item = sr.height() <= 34
            max_w = min(480, max(260, vw - sr.x() - 12))
            font, box_w, box_h = self._fitter.fit(
                text, sr.width(), sr.height(), max_w=max_w, pad=pad, prefer_wide=is_row_item
            )

            if is_row_item:
                bx = max(4, min(sr.x() - 2, vw - box_w - 4))
                cy = sr.y() + sr.height() // 2
                by = max(4, min(cy - box_h // 2, vh - box_h - 4))
                flags = self._fitter.list_flags
            else:
                cx = sr.x() + sr.width() // 2
                cy = sr.y() + sr.height() // 2
                bx = max(4, min(cx - box_w // 2, vw - box_w - 4))
                by = max(4, min(cy - box_h // 2, vh - box_h - 4))
                flags = self._fitter.flags

            bg_rect = QRect(bx, by, box_w, box_h)
            text_rect = QRect(bx + pad, by + 2, max(1, box_w - pad * 2), max(1, box_h - 4))
            compiled.append((bg_rect, text_rect, font, text, is_pending, flags))

        self._capsules = compiled
        if not self.isVisible():
            self.show()
        if len(compiled) > 1 and not self._hover_timer.isActive():
            self._hover_timer.start()
        elif len(compiled) <= 1 and self._hover_timer.isActive():
            self._hover_timer.stop()
        self.update()

    def render_highlight(self, global_rect: QRect):
        self._sync_geometry()
        self._capsules = []
        self._hovered_idx = -1
        self._hover_timer.stop()
        self._highlight_rect = global_rect.translated(-self.x(), -self.y())
        if not self.isVisible():
            self.show()
        self.update()

    def clear_view(self):
        self._capsules = []
        self._highlight_rect = None
        self._live_zone_rect = None
        self._hovered_idx = -1
        self._hover_timer.stop()
        if self.isVisible():
            self.hide()

    def _draw_capsule(self, painter: QPainter, item, hovered: bool):
        bg_rect, text_rect, font, text, is_pending, flags = item
        painter.setPen(self._hover_border_pen if hovered else self._border_pen)
        painter.setBrush(self._hover_bg_brush if hovered else self._bg_brush)
        painter.drawRoundedRect(bg_rect, self._radius, self._radius)

        painter.setFont(font)
        painter.setPen(self._pending_pen if is_pending else self._text_pen)
        painter.drawText(text_rect, flags, text)

    def paintEvent(self, event):
        if not self._capsules and self._highlight_rect is None and self._live_zone_rect is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        if self._live_zone_rect is not None:
            painter.setPen(self._live_zone_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(self._live_zone_rect.adjusted(-2, -2, 2, 2), 4, 4)

        if self._highlight_rect is not None:
            painter.setPen(self._highlight_pen)
            painter.setBrush(self._highlight_brush)
            painter.drawRoundedRect(self._highlight_rect, 6, 6)

        hovered = self._hovered_idx
        for idx, item in enumerate(self._capsules):
            if idx != hovered:
                self._draw_capsule(painter, item, hovered=False)

        if 0 <= hovered < len(self._capsules):
            self._draw_capsule(painter, self._capsules[hovered], hovered=True)

        painter.end()


class PointerView(QWidget):
    """Draggable floating reading card pointing to the highlighted snipped target."""

    closed_by_user = None

    def __init__(self):
        super().__init__()
        self._drag_pos: QPoint | None = None
        self._last_req_id: int = -1
        self._arrow: str = "←"

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self.card = QWidget(self)
        self.card.setObjectName("ptrCard")
        self.card.setStyleSheet("""
            QWidget#ptrCard {
                background-color: rgba(20, 24, 34, 248);
                border: 1px solid rgba(78, 138, 248, 195);
                border-radius: 10px;
            }
            QLabel {
                color: #A8C0E8;
                font-family: 'Segoe UI';
                font-size: 11px;
                font-weight: bold;
            }
            QTextEdit {
                background: transparent;
                border: none;
                color: #F6F9FF;
                font-family: 'Segoe UI';
                font-size: 14px;
            }
            QPushButton {
                background-color: rgba(52, 82, 148, 200);
                color: white;
                border: none;
                border-radius: 5px;
                padding: 3px 8px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: rgba(78, 125, 220, 240);
            }
            QPushButton#closeBtn {
                background: transparent;
                color: #8899AA;
                font-size: 13px;
                font-weight: bold;
            }
            QPushButton#closeBtn:hover {
                color: #FF6B6B;
            }
        """)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.card)

        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(14, 10, 14, 12)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.title_label = QLabel("← TRANSLATION")
        header.addWidget(self.title_label)
        header.addStretch()

        self.copy_btn = QPushButton("Copy")
        self.copy_btn.clicked.connect(self._copy_text)
        header.addWidget(self.copy_btn)

        close_btn = QPushButton("✕")
        close_btn.setObjectName("closeBtn")
        close_btn.clicked.connect(self._on_close)
        header.addWidget(close_btn)
        layout.addLayout(header)

        self.orig_edit = QTextEdit()
        self.orig_edit.setReadOnly(True)
        self.orig_edit.setMaximumHeight(54)
        self.orig_edit.setStyleSheet("color: #8E9BB0; font-size: 12px;")
        layout.addWidget(self.orig_edit)

        self.trans_edit = QTextEdit()
        self.trans_edit.setReadOnly(True)
        self.trans_edit.setMinimumHeight(80)
        self.trans_edit.setMaximumHeight(240)
        layout.addWidget(self.trans_edit)

        self.resize(440, 250)

    def render_result(self, result: SnipResult, reposition: bool = False):
        lang = "VIETNAMESE" if result.target_lang == "vi" else "ENGLISH"

        if reposition or self._last_req_id != result.req_id or not self.isVisible():
            self._last_req_id = result.req_id
            x, y, arrow = _place_beside_rect(result.snip_rect, self.width(), self.height())
            self._arrow = arrow
            self.orig_edit.setPlainText(result.all_original)
            self.move(x, y)
            self.show()
            self.raise_()

        self.title_label.setText(f"{self._arrow} TRANSLATION ({lang})")
        self.trans_edit.setPlainText(result.all_translated or "Translating...")

    def clear_view(self):
        self._last_req_id = -1
        if self.isVisible():
            self.hide()

    def _on_close(self):
        self.hide()
        if callable(self.closed_by_user):
            self.closed_by_user()

    def _copy_text(self):
        text = self.trans_edit.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.copy_btn.setText("Copied!")
            QTimer.singleShot(1200, lambda: self.copy_btn.setText("Copy"))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self._on_close()
        else:
            super().keyPressEvent(event)


class _SubmitTextEdit(QTextEdit):
    """Input box where Enter submits translation and Shift+Enter inserts a newline."""

    submitted = pyqtSignal()
    escaped = pyqtSignal()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self.submitted.emit()
                return
        if event.key() == Qt.Key.Key_Escape:
            self.escaped.emit()
            return
        super().keyPressEvent(event)


class DirectTranslateDropdown(QWidget):
    """
    Dropdown direct-translate box anchored cleanly beneath MiniHud.
    Type or paste any text and press Enter (or click Translate) for live streaming translation.
    """

    translate_requested = pyqtSignal(str)
    closed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self.card = QWidget(self)
        self.card.setObjectName("directCard")
        self.card.setStyleSheet("""
            QWidget#directCard {
                background-color: rgba(18, 22, 32, 248);
                border: 1px solid rgba(78, 138, 248, 195);
                border-radius: 10px;
            }
            QLabel {
                color: #9BB4DE;
                font-family: 'Segoe UI';
                font-size: 11px;
                font-weight: bold;
            }
            QTextEdit#inputEdit {
                background-color: rgba(28, 34, 48, 235);
                border: 1px solid rgba(75, 105, 165, 150);
                border-radius: 6px;
                color: #F6F9FF;
                font-family: 'Segoe UI';
                font-size: 13px;
                padding: 5px;
            }
            QTextEdit#outputEdit {
                background-color: rgba(22, 27, 40, 220);
                border: 1px solid rgba(60, 82, 130, 120);
                border-radius: 6px;
                color: #E8F2FF;
                font-family: 'Segoe UI';
                font-size: 13px;
                padding: 5px;
            }
            QPushButton {
                background-color: rgba(58, 120, 240, 230);
                color: #FFFFFF;
                border: none;
                border-radius: 6px;
                padding: 4px 10px;
                font-family: 'Segoe UI';
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(82, 144, 255, 255);
            }
            QPushButton#secondaryBtn {
                background-color: rgba(50, 62, 90, 200);
                color: #D4E0F5;
            }
            QPushButton#secondaryBtn:hover {
                background-color: rgba(74, 92, 132, 235);
                color: #FFFFFF;
            }
        """)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.card)

        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(10, 9, 10, 10)
        layout.setSpacing(6)

        # Input box
        self.input_edit = _SubmitTextEdit()
        self.input_edit.setObjectName("inputEdit")
        self.input_edit.setPlaceholderText("Type or paste text to translate… (Enter to translate, Shift+Enter newline)")
        self.input_edit.setFixedHeight(74)
        self.input_edit.submitted.connect(self._submit)
        self.input_edit.escaped.connect(self._close)
        layout.addWidget(self.input_edit)

        # Action row
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.lang_label = QLabel("→ VIETNAMESE")
        btn_row.addWidget(self.lang_label)
        btn_row.addStretch()

        self.clear_in_btn = QPushButton("Clear")
        self.clear_in_btn.setObjectName("secondaryBtn")
        self.clear_in_btn.clicked.connect(self._clear_fields)
        btn_row.addWidget(self.clear_in_btn)

        self.copy_btn = QPushButton("Copy")
        self.copy_btn.setObjectName("secondaryBtn")
        self.copy_btn.clicked.connect(self._copy_output)
        btn_row.addWidget(self.copy_btn)

        self.translate_btn = QPushButton("Translate")
        self.translate_btn.clicked.connect(self._submit)
        btn_row.addWidget(self.translate_btn)
        layout.addLayout(btn_row)

        # Output box
        self.output_edit = QTextEdit()
        self.output_edit.setObjectName("outputEdit")
        self.output_edit.setReadOnly(True)
        self.output_edit.setPlaceholderText("Translation will stream here...")
        self.output_edit.setFixedHeight(96)
        layout.addWidget(self.output_edit)

        self.setFixedSize(410, 224)

    def set_language(self, lang: str):
        self.lang_label.setText("→ VIETNAMESE" if lang == "vi" else "→ ENGLISH")

    def anchor_to(self, hud_rect: QRect):
        screen = QApplication.screenAt(hud_rect.center()) or QApplication.primaryScreen()
        bounds = screen.availableGeometry()
        x = hud_rect.right() - self.width()
        y = hud_rect.bottom() + 6
        if y + self.height() > bounds.bottom() - 6:
            y = hud_rect.top() - self.height() - 6
        x = max(bounds.left() + 6, min(x, bounds.right() - self.width() - 6))
        y = max(bounds.top() + 6, min(y, bounds.bottom() - self.height() - 6))
        self.move(x, y)

    def open_under(self, hud_rect: QRect):
        self.anchor_to(hud_rect)
        self.show()
        self.raise_()
        self.activateWindow()
        self.input_edit.setFocus()

    def set_output(self, text: str, is_done: bool = False):
        self.output_edit.setPlainText(text)

    def _submit(self):
        text = self.input_edit.toPlainText().strip()
        if text:
            self.output_edit.setPlainText("Translating...")
            self.translate_requested.emit(text)

    def _clear_fields(self):
        self.input_edit.clear()
        self.output_edit.clear()
        self.input_edit.setFocus()

    def _copy_output(self):
        text = self.output_edit.toPlainText().strip()
        if text:
            QApplication.clipboard().setText(text)
            self.copy_btn.setText("Copied!")
            QTimer.singleShot(1200, lambda: self.copy_btn.setText("Copy"))

    def _close(self):
        self.hide()
        self.closed.emit()


class DisplayManager:
    """
    Single unified controller for Overlay and Pointer views.
    Switching modes immediately re-renders the current SnipResult in the new mode
    without needing to re-snip.
    """

    def __init__(self, config: dict, initial_mode: DisplayMode = DisplayMode.OVERLAY):
        self.mode = initial_mode
        self.overlay = OverlayView(config)
        self.pointer = PointerView()
        self.pointer.closed_by_user = self.overlay.clear_view
        self._last_result: Optional[SnipResult] = None

    def set_mode(self, mode: DisplayMode):
        if mode == self.mode:
            return
        self.mode = mode
        self._hide_all()
        if self._last_result is not None:
            self.show_result(self._last_result, reposition=True)

    def show_result(self, result: SnipResult, reposition: bool = False):
        self._last_result = result
        if self.mode == DisplayMode.OVERLAY:
            self.pointer.clear_view()
            self.overlay.render_bubbles(result)
        else:
            self.overlay.render_highlight(result.snip_rect)
            self.pointer.render_result(result, reposition=reposition)

    def _hide_all(self):
        self.overlay.clear_view()
        self.pointer.clear_view()

    def clear_all(self):
        self._last_result = None
        self._hide_all()
