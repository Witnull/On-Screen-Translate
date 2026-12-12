import ctypes
from dataclasses import dataclass
import sys
from typing import List, Optional
from PyQt6.QtCore import Qt, QRect, QPoint, QPointF, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter, QPainterPath, QColor, QFont, QPen, QBrush, QCursor
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QApplication,
)

from languages import get_language_name
from models import DisplayMode, SnipResult
from ui.theme import (
    BG_BUBBLE_HOVER, BORDER_HOVER,
    TEXT_PENDING, FontFitter,
)

_WDA_EXCLUDEFROMCAPTURE = 0x00000011


@dataclass
class _CapsuleItem:
    bg_rect: QRect
    text_rect: QRect
    font: QFont
    text: str
    is_pending: bool
    flags: int
    source_rect: Optional[QRect] = None
    line_start: Optional[QPoint] = None
    line_end: Optional[QPoint] = None


def _resolve_vertical_overlaps(
    items: List[_CapsuleItem], max_bottom: int, gap: int = 2
) -> None:
    """
    Nudges vertically colliding capsules downward so translations don't stack
    on top of each other. Operates in-place in top-to-bottom order.
    """
    order = sorted(range(len(items)), key=lambda i: (items[i].bg_rect.y(), items[i].bg_rect.x()))
    placed: List[int] = []
    for idx in order:
        cur = items[idx].bg_rect
        for prev_idx in placed:
            prev = items[prev_idx].bg_rect
            # Only resolve if they overlap horizontally
            if min(cur.right(), prev.right()) - max(cur.left(), prev.left()) > 0:
                min_top = prev.bottom() + gap
                if cur.top() < min_top:
                    dy = min_top - cur.top()
                    if cur.bottom() + dy > max_bottom:
                        dy = max(0, max_bottom - cur.bottom())
                    if dy > 0:
                        items[idx].bg_rect.translate(0, dy)
                        items[idx].text_rect.translate(0, dy)
                        cur = items[idx].bg_rect
        placed.append(idx)


class OverlayView(QWidget):
    """
    Native Qt6 click-through virtual-desktop overlay.
    - Overlay mode: renders compact, uniform-font translated capsules on top of
      each detected text block with automatic overlap reduction.
    - Point mode: keeps original text unobstructed and places each block's
      translated capsule to the side with a pointer line to the exact original block.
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
            max_size=min(13, int(cfg.get("font_size", 12))),
            min_size=9,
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
        self._source_pen = QPen(QColor(78, 138, 248, 135), 1, Qt.PenStyle.DashLine)
        self._source_hover_pen = QPen(BORDER_HOVER, 1.5)
        self._source_fill = QBrush(QColor(78, 138, 248, 18))
        self._connector_pen = QPen(QColor(95, 155, 255, 175), 1.3)
        self._connector_hover_pen = QPen(BORDER_HOVER, 2.0)
        self._dot_brush = QBrush(QColor(110, 175, 255, 235))
        self._live_zone_pens = {
            "watching": QPen(QColor(95, 225, 140, 145), 1, Qt.PenStyle.DashLine),
            "translating": QPen(QColor(242, 204, 96, 185), 1.5, Qt.PenStyle.DashLine),
            "error": QPen(QColor(255, 107, 107, 195), 1.5, Qt.PenStyle.DashLine),
        }
        self._live_zone_pen = self._live_zone_pens["watching"]
        self._radius = max(2, min(int(cfg.get("border_radius", 3)), 4))
        raw_pad = int(cfg.get("padding", 2))
        self._h_pad = max(1, min(raw_pad, 2))
        self._v_pad = max(0, min(raw_pad // 2, 1))

        self._capsules: List[_CapsuleItem] = []
        self._live_zone_rect: Optional[QRect] = None
        self._hovered_idx: int = -1
        self._capture_excluded = False

        self._hover_timer = QTimer(self)
        self._hover_timer.setInterval(40)
        self._hover_timer.timeout.connect(self._poll_hover)

    def showEvent(self, event):
        super().showEvent(event)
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
        self._live_zone_pen = self._live_zone_pens["watching"]
        if self._live_zone_rect is not None and not self.isVisible():
            self.show()
        self.update()

    def set_live_state(self, state: str):
        pen = self._live_zone_pens.get(state, self._live_zone_pens["watching"])
        if pen is not self._live_zone_pen:
            self._live_zone_pen = pen
            if self._live_zone_rect is not None:
                self.update()

    def apply_config(self, config: dict):
        """Hot-updates font size, padding, and background opacity from Settings."""
        cfg = config.get("overlay", {})
        self._fitter = FontFitter(
            family=cfg.get("font_family", "Segoe UI"),
            max_size=min(16, int(cfg.get("font_size", 12))),
            min_size=9,
        )
        bg = cfg.get("bg_color", [18, 22, 30, 225])
        self._bg_brush = QBrush(QColor(*bg))
        raw_pad = int(cfg.get("padding", 2))
        self._h_pad = max(1, min(raw_pad, 6))
        self._v_pad = max(0, min(raw_pad // 2, 3))
        if self.isVisible():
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
            cap = self._capsules[idx]
            if cap.bg_rect.contains(local_pt) or (
                cap.source_rect is not None and cap.source_rect.contains(local_pt)
            ):
                found = idx
                break
        if found != self._hovered_idx:
            self._hovered_idx = found
            self.update()

    def render_bubbles(self, result: SnipResult):
        """Overlay mode: compact, consistent-font capsules placed over each block."""
        self._sync_geometry()
        self._hovered_idx = -1
        ox, oy = self.x(), self.y()
        vw, vh = self.width(), self.height()
        h_pad, v_pad = self._h_pad, self._v_pad

        uniform_size = self._fitter.pick_uniform_size(
            [b.screen_rect.height() for b in result.bubbles]
        )

        compiled: List[_CapsuleItem] = []
        for b in result.bubbles:
            text = b.translated or "..."
            is_pending = not b.done and not b.translated
            sr = b.screen_rect.translated(-ox, -oy)

            is_row_item = sr.height() <= 32
            max_w = max(44, vw - sr.x() - 6)
            font, box_w, box_h = self._fitter.fit_consistent(
                text,
                sr.width(),
                sr.height(),
                font_size=uniform_size,
                max_w=max_w,
                h_pad=h_pad,
                v_pad=v_pad,
                prefer_wide=is_row_item,
                match_box_width=True,
            )

            bx = max(4, min(sr.x(), vw - box_w - 4))
            cy = sr.y() + sr.height() // 2
            by = max(4, min(cy - box_h // 2, vh - box_h - 4))
            flags = self._fitter.list_flags if is_row_item else self._fitter.flags

            bg_rect = QRect(bx, by, box_w, box_h)
            text_rect = QRect(
                bx + h_pad,
                by + v_pad,
                max(1, box_w - h_pad * 2),
                max(1, box_h - v_pad * 2),
            )
            compiled.append(_CapsuleItem(bg_rect, text_rect, font, text, is_pending, flags))

        if len(compiled) > 1:
            _resolve_vertical_overlaps(compiled, max_bottom=vh - 4, gap=1)

        self._apply_capsules(compiled)

    def render_pointers(self, result: SnipResult):
        """
        Point mode: keeps original text visible, frames each exact block,
        and places each block's translated capsule to the side with a pointer line.
        No repeated original text.
        """
        self._sync_geometry()
        self._hovered_idx = -1
        ox, oy = self.x(), self.y()
        vw, vh = self.width(), self.height()
        h_pad, v_pad = self._h_pad, self._v_pad

        screen = QApplication.screenAt(result.snip_rect.center()) or QApplication.primaryScreen()
        bounds = screen.availableGeometry().translated(-ox, -oy)
        snip_local = result.snip_rect.translated(-ox, -oy)

        gap = 18
        right_space = bounds.right() - snip_local.right() - gap - 8
        left_space = snip_local.left() - bounds.left() - gap - 8

        # Choose side with comfortable room for callout column; fallback to per-block side
        if right_space >= 170 or (right_space >= 120 and right_space >= left_space):
            side = "right"
            col_max_w = min(360, max(160, right_space))
        elif left_space >= 120:
            side = "left"
            col_max_w = min(360, max(160, left_space))
        else:
            side = "auto"
            col_max_w = min(320, max(160, bounds.width() // 3))

        uniform_size = self._fitter.pick_uniform_size(
            [b.screen_rect.height() for b in result.bubbles]
        )

        # Sort bubbles top-to-bottom so side callouts stack naturally without crossing lines
        ordered_bubbles = sorted(
            result.bubbles, key=lambda b: (b.screen_rect.center().y(), b.screen_rect.x())
        )

        compiled: List[_CapsuleItem] = []
        for b in ordered_bubbles:
            text = b.translated or "..."
            is_pending = not b.done and not b.translated
            sr = b.screen_rect.translated(-ox, -oy)

            font, box_w, box_h = self._fitter.fit_consistent(
                text,
                min(sr.width(), col_max_w),
                sr.height(),
                font_size=uniform_size,
                max_w=col_max_w,
                h_pad=h_pad,
                v_pad=v_pad,
                prefer_wide=True,
            )
            box_w = min(box_w, col_max_w)

            if side == "right":
                bx = min(bounds.right() - box_w - 6, snip_local.right() + gap)
                place_right = True
            elif side == "left":
                bx = max(bounds.left() + 6, snip_local.left() - gap - box_w)
                place_right = False
            else:
                # Full-width snip fallback: place beside each individual block
                if sr.right() + gap + box_w <= bounds.right() - 6:
                    bx = sr.right() + gap
                    place_right = True
                elif sr.left() - gap - box_w >= bounds.left() + 6:
                    bx = sr.left() - gap - box_w
                    place_right = False
                else:
                    bx = max(bounds.left() + 6, min(sr.x(), bounds.right() - box_w - 6))
                    place_right = True

            cy = sr.y() + sr.height() // 2
            by = max(bounds.top() + 6, min(cy - box_h // 2, bounds.bottom() - box_h - 6))

            bg_rect = QRect(bx, by, box_w, box_h)
            text_rect = QRect(
                bx + h_pad,
                by + v_pad,
                max(1, box_w - h_pad * 2),
                max(1, box_h - v_pad * 2),
            )
            compiled.append(
                _CapsuleItem(
                    bg_rect=bg_rect,
                    text_rect=text_rect,
                    font=font,
                    text=text,
                    is_pending=is_pending,
                    flags=self._fitter.list_flags,
                    source_rect=sr,
                    line_start=QPoint(sr.right() if place_right else sr.left(), sr.center().y()),
                    line_end=QPoint(bg_rect.left() if place_right else bg_rect.right(), bg_rect.center().y()),
                )
            )

        if len(compiled) > 1:
            _resolve_vertical_overlaps(compiled, max_bottom=bounds.bottom() - 6, gap=4)
            # Recompute connector endpoints after vertical nudge so lines stay pinned cleanly
            for cap in compiled:
                if cap.source_rect is not None:
                    place_right = cap.bg_rect.center().x() >= cap.source_rect.center().x()
                    cap.line_start = QPoint(
                        cap.source_rect.right() if place_right else cap.source_rect.left(),
                        cap.source_rect.center().y(),
                    )
                    cap.line_end = QPoint(
                        cap.bg_rect.left() if place_right else cap.bg_rect.right(),
                        cap.bg_rect.center().y(),
                    )

        self._apply_capsules(compiled)

    def _apply_capsules(self, compiled: List[_CapsuleItem]):
        self._capsules = compiled
        if not self.isVisible():
            self.show()
        if len(compiled) >= 1 and not self._hover_timer.isActive():
            self._hover_timer.start()
        elif not compiled and self._hover_timer.isActive():
            self._hover_timer.stop()
        self.update()

    def clear_view(self):
        self._capsules = []
        self._live_zone_rect = None
        self._hovered_idx = -1
        self._hover_timer.stop()
        if self.isVisible():
            self.hide()

    def _draw_pointer_link(self, painter: QPainter, item: _CapsuleItem, hovered: bool):
        if item.source_rect is not None:
            painter.setPen(self._source_hover_pen if hovered else self._source_pen)
            painter.setBrush(self._source_fill)
            painter.drawRoundedRect(item.source_rect.adjusted(-1, -1, 1, 1), 3, 3)

        if item.line_start is not None and item.line_end is not None:
            p1 = QPointF(item.line_start)
            p2 = QPointF(item.line_end)
            mid_x = (p1.x() + p2.x()) / 2.0
            path = QPainterPath(p1)
            path.cubicTo(QPointF(mid_x, p1.y()), QPointF(mid_x, p2.y()), p2)
            painter.setPen(self._connector_hover_pen if hovered else self._connector_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

            # Anchor dot on the exact original block edge
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._dot_brush)
            painter.drawEllipse(p1, 2.5 if not hovered else 3.2, 2.5 if not hovered else 3.2)

    def _draw_capsule(self, painter: QPainter, item: _CapsuleItem, hovered: bool):
        painter.setPen(self._hover_border_pen if hovered else self._border_pen)
        painter.setBrush(self._hover_bg_brush if hovered else self._bg_brush)
        painter.drawRoundedRect(item.bg_rect, self._radius, self._radius)

        painter.setFont(item.font)
        painter.setPen(self._pending_pen if item.is_pending else self._text_pen)
        painter.drawText(item.text_rect, item.flags, item.text)

    def paintEvent(self, event):
        if not self._capsules and self._live_zone_rect is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        if self._live_zone_rect is not None:
            painter.setPen(self._live_zone_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(self._live_zone_rect.adjusted(-2, -2, 2, 2), 4, 4)

        hovered = self._hovered_idx

        # Pass 1: Non-hovered pointer frames & connector lines underneath capsules
        for idx, item in enumerate(self._capsules):
            if idx != hovered and item.source_rect is not None:
                self._draw_pointer_link(painter, item, hovered=False)

        # Pass 2: Non-hovered capsules
        for idx, item in enumerate(self._capsules):
            if idx != hovered:
                self._draw_capsule(painter, item, hovered=False)

        # Pass 3: Hovered item + its link drawn cleanly on top
        if 0 <= hovered < len(self._capsules):
            item = self._capsules[hovered]
            if item.source_rect is not None:
                self._draw_pointer_link(painter, item, hovered=True)
            self._draw_capsule(painter, item, hovered=True)

        painter.end()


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

        self.input_edit = _SubmitTextEdit()
        self.input_edit.setObjectName("inputEdit")
        self.input_edit.setPlaceholderText("Type or paste text to translate… (Enter to translate, Shift+Enter newline)")
        self.input_edit.setFixedHeight(74)
        self.input_edit.submitted.connect(self._submit)
        self.input_edit.escaped.connect(self._close)
        layout.addWidget(self.input_edit)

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

        self.output_edit = QTextEdit()
        self.output_edit.setObjectName("outputEdit")
        self.output_edit.setReadOnly(True)
        self.output_edit.setPlaceholderText("Translation will stream here...")
        self.output_edit.setFixedHeight(96)
        layout.addWidget(self.output_edit)

        self.setFixedSize(410, 224)

    def set_language(self, lang: str):
        self.lang_label.setText(f"→ {get_language_name(lang).upper()}")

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
    Single unified controller for Overlay and Point modes.
    Switching modes immediately re-renders the current SnipResult in the new mode
    without needing to re-snip.
    """

    def __init__(self, config: dict, initial_mode: DisplayMode = DisplayMode.OVERLAY):
        self.mode = initial_mode
        self.overlay = OverlayView(config)
        self._last_result: Optional[SnipResult] = None

    def set_mode(self, mode: DisplayMode):
        if mode == self.mode:
            return
        self.mode = mode
        if self._last_result is not None:
            self.show_result(self._last_result, reposition=True)
        else:
            self.overlay.clear_view()

    def show_result(self, result: SnipResult, reposition: bool = False):
        self._last_result = result
        if self.mode == DisplayMode.OVERLAY:
            self.overlay.render_bubbles(result)
        else:
            self.overlay.render_pointers(result)

    def clear_all(self):
        self._last_result = None
        self.overlay.clear_view()
