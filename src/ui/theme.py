from typing import List, Tuple
from PyQt6.QtCore import Qt, QRect
from PyQt6.QtGui import QColor, QFont, QFontMetrics

# Unified Dark Glass Palette
BG_SURFACE = QColor(18, 22, 32, 238)
BG_CARD = QColor(22, 27, 38, 245)
BG_BUBBLE = QColor(20, 25, 36, 232)
BG_BUBBLE_HOVER = QColor(24, 30, 44, 252)
BORDER_ACCENT = QColor(78, 138, 248, 195)
BORDER_HOVER = QColor(125, 185, 255, 255)
BORDER_SUBTLE = QColor(85, 110, 160, 140)
TEXT_PRIMARY = QColor(246, 249, 255)
TEXT_MUTED = QColor(148, 166, 196)
TEXT_PENDING = QColor(150, 175, 220)
ACCENT_FILL = QColor(78, 138, 248, 26)


class FontFitter:
    """
    Pre-allocated font ladder for auto-fitting translated text inside manga bubbles
    and compact CJK list items without vertical overlap.
    """

    def __init__(self, family: str = "Segoe UI", max_size: int = 13, min_size: int = 8):
        self.flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
        self.list_flags = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap
        self._ladder: List[Tuple[QFont, QFontMetrics]] = [
            (QFont(family, sz), QFontMetrics(QFont(family, sz)))
            for sz in range(max_size, min_size - 1, -1)
        ]

    def fit(
        self,
        text: str,
        box_w: int,
        box_h: int,
        max_w: int = 460,
        pad: int = 4,
        prefer_wide: bool = False,
    ) -> Tuple[QFont, int, int]:
        """
        If `prefer_wide` is True (compact single-line / CJK list rows), expands width
        horizontally first so the translation stays on 1 line and doesn't overlap the row below.
        """
        if prefer_wide:
            wide_cap = min(max_w, max(box_w * 3, 300))
            for font, metrics in self._ladder:
                # Try single-line width first
                single = metrics.boundingRect(text)
                if single.width() + pad * 2 + 10 <= wide_cap and single.height() <= max(box_h + 6, 24):
                    w = max(box_w + pad * 2, single.width() + pad * 2 + 10)
                    h = max(box_h + 4, single.height() + pad * 2)
                    return font, w, h
            # Fallback: wrap inside wide_cap with smallest fitting font
            for font, metrics in self._ladder:
                bound = metrics.boundingRect(QRect(0, 0, wide_cap, 10000), self.list_flags, text)
                if bound.height() <= max(box_h * 1.4, 34):
                    w = max(box_w + pad * 2, bound.width() + pad * 2 + 10)
                    h = max(box_h + 4, bound.height() + pad * 2)
                    return font, w, h

        target_w = max(box_w + 28, 96)
        target_h = max(box_h + 12, 28)

        for font, metrics in self._ladder:
            bound = metrics.boundingRect(QRect(0, 0, target_w, 10000), self.flags, text)
            if bound.height() <= target_h * 1.35:
                w = max(box_w + pad * 2, bound.width() + pad * 2 + 8)
                h = max(box_h + pad * 2, bound.height() + pad * 2 + 4)
                return font, w, h

        font, metrics = self._ladder[-1]
        wide_w = min(max(target_w + 90, 220), max_w)
        bound = metrics.boundingRect(QRect(0, 0, wide_w, 10000), self.flags, text)
        w = max(box_w + pad * 2, bound.width() + pad * 2 + 8)
        h = max(box_h + pad * 2, bound.height() + pad * 2 + 4)
        return font, w, h
