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
    Pre-allocated font helper for compact, visually consistent translated capsules.
    Uses a uniform font size across all bubbles in a snip so neighboring blocks
    share the same typography, with tight padding to minimize overlap.
    """

    def __init__(self, family: str = "Segoe UI", max_size: int = 12, min_size: int = 9):
        self.family = family
        self.max_size = max(min_size, max_size)
        self.min_size = min_size
        self.flags = (
            Qt.AlignmentFlag.AlignVCenter
            | Qt.AlignmentFlag.AlignLeft
            | Qt.TextFlag.TextWordWrap
        )
        self.list_flags = self.flags
        self._fonts: dict[int, Tuple[QFont, QFontMetrics]] = {
            sz: (QFont(family, sz), QFontMetrics(QFont(family, sz)))
            for sz in range(min_size, self.max_size + 1)
        }

    def pick_uniform_size(self, box_heights: List[int]) -> int:
        """
        Chooses one consistent font size for a set of bubbles based on typical
        source box height so all bubbles in a snip share identical text size.
        """
        if not box_heights:
            return min(self.max_size, 11)
        sorted_h = sorted(h for h in box_heights if h > 0)
        if not sorted_h:
            return min(self.max_size, 11)
        median_h = sorted_h[len(sorted_h) // 2]
        # Compact mapping: ~18px row -> 9-10pt, ~28px -> 10-11pt, >=42px -> max_size (capped at 12pt)
        if median_h <= 20:
            chosen = self.min_size
        elif median_h <= 30:
            chosen = min(self.max_size, max(self.min_size, 10))
        elif median_h <= 44:
            chosen = min(self.max_size, max(self.min_size, 11))
        else:
            chosen = min(self.max_size, 12)
        return max(self.min_size, min(self.max_size, chosen))

    def fit_consistent(
        self,
        text: str,
        box_w: int,
        box_h: int,
        font_size: int,
        max_w: int = 420,
        h_pad: int = 2,
        v_pad: int = 1,
        prefer_wide: bool = False,
        match_box_width: bool = False,
    ) -> Tuple[QFont, int, int]:
        """
        Measures an ultra-compact capsule around `text` using exact `font_size`.
        - When `match_box_width=True` (Overlay mode): locks capsule width to the
          original OCR block/line width (with a tiny 44px readability floor) and
          wraps cleanly inside it with minimal padding.
        - When `match_box_width=False` (Point mode): hugs the translated text
          tightly up to `max_w` with minimal padding.
        """
        sz = max(self.min_size, min(self.max_size, font_size))
        font, metrics = self._fonts[sz]
        flags = self.list_flags if prefer_wide else self.flags

        if match_box_width:
            # Match original block width for normal/wide blocks; for tiny 2-3 char CJK tags (<110px),
            # allow compact expansion up to 110px so 1-2 word translations stay on 1 crisp line
            if box_w < 110:
                single = metrics.boundingRect(text)
                needed_w = single.width() + h_pad * 2 + 2
                w = min(max_w, max(box_w, min(needed_w, 110)))
            else:
                w = min(max_w, max(box_w, 44))
            inner_w = max(24, w - h_pad * 2)
            bound = metrics.boundingRect(QRect(0, 0, inner_w, 10000), flags, text)
            h = max(metrics.height() + v_pad * 2, bound.height() + v_pad * 2)
            return font, w, h

        if prefer_wide:
            wide_cap = min(max_w, max(box_w * 2, 260))
            single = metrics.boundingRect(text)
            if single.width() + h_pad * 2 + 2 <= wide_cap:
                w = max(28, single.width() + h_pad * 2 + 2)
                h = single.height() + v_pad * 2
                return font, w, h
            bound = metrics.boundingRect(QRect(0, 0, max(48, wide_cap - h_pad * 2), 10000), flags, text)
            w = min(wide_cap, max(28, bound.width() + h_pad * 2 + 2))
            h = bound.height() + v_pad * 2
            return font, w, h

        target_w = min(max_w, max(box_w, 64))
        bound = metrics.boundingRect(QRect(0, 0, max(48, target_w - h_pad * 2), 10000), flags, text)
        w = min(max_w, max(28, bound.width() + h_pad * 2 + 2))
        h = bound.height() + v_pad * 2
        return font, w, h

    def fit(
        self,
        text: str,
        box_w: int,
        box_h: int,
        max_w: int = 420,
        pad: int = 3,
        prefer_wide: bool = False,
    ) -> Tuple[QFont, int, int]:
        """Backward-compatible wrapper using consistent default size."""
        h_pad = max(2, min(pad, 4))
        v_pad = max(1, min(pad // 2, 2))
        return self.fit_consistent(
            text,
            box_w,
            box_h,
            font_size=self.pick_uniform_size([box_h]),
            max_w=max_w,
            h_pad=h_pad,
            v_pad=v_pad,
            prefer_wide=prefer_wide,
        )
