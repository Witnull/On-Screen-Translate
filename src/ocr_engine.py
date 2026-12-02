import re
import threading
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
from rapidocr_onnxruntime import RapidOCR

_LIST_PREFIX_RE = re.compile(
    r"^(?:\d+[\.\)、:\-]|[\-\*•·▪▸►◆◇○●]|[一二三四五六七八九十]+[、\.]|第[一二三四五六七八九十\d]+[章话回节卷]|[\[\(【（])"
)


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def _has_cjk(text: str) -> bool:
    return any(_is_cjk_char(c) for c in text)


class OCREngine:
    def __init__(
        self,
        min_confidence: float = 0.45,
        min_text_len: int = 2,
        det_limit_side_len: int = 1280,
        rec_batch_num: int = 16,
    ):
        self.min_confidence = min_confidence
        self.min_text_len = min_text_len
        self._lock = threading.Lock()

        ocr_kwargs = dict(
            use_cls=False,
            det_limit_type="max",
            det_limit_side_len=det_limit_side_len,
            det_unclip_ratio=1.6,
            rec_batch_num=rec_batch_num,
        )
        try:
            self.engine = RapidOCR(
                det_use_dml=True,
                rec_use_dml=True,
                **ocr_kwargs,
            )
        except Exception:
            self.engine = RapidOCR(**ocr_kwargs)

    @staticmethod
    def _preprocess_for_ocr(image_np: np.ndarray) -> Tuple[np.ndarray, float, int]:
        """
        Keeps OCR both fast (~15-130ms) and accurate on tight/small snips:
        1. Gently upscales very small snips (1.5x) without exceeding 1280px.
        2. Adds a 12px replicated border so characters touching the snip edge aren't clipped.
        """
        h, w = image_np.shape[:2]
        scale = 1.0
        if min(h, w) < 90 and max(h, w) < 800:
            scale = 1.5
            proc = cv2.resize(
                image_np,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            proc = image_np

        pad = 12
        proc = cv2.copyMakeBorder(proc, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        return proc, scale, pad

    def warmup(self):
        """Compiles DirectML shaders once so the first user snip has zero cold-start lag."""
        dummy = np.full((64, 192, 3), 255, dtype=np.uint8)
        with self._lock:
            try:
                self.engine(dummy, use_cls=False)
            except Exception:
                pass

    def detect_text(self, image_np: np.ndarray) -> List[Dict[str, Any]]:
        """
        Runs OCR on a BGR/RGB numpy array with edge-padding and small-snip upscaling.
        Returns line-level text boxes mapped back to exact original image coordinates.
        """
        if image_np is None or image_np.size == 0:
            return []

        orig_h, orig_w = image_np.shape[:2]
        proc_img, scale, pad = self._preprocess_for_ocr(image_np)

        with self._lock:
            result, _ = self.engine(proc_img, use_cls=False)

        if not result:
            return []

        min_conf = self.min_confidence
        min_len = self.min_text_len
        text_boxes: List[Dict[str, Any]] = []

        for dt_boxes, text, score in result:
            score = float(score)
            text = text.strip()

            if score < min_conf:
                continue
            # Allow 1-character CJK ideographs (e.g. 男/女/开/关/是/否), enforce min_len for Latin
            if len(text) < min_len and not _has_cjk(text):
                continue
            if text.isdigit() or not any(c.isalnum() for c in text):
                continue

            x_min = int(round((min(pt[0] for pt in dt_boxes) - pad) / scale))
            x_max = int(round((max(pt[0] for pt in dt_boxes) - pad) / scale))
            y_min = int(round((min(pt[1] for pt in dt_boxes) - pad) / scale))
            y_max = int(round((max(pt[1] for pt in dt_boxes) - pad) / scale))

            x_min = max(0, min(x_min, orig_w - 1))
            y_min = max(0, min(y_min, orig_h - 1))
            x_max = max(x_min + 1, min(x_max, orig_w))
            y_max = max(y_min + 1, min(y_max, orig_h))

            text_boxes.append({
                "text": text,
                "confidence": score,
                "box": [x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min)],
            })

        return text_boxes

    @staticmethod
    def _join_lines(texts: List[str]) -> str:
        """Joins OCR lines cleanly: de-hyphenates Latin, avoids bogus spaces between CJK chars."""
        if not texts:
            return ""
        out = texts[0]
        for nxt in texts[1:]:
            if not nxt:
                continue
            if out.endswith("-") and len(out) > 1 and out[-2].isalpha() and nxt[0].isalpha():
                out = out[:-1] + nxt
            elif _is_cjk_char(out[-1]) and _is_cjk_char(nxt[0]):
                out = out + nxt
            else:
                out = out + " " + nxt
        return out.strip()

    def detect_paragraphs(
        self, image_np: np.ndarray, line_gap_threshold: int = 24
    ) -> List[Dict[str, Any]]:
        """
        2D spatial Union-Find clustering of OCR lines into distinct manga speech bubbles,
        paragraphs, or individual list items (preserving vertical Chinese/English lists
        as separate items so each translates in parallel and aligns row-by-row).
        """
        lines = self.detect_text(image_np)
        if not lines:
            return []

        n = len(lines)
        parent = list(range(n))
        is_list_item = [bool(_LIST_PREFIX_RE.match(it["text"])) for it in lines]

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(a: int, b: int):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(n):
            x1, y1, w1, h1 = lines[i]["box"]
            r1, b1 = x1 + w1, y1 + h1
            for j in range(i + 1, n):
                x2, y2, w2, h2 = lines[j]["box"]
                r2, b2 = x2 + w2, y2 + h2

                min_h = max(8, min(h1, h2))
                max_h = max(h1, h2)
                # Never merge different typography levels (e.g. heading + small subtitle/badge)
                if max_h / min_h > 1.35:
                    continue

                ref_h = max(12, min_h)
                v_gap = max(y1 - b2, y2 - b1)
                h_gap = max(x1 - r2, x2 - r1)
                v_overlap = min(b1, b2) - max(y1, y2)
                h_overlap = min(r1, r2) - max(x1, x2)

                # Case A: Same horizontal line split into two close word fragments
                # Keep gap tight so side-by-side UI buttons/badges/columns stay separate!
                max_inline_gap = min(14, max(6, int(ref_h * 0.60)))
                if v_overlap >= ref_h * 0.55 and h_gap <= max_inline_gap:
                    union(i, j)
                    continue

                # Case B: Vertically stacked lines in the same bubble / paragraph
                # Never merge a lower line that explicitly begins a new list item!
                lower_idx = j if y2 >= y1 else i
                if is_list_item[lower_idx]:
                    continue

                # Must genuinely overlap horizontally (prevents merging separate columns/cards)
                min_w = max(1, min(w1, w2))
                if h_overlap < min_w * 0.25:
                    continue

                # Require either left-edge alignment (paragraphs) or center alignment (manga bubbles)
                left_aligned = abs(x1 - x2) <= max(14, int(ref_h * 1.1))
                center_aligned = abs((x1 + w1 * 0.5) - (x2 + w2 * 0.5)) <= max(20, int(ref_h * 1.5))
                if not (left_aligned or center_aligned):
                    continue

                max_v_gap = min(line_gap_threshold, max(6, int(ref_h * 0.42)))
                if v_gap <= max_v_gap:
                    union(i, j)

        clusters: Dict[int, List[Dict[str, Any]]] = {}
        for i, item in enumerate(lines):
            clusters.setdefault(find(i), []).append(item)

        paragraphs: List[Dict[str, Any]] = []
        for group in clusters.values():
            avg_h = max(8, sum(it["box"][3] for it in group) // len(group))
            group.sort(key=lambda it: (it["box"][1] // max(1, avg_h // 2), it["box"][0]))

            x_min = min(it["box"][0] for it in group)
            y_min = min(it["box"][1] for it in group)
            x_max = max(it["box"][0] + it["box"][2] for it in group)
            y_max = max(it["box"][1] + it["box"][3] for it in group)

            paragraphs.append({
                "text": self._join_lines([it["text"] for it in group]),
                "box": [x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min)],
                "confidence": sum(it["confidence"] for it in group) / len(group),
            })

        paragraphs.sort(key=lambda p: (p["box"][1], p["box"][0]))
        return paragraphs

    def close(self):
        """Releases DirectML ONNX Runtime sessions and frees GPU VRAM."""
        with self._lock:
            self.engine = None
