from pathlib import Path
import re
import threading
import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

from logger import get_logger

log = get_logger("ocr")

try:
    from rapidocr import (
        EngineType as _RapidEngineType,
        LangDet as _RapidLangDet,
        LangRec as _RapidLangRec,
        ModelType as _RapidModelType,
        OCRVersion as _RapidOCRVersion,
        RapidOCR as _RapidOCRv3,
    )
    _HAS_RAPIDOCR_V3 = True
except Exception:
    _HAS_RAPIDOCR_V3 = False

try:
    from rapidocr_onnxruntime import RapidOCR as _RapidOCRLegacy
except Exception:
    _RapidOCRLegacy = None

_LIST_PREFIX_RE = re.compile(
    r"^(?:\d+[\.\)、:\-]|[\-\*•·▪▸►◆◇○●]|[一二三四五六七八九十]+[、\.]|第[一二三四五六七八九十\d]+[章话回节卷]|[\[\(【（])"
)


_SENTENCE_END_RE = re.compile(r"[\.!\?。！？:：]$")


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


class OnnxBlockDetector:
    """
    Optional ONNX neural manga/comic bubble & text-block detector (e.g. RT-DETR-v2 / YOLOv8).
    When an ONNX detector model is provided (e.g. model/bubble_detector.onnx), it predicts
    exact [x, y, w, h] bubble/block regions so OCR lines never bleed across adjacent bubbles.
    """

    def __init__(self, model_path: Path, score_thresh: float = 0.45):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.score_thresh = score_thresh
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        try:
            self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        except Exception:
            self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_meta = self.session.get_inputs()[0]

    def detect_blocks(self, image_np: np.ndarray) -> List[List[int]]:
        """Runs ONNX block detection and returns [x, y, w, h] boxes in original image coordinates."""
        if image_np is None or image_np.size == 0:
            return []
        try:
            orig_h, orig_w = image_np.shape[:2]
            shape = self.input_meta.shape
            in_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640
            in_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 640

            rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
            tensor = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

            feed = {self.input_meta.name: tensor}
            if len(self.session.get_inputs()) > 1:
                feed[self.session.get_inputs()[1].name] = np.array([[in_h, in_w]], dtype=np.int64)

            outputs = self.session.run(None, feed)
            boxes_out: List[List[int]] = []
            # Support standard RT-DETR (labels, boxes, scores) or YOLO (1, N, 6) ONNX outputs
            if len(outputs) >= 3:
                boxes, scores = outputs[1][0], outputs[2][0]
                sx, sy = orig_w / in_w, orig_h / in_h
                for box, sc in zip(boxes, scores):
                    if float(sc) < self.score_thresh:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in box[:4]]
                    if x2 <= 1.5 and y2 <= 1.5:
                        x1, x2 = x1 * orig_w, x2 * orig_w
                        y1, y2 = y1 * orig_h, y2 * orig_h
                    else:
                        x1, x2 = x1 * sx, x2 * sx
                        y1, y2 = y1 * sy, y2 * sy
                    bw, bh = int(round(x2 - x1)), int(round(y2 - y1))
                    if bw >= 8 and bh >= 8:
                        boxes_out.append([max(0, int(round(x1))), max(0, int(round(y1))), bw, bh])
            return boxes_out
        except Exception as e:
            log.warning("ONNX block detector inference failed: %s", e)
            return []


class OCREngine:
    def __init__(
        self,
        min_confidence: float = 0.45,
        min_text_len: int = 2,
        det_limit_side_len: int = 1600,
        rec_batch_num: int = 16,
        lazy_init: bool = False,
        block_detector_path: Optional[str] = None,
    ):
        self.min_confidence = min_confidence
        self.min_text_len = min_text_len
        self._det_limit_side_len = det_limit_side_len
        self._rec_batch_num = rec_batch_num
        self._block_detector_path = block_detector_path
        self._block_detector: Optional[Any] = None
        self._lock = threading.Lock()
        self.engine = None
        self._is_v3 = False
        self.ocr_version = "PP-OCRv5" if _HAS_RAPIDOCR_V3 else "PP-OCRv4"
        if not lazy_init:
            self._init_engine()

    def _init_engine(self):
        if self.engine is not None:
            return
        if _HAS_RAPIDOCR_V3:
            params = {
                "Global.use_cls": False,
                "Det.engine_type": _RapidEngineType.ONNXRUNTIME,
                "Det.lang_type": _RapidLangDet.CH,
                "Det.model_type": _RapidModelType.MOBILE,
                "Det.ocr_version": _RapidOCRVersion.PPOCRV5,
                "Det.limit_type": "max",
                "Det.limit_side_len": self._det_limit_side_len,
                "Det.unclip_ratio": 1.6,
                "Rec.engine_type": _RapidEngineType.ONNXRUNTIME,
                "Rec.lang_type": _RapidLangRec.CH,
                "Rec.model_type": _RapidModelType.MOBILE,
                "Rec.ocr_version": _RapidOCRVersion.PPOCRV5,
                "Rec.rec_batch_num": self._rec_batch_num,
                "EngineConfig.onnxruntime.use_dml": True,
            }
            try:
                self.engine = _RapidOCRv3(params=params)
                self._is_v3 = True
                self.ocr_version = "PP-OCRv5"
                log.info("Initialized RapidOCR PP-OCRv5 (DirectML)")
            except Exception as e:
                log.warning("DirectML PP-OCRv5 init failed (%s), falling back to CPU PP-OCRv5", e)
                params["EngineConfig.onnxruntime.use_dml"] = False
                self.engine = _RapidOCRv3(params=params)
                self._is_v3 = True
                self.ocr_version = "PP-OCRv5"
        elif _RapidOCRLegacy is not None:
            ocr_kwargs = dict(
                use_cls=False,
                det_limit_type="max",
                det_limit_side_len=self._det_limit_side_len,
                det_unclip_ratio=1.6,
                rec_batch_num=self._rec_batch_num,
            )
            try:
                self.engine = _RapidOCRLegacy(det_use_dml=True, rec_use_dml=True, **ocr_kwargs)
            except Exception:
                self.engine = _RapidOCRLegacy(**ocr_kwargs)
            self._is_v3 = False
            self.ocr_version = "PP-OCRv4"
        else:
            raise RuntimeError("No RapidOCR backend installed. Run setup.bat or pip install rapidocr.")

        if self._block_detector is None and self._block_detector_path:
            p = Path(self._block_detector_path)
            if p.exists():
                try:
                    self._block_detector = OnnxBlockDetector(p)
                    log.info("Loaded neural block detector: %s", p.name)
                except Exception as e:
                    log.warning("Could not load block detector %s: %s", p, e)

    @staticmethod
    def _preprocess_for_ocr(image_np: np.ndarray) -> Tuple[np.ndarray, float, int]:
        """
        Clean preprocessing tuned for PP-OCRv5 (fast & halo-free):
        1. Upscales only small snips (< 640px max side, up to 1.5x) so tiny UI fonts
           don't lose spaces, while keeping full-size screenshots at crisp native resolution.
        2. Inverts dark-mode snips (median luma < 90) for higher dark-on-light accuracy.
        3. Adds a 12px replicated border so characters touching the snip edge aren't clipped.
        """
        h, w = image_np.shape[:2]
        max_side = max(h, w)
        scale = 1.0
        if max_side < 640:
            scale = min(1.5, 960.0 / max(1, max_side))
            proc = cv2.resize(
                image_np,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            proc = image_np.copy()

        # Dark-mode detection: if image is predominantly dark, invert for higher OCR accuracy
        gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
        if float(np.median(gray)) < 90.0:
            proc = cv2.bitwise_not(proc)

        pad = 12
        proc = cv2.copyMakeBorder(proc, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        return proc, scale, pad

    def warmup(self):
        """Initializes DirectML ONNX sessions and compiles shaders in background so UI boots instantly."""
        dummy = np.full((64, 192, 3), 255, dtype=np.uint8)
        with self._lock:
            try:
                self._init_engine()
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
            self._init_engine()
            raw_out = self.engine(proc_img, use_cls=False)

        if self._is_v3:
            if not raw_out or not getattr(raw_out, "txts", None):
                return []
            items = list(zip(raw_out.boxes, raw_out.txts, raw_out.scores))
        else:
            result, _ = raw_out
            if not result:
                return []
            items = result

        min_conf = self.min_confidence
        min_len = self.min_text_len
        text_boxes: List[Dict[str, Any]] = []

        for dt_boxes, text, score in items:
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

    @staticmethod
    def _has_visual_divider(image_np: np.ndarray, box_a: List[int], box_b: List[int]) -> bool:
        """
        Detects horizontal UI dividers, card borders, or background color shifts
        between two vertically stacked text boxes so distinct UI cards never merge.
        """
        if image_np is None or image_np.size == 0 or image_np.ndim < 2:
            return False
        img_h, img_w = image_np.shape[:2]
        x1, y1, w1, h1 = box_a
        x2, y2, w2, h2 = box_b
        if y1 > y2:
            x1, y1, w1, h1, x2, y2, w2, h2 = x2, y2, w2, h2, x1, y1, w1, h1

        gap_top = max(0, min(img_h - 1, y1 + h1))
        gap_bot = max(0, min(img_h, y2))
        if gap_bot - gap_top < 3:
            return False

        ox1 = max(0, max(x1, x2))
        ox2 = min(img_w, min(x1 + w1, x2 + w2))
        if ox2 - ox1 < 16:
            return False

        strip = image_np[gap_top:gap_bot, ox1:ox2]
        if strip.size == 0:
            return False
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY) if strip.ndim == 3 else strip
        row_means = gray.mean(axis=1)
        # Sharp horizontal divider line or card-edge transition inside the gap
        if float(row_means.max() - row_means.min()) >= 28.0:
            return True
        return False

    @staticmethod
    def _has_distinct_text_style(image_np: np.ndarray, box_a: List[int], box_b: List[int]) -> bool:
        """
        Detects when two stacked lines have noticeably different ink brightness/weight
        (e.g. bold dark title above muted gray subtitle/chapter metadata), so they stay split.
        """
        if image_np is None or image_np.size == 0 or image_np.ndim < 2:
            return False
        img_h, img_w = image_np.shape[:2]

        def _ink_luma(box: List[int]) -> float | None:
            x, y, w, h = box
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(img_w, x + w), min(img_h, y + h)
            if x2 - x1 < 4 or y2 - y1 < 4:
                return None
            crop = image_np[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            bg = float(np.median(gray))
            # On light background, ink is the darkest 10%; on dark background, ink is brightest 90%
            ink = float(np.percentile(gray, 10)) if bg >= 128.0 else float(np.percentile(gray, 90))
            return abs(bg - ink)

        c1 = _ink_luma(box_a)
        c2 = _ink_luma(box_b)
        if c1 is None or c2 is None:
            return False
        return abs(c1 - c2) >= 35.0

    def detect_paragraphs(
        self, image_np: np.ndarray, line_gap_threshold: int = 18
    ) -> List[Dict[str, Any]]:
        """
        2D spatial clustering of OCR lines into distinct paragraphs, speech bubbles,
        or UI rows — with strict guards against over-merging large chunks of text:
        - Splits on typography changes, horizontal UI dividers, paragraph-ending short lines,
          and non-overlapping columns.
        - Caps cluster size (max 5 lines) so a dense wall of text never becomes one giant overlay.
        """
        lines = self.detect_text(image_np)
        if not lines:
            return []

        n = len(lines)
        parent = list(range(n))
        cluster_size = [1] * n
        is_list_item = [bool(_LIST_PREFIX_RE.match(it["text"])) for it in lines]
        max_lines_per_block = 5

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(a: int, b: int):
            ra, rb = find(a), find(b)
            if ra != rb:
                if cluster_size[ra] + cluster_size[rb] > max_lines_per_block:
                    return
                parent[rb] = ra
                cluster_size[ra] += cluster_size[rb]

        # Sort lines top-to-bottom, left-to-right so merges happen between immediate neighbors
        lines.sort(key=lambda it: (it["box"][1], it["box"][0]))
        is_list_item = [bool(_LIST_PREFIX_RE.match(it["text"])) for it in lines]

        # Optional neural block/bubble detector partitioning (RT-DETR-v2 / CTD ONNX):
        # Assigns each OCR line to its predicted bubble/block ID so lines in different
        # neural bubbles NEVER bleed together, even if only 2px apart!
        neural_block_id: List[int] = [-1] * n
        block_detector = getattr(self, "_block_detector", None)
        if block_detector is not None:
            try:
                detected_blocks = block_detector.detect_blocks(image_np) or []
            except Exception:
                detected_blocks = []
            for idx, ln in enumerate(lines):
                lx, ly, lw, lh = ln["box"]
                cx, cy = lx + lw * 0.5, ly + lh * 0.5
                best_bid = -1
                best_area = float("inf")
                for bid, (bx, by, bw, bh) in enumerate(detected_blocks):
                    if bx <= cx <= bx + bw and by <= cy <= by + bh:
                        area = bw * bh
                        if area < best_area:
                            best_area = area
                            best_bid = bid
                neural_block_id[idx] = best_bid

        for i in range(n):
            x1, y1, w1, h1 = lines[i]["box"]
            r1, b1 = x1 + w1, y1 + h1
            for j in range(i + 1, n):
                # If a neural block detector assigned bubble IDs, enforce strict bubble boundaries
                bi, bj = neural_block_id[i], neural_block_id[j]
                if bi != -1 or bj != -1:
                    if bi == bj:
                        union(i, j)
                    continue

                x2, y2, w2, h2 = lines[j]["box"]
                r2, b2 = x2 + w2, y2 + h2

                # Early exit since lines are sorted by y
                if y2 - b1 > max(line_gap_threshold, h1):
                    break

                min_h = max(8, min(h1, h2))
                max_h = max(h1, h2)
                # Never merge different typography levels (e.g. heading + small subtitle/badge)
                if max_h / min_h > 1.22:
                    continue

                ref_h = max(12, min_h)
                v_gap = max(y1 - b2, y2 - b1)
                h_gap = max(x1 - r2, x2 - r1)
                v_overlap = min(b1, b2) - max(y1, y2)
                h_overlap = min(r1, r2) - max(x1, x2)

                # Case A: Same horizontal line split into two close word fragments
                max_inline_gap = min(14, max(6, int(ref_h * 0.58)))
                if v_overlap >= ref_h * 0.55 and h_gap <= max_inline_gap:
                    union(i, j)
                    continue

                # Case B: Vertically stacked lines in the same bubble / paragraph
                upper_idx, lower_idx = (i, j) if y1 <= y2 else (j, i)
                if is_list_item[lower_idx]:
                    continue

                # Must genuinely overlap horizontally (prevents merging separate columns/cards)
                min_w = max(1, min(w1, w2))
                if h_overlap < min_w * 0.25:
                    continue

                # Require either left-edge alignment (paragraphs) or center alignment (manga bubbles)
                left_aligned = abs(x1 - x2) <= max(12, int(ref_h * 1.0))
                center_aligned = abs((x1 + w1 * 0.5) - (x2 + w2 * 0.5)) <= max(18, int(ref_h * 1.4))
                if not (left_aligned or center_aligned):
                    continue

                # Tight vertical gap prevents merging distinct paragraphs or spaced UI rows
                max_v_gap = min(line_gap_threshold, max(5, int(ref_h * 0.36)))
                if v_gap > max_v_gap:
                    continue

                # Don't merge across an explicit paragraph ending (short upper line ending with punctuation)
                upper_text = lines[upper_idx]["text"].strip()
                upper_w = lines[upper_idx]["box"][2]
                lower_w = lines[lower_idx]["box"][2]
                if _SENTENCE_END_RE.search(upper_text) and upper_w < lower_w * 0.80:
                    continue

                # Don't merge across a visible horizontal card border / divider line
                if self._has_visual_divider(image_np, lines[upper_idx]["box"], lines[lower_idx]["box"]):
                    continue

                # Don't merge bold/dark title with muted gray subtitle/metadata underneath
                if self._has_distinct_text_style(image_np, lines[upper_idx]["box"], lines[lower_idx]["box"]):
                    continue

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
