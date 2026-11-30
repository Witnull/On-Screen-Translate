from difflib import SequenceMatcher
import re
import threading
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from PyQt6.QtCore import QObject, QRect, pyqtSignal

from models import Bubble, DisplayMode, SnipResult
from ocr_engine import OCREngine
from translator import LLMTranslator

_NORM_RE = re.compile(r"[\s\W_]+", re.UNICODE)


class SnipPipeline(QObject):
    """
    Unified Snip-to-Translate workflow controller.
    Takes a DPI-exact captured BGR image + its global logical QRect,
    runs 2D manga bubble OCR, maps coordinates back to exact logical screen pixels,
    and executes parallel (or live-streaming) translation with cancellation support.
    """

    result_updated = pyqtSignal(object)     # SnipResult
    direct_updated = pyqtSignal(str, bool)  # (translated_text, is_done)
    live_cleared = pyqtSignal()             # clear capsules when watched zone becomes empty
    status_changed = pyqtSignal(str, str)   # (text, hex_color)

    def __init__(
        self,
        ocr: OCREngine,
        translator: LLMTranslator,
        server_ready: threading.Event,
    ):
        super().__init__()
        self.ocr = ocr
        self.translator = translator
        self._server_ready = server_ready
        self._lock = threading.Lock()
        self._active_req_id = 0

        # Live overlay watcher state (manga + subtitles)
        self._live_busy = threading.Event()
        self._live_active = False
        self._live_last_processed_thumb: Optional[np.ndarray] = None
        self._live_prev_tick_thumb: Optional[np.ndarray] = None
        self._live_last_norm_all: str = ""
        self._live_last_boxes: List[Tuple[int, int]] = []
        self._live_bubble_cache: Dict[str, str] = {}
        self._live_empty_streak: int = 0

    def cancel_active(self) -> int:
        with self._lock:
            self._active_req_id += 1
            return self._active_req_id

    def _is_stale(self, req_id: int) -> bool:
        return req_id != self._active_req_id

    def process_snip(
        self,
        image_bgr: np.ndarray,
        snip_rect: QRect,
        mode: DisplayMode,
        target_lang: str,
    ):
        """Starts background OCR + parallel translation for a captured snip."""
        req_id = self.cancel_active()
        self.status_changed.emit("OCR...", "#F2CC60")
        threading.Thread(
            target=self._worker,
            args=(req_id, image_bgr, QRect(snip_rect), mode, target_lang),
            daemon=True,
        ).start()

    def start_live_session(self):
        """Resets live watcher state for a new watched manga or subtitle zone."""
        self.cancel_active()
        self._live_active = True
        self._live_last_processed_thumb = None
        self._live_prev_tick_thumb = None
        self._live_last_norm_all = ""
        self._live_last_boxes = []
        self._live_empty_streak = 0
        self._live_busy.clear()
        self.status_changed.emit("Live", "#7EE787")

    def stop_live_session(self):
        """Stops any in-flight live overlay translation cleanly."""
        self._live_active = False
        self.cancel_active()
        self._live_last_processed_thumb = None
        self._live_prev_tick_thumb = None
        self._live_last_norm_all = ""
        self._live_last_boxes = []
        self._live_empty_streak = 0
        self.live_cleared.emit()

    def submit_live_frame(self, image_bgr: np.ndarray, watch_rect: QRect, target_lang: str):
        """
        3-layer change detection so Live mode NEVER wastes GPU/LLM regenerating:
          1. Area-based pixel diff ignores mouse cursor & minor video compression noise.
          2. Motion-settle check waits until active manga scrolling stops before running OCR.
          3. Fuzzy text similarity (>=88%) + position tolerance (25px) ignores OCR jitter.
        """
        if not self._live_active or self._live_busy.is_set():
            return
        if image_bgr is None or image_bgr.size == 0:
            return

        small = cv2.resize(
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY),
            (96, 54),
            interpolation=cv2.INTER_AREA,
        )

        # Check if screen is actively scrolling right now (large jump vs previous 250ms tick)
        if self._live_prev_tick_thumb is not None:
            motion = cv2.absdiff(small, self._live_prev_tick_thumb)
            if float(np.mean(motion > 22)) > 0.18:
                # User is mid-scroll: record frame and wait 1 tick for page to settle
                self._live_prev_tick_thumb = small
                return
        self._live_prev_tick_thumb = small

        # Layer 1: Compare against the last frame we actually processed
        if self._live_last_processed_thumb is not None:
            diff = cv2.absdiff(small, self._live_last_processed_thumb)
            changed_ratio = float(np.mean(diff > 18))
            mean_diff = float(diff.mean())
            # Ignore mouse cursor (<0.8% area) & tiny compression noise
            if changed_ratio < 0.008 and mean_diff < 1.5:
                return

        self._live_last_processed_thumb = small
        self._live_busy.set()
        req_id = self._active_req_id
        threading.Thread(
            target=self._live_worker,
            args=(req_id, image_bgr, QRect(watch_rect), target_lang),
            daemon=True,
        ).start()

    def _live_worker(
        self, req_id: int, image_bgr: np.ndarray, watch_rect: QRect, target_lang: str
    ):
        try:
            if not self._live_active or self._is_stale(req_id):
                return

            img_h, img_w = image_bgr.shape[:2]
            raw_bubbles = self.ocr.detect_paragraphs(image_bgr)
            if not self._live_active or self._is_stale(req_id):
                return

            if not raw_bubbles:
                self._live_empty_streak += 1
                if self._live_empty_streak >= 2 and self._live_last_norm_all:
                    self._live_last_norm_all = ""
                    self._live_last_boxes = []
                    self.live_cleared.emit()
                return

            self._live_empty_streak = 0
            sx = watch_rect.width() / max(1, img_w)
            sy = watch_rect.height() / max(1, img_h)

            bubbles = []
            norm_parts = []
            centers: List[Tuple[int, int]] = []
            for idx, b in enumerate(raw_bubbles):
                bx, by, bw, bh = b["box"]
                rx = round(bx * sx)
                ry = round(by * sy)
                rw = max(1, round(bw * sx))
                rh = max(1, round(bh * sy))
                rel_rect = QRect(rx, ry, rw, rh)
                screen_rect = QRect(watch_rect.x() + rx, watch_rect.y() + ry, rw, rh)
                bubbles.append(
                    Bubble(
                        index=idx,
                        rel_rect=rel_rect,
                        screen_rect=screen_rect,
                        original=b["text"],
                    )
                )
                norm_parts.append(_NORM_RE.sub("", b["text"]).lower())
                centers.append((rx + rw // 2, ry + rh // 2))

            norm_all = "|".join(norm_parts)

            # Layer 3: Fuzzy text + position stability gate (ignores OCR jitter!)
            if self._live_last_norm_all:
                sim = SequenceMatcher(None, norm_all, self._live_last_norm_all).ratio()
                same_pos = (
                    len(centers) == len(self._live_last_boxes)
                    and all(
                        abs(c1[0] - c2[0]) <= 24 and abs(c1[1] - c2[1]) <= 24
                        for c1, c2 in zip(centers, self._live_last_boxes)
                    )
                )
                if sim >= 0.88 and same_pos:
                    return

            self._live_last_norm_all = norm_all
            self._live_last_boxes = centers

            # Check per-bubble normalized cache first so unchanged bubbles never hit LLM
            uncached_indices: List[int] = []
            for idx, b in enumerate(bubbles):
                key = f"{target_lang}:{norm_parts[idx]}"
                cached_tr = self._live_bubble_cache.get(key)
                if cached_tr:
                    b.translated = cached_tr
                    b.done = True
                else:
                    uncached_indices.append(idx)

            result = SnipResult(
                req_id=req_id,
                snip_rect=watch_rect,
                target_lang=target_lang,
                bubbles=bubbles,
            )

            # All bubbles already cached (e.g. slight scroll) -> instant 0ms reposition!
            if not uncached_indices:
                self.result_updated.emit(self._snapshot(result))
                return

            self._server_ready.wait(timeout=65)
            if not self._live_active or self._is_stale(req_id):
                return

            t0 = time.perf_counter()
            update_lock = threading.Lock()
            to_translate = [bubbles[i].original for i in uncached_indices]

            def on_item_done(local_i: int, translated: str):
                if not self._live_active or self._is_stale(req_id):
                    return
                global_i = uncached_indices[local_i]
                key = f"{target_lang}:{norm_parts[global_i]}"
                with update_lock:
                    bubbles[global_i].translated = translated
                    bubbles[global_i].done = True
                    self._live_bubble_cache[key] = translated
                    if len(self._live_bubble_cache) > 1000:
                        self._live_bubble_cache.pop(next(iter(self._live_bubble_cache)))
                    snap = self._snapshot(result)
                self.result_updated.emit(snap)

            self.translator.translate_parallel(
                to_translate,
                target_lang=target_lang,
                on_item_done=on_item_done,
                cancel_check=lambda: (not self._live_active) or self._is_stale(req_id),
            )

            if self._live_active and not self._is_stale(req_id):
                result.elapsed_s = time.perf_counter() - t0
                self.result_updated.emit(self._snapshot(result))
                self.status_changed.emit(f"L {result.elapsed_s:.1f}s", "#7EE787")
        except Exception as e:
            print(f"[Live Overlay Error] {e}")
        finally:
            self._live_busy.clear()

    def translate_direct(self, text: str, target_lang: str):
        """Streams a direct user-typed translation for the HUD dropdown box."""
        clean = text.strip()
        if not clean:
            self.direct_updated.emit("", True)
            return
        req_id = self.cancel_active()
        self.status_changed.emit("...", "#F2CC60")
        threading.Thread(
            target=self._direct_worker,
            args=(req_id, clean, target_lang),
            daemon=True,
        ).start()

    def _direct_worker(self, req_id: int, text: str, target_lang: str):
        t0 = time.perf_counter()
        try:
            self._server_ready.wait(timeout=65)
            if self._is_stale(req_id):
                return

            last_emit = 0.0
            latest = ""
            for partial in self.translator.translate_single_stream(
                text, target_lang=target_lang, cancel_check=lambda: self._is_stale(req_id)
            ):
                if self._is_stale(req_id):
                    return
                latest = partial
                now = time.perf_counter()
                if now - last_emit >= 0.016:
                    self.direct_updated.emit(latest, False)
                    last_emit = now

            if not self._is_stale(req_id):
                dt = time.perf_counter() - t0
                self.direct_updated.emit(latest, True)
                self.status_changed.emit(f"{dt:.2f}s", "#7EE787")
        except Exception as e:
            print(f"[Direct Translate Error] {e}")
            self.direct_updated.emit("", True)
            self.status_changed.emit("Error", "#FF6B6B")

    def _worker(
        self,
        req_id: int,
        image_bgr: np.ndarray,
        snip_rect: QRect,
        mode: DisplayMode,
        target_lang: str,
    ):
        t0 = time.perf_counter()
        try:
            img_h, img_w = image_bgr.shape[:2]
            if img_w <= 0 or img_h <= 0:
                self.status_changed.emit("Ready", "#7EE787")
                return

            raw_bubbles = self.ocr.detect_paragraphs(image_bgr)
            if self._is_stale(req_id):
                return
            if not raw_bubbles:
                self.status_changed.emit("No text", "#8899AA")
                return

            # Exact physical-image -> logical-screen coordinate mapping (zero DPI offset!)
            sx = snip_rect.width() / img_w
            sy = snip_rect.height() / img_h

            bubbles = []
            for idx, b in enumerate(raw_bubbles):
                bx, by, bw, bh = b["box"]
                rx = round(bx * sx)
                ry = round(by * sy)
                rw = max(1, round(bw * sx))
                rh = max(1, round(bh * sy))
                rel_rect = QRect(rx, ry, rw, rh)
                screen_rect = QRect(snip_rect.x() + rx, snip_rect.y() + ry, rw, rh)
                bubbles.append(
                    Bubble(
                        index=idx,
                        rel_rect=rel_rect,
                        screen_rect=screen_rect,
                        original=b["text"],
                    )
                )

            result = SnipResult(
                req_id=req_id,
                snip_rect=snip_rect,
                target_lang=target_lang,
                bubbles=bubbles,
            )

            # Emit immediately so UI shows placeholders at exact bubble positions
            self.status_changed.emit(f"0/{len(bubbles)}", "#F2CC60")
            self.result_updated.emit(self._snapshot(result))

            self._server_ready.wait(timeout=65)
            if self._is_stale(req_id):
                return

            # Single bubble in Pointer mode -> live token streaming (~110ms TTFT)
            if len(bubbles) == 1 and mode == DisplayMode.POINTER:
                result.is_streaming_single = True
                last_emit = 0.0
                for partial in self.translator.translate_single_stream(
                    bubbles[0].original,
                    target_lang=target_lang,
                    cancel_check=lambda: self._is_stale(req_id),
                ):
                    if self._is_stale(req_id):
                        return
                    result.stream_text = partial
                    bubbles[0].translated = partial
                    now = time.perf_counter()
                    if now - last_emit >= 0.016:
                        self.result_updated.emit(self._snapshot(result))
                        last_emit = now

                if not self._is_stale(req_id):
                    bubbles[0].done = True
                    result.elapsed_s = time.perf_counter() - t0
                    self.result_updated.emit(self._snapshot(result))
                    self.status_changed.emit(f"{result.elapsed_s:.2f}s", "#7EE787")
                return

            # Multi-bubble or Overlay / Side-by-Side -> 4-way parallel continuous batching
            update_lock = threading.Lock()
            texts = [b.original for b in bubbles]

            def on_item_done(idx: int, translated: str):
                if self._is_stale(req_id):
                    return
                with update_lock:
                    bubbles[idx].translated = translated
                    bubbles[idx].done = True
                    done_n = result.done_count
                    snap = self._snapshot(result)
                self.status_changed.emit(f"{done_n}/{len(bubbles)}", "#F2CC60")
                self.result_updated.emit(snap)

            self.translator.translate_parallel(
                texts,
                target_lang=target_lang,
                on_item_done=on_item_done,
                cancel_check=lambda: self._is_stale(req_id),
            )

            if not self._is_stale(req_id):
                result.elapsed_s = time.perf_counter() - t0
                self.result_updated.emit(self._snapshot(result))
                self.status_changed.emit(f"{result.elapsed_s:.2f}s", "#7EE787")

        except Exception as e:
            print(f"[Pipeline Error] {e}")
            self.status_changed.emit("Error", "#FF6B6B")

    @staticmethod
    def _snapshot(res: SnipResult) -> SnipResult:
        return SnipResult(
            req_id=res.req_id,
            snip_rect=QRect(res.snip_rect),
            target_lang=res.target_lang,
            bubbles=[
                Bubble(
                    index=b.index,
                    rel_rect=QRect(b.rel_rect),
                    screen_rect=QRect(b.screen_rect),
                    original=b.original,
                    translated=b.translated,
                    done=b.done,
                )
                for b in res.bubbles
            ],
            elapsed_s=res.elapsed_s,
            is_streaming_single=res.is_streaming_single,
            stream_text=res.stream_text,
        )
