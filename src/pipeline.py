from collections import OrderedDict
from difflib import SequenceMatcher
import re
import threading
import time
from typing import List, Optional, Tuple
import cv2
import numpy as np
from PyQt6.QtCore import QObject, QRect, pyqtSignal

from logger import get_logger
from models import Bubble, DisplayMode, SnipResult
from ocr_engine import OCREngine
from translator import LLMTranslator

log = get_logger("pipeline")

_NORM_RE = re.compile(r"[\s\W_]+", re.UNICODE)


class SnipPipeline(QObject):
    """
    Unified Snip-to-Translate & Live-Watch workflow controller.
    Takes a DPI-exact captured BGR image + its global logical QRect,
    runs 2D manga bubble OCR, maps coordinates back to exact logical screen pixels,
    and executes parallel (or live-streaming / batched API) translation with
    cancellation, cooldown backoff, stability debouncing, and fuzzy cache support.
    """

    result_updated = pyqtSignal(object)          # SnipResult
    direct_updated = pyqtSignal(str, bool)       # (translated_text, is_done)
    live_cleared = pyqtSignal()                  # clear capsules when watched zone becomes empty
    live_state_changed = pyqtSignal(str)         # "watching" | "translating" | "error"
    status_changed = pyqtSignal(str, str, str)   # (short_text, hex_color, tooltip_detail)

    def __init__(
        self,
        ocr: OCREngine,
        translator: LLMTranslator,
        server_ready: threading.Event,
        live_config: Optional[dict] = None,
    ):
        super().__init__()
        self.ocr = ocr
        self.translator = translator
        self._server_ready = server_ready
        self._lock = threading.Lock()
        self._active_req_id = 0

        lcfg = live_config or {}
        self._api_min_interval_s = float(lcfg.get("api_min_interval_s", 1.2))
        self._api_settle_ticks = max(1, int(lcfg.get("api_settle_ticks", 2)))
        self._api_timeout_s = float(lcfg.get("api_timeout_s", 25.0))
        self._similarity_threshold = float(lcfg.get("similarity_threshold", 0.88))
        self._fuzzy_cache_threshold = float(lcfg.get("fuzzy_cache_threshold", 0.92))

        # Live overlay watcher state (manga + subtitles)
        self._live_busy = threading.Event()
        self._live_active = False
        self._live_last_processed_thumb: Optional[np.ndarray] = None
        self._live_prev_tick_thumb: Optional[np.ndarray] = None
        self._live_stable_ticks: int = 0
        self._live_dirty: bool = False
        self._live_last_api_ts: float = 0.0
        self._live_last_norm_all: str = ""
        self._live_last_boxes: List[Tuple[int, int]] = []
        self._live_last_bubbles: List[Bubble] = []
        self._live_bubble_cache: OrderedDict[Tuple[str, str], str] = OrderedDict()
        self._live_cache_lock = threading.Lock()
        self._live_empty_streak: int = 0

    def cancel_active(self) -> int:
        with self._lock:
            self._active_req_id += 1
            return self._active_req_id

    def _is_stale(self, req_id: int) -> bool:
        return req_id != self._active_req_id

    def _emit_status(self, text: str, color: str, detail: str = ""):
        self.status_changed.emit(text, color, detail)

    def _lookup_live_cache(self, target_lang: str, norm_text: str) -> Optional[str]:
        if not norm_text:
            return None
        key = (target_lang, norm_text)
        with self._live_cache_lock:
            exact = self._live_bubble_cache.get(key)
            if exact is not None:
                self._live_bubble_cache.move_to_end(key)
                return exact

            # Fuzzy cache hit for minor 1-2 char OCR jitter on longer text
            n_len = len(norm_text)
            if n_len < 6:
                return None
            max_len_diff = max(2, int(n_len * 0.12))
            best_val: Optional[str] = None
            best_ratio = self._fuzzy_cache_threshold
            # Check most recent 200 entries for sub-millisecond performance
            checked = 0
            for (lang, cached_norm), val in reversed(self._live_bubble_cache.items()):
                if lang != target_lang:
                    continue
                if abs(len(cached_norm) - n_len) > max_len_diff:
                    continue
                ratio = SequenceMatcher(None, norm_text, cached_norm).ratio()
                if ratio >= best_ratio:
                    best_ratio = ratio
                    best_val = val
                    if ratio >= 0.97:
                        break
                checked += 1
                if checked >= 200:
                    break
            return best_val

    def _store_live_cache(self, target_lang: str, norm_text: str, translated: str):
        if not norm_text or not translated:
            return
        key = (target_lang, norm_text)
        with self._live_cache_lock:
            self._live_bubble_cache[key] = translated
            self._live_bubble_cache.move_to_end(key)
            if len(self._live_bubble_cache) > 1000:
                self._live_bubble_cache.popitem(last=False)

    def process_snip(
        self,
        image_bgr: np.ndarray,
        snip_rect: QRect,
        mode: DisplayMode,
        target_lang: str,
    ):
        """Starts background OCR + parallel translation for a captured snip."""
        req_id = self.cancel_active()
        self._emit_status("OCR...", "#F2CC60", "Running OCR on selected region")
        threading.Thread(
            target=self._worker,
            args=(req_id, image_bgr, QRect(snip_rect), mode, target_lang),
            daemon=True,
            name="snip-worker",
        ).start()

    def start_live_session(self):
        """Resets live watcher state for a new watched manga or subtitle zone."""
        self.cancel_active()
        self._live_active = True
        self._live_last_processed_thumb = None
        self._live_prev_tick_thumb = None
        self._live_stable_ticks = 0
        self._live_dirty = True
        self._live_last_api_ts = 0.0
        self._live_last_norm_all = ""
        self._live_last_boxes = []
        self._live_last_bubbles = []
        self._live_empty_streak = 0
        self._live_busy.clear()
        self.live_state_changed.emit("watching")
        self._emit_status("Live", "#7EE787", "Watching region for text changes")

    def stop_live_session(self):
        """Stops any in-flight live overlay translation cleanly."""
        self._live_active = False
        self.cancel_active()
        self._live_last_processed_thumb = None
        self._live_prev_tick_thumb = None
        self._live_stable_ticks = 0
        self._live_dirty = False
        self._live_last_norm_all = ""
        self._live_last_boxes = []
        self._live_last_bubbles = []
        self._live_empty_streak = 0
        self.live_cleared.emit()

    @staticmethod
    def _compute_dirty_roi(
        prev_thumb: Optional[np.ndarray],
        cur_thumb: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Partitions the 96x54 grayscale thumbnail into a 6x6 tile grid to find
        only the changed sub-region. Returns (x1, y1, x2, y2) in full-image pixel
        coordinates if <55% of tiles changed, or None to trigger a full-frame OCR.
        """
        if prev_thumb is None or prev_thumb.shape != cur_thumb.shape:
            return None
        th, tw = cur_thumb.shape[:2]
        rows, cols = 6, 6
        tile_h = max(1, th // rows)
        tile_w = max(1, tw // cols)
        diff = cv2.absdiff(cur_thumb, prev_thumb)

        dirty_cells: List[Tuple[int, int]] = []
        for r in range(rows):
            ry1 = r * tile_h
            ry2 = th if r == rows - 1 else (r + 1) * tile_h
            for c in range(cols):
                cx1 = c * tile_w
                cx2 = tw if c == cols - 1 else (c + 1) * tile_w
                patch = diff[ry1:ry2, cx1:cx2]
                if float(np.mean(patch > 18)) >= 0.03 or float(patch.mean()) >= 2.5:
                    dirty_cells.append((r, c))

        if not dirty_cells:
            return None
        if len(dirty_cells) / float(rows * cols) >= 0.55:
            return None

        min_r = min(r for r, _ in dirty_cells)
        max_r = max(r for r, _ in dirty_cells)
        min_c = min(c for _, c in dirty_cells)
        max_c = max(c for _, c in dirty_cells)

        margin = 14
        x1 = max(0, int((min_c / cols) * img_w) - margin)
        y1 = max(0, int((min_r / rows) * img_h) - margin)
        x2 = min(img_w, int(((max_c + 1) / cols) * img_w) + margin)
        y2 = min(img_h, int(((max_r + 1) / rows) * img_h) + margin)

        if (x2 - x1) < 24 or (y2 - y1) < 24:
            return None
        # Only use partial crop if it genuinely saves area (<65% of full height or area)
        if (x2 - x1) * (y2 - y1) >= img_w * img_h * 0.65:
            return None
        return (x1, y1, x2, y2)

    def submit_live_frame(self, image_bgr: np.ndarray, watch_rect: QRect, target_lang: str):
        """
        Provider-aware multi-layer change detection for Live mode:
          1. Area-based pixel diff ignores mouse cursor & minor video compression noise.
          2. Motion-settle check waits until active scrolling/typewriter text stabilizes
             (extra settle ticks for remote APIs to conserve quota).
          3. Rate-limit & cooldown awareness for remote APIs (shows countdown instead of hammering).
          4. Fuzzy text similarity + position tolerance + fuzzy bubble cache avoids redundant calls.
        """
        if not self._live_active:
            return
        if image_bgr is None or image_bgr.size == 0:
            return

        small = cv2.resize(
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY),
            (96, 54),
            interpolation=cv2.INTER_AREA,
        )

        # If a worker is already running, track whether pixels changed so we re-check promptly
        if self._live_busy.is_set():
            if self._live_last_processed_thumb is not None:
                diff = cv2.absdiff(small, self._live_last_processed_thumb)
                if float(np.mean(diff > 18)) >= 0.008 or float(diff.mean()) >= 1.5:
                    self._live_dirty = True
            self._live_prev_tick_thumb = small
            return

        is_remote = self.translator.is_remote_api

        # Check motion vs previous tick
        if self._live_prev_tick_thumb is not None:
            motion = cv2.absdiff(small, self._live_prev_tick_thumb)
            motion_ratio = float(np.mean(motion > 20))
            if motion_ratio > (0.04 if is_remote else 0.18):
                # Screen is actively scrolling or subtitles are fading/typing in -> reset settle counter
                self._live_prev_tick_thumb = small
                self._live_stable_ticks = 0
                self._live_dirty = True
                return
            self._live_stable_ticks += 1
        else:
            self._live_stable_ticks = self._api_settle_ticks  # First frame runs immediately
        self._live_prev_tick_thumb = small

        # Layer 1: Compare against the last frame we actually processed
        if not self._live_dirty and self._live_last_processed_thumb is not None:
            diff = cv2.absdiff(small, self._live_last_processed_thumb)
            changed_ratio = float(np.mean(diff > 18))
            mean_diff = float(diff.mean())
            if changed_ratio < 0.008 and mean_diff < 1.5:
                return

        # Remote API stability debounce: wait for frame to settle before spending API quota
        if is_remote and self._live_last_processed_thumb is not None:
            if self._live_stable_ticks < self._api_settle_ticks:
                return

        # Remote API rate-limit / cooldown guard
        if is_remote:
            cooldown = self.translator.get_cooldown_remaining()
            if cooldown > 0.0:
                detail = (
                    self.translator.last_error.detail
                    if self.translator.last_error
                    else f"Rate limited — retrying in {cooldown:.1f}s"
                )
                self.live_state_changed.emit("error")
                self._emit_status(f"429 {int(cooldown) + 1}s", "#F2CC60", detail)
                return

            since_last = time.monotonic() - self._live_last_api_ts
            if self._live_last_api_ts > 0 and since_last < self._api_min_interval_s:
                return

        prev_processed = self._live_last_processed_thumb
        img_h, img_w = image_bgr.shape[:2]
        dirty_roi = (
            self._compute_dirty_roi(prev_processed, small, img_w, img_h)
            if self._live_last_bubbles
            else None
        )

        self._live_last_processed_thumb = small
        self._live_dirty = False
        self._live_busy.set()
        req_id = self._active_req_id
        threading.Thread(
            target=self._live_worker,
            args=(req_id, image_bgr, QRect(watch_rect), target_lang, dirty_roi),
            daemon=True,
            name="live-worker",
        ).start()

    def _live_worker(
        self,
        req_id: int,
        image_bgr: np.ndarray,
        watch_rect: QRect,
        target_lang: str,
        dirty_roi: Optional[Tuple[int, int, int, int]] = None,
    ):
        try:
            if not self._live_active or self._is_stale(req_id):
                return

            img_h, img_w = image_bgr.shape[:2]
            sx = watch_rect.width() / max(1, img_w)
            sy = watch_rect.height() / max(1, img_h)

            preserved_bubbles: List[Bubble] = []
            if dirty_roi is not None and self._live_last_bubbles:
                dx1, dy1, dx2, dy2 = dirty_roi
                sub_img = image_bgr[dy1:dy2, dx1:dx2]
                raw_sub = self.ocr.detect_paragraphs(sub_img)
                raw_bubbles = []
                for b in raw_sub:
                    bx, by, bw, bh = b["box"]
                    raw_bubbles.append({
                        "text": b["text"],
                        "box": [bx + dx1, by + dy1, bw, bh],
                        "confidence": b["confidence"],
                    })
                dirty_logical = QRect(
                    round(dx1 * sx),
                    round(dy1 * sy),
                    max(1, round((dx2 - dx1) * sx)),
                    max(1, round((dy2 - dy1) * sy)),
                )
                for old_b in self._live_last_bubbles:
                    if not old_b.rel_rect.intersects(dirty_logical):
                        preserved_bubbles.append(
                            Bubble(
                                index=old_b.index,
                                rel_rect=QRect(old_b.rel_rect),
                                screen_rect=QRect(old_b.screen_rect),
                                original=old_b.original,
                                translated=old_b.translated,
                                done=old_b.done,
                            )
                        )
            else:
                raw_bubbles = self.ocr.detect_paragraphs(image_bgr)

            if not self._live_active or self._is_stale(req_id):
                return

            if not raw_bubbles and not preserved_bubbles:
                self._live_empty_streak += 1
                if self._live_empty_streak >= 2 and self._live_last_norm_all:
                    self._live_last_norm_all = ""
                    self._live_last_boxes = []
                    self._live_last_bubbles = []
                    self.live_cleared.emit()
                    self.live_state_changed.emit("watching")
                    self._emit_status("Live", "#7EE787", "Watching region (no text)")
                return

            self._live_empty_streak = 0

            bubbles: List[Bubble] = list(preserved_bubbles)
            for b in raw_bubbles:
                bx, by, bw, bh = b["box"]
                rx = round(bx * sx)
                ry = round(by * sy)
                rw = max(1, round(bw * sx))
                rh = max(1, round(bh * sy))
                rel_rect = QRect(rx, ry, rw, rh)
                screen_rect = QRect(watch_rect.x() + rx, watch_rect.y() + ry, rw, rh)
                bubbles.append(
                    Bubble(
                        index=len(bubbles),
                        rel_rect=rel_rect,
                        screen_rect=screen_rect,
                        original=b["text"],
                    )
                )

            bubbles.sort(key=lambda b: (b.rel_rect.y(), b.rel_rect.x()))
            norm_parts: List[str] = []
            centers: List[Tuple[int, int]] = []
            for idx, b in enumerate(bubbles):
                b.index = idx
                norm_parts.append(_NORM_RE.sub("", b.original).lower())
                centers.append((b.rel_rect.center().x(), b.rel_rect.center().y()))

            norm_all = "|".join(norm_parts)

            # Layer 3: Fuzzy text + position stability gate (ignores OCR jitter!)
            if self._live_last_norm_all and dirty_roi is None:
                sim = SequenceMatcher(None, norm_all, self._live_last_norm_all).ratio()
                same_pos = (
                    len(centers) == len(self._live_last_boxes)
                    and all(
                        abs(c1[0] - c2[0]) <= 24 and abs(c1[1] - c2[1]) <= 24
                        for c1, c2 in zip(centers, self._live_last_boxes)
                    )
                )
                if sim >= self._similarity_threshold and same_pos:
                    return

            # Check per-bubble exact + fuzzy cache so unchanged bubbles never hit LLM/API
            uncached_indices: List[int] = []
            for idx, b in enumerate(bubbles):
                if b.done and b.translated:
                    continue
                cached_tr = self._lookup_live_cache(target_lang, norm_parts[idx])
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

            # All bubbles already cached/preserved -> instant 0ms update!
            if not uncached_indices:
                self._live_last_norm_all = norm_all
                self._live_last_boxes = centers
                self._live_last_bubbles = self._snapshot(result).bubbles
                self.live_state_changed.emit("watching")
                self.result_updated.emit(self._snapshot(result))
                return

            self._server_ready.wait(timeout=65)
            if not self._live_active or self._is_stale(req_id):
                return

            is_remote = self.translator.is_remote_api
            if is_remote:
                self._live_last_api_ts = time.monotonic()
                self.live_state_changed.emit("translating")
                self._emit_status("API...", "#F2CC60", f"Translating {len(uncached_indices)} item(s) via {self.translator.provider}")
            else:
                self.live_state_changed.emit("translating")

            t0 = time.perf_counter()
            update_lock = threading.Lock()
            to_translate = [bubbles[i].original for i in uncached_indices]

            def on_item_done(local_i: int, translated: str, succeeded: bool):
                if not self._live_active or self._is_stale(req_id):
                    return
                if not succeeded:
                    return
                global_i = uncached_indices[local_i]
                with update_lock:
                    bubbles[global_i].translated = translated
                    bubbles[global_i].done = True
                    self._store_live_cache(target_lang, norm_parts[global_i], translated)
                    snap = self._snapshot(result)
                self.result_updated.emit(snap)

            batch_res = self.translator.translate_parallel_detailed(
                to_translate,
                target_lang=target_lang,
                on_item_done=on_item_done,
                cancel_check=lambda: (not self._live_active) or self._is_stale(req_id),
                timeout_s=self._api_timeout_s if is_remote else None,
                is_live=True,
            )

            if not self._live_active or self._is_stale(req_id):
                return

            if batch_res.error is not None:
                # Do NOT lock _live_last_norm_all or poison cache; mark dirty so it retries cleanly!
                self._live_dirty = True
                self._live_last_processed_thumb = None
                err = batch_res.error
                color = "#F2CC60" if err.code == "429" else "#FF6B6B"
                self.live_state_changed.emit("error")
                self._emit_status(err.short_label, color, err.detail)
                # Still emit any bubbles that DID succeed (cached or partial chunk)
                if any(b.done for b in bubbles):
                    self.result_updated.emit(self._snapshot(result))
                return

            # All requested bubbles succeeded (or had no hard error)
            if len(batch_res.succeeded_indices) == len(to_translate):
                self._live_last_norm_all = norm_all
                self._live_last_boxes = centers
                self._live_last_bubbles = self._snapshot(result).bubbles
            else:
                # Partial parse miss: allow next tick to retry missing items
                self._live_dirty = True

            result.elapsed_s = time.perf_counter() - t0
            self.live_state_changed.emit("watching")
            self.result_updated.emit(self._snapshot(result))
            self._emit_status(
                f"L {result.elapsed_s:.1f}s",
                "#7EE787",
                f"Live translated {len(bubbles)} item(s) in {result.elapsed_s:.2f}s ({self.translator.provider})",
            )
        except Exception as e:
            log.exception("Live overlay worker error: %s", e)
            self._live_dirty = True
            self.live_state_changed.emit("error")
            self._emit_status("Live Err", "#FF6B6B", str(e))
        finally:
            self._live_busy.clear()

    def translate_direct(self, text: str, target_lang: str):
        """Streams a direct user-typed translation for the HUD dropdown box."""
        clean = text.strip()
        if not clean:
            self.direct_updated.emit("", True)
            return
        req_id = self.cancel_active()
        self._emit_status("...", "#F2CC60", f"Translating text via {self.translator.provider}")
        threading.Thread(
            target=self._direct_worker,
            args=(req_id, clean, target_lang),
            daemon=True,
            name="direct-worker",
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
                if not latest and self.translator.last_error is not None:
                    err = self.translator.last_error
                    self.direct_updated.emit(f"[Error] {err.detail}", True)
                    self._emit_status(err.short_label, "#FF6B6B", err.detail)
                    return
                dt = time.perf_counter() - t0
                self.direct_updated.emit(latest, True)
                self._emit_status(f"{dt:.2f}s", "#7EE787", f"Translated in {dt:.2f}s ({self.translator.provider})")
        except Exception as e:
            log.exception("Direct translate error: %s", e)
            self.direct_updated.emit(f"[Error] {e}", True)
            self._emit_status("Error", "#FF6B6B", str(e))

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
                self._emit_status("Ready", "#7EE787")
                return

            raw_bubbles = self.ocr.detect_paragraphs(image_bgr)
            if self._is_stale(req_id):
                return
            if not raw_bubbles:
                self._emit_status("No text", "#8899AA", "No text detected in selected region")
                return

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

            self._emit_status(f"0/{len(bubbles)}", "#F2CC60", f"Translating {len(bubbles)} item(s)")
            self.result_updated.emit(self._snapshot(result))

            self._server_ready.wait(timeout=65)
            if self._is_stale(req_id):
                return

            # Single bubble in Overlay or Point mode -> live token streaming
            if len(bubbles) == 1:
                result.is_streaming_single = True
                last_emit = 0.0
                got_any = False
                for partial in self.translator.translate_single_stream(
                    bubbles[0].original,
                    target_lang=target_lang,
                    cancel_check=lambda: self._is_stale(req_id),
                ):
                    if self._is_stale(req_id):
                        return
                    got_any = True
                    result.stream_text = partial
                    bubbles[0].translated = partial
                    now = time.perf_counter()
                    if now - last_emit >= 0.016:
                        self.result_updated.emit(self._snapshot(result))
                        last_emit = now

                if not self._is_stale(req_id):
                    if not got_any and self.translator.last_error is not None:
                        err = self.translator.last_error
                        bubbles[0].translated = f"[{err.short_label}] {bubbles[0].original}"
                        bubbles[0].done = True
                        self.result_updated.emit(self._snapshot(result))
                        self._emit_status(err.short_label, "#FF6B6B", err.detail)
                        return
                    bubbles[0].done = True
                    result.elapsed_s = time.perf_counter() - t0
                    self.result_updated.emit(self._snapshot(result))
                    self._emit_status(
                        f"{result.elapsed_s:.2f}s",
                        "#7EE787",
                        f"Translated in {result.elapsed_s:.2f}s ({self.translator.provider})",
                    )
                return

            # Multi-bubble or Overlay -> parallel slots (local) or chunked JSON batch (API)
            update_lock = threading.Lock()
            texts = [b.original for b in bubbles]

            def on_item_done(idx: int, translated: str, succeeded: bool):
                if self._is_stale(req_id):
                    return
                with update_lock:
                    bubbles[idx].translated = translated
                    bubbles[idx].done = True
                    done_n = result.done_count
                    snap = self._snapshot(result)
                self._emit_status(f"{done_n}/{len(bubbles)}", "#F2CC60")
                self.result_updated.emit(snap)

            batch_res = self.translator.translate_parallel_detailed(
                texts,
                target_lang=target_lang,
                on_item_done=on_item_done,
                cancel_check=lambda: self._is_stale(req_id),
            )

            if not self._is_stale(req_id):
                result.elapsed_s = time.perf_counter() - t0
                self.result_updated.emit(self._snapshot(result))
                if batch_res.error is not None:
                    err = batch_res.error
                    color = "#F2CC60" if err.code == "429" else "#FF6B6B"
                    self._emit_status(err.short_label, color, err.detail)
                else:
                    self._emit_status(
                        f"{result.elapsed_s:.2f}s",
                        "#7EE787",
                        f"Translated {len(bubbles)} item(s) in {result.elapsed_s:.2f}s ({self.translator.provider})",
                    )

        except Exception as e:
            log.exception("Snip pipeline error: %s", e)
            self._emit_status("Error", "#FF6B6B", str(e))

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
