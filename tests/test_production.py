import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import numpy as np
from PyQt6.QtCore import QRect
from PyQt6.QtWidgets import QApplication

ROOT_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT_DIR / "src"))

from config import load_config, resolve_provider_settings, save_config
from models import Bubble, SnipResult
from ocr_engine import OCREngine
from pipeline import SnipPipeline
from translator import LLMTranslator, _strip_reasoning
from ui.views import OverlayView, _resolve_vertical_overlaps


class _FakeResponse:
    def __init__(self, status_code: int = 200, json_data=None, text: str = "", headers=None):
        self.status_code = status_code
        self._json = json_data
        self.text = text or (json.dumps(json_data) if json_data is not None else "")
        self.headers = headers or {}

    def json(self):
        if self._json is None:
            raise ValueError("No JSON")
        return self._json

    def read(self):
        return self.text.encode("utf-8")


class _FakeStreamCtx:
    def __init__(self, status_code: int, lines: list[str], headers=None, text: str = ""):
        self.status_code = status_code
        self._lines = lines
        self.headers = headers or {}
        self.text = text

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_lines(self):
        for line in self._lines:
            yield line

    def read(self):
        return self.text.encode("utf-8")

    def json(self):
        return json.loads(self.text) if self.text else {}


class TestConfig(unittest.TestCase):
    def test_deep_merge_and_atomic_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "config.json").write_text(
                json.dumps({"api": {"provider": "gemini", "presets": {"gemini": {"base_url": "https://x"}}}}),
                encoding="utf-8",
            )
            cfg = load_config(tmp_path)
            self.assertEqual(cfg["api"]["provider"], "gemini")
            self.assertIn("live", cfg)
            self.assertEqual(cfg["live"]["api_settle_ticks"], 2)

            cfg["overlay"]["hud_pos"] = [120, 45]
            self.assertTrue(save_config(cfg, tmp_path))
            reloaded = load_config(tmp_path)
            self.assertEqual(reloaded["overlay"]["hud_pos"], [120, 45])

    def test_resolve_provider_no_key_bleed(self):
        cfg = {
            "api": {
                "provider": "openai",
                "api_key": "sk-openai-only",
                "presets": {
                    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "api_key_env": "TEST_OAI_KEY"},
                    "gemini": {"base_url": "https://gemini.example/v1", "model": "gemini-2.5-flash", "api_key_env": "TEST_GEM_KEY"},
                },
            }
        }
        os.environ.pop("TEST_GEM_KEY", None)
        base_url, model, api_key, key_env = resolve_provider_settings(cfg, "gemini")
        self.assertEqual(base_url, "https://gemini.example/v1")
        self.assertEqual(model, "gemini-2.5-flash")
        self.assertEqual(api_key, "")
        self.assertEqual(key_env, "TEST_GEM_KEY")


class TestTranslator(unittest.TestCase):
    def test_strip_reasoning(self):
        self.assertEqual(_strip_reasoning("<think>internal thoughts</think>Xin chào"), "Xin chào")
        self.assertEqual(_strip_reasoning("<think>truncated reasoning"), "")

    def test_parse_batch_formats(self):
        # 1. JSON with <think> and markdown fence
        raw = '<think>translating...</think>\n```json\n{"1": "Xin chào", "2": "Tạm biệt"}\n```'
        parsed = LLMTranslator._parse_batch_response(raw, 2)
        self.assertEqual(parsed, {1: "Xin chào", 2: "Tạm biệt"})

        # 2. JSON array
        parsed_arr = LLMTranslator._parse_batch_response('["Một", "Hai"]', 2)
        self.assertEqual(parsed_arr, {1: "Một", 2: "Hai"})

        # 3. Fallback numbered lines
        parsed_lines = LLMTranslator._parse_batch_response("1: Xin chào\n2. Tạm biệt", 2)
        self.assertEqual(parsed_lines, {1: "Xin chào", 2: "Tạm biệt"})

        # 4. Truncated JSON recovery (e.g. OpenRouter hit max_tokens mid-string)
        truncated = (
            '{"1": "Baidu:ERNIE-5.5-Flash-Preview (miễn phí)", "2": "API", '
            '"3": "Thử mô hình này", "4": "So sánh", "5": "baidu/ernie-5.5-flash-preview:free", '
            '"6": "Trọng số'
        )
        parsed_trunc = LLMTranslator._parse_batch_response(truncated, 6)
        self.assertEqual(len(parsed_trunc), 5)
        self.assertEqual(parsed_trunc[3], "Thử mô hình này")
        self.assertGreaterEqual(
            LLMTranslator._estimate_max_tokens(truncated, cap=4096, is_batch=True, is_remote=True),
            1024,
        )

    def test_batch_chunking_by_max_batch_size(self):
        tr = LLMTranslator(
            base_url="https://api.example.com/v1",
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
            max_batch_size=2,
        )
        calls = []

        def fake_stream(method, url, json=None, timeout=None):
            calls.append(json)
            req_map = __import__("json").loads(json["messages"][1]["content"])
            out_map = {k: f"VI_{v}" for k, v in req_map.items()}
            payload_str = __import__("json").dumps(out_map)
            # Split into 2 SSE chunks to verify incremental streaming
            mid = len(payload_str) // 2
            lines = [
                "data: " + __import__("json").dumps({"choices": [{"delta": {"content": payload_str[:mid]}}]}),
                "data: " + __import__("json").dumps({"choices": [{"delta": {"content": payload_str[mid:]}}]}),
                "data: [DONE]",
            ]
            return _FakeStreamCtx(200, lines)

        tr._client_slot.client.stream = fake_stream
        emitted_order = []
        res = tr.translate_parallel_detailed(
            ["One", "Two", "Three", "Four", "Five"],
            target_lang="vi",
            on_item_done=lambda i, text, ok: emitted_order.append((i, text, ok)),
        )
        self.assertEqual(len(calls), 3)  # chunks of 2, 2, 1
        self.assertIsNone(res.error)
        self.assertEqual(len(res.succeeded_indices), 5)
        self.assertEqual(len(emitted_order), 5)
        self.assertEqual(res.translations, ["VI_One", "VI_Two", "VI_Three", "VI_Four", "VI_Five"])
        tr.close()

    def test_429_sets_cooldown_and_does_not_poison_cache(self):
        tr = LLMTranslator(
            base_url="https://api.example.com/v1",
            provider="openrouter",
            model="test-model",
            api_key="test-key",
        )
        tr._client_slot.client.stream = lambda method, url, json=None, timeout=None: _FakeStreamCtx(
            429,
            [],
            headers={"Retry-After": "3"},
            text=json_mod.dumps({"error": {"message": "Rate limit exceeded"}}) if (json_mod := __import__("json")) else "",
        )
        res = tr.translate_parallel_detailed(["Hello world", "Second line"], target_lang="vi", is_live=True)
        self.assertIsNotNone(res.error)
        self.assertEqual(res.error.code, "429")
        self.assertEqual(len(res.succeeded_indices), 0)
        self.assertGreater(tr.get_cooldown_remaining(), 1.5)
        # Cache must NOT contain failed untranslated text
        self.assertIsNone(tr._get_from_cache("Hello world", "vi"))
        tr.close()

    def test_stream_filters_think_blocks(self):
        tr = LLMTranslator(
            base_url="https://api.example.com/v1",
            provider="gemini",
            model="gemini-2.5-flash",
            api_key="test-key",
        )
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"<think>hmm"}}]}',
            'data: {"choices":[{"delta":{"content":" still thinking</think>"}}]}',
            'data: {"choices":[{"delta":{"content":"Xin "}}]}',
            'data: {"choices":[{"delta":{"content":"chào"}}]}',
            "data: [DONE]",
        ]
        tr._client_slot.client.stream = lambda method, url, json=None: _FakeStreamCtx(200, sse_lines)
        chunks = list(tr.translate_single_stream("Hello", target_lang="vi"))
        self.assertEqual(chunks, ["Xin", "Xin chào"])
        self.assertEqual(tr._get_from_cache("Hello", "vi"), "Xin chào")
        tr.close()

    def test_connection_probe_success_and_auth_failure(self):
        tr = LLMTranslator(
            base_url="https://api.example.com/v1",
            provider="openai",
            model="gpt-4o-mini",
            api_key="bad-key",
        )
        tr._client_slot.client.post = lambda url, json=None, timeout=None: _FakeResponse(
            401, {"error": {"message": "Invalid API key"}}
        )
        ok, _, err = tr.test_connection(timeout_s=5.0)
        self.assertFalse(ok)
        self.assertIsNotNone(err)
        self.assertEqual(err.code, "401")
        self.assertEqual(err.short_label, "401 Key")

        tr._client_slot.client.post = lambda url, json=None, timeout=None: _FakeResponse(
            200, {"choices": [{"message": {"content": "OK"}}]}
        )
        ok, _, err = tr.test_connection(timeout_s=5.0)
        self.assertTrue(ok)
        self.assertIsNone(err)
        tr.close()

    def test_batch_json_schema_and_400_fallback(self):
        tr = LLMTranslator(
            base_url="https://openrouter.ai/api/v1",
            provider="openrouter",
            model="nvidia/nemotron-3.5-lightning:free",
            api_key="test-key",
        )
        seen_payloads = []

        def fake_stream(method, url, json=None, timeout=None):
            seen_payloads.append(dict(json))
            if "response_format" in json:
                return _FakeStreamCtx(
                    400,
                    [],
                    text='{"error": {"message": "response_format json_schema not supported"}}',
                )
            sse = [
                'data: {"choices":[{"delta":{"content":"{\\"1\\": \\"Xin chào\\", "}}]}',
                'data: {"choices":[{"delta":{"content":"\\"2\\": \\"Tạm biệt\\"}"}}]}',
                "data: [DONE]",
            ]
            return _FakeStreamCtx(200, sse)

        tr._client_slot.client.stream = fake_stream
        emitted = []
        res = tr.translate_parallel_detailed(
            ["Hello", "Goodbye"],
            target_lang="vi",
            on_item_done=lambda i, text, ok: emitted.append((i, text, ok)),
        )
        self.assertIsNone(res.error)
        self.assertEqual(res.translations, ["Xin chào", "Tạm biệt"])
        self.assertEqual(emitted, [(0, "Xin chào", True), (1, "Tạm biệt", True)])
        # First call sent strict JSON schema + OpenRouter reasoning disabled + stream=True
        self.assertIn("response_format", seen_payloads[0])
        self.assertTrue(seen_payloads[0]["stream"])
        self.assertEqual(seen_payloads[0]["response_format"]["type"], "json_schema")
        self.assertEqual(seen_payloads[0]["reasoning"], {"enabled": False})
        # Second call automatically fell back without response_format
        self.assertNotIn("response_format", seen_payloads[1])
        tr.close()

    def test_translategemma_uses_native_prompt_and_skips_json_schema(self):
        tr = LLMTranslator(
            base_url="http://127.0.0.1:8080",
            provider="local",
            model="translategemma-4b-it.Q4_K_M.gguf",
        )
        self.assertTrue(tr.is_translategemma)
        seen = []

        def fake_post(url, json=None, timeout=None):
            seen.append(dict(json))
            return _FakeResponse(200, {"choices": [{"message": {"content": "Xin chào"}}]})

        tr._client_slot.client.post = fake_post
        res = tr.translate_parallel_detailed(["Hello", "ゲーム開始"], target_lang="vi")
        self.assertIsNone(res.error)
        self.assertEqual(len(seen), 2)  # per-item native prompt, NOT JSON schema batch
        for p in seen:
            self.assertEqual(len(p["messages"]), 1)
            self.assertEqual(p["messages"][0]["role"], "user")
            self.assertNotIn("response_format", p)
        self.assertIn("Japanese (ja) to Vietnamese (vi)", seen[1]["messages"][0]["content"])
        tr.close()

    def test_hymt_uses_native_zh_context_and_skips_json_schema(self):
        tr = LLMTranslator(
            base_url="http://127.0.0.1:8080",
            provider="local",
            model="HY-MT1.5-1.8B.i1-Q4_K_M.gguf",
        )
        self.assertTrue(tr.is_hymt)
        seen = []

        def fake_post(url, json=None, timeout=None):
            seen.append(dict(json))
            return _FakeResponse(200, {"choices": [{"message": {"content": "Bật"}}]})

        tr._client_slot.client.post = fake_post
        out = tr.translate_single("开", "vi", context="自动瞄准设置：开 / 关")
        self.assertEqual(out, "Bật")
        self.assertEqual(len(seen), 1)
        self.assertIn("参考上面的信息", seen[0]["messages"][0]["content"])
        self.assertNotIn("response_format", seen[0])
        tr.close()

    def test_universal_language_support(self):
        from languages import detect_source_lang, get_language_name, is_already_target

        self.assertEqual(get_language_name("ja"), "Japanese")
        self.assertEqual(get_language_name("fr"), "French")
        self.assertEqual(get_language_name("th"), "Thai")
        self.assertEqual(detect_source_lang("Привет мир", "en"), ("Russian", "ru"))
        self.assertEqual(detect_source_lang("สวัสดีครับ", "en"), ("Thai", "th"))
        self.assertTrue(is_already_target("こんにちは世界", "ja"))
        self.assertFalse(is_already_target("Hello world", "ja"))

        tr = LLMTranslator(base_url="http://127.0.0.1:8080", provider="local")
        tr.set_target_language("fr")
        self.assertEqual(tr.target_lang, "fr")
        self.assertIn("French", tr._system_prompt("fr"))
        tr.close()


class TestOverlayAndPointViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def _sample_result(self) -> SnipResult:
        snip = QRect(100, 100, 300, 120)
        bubbles = [
            Bubble(0, QRect(10, 10, 180, 22), QRect(110, 110, 180, 22), "Original line one", "Dòng dịch thứ nhất", True),
            Bubble(1, QRect(10, 26, 180, 22), QRect(110, 126, 180, 22), "Original line two", "Dòng dịch thứ hai", True),
            Bubble(2, QRect(10, 60, 180, 28), QRect(110, 160, 180, 28), "Original line three", "Dòng dịch thứ ba", True),
        ]
        return SnipResult(req_id=1, snip_rect=snip, target_lang="vi", bubbles=bubbles)

    def test_overlay_consistent_font_and_no_overlap(self):
        view = OverlayView({"overlay": {"font_size": 12, "padding": 2}})
        res = self._sample_result()
        view.render_bubbles(res)
        caps = view._capsules
        self.assertEqual(len(caps), 3)
        # All bubbles share identical font size and match original block width
        sizes = {c.font.pointSize() for c in caps}
        self.assertEqual(len(sizes), 1)
        for cap, b in zip(caps, res.bubbles):
            self.assertEqual(cap.bg_rect.width(), b.screen_rect.width())
        # No vertical overlap between stacked capsules
        for i in range(len(caps) - 1):
            self.assertLessEqual(caps[i].bg_rect.bottom(), caps[i + 1].bg_rect.top())
        view.clear_view()

    def test_point_mode_per_block_side_callouts_no_original_text(self):
        view = OverlayView({"overlay": {"font_size": 12, "padding": 3}})
        res = self._sample_result()
        view.render_pointers(res)
        caps = view._capsules
        self.assertEqual(len(caps), 3)
        for cap, b in zip(caps, res.bubbles):
            self.assertEqual(cap.text, b.translated)
            self.assertNotIn("Original", cap.text)
            self.assertIsNotNone(cap.source_rect)
            self.assertIsNotNone(cap.line_start)
            self.assertIsNotNone(cap.line_end)
            # Side callout must NOT cover its own source block
            self.assertFalse(cap.bg_rect.intersects(cap.source_rect))
        for i in range(len(caps) - 1):
            self.assertLessEqual(caps[i].bg_rect.bottom(), caps[i + 1].bg_rect.top())
        view.clear_view()


class TestOCRClustering(unittest.TestCase):
    def _cluster(self, fake_lines):
        ocr = object.__new__(OCREngine)
        ocr.detect_text = lambda _img: fake_lines
        return ocr.detect_paragraphs(np.zeros((200, 400, 3), dtype=np.uint8))

    def test_keeps_buttons_headings_and_columns_separate_but_merges_paragraph(self):
        lines = [
            # Heading (h=28) above small subtitle (h=14) -> must stay split!
            {"text": "Model Title", "box": [10, 10, 140, 28], "confidence": 0.98},
            {"text": "provider/model-id", "box": [10, 42, 140, 14], "confidence": 0.95},
            # Two side-by-side buttons 18px apart -> must stay split!
            {"text": "API", "box": [10, 80, 40, 18], "confidence": 0.99},
            {"text": "Compare", "box": [68, 80, 70, 18], "confidence": 0.99},
            # True 2-line paragraph (same height, left-aligned, tight v_gap=5) -> must merge!
            {"text": "First line of", "box": [10, 120, 160, 18], "confidence": 0.97},
            {"text": "the same paragraph.", "box": [10, 143, 150, 18], "confidence": 0.97},
            # Separate right column -> must stay split!
            {"text": "Right col", "box": [220, 120, 90, 18], "confidence": 0.96},
        ]
        groups = self._cluster(lines)
        texts = [g["text"] for g in groups]
        self.assertIn("Model Title", texts)
        self.assertIn("provider/model-id", texts)
        self.assertIn("API", texts)
        self.assertIn("Compare", texts)
        self.assertIn("First line of the same paragraph.", texts)
        self.assertIn("Right col", texts)
        self.assertEqual(len(groups), 6)


class TestLivePipelineAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def _make_frame(self, val: int) -> np.ndarray:
        return np.full((120, 320, 3), val, dtype=np.uint8)

    def test_live_api_no_cache_poisoning_and_fuzzy_cache(self):
        ocr = MagicMock()
        ocr.detect_paragraphs.return_value = [
            {"text": "Hello world from manga!", "box": [10, 10, 200, 30], "confidence": 0.95}
        ]

        tr = LLMTranslator(
            base_url="https://api.example.com/v1",
            provider="openrouter",
            model="test-model",
            api_key="test-key",
        )
        attempt = {"n": 0}

        def fake_post(url, json=None, timeout=None):
            attempt["n"] += 1
            if attempt["n"] == 1:
                return _FakeResponse(429, {"error": {"message": "Too many requests"}}, headers={"Retry-After": "0.2"})
            return _FakeResponse(200, {"choices": [{"message": {"content": "Xin chào thế giới từ manga!"}}]})

        tr._client_slot.client.post = fake_post

        ready = threading.Event()
        ready.set()
        pipe = SnipPipeline(
            ocr,
            tr,
            ready,
            live_config={
                "api_min_interval_s": 0.05,
                "api_settle_ticks": 1,
                "fuzzy_cache_threshold": 0.90,
            },
        )
        pipe.start_live_session()
        rect = QRect(0, 0, 320, 120)

        # Tick 1: hits 429 -> must NOT poison cache or lock _live_last_norm_all
        pipe.submit_live_frame(self._make_frame(20), rect, "vi")
        for _ in range(40):
            if not pipe._live_busy.is_set():
                break
            time.sleep(0.02)

        self.assertEqual(attempt["n"], 1)
        self.assertEqual(pipe._live_last_norm_all, "")
        self.assertEqual(len(pipe._live_bubble_cache), 0)

        # Force cooldown expired & wait min interval
        with tr._rate_lock:
            tr._cooldown_until = 0.0
        time.sleep(0.08)

        # Tick 2: retries cleanly and succeeds!
        pipe.submit_live_frame(self._make_frame(20), rect, "vi")
        for _ in range(40):
            if not pipe._live_busy.is_set():
                break
            time.sleep(0.02)

        self.assertEqual(attempt["n"], 2)
        self.assertEqual(len(pipe._live_bubble_cache), 1)

        # Tick 3: 1-char OCR jitter ("Hello worId from manga!") -> fuzzy cache hit, 0 new API calls!
        ocr.detect_paragraphs.return_value = [
            {"text": "Hello worId from manga!", "box": [10, 10, 200, 30], "confidence": 0.95}
        ]
        time.sleep(0.08)
        pipe._live_last_norm_all = ""  # force past layer 3 to specifically test fuzzy bubble cache
        pipe._live_dirty = True
        pipe.submit_live_frame(self._make_frame(80), rect, "vi")
        for _ in range(40):
            if not pipe._live_busy.is_set():
                break
            time.sleep(0.02)

        self.assertEqual(attempt["n"], 2)  # Still 2! No redundant API call!
        pipe.stop_live_session()
        tr.close()


if __name__ == "__main__":
    unittest.main()
