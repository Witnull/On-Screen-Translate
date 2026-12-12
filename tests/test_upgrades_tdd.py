"""
Strict Test-Driven Development (TDD) acceptance suite written BEFORE implementing:
  1. PP-OCRv5 upgrade (real-world Traditional Chinese manga grid accuracy + splitting)
  2. Neural block/bubble detector integration (zero cross-bubble bleeding)
  3. Dirty-tile Live Watch (partial region OCR + static bubble preservation)
"""
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np
from PyQt6.QtCore import QRect
from PyQt6.QtWidgets import QApplication

ROOT_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT_DIR / "src"))

from ocr_engine import OCREngine
from pipeline import SnipPipeline
from translator import BatchResult

TEST_MANGA_IMAGE = Path(
    r"C:\Users\null/.gemini/antigravity/brain/da595962-ce4e-43a3-b398-dd3bb1fe43ce/.user_uploaded/media_1797062638211_ff154e87.jpg"
)


class TestPPOCRv5RealImageTDD(unittest.TestCase):
    @unittest.skipUnless(TEST_MANGA_IMAGE.exists(), "Uploaded manga grid test image not present")
    def test_ppocrv5_accuracy_and_clean_splitting_on_real_manga_grid(self):
        img = cv2.imread(str(TEST_MANGA_IMAGE))
        self.assertIsNotNone(img)

        ocr = OCREngine()
        try:
            # Must actively run PP-OCRv5 (not legacy PP-OCRv4)
            self.assertEqual(getattr(ocr, "ocr_version", None), "PP-OCRv5")

            blocks = ocr.detect_paragraphs(img)
            texts = [b["text"] for b in blocks]
            joined = "\n".join(texts)

            # Strict Traditional Chinese accuracy checks (exact substrings that PP-OCRv4 got wrong!)
            required_substrings = [
                "熱門漫畫",
                "更多",
                "死靈法師！我即是",
                "氣運",            # PP-OCRv4 misread as 氣理
                "登陸未來一萬年",  # PP-OCRv4 misread as 登陵 / 登睦
                "這一世我要當至尊",
                "妖神記",
                "魔皇大管家",
                "花開花落",        # PP-OCRv4 misread as 花屏花落
                "古風穿越",        # PP-OCRv4 misread as 古国穿越
                "武炼巅峰",
            ]
            for sub in required_substrings:
                self.assertIn(sub, joined, f"Expected accurate PP-OCRv5 text containing {sub!r}")

            # Strict splitting check: NO manga title may be merged with its '更新至' subtitle!
            title_markers = ["死靈法師", "氣運", "登陸未來", "這一世我要當至尊", "妖神記", "魔皇大管家"]
            for txt in texts:
                for marker in title_markers:
                    if marker in txt:
                        self.assertNotIn(
                            "更新至",
                            txt,
                            f"Title and chapter subtitle were wrongly merged: {txt!r}",
                        )
        finally:
            ocr.close()


class TestNeuralBlockDetectorTDD(unittest.TestCase):
    def test_neural_bubble_regions_prevent_cross_bubble_bleeding(self):
        """
        Even when two speech bubbles sit 4px apart with identical font height & alignment,
        a neural bubble detector's predicted regions must keep them strictly separate
        while merging lines inside the same bubble.
        """
        ocr = object.__new__(OCREngine)
        ocr._block_detector = MagicMock()
        # Two adjacent bubbles only 2px apart vertically (would ALWAYS merge heuristically!)
        ocr._block_detector.detect_blocks.return_value = [
            [10, 10, 160, 42],   # Bubble A (y=10..52)
            [10, 54, 160, 42],   # Bubble B (y=54..96 — only 2px gap!)
        ]
        ocr.detect_text = lambda _img: [
            {"text": "Bubble A line 1", "box": [14, 12, 140, 18], "confidence": 0.98},
            {"text": "Bubble A line 2", "box": [14, 32, 140, 18], "confidence": 0.98},
            {"text": "Bubble B line 1", "box": [14, 54, 140, 18], "confidence": 0.98},
            {"text": "Bubble B line 2", "box": [14, 74, 140, 18], "confidence": 0.98},
        ]

        blocks = ocr.detect_paragraphs(np.full((120, 200, 3), 255, dtype=np.uint8))
        texts = [b["text"] for b in blocks]
        self.assertEqual(len(blocks), 2, f"Expected 2 cleanly separated bubbles, got {texts}")
        self.assertEqual(texts[0], "Bubble A line 1 Bubble A line 2")
        self.assertEqual(texts[1], "Bubble B line 1 Bubble B line 2")


class TestDirtyTileLiveWatchTDD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def test_partial_screen_change_only_ocrs_dirty_region_and_preserves_static_bubbles(self):
        """
        Frame 1: full 400x300 zone -> 2 bubbles (top static + bottom subtitle).
        Frame 2: ONLY bottom 45px changes -> pipeline must crop OCR to the dirty bottom region
                 (height < 65% of full frame), keep top bubble's translation untouched at 0ms,
                 and translate ONLY the new bottom subtitle!
        Frame 3: >65% of pixels change (page flip) -> runs full-frame OCR.
        """
        ocr_calls = []

        def fake_detect_paragraphs(img_np):
            h, w = img_np.shape[:2]
            ocr_calls.append((h, w))
            if len(ocr_calls) == 1:
                # Full frame 1: top static header + bottom subtitle 1
                return [
                    {"text": "Static Chapter Title", "box": [20, 15, 220, 24], "confidence": 0.99},
                    {"text": "Subtitle line one", "box": [40, 255, 240, 24], "confidence": 0.98},
                ]
            if len(ocr_calls) == 2:
                # Cropped bottom dirty region: coordinates relative to crop!
                return [
                    {"text": "Subtitle line two", "box": [40, max(2, h - 45), 240, 24], "confidence": 0.98},
                ]
            # Full frame 3 (page flip)
            return [
                {"text": "Brand new page text", "box": [30, 80, 260, 26], "confidence": 0.99},
            ]

        ocr = MagicMock()
        ocr.detect_paragraphs.side_effect = fake_detect_paragraphs

        translated_batches = []
        tr = MagicMock()
        tr.is_remote_api = False
        tr.provider = "local"

        def fake_translate(texts, target_lang="vi", on_item_done=None, **kwargs):
            translated_batches.append(list(texts))
            out = [f"VI:{t}" for t in texts]
            for i, val in enumerate(out):
                if on_item_done:
                    on_item_done(i, val, True)
            return BatchResult(translations=out, succeeded_indices=set(range(len(out))))

        tr.translate_parallel_detailed.side_effect = fake_translate

        ready = threading.Event()
        ready.set()
        pipe = SnipPipeline(ocr, tr, ready)
        emitted = []
        pipe.result_updated.connect(lambda res: emitted.append(res))
        pipe.start_live_session()

        rect = QRect(0, 0, 400, 300)

        def wait_idle():
            for _ in range(60):
                self._app.processEvents()
                if not pipe._live_busy.is_set():
                    self._app.processEvents()
                    return
                time.sleep(0.015)

        # Frame 1: white background
        frame1 = np.full((300, 400, 3), 240, dtype=np.uint8)
        pipe.submit_live_frame(frame1, rect, "vi")
        wait_idle()
        self.assertEqual(len(ocr_calls), 1)
        self.assertEqual(ocr_calls[0], (300, 400))
        self.assertEqual(len(translated_batches), 1)
        self.assertEqual(translated_batches[0], ["Static Chapter Title", "Subtitle line one"])

        # Frame 2: ONLY bottom 45px changes (e.g. subtitle changed while top 85% is static)
        frame2 = frame1.copy()
        frame2[255:300, 20:380] = 30
        pipe.submit_live_frame(frame2, rect, "vi")
        wait_idle()
        self.assertEqual(len(ocr_calls), 2)
        # Must have cropped OCR strictly to the dirty bottom area (< 65% of full height)!
        self.assertLess(
            ocr_calls[1][0],
            int(300 * 0.65),
            f"Expected dirty-tile cropped OCR height < 195px, got {ocr_calls[1]}",
        )
        # Must NOT have re-translated the static top bubble!
        self.assertEqual(len(translated_batches), 2)
        self.assertEqual(translated_batches[1], ["Subtitle line two"])
        # Final emitted result must contain BOTH the preserved static bubble AND the new subtitle!
        latest_texts = [b.translated for b in emitted[-1].bubbles]
        self.assertIn("VI:Static Chapter Title", latest_texts)
        self.assertIn("VI:Subtitle line two", latest_texts)
        self.assertNotIn("VI:Subtitle line one", latest_texts)

        # Frame 3: full page flip (>65% pixels changed) -> must run full-frame OCR!
        frame3 = np.full((300, 400, 3), 20, dtype=np.uint8)
        # Send 2 ticks so motion settle passes
        pipe.submit_live_frame(frame3, rect, "vi")
        wait_idle()
        pipe.submit_live_frame(frame3, rect, "vi")
        wait_idle()
        self.assertEqual(len(ocr_calls), 3)
        self.assertEqual(ocr_calls[2], (300, 400))
        latest_texts = [b.translated for b in emitted[-1].bubbles]
        self.assertEqual(latest_texts, ["VI:Brand new page text"])

        pipe.stop_live_session()


class TestSpecDecodingAndSettingsTDD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def test_auto_spec_detects_mtp_dflash_and_ngram(self):
        from server_manager import LlamaServerManager

        # DFlash draft model auto-detection
        mgr = object.__new__(LlamaServerManager)
        mgr.exe_path = Path("llama-server.exe")
        mgr.model_path = Path("Nanbeige4.3-3B.gguf")
        mgr.draft_model_path = Path("Nanbeige4.3-3B-Dflash2-Q8_0.gguf")
        mgr.spec_type = "auto"
        mgr.spec_draft_n_max = 6
        mgr.threads = 8
        mgr.kv_cache_type = "q8_0"
        mgr.cache_reuse = 256
        mgr.reasoning = "off"
        mgr.host = "127.0.0.1"
        mgr.port = 8080
        mgr.parallel_slots = 1
        mgr.ctx_size = 4096
        mgr.gpu_layers = 99
        mgr.use_draft = True
        mgr.use_kv_quant = True
        mgr.fit_margin_mb = 0
        mgr.batch_size = 1024
        mgr.ubatch_size = 1024

        # Mock exists() via resolved helper
        resolved = mgr._resolve_spec_type(has_draft=True)
        self.assertEqual(resolved, "draft-dflash")

        # MTP draft model auto-detection
        mgr.draft_model_path = Path("mtp-gemma-4-E4B-it-Q8_0.gguf")
        self.assertEqual(mgr._resolve_spec_type(has_draft=True), "draft-mtp")

        # Explicit ngram-cache works without any draft file
        mgr.spec_type = "ngram-cache"
        mgr.draft_model_path = None
        mgr.use_draft = False
        cmd = mgr._build_cmd(cpu_fallback=False)
        self.assertIn("--spec-type", cmd)
        self.assertIn("ngram-cache", cmd)

    def test_auto_spec_detects_builtin_mtp_from_gguf_header(self):
        import tempfile
        from server_manager import LlamaServerManager

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Fake GGUF with built-in MTP ('nextn' tensor metadata) and NO separate draft file
            mtp_gguf = tmp_dir / "custom-model-q4.gguf"
            mtp_gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64 + b"blk.0.nextn_eh_proj.weight")

            plain_gguf = tmp_dir / "plain-model-q4.gguf"
            plain_gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64 + b"blk.0.attn_q.weight")

            self.assertTrue(LlamaServerManager._has_builtin_mtp(mtp_gguf))
            self.assertFalse(LlamaServerManager._has_builtin_mtp(plain_gguf))

            mgr = object.__new__(LlamaServerManager)
            mgr.exe_path = Path("llama-server.exe")
            mgr.model_path = mtp_gguf
            mgr.draft_model_path = None
            mgr.spec_type = "auto"
            mgr.spec_draft_n_max = 4
            mgr.threads = 8
            mgr.kv_cache_type = "q8_0"
            mgr.cache_reuse = 256
            mgr.reasoning = "off"
            mgr.host = "127.0.0.1"
            mgr.port = 8080
            mgr.parallel_slots = 1
            mgr.ctx_size = 4096
            mgr.gpu_layers = 99
            mgr.use_draft = False
            mgr.use_builtin_mtp = True
            mgr.use_kv_quant = True
            mgr.fit_margin_mb = 0
            mgr.batch_size = 1024
            mgr.ubatch_size = 1024

            cmd = mgr._build_cmd(cpu_fallback=False)
            self.assertIn("--spec-type", cmd)
            self.assertIn("draft-mtp", cmd)
            self.assertNotIn("--spec-draft-model", cmd)

    def test_translator_respects_configured_temperature_and_style(self):
        from translator import LLMTranslator

        tr = LLMTranslator(
            base_url="http://127.0.0.1:8080",
            provider="local",
            temperature=0.55,
            style="natural",
        )
        p = tr._make_payload("vi", "Hello", 128, False)
        self.assertAlmostEqual(p["temperature"], 0.55, places=2)
        self.assertIn("Hán-Việt", tr._system_prompt("vi"))

        tr.set_style("concise")
        self.assertIn("concise", tr._system_prompt("en").lower())
        tr.close()

    def test_expanded_settings_dialog_has_tabs_and_controls(self):
        from config import load_config
        from ui import SettingsDialog

        dlg = SettingsDialog(load_config(ROOT_DIR))
        self.assertGreaterEqual(dlg.tabs.count(), 3)
        self.assertTrue(hasattr(dlg, "temp_spin"))
        self.assertTrue(hasattr(dlg, "style_combo"))
        self.assertTrue(hasattr(dlg, "spec_combo"))
        self.assertTrue(hasattr(dlg, "draft_model_edit"))
        self.assertTrue(hasattr(dlg, "draft_nmax_spin"))
        self.assertTrue(hasattr(dlg, "ctx_combo"))
        self.assertTrue(hasattr(dlg, "live_poll_spin"))
        self.assertTrue(hasattr(dlg, "live_cooldown_spin"))
        self.assertTrue(hasattr(dlg, "get_llama_btn"))
        dlg.close()

    def test_prebuilt_llama_asset_selection(self):
        sys.path.insert(0, str(ROOT_DIR / "scripts"))
        from setup_wizard import select_prebuilt_assets

        fake_assets = [
            {"name": "llama-b5000-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://ex/cuda.zip"},
            {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://ex/cudart.zip"},
            {"name": "llama-b5000-bin-win-vulkan-x64.zip", "browser_download_url": "https://ex/vulkan.zip"},
            {"name": "llama-b5000-bin-win-cpu-x64.zip", "browser_download_url": "https://ex/cpu.zip"},
        ]
        nv = select_prebuilt_assets(fake_assets, has_nvidia=True)
        self.assertEqual([n for n, _ in nv], [
            "llama-b5000-bin-win-cuda-12.4-x64.zip",
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
        ])
        non_nv = select_prebuilt_assets(fake_assets, has_nvidia=False)
        self.assertEqual([n for n, _ in non_nv], ["llama-b5000-bin-win-vulkan-x64.zip"])

    def test_draft_compatibility_rejects_unrelated_models_and_strips_prompt_leak(self):
        from server_manager import LlamaServerManager
        from translator import LLMTranslator

        # Unrelated 35B model must NEVER match 1.8B HY-MT model
        self.assertFalse(
            LlamaServerManager._is_draft_compatible(
                "HY-MT1.5-1.8B.i1-Q4_K_M.gguf",
                "Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL .gguf",
            )
        )
        # Same family Gemma-4 draft matches Gemma-4 main
        self.assertTrue(
            LlamaServerManager._is_draft_compatible(
                "Gemma-4-E4B-Uncensored-Q4_K_M.gguf",
                "mtp-gemma-4-E4B-it-Q8_0.gguf",
            )
        )
        # Prompt leak stripping
        leaked = "Dịch đoạn văn sau sang tiếng Việt, không cần giải thích thêm.\nXin chào"
        self.assertEqual(LLMTranslator._clean_output(leaked, "Hello"), "Xin chào")
        # HY-MT temperature capped at 0.7 even if user sets 1.0
        tr = LLMTranslator(
            base_url="http://127.0.0.1:8080",
            provider="local",
            model="HY-MT1.5-1.8B.i1-Q4_K_M.gguf",
            temperature=1.0,
        )
        self.assertLessEqual(tr._make_payload("vi", "Hello", 64, False)["temperature"], 0.7)
        tr.close()


if __name__ == "__main__":
    unittest.main()
