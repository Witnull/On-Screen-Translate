import os
import sys
import signal
import time
import threading
from PIL import Image, ImageDraw

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QObject, QRect, QTimer, pyqtSignal

import pystray
from pystray import MenuItem as item, Menu
import keyboard

from config import ROOT_DIR, load_config, load_dotenv
from models import DisplayMode
from server_manager import LlamaServerManager
from capture import capture_qt_region
from ocr_engine import OCREngine
from translator import LLMTranslator
from pipeline import SnipPipeline
from ui import MiniHud, SnipOverlay, DisplayManager, DirectTranslateDropdown


def create_tray_icon_image():
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [4, 4, 60, 60],
        radius=12,
        fill=(24, 28, 38, 255),
        outline=(78, 138, 248, 255),
        width=3,
    )
    draw.text((18, 12), "文", fill=(255, 255, 255, 255))
    draw.text((32, 28), "A", fill=(78, 180, 255, 255))
    return img


class AppSignals(QObject):
    """Thread-safe bridge from global hotkeys, tray icon, and SIGINT to the Qt main thread."""

    snip = pyqtSignal()
    live_snip = pyqtSignal()
    cycle_mode = pyqtSignal()
    set_mode = pyqtSignal(object)  # DisplayMode
    set_backend = pyqtSignal(str)
    toggle_lang = pyqtSignal()
    set_lang = pyqtSignal(str)
    clear = pyqtSignal()
    toggle_hud = pyqtSignal()
    quit_app = pyqtSignal()
    hud_status = pyqtSignal(str, str)


class ScreenHelperApp:
    def __init__(self):
        t_boot = time.perf_counter()
        self.config = load_config(ROOT_DIR)
        self.is_running = True

        api_cfg = self.config.get("api", {})
        trans_cfg = self.config.get("translation", {})
        ocr_cfg = self.config.get("ocr", {})
        overlay_cfg = self.config.get("overlay", {})

        self.target_lang = trans_cfg.get("target_language", "vi")
        self.mode = DisplayMode.from_str(overlay_cfg.get("display_mode", "overlay"))
        self.provider = (api_cfg.get("provider") or "local").strip().lower()

        # 1. Core services: local llama-server OR external API (OpenRouter, Gemini, Ollama, OpenAI, custom)
        self._server_ready = threading.Event()
        self.server_mgr: LlamaServerManager | None = None

        if self.provider == "local":
            self.server_mgr = LlamaServerManager(self.config, ROOT_DIR)
            base_url = f"http://{self.server_mgr.host}:{self.server_mgr.port}"
            api_model = ""
            api_key = ""
            parallel_slots = self.server_mgr.parallel_slots
        else:
            preset = api_cfg.get("presets", {}).get(self.provider, {})
            base_url = (api_cfg.get("base_url") or preset.get("base_url") or "").strip()
            api_model = (api_cfg.get("model") or preset.get("model") or "").strip()
            key_env = (api_cfg.get("api_key_env") or preset.get("api_key_env") or "").strip()
            api_key = (api_cfg.get("api_key") or (os.environ.get(key_env, "") if key_env else "")).strip()
            parallel_slots = 4
            if not base_url:
                raise ValueError(f"No base_url configured for api.provider='{self.provider}'")
            print(f"[App] Using external API provider: {self.provider} ({api_model or 'default'} @ {base_url})")
            if key_env and not api_key:
                print(f"[App Warning] API key not set! Set api.api_key in config.json or env var {key_env}.")

        self.translator = LLMTranslator(
            base_url=base_url,
            target_lang=self.target_lang,
            cache_size=trans_cfg.get("cache_size", 2000),
            max_batch_size=trans_cfg.get("max_batch_size", 12),
            max_workers=parallel_slots,
            provider=self.provider,
            model=api_model,
            api_key=api_key,
        )

        print("[App] Initializing DirectML OCR Engine...")
        min_conf = ocr_cfg.get("min_box_confidence", ocr_cfg.get("min_confidence", 0.45))
        self.ocr = OCREngine(
            min_confidence=min_conf,
            min_text_len=ocr_cfg.get("min_text_len", 2),
        )
        threading.Thread(target=self.ocr.warmup, daemon=True).start()

        # 2. Qt Application & Unified UI
        self.qt_app = QApplication(sys.argv)
        self.signals = AppSignals()

        self.display = DisplayManager(self.config, initial_mode=self.mode)
        self.snipper = SnipOverlay()
        presets = list(api_cfg.get("presets", {}).keys())
        self._available_backends = ["local"] + presets
        if self.provider not in self._available_backends:
            self._available_backends.append(self.provider)
        self.hud = MiniHud(
            initial_mode=self.mode,
            initial_lang=self.target_lang,
            initial_backend=self.provider,
            backends=self._available_backends,
        )
        self.direct_box = DirectTranslateDropdown()
        self.direct_box.set_language(self.target_lang)
        self.pipeline = SnipPipeline(self.ocr, self.translator, self._server_ready)

        # Live overlay watcher state (manga + subtitles)
        self._snip_for_live = False
        self._live_watch_rect: QRect | None = None
        self._live_timer = QTimer()
        self._live_timer.setInterval(250)
        self._live_timer.timeout.connect(self._on_live_tick)

        # Wire pipeline -> Display, Direct Dropdown & HUD
        self.pipeline.result_updated.connect(self.display.show_result)
        self.pipeline.live_cleared.connect(self.display.overlay.clear_bubbles_only)
        self.pipeline.direct_updated.connect(self.direct_box.set_output)
        self.pipeline.status_changed.connect(self.hud.set_status)

        # Wire Snipper -> DPI-exact capture -> Pipeline
        self.snipper.snippet_selected.connect(self._on_snippet_selected)
        self.snipper.snip_cancelled.connect(self._on_snip_cancelled)

        # Wire HUD controls & Direct Translate dropdown
        self.hud.snip_clicked.connect(self._start_snip)
        self.hud.live_clicked.connect(self._toggle_live_snip)
        self.hud.mode_selected.connect(self._set_mode)
        self.hud.backend_selected.connect(self._switch_backend)
        self.hud.direct_toggled.connect(self._on_direct_toggled)
        self.hud.lang_toggled.connect(self._toggle_lang)
        self.hud.clear_clicked.connect(self._clear_all)
        self.hud.quit_clicked.connect(self.quit)
        self.hud.moved.connect(self._sync_direct_pos)
        self.direct_box.translate_requested.connect(self._on_direct_translate)
        self.direct_box.closed.connect(lambda: self.hud.set_direct_open(False))
        self.hud.show()

        # Wire cross-thread signals
        self.signals.snip.connect(self._start_snip)
        self.signals.live_snip.connect(self._toggle_live_snip)
        self.signals.cycle_mode.connect(self._cycle_mode)
        self.signals.set_mode.connect(self._set_mode)
        self.signals.set_backend.connect(self._switch_backend)
        self.signals.toggle_lang.connect(self._toggle_lang)
        self.signals.set_lang.connect(self._set_lang)
        self.signals.clear.connect(self._clear_all)
        self.signals.toggle_hud.connect(self._toggle_hud)
        self.signals.quit_app.connect(self.quit)
        self.signals.hud_status.connect(self.hud.set_status)

        # 3. Boot llama-server in background (only when provider == "local")
        if self.server_mgr is not None:
            threading.Thread(target=self._boot_server, daemon=True).start()
        else:
            self._server_ready.set()
            self.hud.set_status(self.provider[:6].upper(), "#7EE787")

        # 4. Hotkeys & System Tray
        self._setup_hotkeys()
        self.tray_icon = None
        self._setup_tray()

        # 5. Responsive Ctrl+C / SIGBREAK / aboutToQuit cleanup
        signal.signal(signal.SIGINT, lambda *_: self.signals.quit_app.emit())
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, lambda *_: self.signals.quit_app.emit())
        self.qt_app.aboutToQuit.connect(self.quit)
        self._sigint_timer = QTimer()
        self._sigint_timer.timeout.connect(lambda: None)
        self._sigint_timer.start(200)

        print(
            f"[App] Ready in {time.perf_counter() - t_boot:.2f}s | "
            f"Mode: {self.mode.value} | Target: {self.target_lang.upper()}"
        )
        print("[App] Controls:")
        print("  - [Alt+Q] or HUD Snip: Snip manga/text region (parallel translate)")
        print("  - [Alt+W] or HUD ▶ Live: Realtime subtitle snip (watch zone for changes)")
        print("  - [Ctrl+Alt+M] or HUD: Switch mode (Overlay / Point)")
        print("  - HUD [Text ▾]: Open direct text input translation box")
        print("  - [Ctrl+Alt+L] or HUD: Switch target language (VI <-> EN)")
        print("  - [Ctrl+Alt+C] or HUD Clear: Clear active overlay")
        print("  - HUD [✕] or [Ctrl+C]: Terminate cleanly")

    def _boot_server(self):
        try:
            print("[App] Starting llama-server...")
            self.server_mgr.start()
            self.translator.warmup()
            self.signals.hud_status.emit("Ready", "#7EE787")
        except Exception as e:
            print(f"[App Error] llama-server failed: {e}")
            self.signals.hud_status.emit("Error", "#FF6B6B")
        finally:
            self._server_ready.set()

    def _setup_hotkeys(self):
        hk = self.config.get("hotkeys", {})
        try:
            keyboard.add_hotkey(hk.get("snip", "alt+q"), self.signals.snip.emit)
            keyboard.add_hotkey(hk.get("live_snip", "alt+w"), self.signals.live_snip.emit)
            keyboard.add_hotkey(hk.get("snip_alt", "ctrl+alt+s"), self.signals.snip.emit)
            keyboard.add_hotkey(hk.get("switch_mode", "ctrl+alt+m"), self.signals.cycle_mode.emit)
            keyboard.add_hotkey(hk.get("switch_language", "ctrl+alt+l"), self.signals.toggle_lang.emit)
            keyboard.add_hotkey(hk.get("clear_overlay", "ctrl+alt+c"), self.signals.clear.emit)
        except Exception as e:
            print(f"[Hotkey Warning] {e}")

    def _on_direct_toggled(self, is_open: bool):
        if is_open:
            self.direct_box.open_under(self.hud.frameGeometry())
        else:
            self.direct_box.hide()

    def _sync_direct_pos(self):
        if self.direct_box.isVisible():
            self.direct_box.anchor_to(self.hud.frameGeometry())

    def _on_direct_translate(self, text: str):
        self.pipeline.translate_direct(text, self.target_lang)

    def _start_snip(self):
        self._stop_live_watch()
        self._snip_for_live = False
        self.pipeline.cancel_active()
        self.display.clear_all()
        if self.direct_box.isVisible():
            self.direct_box.hide()
            self.hud.set_direct_open(False)
        self._hud_was_visible = self.hud.isVisible()
        if self._hud_was_visible:
            self.hud.hide()
        self.snipper.start_snip()

    def _toggle_live_snip(self):
        """Toggles Realtime Subtitle Snip: if active -> stop; else select subtitle zone."""
        if self._live_watch_rect is not None:
            self._stop_live_watch()
            self.hud.set_status("Ready", "#7EE787")
            return
        self._snip_for_live = True
        self.pipeline.cancel_active()
        self.display.clear_all()
        if self.direct_box.isVisible():
            self.direct_box.hide()
            self.hud.set_direct_open(False)
        self._hud_was_visible = self.hud.isVisible()
        if self._hud_was_visible:
            self.hud.hide()
        self.snipper.start_snip()

    def _stop_live_watch(self):
        self._live_timer.stop()
        self._live_watch_rect = None
        self.pipeline.stop_live_session()
        self.display.overlay.set_live_zone(None)
        self.display.clear_all()
        self.hud.set_live_active(False)

    def _on_live_tick(self):
        if self._live_watch_rect is None:
            self._live_timer.stop()
            return
        img = capture_qt_region(self._live_watch_rect)
        if img is not None:
            self.pipeline.submit_live_frame(img, self._live_watch_rect, self.target_lang)

    def _on_snip_cancelled(self):
        self._snip_for_live = False
        if getattr(self, "_hud_was_visible", True):
            self.hud.show()

    def _on_snippet_selected(self, global_rect: QRect):
        if self._snip_for_live:
            self._snip_for_live = False
            if getattr(self, "_hud_was_visible", True):
                self.hud.show()
            # Ensure Overlay mode is active for Live manga/subtitle overlay
            if self.mode != DisplayMode.OVERLAY:
                self._set_mode(DisplayMode.OVERLAY)
            self._live_watch_rect = QRect(global_rect)
            self.display.overlay.set_live_zone(global_rect)
            self.pipeline.start_live_session()
            self.hud.set_live_active(True)
            self._on_live_tick()
            self._live_timer.start()
            return

        image_bgr = capture_qt_region(global_rect)
        if getattr(self, "_hud_was_visible", True):
            self.hud.show()

        if image_bgr is None or image_bgr.size == 0:
            self.hud.set_status("Err", "#FF6B6B")
            return

        self.pipeline.process_snip(image_bgr, global_rect, self.mode, self.target_lang)

    def _set_mode(self, mode: DisplayMode):
        self.mode = mode
        self.hud.set_mode(mode)
        self.display.set_mode(mode)
        if self.tray_icon:
            self.tray_icon.update_menu()

    def _switch_backend(self, provider: str):
        """Live-switches between Local GPU (llama-server) and any API preset."""
        provider = (provider or "local").strip().lower()
        if provider == self.provider:
            return
        self.pipeline.cancel_active()
        self.provider = provider
        self.hud.set_backend(provider)

        if provider == "local":
            self._server_ready.clear()
            self.hud.set_status("Loading", "#F2CC60")
            if self.server_mgr is None:
                self.server_mgr = LlamaServerManager(self.config, ROOT_DIR)
            else:
                self.server_mgr._stopped = False
            self.translator.switch_backend(
                base_url=f"http://{self.server_mgr.host}:{self.server_mgr.port}",
                provider="local",
            )
            threading.Thread(target=self._boot_server, daemon=True).start()
            print("[App] Switched backend -> Local (llama-server)")
        else:
            # Reload .env so newly added API keys work immediately without restarting
            load_dotenv(ROOT_DIR)
            # Stop local llama-server to immediately free GPU VRAM when using cloud API
            if self.server_mgr is not None:
                self.server_mgr.stop()
            api_cfg = self.config.get("api", {})
            preset = api_cfg.get("presets", {}).get(provider, {})
            base_url = (preset.get("base_url") or api_cfg.get("base_url") or "").strip()
            api_model = (preset.get("model") or api_cfg.get("model") or "").strip()
            key_env = (preset.get("api_key_env") or api_cfg.get("api_key_env") or "").strip()
            api_key = (api_cfg.get("api_key") or (os.environ.get(key_env, "") if key_env else "")).strip()

            if not base_url:
                self.hud.set_status("No URL", "#FF6B6B")
                return
            self.translator.switch_backend(
                base_url=base_url,
                provider=provider,
                model=api_model,
                api_key=api_key,
            )
            self._server_ready.set()
            if key_env and not api_key:
                self.hud.set_status("No Key", "#F2CC60")
                print(f"[App Warning] Switched to {provider}, but {key_env} / api.api_key is empty!")
            else:
                self.hud.set_status("Ready", "#7EE787")
                print(f"[App] Switched backend -> {provider} ({api_model} @ {base_url})")

        if self.tray_icon:
            self.tray_icon.update_menu()

    def _cycle_mode(self):
        self._set_mode(self.mode.next_mode())

    def _toggle_lang(self):
        self._set_lang("en" if self.target_lang == "vi" else "vi")

    def _set_lang(self, lang: str):
        self.target_lang = lang
        self.translator.set_target_language(lang)
        self.hud.set_language(lang)
        self.direct_box.set_language(lang)
        if self._live_watch_rect is not None:
            self.pipeline.start_live_session()
            self._on_live_tick()
        if self.tray_icon:
            self.tray_icon.update_menu()

    def _clear_all(self):
        self._stop_live_watch()
        self.pipeline.cancel_active()
        self.display.clear_all()
        self.hud.set_status("Ready", "#7EE787")

    def _toggle_hud(self):
        if self.hud.isVisible():
            self.hud.hide()
            self.direct_box.hide()
            self.hud.set_direct_open(False)
        else:
            self.hud.show()

    def _setup_tray(self):
        menu = Menu(
            item("ScreenHelper (Snip-Only)", lambda: None, enabled=False),
            Menu.SEPARATOR,
            item("Snip to Translate (Alt+Q)", lambda *_: self.signals.snip.emit()),
            item("Realtime Subtitle Snip (Alt+W)", lambda *_: self.signals.live_snip.emit()),
            item("Clear Translation (Ctrl+Alt+C)", lambda *_: self.signals.clear.emit()),
            item("Show Mini HUD", lambda *_: self.signals.toggle_hud.emit(), checked=lambda _: self.hud.isVisible()),
            Menu.SEPARATOR,
            item("Mode: Overlay (Location-Aware)", lambda *_: self.signals.set_mode.emit(DisplayMode.OVERLAY), checked=lambda _: self.mode == DisplayMode.OVERLAY),
            item("Mode: Pointer Card", lambda *_: self.signals.set_mode.emit(DisplayMode.POINTER), checked=lambda _: self.mode == DisplayMode.POINTER),
            Menu.SEPARATOR,
            item(
                "Backend",
                Menu(
                    *[
                        item(
                            "Local (llama-server)" if b == "local" else f"API: {b}",
                            (lambda name: lambda *_: self.signals.set_backend.emit(name))(b),
                            checked=(lambda name: lambda _: self.provider == name)(b),
                        )
                        for b in self._available_backends
                    ]
                ),
            ),
            Menu.SEPARATOR,
            item("Target: Vietnamese (VI)", lambda *_: self.signals.set_lang.emit("vi"), checked=lambda _: self.target_lang == "vi"),
            item("Target: English (EN)", lambda *_: self.signals.set_lang.emit("en"), checked=lambda _: self.target_lang == "en"),
            Menu.SEPARATOR,
            item("Exit (Ctrl+C)", lambda *_: self.signals.quit_app.emit()),
        )
        self.tray_icon = pystray.Icon(
            "ScreenHelper", create_tray_icon_image(), "ScreenHelper (Snip-Only)", menu
        )
        threading.Thread(target=self.tray_icon.run, daemon=True).start()

    def quit(self):
        if not self.is_running:
            return
        print("[App] Terminating ScreenHelper...")
        self.is_running = False
        self._stop_live_watch()
        self.pipeline.cancel_active()
        try:
            keyboard.unhook_all()
        except Exception:
            pass
        if self.tray_icon:
            try:
                self.tray_icon.stop()
            except Exception:
                pass
        if self.server_mgr is not None:
            self.server_mgr.stop()
        self.translator.close()
        self.ocr.close()
        self.qt_app.quit()

    def run(self):
        try:
            sys.exit(self.qt_app.exec())
        except KeyboardInterrupt:
            self.quit()


if __name__ == "__main__":
    # Windows consoles and redirected output may use a legacy code page.
    # Keep Unicode status messages from aborting startup (pythonw has no streams).
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    app = ScreenHelperApp()
    app.run()
