import ctypes
from ctypes import wintypes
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

from config import ROOT_DIR, load_config, load_dotenv, resolve_provider_settings, save_config
from languages import LANGUAGE_LIST, normalize_lang_code
from logger import setup_logging, get_logger
from models import DisplayMode
from server_manager import LlamaServerManager
from capture import capture_qt_region
from ocr_engine import OCREngine
from translator import LLMTranslator
from pipeline import SnipPipeline
from ui import MiniHud, SnipOverlay, DisplayManager, DirectTranslateDropdown, SettingsDialog

log = get_logger("app")

_ERROR_ALREADY_EXISTS = 183


def _acquire_single_instance_mutex(name: str = "Local\\ScreenHelper_SingleInstance_Mutex"):
    """Prevents multiple concurrent ScreenHelper instances on Windows."""
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        handle = kernel32.CreateMutexW(None, False, name)
        if not handle:
            return None
        if kernel32.GetLastError() == _ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False
        return int(handle)
    except Exception:
        return None


def _release_mutex(handle):
    if os.name == "nt" and isinstance(handle, int) and handle:
        try:
            ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(handle))
        except Exception:
            pass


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
    reload_cfg = pyqtSignal()
    open_settings = pyqtSignal()
    open_logs = pyqtSignal()
    open_cfg = pyqtSignal()
    quit_app = pyqtSignal()
    hud_status = pyqtSignal(str, str, str)  # (text, color, tooltip)
    api_probe_done = pyqtSignal(int, str, bool, float, object, bool)  # (gen, provider, ok, dt, err, resume_live)


class ScreenHelperApp:
    def __init__(self, instance_mutex=None):
        t_boot = time.perf_counter()
        self._instance_mutex = instance_mutex
        self.config = load_config(ROOT_DIR)
        self.is_running = True

        api_cfg = self.config.get("api", {})
        trans_cfg = self.config.get("translation", {})
        live_cfg = self.config.get("live", {})
        ocr_cfg = self.config.get("ocr", {})
        overlay_cfg = self.config.get("overlay", {})

        self.target_lang = trans_cfg.get("target_language", "vi")
        self.mode = DisplayMode.from_str(overlay_cfg.get("display_mode", "overlay"))
        self.provider = (api_cfg.get("provider") or "local").strip().lower()

        # 1. Core services: local llama-server OR external API
        self._server_ready = threading.Event()
        self._probe_gen = 0
        self.server_mgr: LlamaServerManager | None = None
        missing_key_env = ""

        if self.provider == "local":
            self.server_mgr = LlamaServerManager(self.config, ROOT_DIR)
            base_url = f"http://{self.server_mgr.host}:{self.server_mgr.port}"
            api_model = self.server_mgr.model_path.name
            api_key = ""
            parallel_slots = self.server_mgr.parallel_slots
        else:
            base_url, api_model, api_key, key_env = resolve_provider_settings(
                self.config, self.provider
            )
            parallel_slots = 4
            if not base_url:
                raise ValueError(f"No base_url configured for api.provider='{self.provider}'")
            log.info(
                "Using external API provider: %s (%s @ %s)",
                self.provider, api_model or "default", base_url,
            )
            if key_env and not api_key:
                missing_key_env = key_env
                log.warning(
                    "API key not set for %s! Set api.api_key in config.json or env var %s.",
                    self.provider, key_env,
                )

        self.translator = LLMTranslator(
            base_url=base_url,
            target_lang=self.target_lang,
            cache_size=trans_cfg.get("cache_size", 2000),
            max_batch_size=trans_cfg.get("max_batch_size", 12),
            max_workers=parallel_slots,
            provider=self.provider,
            model=api_model,
            api_key=api_key,
            temperature=trans_cfg.get("temperature", 0.4),
            style=trans_cfg.get("style", "natural"),
        )

        log.info("Scheduling lazy DirectML OCR initialization in background...")
        min_conf = ocr_cfg.get("min_box_confidence", ocr_cfg.get("min_confidence", 0.45))
        det_path = ocr_cfg.get("block_detector_path") or str(ROOT_DIR / "model" / "bubble_detector.onnx")
        self.ocr = OCREngine(
            min_confidence=min_conf,
            min_text_len=ocr_cfg.get("min_text_len", 2),
            lazy_init=True,
            block_detector_path=det_path,
        )
        threading.Thread(target=self.ocr.warmup, daemon=True, name="ocr-warmup").start()

        # 2. Qt Application & Unified UI
        self.qt_app = QApplication(sys.argv)
        # Prevent closing SettingsDialog (a non-Tool dialog) from quitting the tray/HUD app!
        self.qt_app.setQuitOnLastWindowClosed(False)
        self.signals = AppSignals()

        self.display = DisplayManager(self.config, initial_mode=self.mode)
        self.snipper = SnipOverlay()
        presets = list(api_cfg.get("presets", {}).keys())
        self._available_backends = ["local"] + presets
        if self.provider not in self._available_backends:
            self._available_backends.append(self.provider)

        saved_pos = overlay_cfg.get("hud_pos")
        initial_pos = (
            (int(saved_pos[0]), int(saved_pos[1]))
            if isinstance(saved_pos, list) and len(saved_pos) == 2
            else None
        )
        self.hud = MiniHud(
            initial_mode=self.mode,
            initial_lang=self.target_lang,
            initial_pos=initial_pos,
        )
        self.direct_box = DirectTranslateDropdown()
        self.direct_box.set_language(self.target_lang)
        self.pipeline = SnipPipeline(
            self.ocr, self.translator, self._server_ready, live_config=live_cfg
        )

        # Live overlay watcher state (manga + subtitles)
        self._snip_for_live = False
        self._live_watch_rect: QRect | None = None
        self._live_timer = QTimer()
        self._live_timer.setInterval(max(120, int(live_cfg.get("poll_interval_ms", 250))))
        self._live_timer.timeout.connect(self._on_live_tick)

        # Wire pipeline -> Display, Direct Dropdown & HUD
        self.pipeline.result_updated.connect(self.display.show_result)
        self.pipeline.live_cleared.connect(self.display.overlay.clear_bubbles_only)
        self.pipeline.live_state_changed.connect(self.display.overlay.set_live_state)
        self.pipeline.direct_updated.connect(self.direct_box.set_output)
        self.pipeline.status_changed.connect(self.hud.set_status)

        # Wire Snipper -> DPI-exact capture -> Pipeline
        self.snipper.snippet_selected.connect(self._on_snippet_selected)
        self.snipper.snip_cancelled.connect(self._on_snip_cancelled)

        # Wire HUD controls & Direct Translate dropdown
        self.hud.snip_clicked.connect(self._start_snip)
        self.hud.live_clicked.connect(self._toggle_live_snip)
        self.hud.mode_selected.connect(self._set_mode)
        self.hud.direct_toggled.connect(self._on_direct_toggled)
        self.hud.lang_selected.connect(self._set_lang)
        self.hud.clear_clicked.connect(self._clear_all)
        self.hud.settings_clicked.connect(self._open_settings)
        self.hud.quit_clicked.connect(self.quit)
        self.hud.moved.connect(self._sync_direct_pos)
        self.hud.move_finished.connect(self._save_hud_pos)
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
        self.signals.reload_cfg.connect(self._reload_config)
        self.signals.open_settings.connect(self._open_settings)
        self.signals.open_logs.connect(self._open_logs_folder)
        self.signals.open_cfg.connect(self._open_config_file)
        self.signals.quit_app.connect(self.quit)
        self.signals.hud_status.connect(self.hud.set_status)
        self.signals.api_probe_done.connect(self._on_api_probe_done)

        # 3. Boot llama-server in background (only when provider == "local")
        if self.server_mgr is not None:
            threading.Thread(target=self._boot_server, daemon=True, name="server-boot").start()
        else:
            self._server_ready.set()
            if missing_key_env:
                self.hud.set_status(
                    "No Key",
                    "#F2CC60",
                    f"Missing API key ({missing_key_env}). Add it to .env and click Reload Config.",
                )
            else:
                self._start_api_probe(self.provider, api_model, resume_live=False)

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

        log.info(
            "Ready in %.2fs | Provider: %s | Mode: %s | Target: %s",
            time.perf_counter() - t_boot,
            self.provider,
            self.mode.value,
            self.target_lang.upper(),
        )

    def _persist_prefs(self):
        self.config.setdefault("api", {})["provider"] = self.provider
        self.config.setdefault("translation", {})["target_language"] = self.target_lang
        self.config.setdefault("overlay", {})["display_mode"] = self.mode.value
        save_config(self.config, ROOT_DIR)

    def _save_hud_pos(self, x: int, y: int):
        self.config.setdefault("overlay", {})["hud_pos"] = [int(x), int(y)]
        save_config(self.config, ROOT_DIR)

    def _boot_server(self):
        try:
            log.info("Starting llama-server...")
            self.server_mgr.start()
            self.translator.warmup()
            self.signals.hud_status.emit("Ready", "#7EE787", "Local llama-server ready")
        except Exception as e:
            log.error("llama-server failed: %s", e)
            self.signals.hud_status.emit("Srv Err", "#FF6B6B", f"llama-server failed: {e}")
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
            log.warning("Hotkey setup warning: %s", e)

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
        """Toggles Realtime Subtitle/Manga Snip: if active -> stop; else select zone."""
        if self._live_watch_rect is not None:
            self._stop_live_watch()
            self.hud.set_status("Ready", "#7EE787", "Live watch stopped")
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
            self.hud.set_status("Err", "#FF6B6B", "Screen capture returned empty image")
            return

        self.pipeline.process_snip(image_bgr, global_rect, self.mode, self.target_lang)

    def _set_mode(self, mode: DisplayMode):
        self.mode = mode
        self.hud.set_mode(mode)
        self.display.set_mode(mode)
        self._persist_prefs()
        if self.tray_icon:
            self.tray_icon.update_menu()

    def _start_api_probe(self, provider: str, model: str, resume_live: bool = False):
        """Tests the newly selected API backend asynchronously before showing Ready."""
        self._probe_gen += 1
        gen = self._probe_gen
        self.hud.set_status(
            "Testing",
            "#F2CC60",
            f"Testing connection to {provider} ({model or 'default'})...",
        )

        def _worker():
            ok, dt, err = self.translator.test_connection(timeout_s=10.0)
            self.signals.api_probe_done.emit(gen, provider, ok, dt, err, resume_live)

        threading.Thread(target=_worker, daemon=True, name="api-probe").start()

    def _on_api_probe_done(
        self, gen: int, provider: str, ok: bool, dt: float, err, resume_live: bool
    ):
        if gen != self._probe_gen or provider != self.provider:
            return
        if ok:
            self.hud.set_status(
                "Ready",
                "#7EE787",
                f"Verified {provider} ({self.translator.model or 'default'}) in {dt:.2f}s",
            )
            if resume_live and self._live_watch_rect is not None:
                self.pipeline.start_live_session()
                self._on_live_tick()
        else:
            short = err.short_label if err else "API Err"
            detail = err.detail if err else f"Connection test failed for {provider}"
            color = "#F2CC60" if (err and err.code == "429") else "#FF6B6B"
            self.hud.set_status(short, color, detail)

    def _switch_backend(self, provider: str, force_reload: bool = False):
        """Live-switches between Local GPU (llama-server) and any API preset."""
        provider = (provider or "local").strip().lower()
        if provider == self.provider and not force_reload:
            return

        was_live = self._live_watch_rect is not None
        self.pipeline.cancel_active()
        self._probe_gen += 1  # Invalidate any in-flight API probe from previous backend
        self.provider = provider

        if provider == "local":
            self._server_ready.clear()
            self.hud.set_status("Loading", "#F2CC60", "Starting local llama-server...")
            if self.server_mgr is not None and force_reload:
                self.server_mgr.stop()
                self.server_mgr = None
            if self.server_mgr is None:
                self.server_mgr = LlamaServerManager(self.config, ROOT_DIR)
            else:
                self.server_mgr._stopped = False
            self.translator.switch_backend(
                base_url=f"http://{self.server_mgr.host}:{self.server_mgr.port}",
                provider="local",
                model=self.server_mgr.model_path.name,
            )
            threading.Thread(target=self._boot_server, daemon=True, name="server-boot").start()
            log.info("Switched backend -> Local (%s)", self.server_mgr.model_path.name)
            if was_live and self._live_watch_rect is not None:
                self.pipeline.start_live_session()
                self._on_live_tick()
        else:
            load_dotenv(ROOT_DIR)
            if self.server_mgr is not None:
                self.server_mgr.stop()
            base_url, api_model, api_key, key_env = resolve_provider_settings(
                self.config, provider
            )

            if not base_url:
                self.hud.set_status("No URL", "#FF6B6B", f"No base_url configured for '{provider}'")
                return
            self.translator.switch_backend(
                base_url=base_url,
                provider=provider,
                model=api_model,
                api_key=api_key,
            )
            self._server_ready.set()
            if key_env and not api_key:
                self.hud.set_status(
                    "No Key",
                    "#F2CC60",
                    f"Missing API key ({key_env}). Add it to .env and reload.",
                )
                log.warning("Switched to %s, but %s is empty!", provider, key_env)
            else:
                log.info("Switched backend -> %s (%s @ %s), testing connection...", provider, api_model, base_url)
                self._start_api_probe(provider, api_model, resume_live=was_live)

        self._persist_prefs()

        if self.tray_icon:
            self.tray_icon.update_menu()

    def _open_settings(self):
        """Opens the non-coder Settings & Setup dialog and hot-applies changes."""
        dlg = SettingsDialog(self.config, parent=self.hud)
        dlg.settings_applied.connect(self._on_settings_applied)
        dlg.exec()

    def _on_settings_applied(self, new_cfg: dict):
        self.config = load_config(ROOT_DIR)
        tr_cfg = self.config.get("translation", {})
        lv_cfg = self.config.get("live", {})
        ov_cfg = self.config.get("overlay", {})

        new_lang = tr_cfg.get("target_language", "vi")
        new_mode = DisplayMode.from_str(ov_cfg.get("display_mode", "overlay"))
        new_provider = (self.config.get("api", {}).get("provider") or "local").strip().lower()

        # Hot-apply translation, live, and overlay settings immediately
        self.translator.set_temperature(tr_cfg.get("temperature", 0.4))
        self.translator.set_style(tr_cfg.get("style", "natural"))
        self.translator.max_batch_size = max(1, int(tr_cfg.get("max_batch_size", 12)))
        self._live_timer.setInterval(max(120, int(lv_cfg.get("poll_interval_ms", 250))))
        self.pipeline._api_min_interval_s = float(lv_cfg.get("api_min_interval_s", 1.2))
        self.display.overlay.apply_config(self.config)

        if new_lang != self.target_lang:
            self._set_lang(new_lang)
        if new_mode != self.mode:
            self._set_mode(new_mode)
        self._switch_backend(new_provider, force_reload=True)

    def _reload_config(self):
        """Hot-reloads config.json and .env without restarting ScreenHelper."""
        log.info("Reloading config.json and .env...")
        self.config = load_config(ROOT_DIR)
        self._switch_backend(self.provider, force_reload=True)

    def _open_logs_folder(self):
        log_dir = ROOT_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(log_dir))
        except Exception as e:
            log.warning("Could not open logs folder: %s", e)

    def _open_config_file(self):
        cfg_path = ROOT_DIR / "config.json"
        try:
            os.startfile(str(cfg_path))
        except Exception as e:
            log.warning("Could not open config.json: %s", e)

    def _cycle_mode(self):
        self._set_mode(self.mode.next_mode())

    def _toggle_lang(self):
        langs = self.config.get("translation", {}).get("supported_languages") or ["vi", "en"]
        langs = [normalize_lang_code(c) for c in langs if c]
        if not langs:
            langs = ["vi", "en"]
        if self.target_lang in langs:
            next_lang = langs[(langs.index(self.target_lang) + 1) % len(langs)]
        else:
            next_lang = langs[0]
        self._set_lang(next_lang)

    def _set_lang(self, lang: str):
        lang = normalize_lang_code(lang)
        self.target_lang = lang
        self.translator.set_target_language(lang)
        self.hud.set_language(lang)
        self.direct_box.set_language(lang)
        self._persist_prefs()
        if self._live_watch_rect is not None:
            self.pipeline.start_live_session()
            self._on_live_tick()
        if self.tray_icon:
            self.tray_icon.update_menu()

    def _clear_all(self):
        self._stop_live_watch()
        self.pipeline.cancel_active()
        self.display.clear_all()
        self.hud.set_status("Ready", "#7EE787", "Cleared")

    def _toggle_hud(self):
        if self.hud.isVisible():
            self.hud.hide()
            self.direct_box.hide()
            self.hud.set_direct_open(False)
        else:
            self.hud.show()

    def _setup_tray(self):
        menu = Menu(
            item("Show Mini HUD", lambda *_: self.signals.toggle_hud.emit(), checked=lambda _: self.hud.isVisible()),
            item("Snip to Translate (Alt+Q)", lambda *_: self.signals.snip.emit()),
            item("Live Watch (Alt+W)", lambda *_: self.signals.live_snip.emit()),
            item("Clear (Ctrl+Alt+C)", lambda *_: self.signals.clear.emit()),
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
            item(
                "Target Language",
                Menu(
                    *[
                        item(
                            f"{name} ({code.upper()})",
                            (lambda c: lambda *_: self.signals.set_lang.emit(c))(code),
                            checked=(lambda c: lambda _: self.target_lang == c)(code),
                        )
                        for code, name, _ in LANGUAGE_LIST
                    ]
                ),
            ),
            Menu.SEPARATOR,
            item("Settings...", lambda *_: self.signals.open_settings.emit()),
            item("Open Logs Folder", lambda *_: self.signals.open_logs.emit()),
            Menu.SEPARATOR,
            item("Exit", lambda *_: self.signals.quit_app.emit()),
        )
        self.tray_icon = pystray.Icon(
            "ScreenHelper", create_tray_icon_image(), "ScreenHelper", menu
        )
        threading.Thread(target=self.tray_icon.run, daemon=True, name="tray").start()

    def quit(self):
        if not self.is_running:
            return
        log.info("Terminating ScreenHelper...")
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
        _release_mutex(self._instance_mutex)
        self._instance_mutex = None
        self.qt_app.quit()

    def run(self):
        try:
            sys.exit(self.qt_app.exec())
        except KeyboardInterrupt:
            self.quit()


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    setup_logging(ROOT_DIR)
    mutex = _acquire_single_instance_mutex()
    if mutex is False:
        log.warning("Another ScreenHelper instance is already running. Exiting.")
        sys.exit(0)

    app = ScreenHelperApp(instance_mutex=mutex)
    app.run()
