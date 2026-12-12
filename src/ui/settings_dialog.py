import os
from pathlib import Path
import threading
from typing import Dict, Any
import webbrowser

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QLineEdit, QFileDialog, QSpinBox, QDoubleSpinBox,
    QFrame, QRadioButton, QButtonGroup, QTabWidget, QWidget, QMenu,
)

from config import ROOT_DIR, resolve_provider_settings, save_config, set_env_var
from languages import LANGUAGE_LIST, normalize_lang_code
from server_manager import detect_gpu_vram_mb
from translator import LLMTranslator


class SettingsDialog(QDialog):
    """
    Friendly, zero-code 3-tab Settings & Setup dialog:
      1. Backend (Cloud API vs Local GPU, API keys + live Test Connection, GGUF Browse)
      2. Translation & Live (Language, Style, Temperature, Batch Size, Live Poll/Cooldown)
      3. Speed & Overlay (MTP/DFlash Speculative Decoding, Draft Model, Context/Slots/KV, Font/Padding/Opacity)
    """

    settings_applied = pyqtSignal(dict)
    _probe_finished = pyqtSignal(bool, float, str)

    def __init__(self, config: Dict[str, Any], parent=None):
        super().__init__(parent)
        self._config = config
        self._testing = False

        self.setWindowTitle("ScreenHelper — Settings")
        self.setWindowFlags(
            Qt.WindowType.Dialog | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setMinimumWidth(520)
        self._probe_finished.connect(self._on_probe_result)

        self.setStyleSheet("""
            QDialog {
                background-color: #131722;
                color: #E6EEFF;
                font-family: 'Segoe UI';
                font-size: 12px;
            }
            QLabel#title {
                font-size: 15px;
                font-weight: bold;
                color: #FFFFFF;
            }
            QLabel#hint {
                font-size: 11px;
                color: #8E9BB5;
            }
            QTabWidget::pane {
                border: 1px solid #2D3954;
                border-radius: 8px;
                background-color: #181E2E;
                padding: 6px;
            }
            QTabBar::tab {
                background-color: #1B2132;
                color: #9FB2D4;
                padding: 6px 14px;
                margin-right: 4px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background-color: #2B3C63;
                color: #FFFFFF;
            }
            QFrame#card {
                background-color: #1B2132;
                border: 1px solid #2D3954;
                border-radius: 8px;
            }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #111622;
                border: 1px solid #334366;
                border-radius: 5px;
                padding: 5px 8px;
                color: #F4F8FF;
                font-size: 12px;
            }
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
                border: 1px solid #5B9BFF;
            }
            QRadioButton {
                color: #E6EEFF;
                font-weight: 600;
                spacing: 6px;
            }
            QPushButton {
                background-color: #2B3A59;
                color: #E6EEFF;
                border: none;
                border-radius: 6px;
                padding: 6px 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #3C5280;
            }
            QPushButton#primaryBtn {
                background-color: #3A78F0;
                color: #FFFFFF;
            }
            QPushButton#primaryBtn:hover {
                background-color: #5290FF;
            }
            QPushButton#testBtn {
                background-color: #265C4B;
                color: #B6F7D0;
            }
            QPushButton#testBtn:hover {
                background-color: #2F7A62;
                color: #FFFFFF;
            }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        self._build_backend_tab()
        self._build_translation_tab()
        self._build_speed_overlay_tab()

        # --- Action Buttons ---
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Save && Apply")
        save_btn.setObjectName("primaryBtn")
        save_btn.clicked.connect(self._save_and_apply)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)

        # Wire events & populate current values
        self.rb_api.toggled.connect(self._sync_backend_cards)
        self.provider_combo.currentTextChanged.connect(self._load_preset_fields)
        self._populate_from_config()

    def _build_backend_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(10)

        mode_row = QHBoxLayout()
        self.rb_api = QRadioButton("Cloud / External API (Fast, no GPU needed)")
        self.rb_local = QRadioButton("Local GPU (Offline GGUF)")
        self._bg = QButtonGroup(self)
        self._bg.addButton(self.rb_api)
        self._bg.addButton(self.rb_local)
        mode_row.addWidget(self.rb_api)
        mode_row.addWidget(self.rb_local)
        mode_row.addStretch()
        lay.addLayout(mode_row)

        # API Card
        self.api_card = QFrame()
        self.api_card.setObjectName("card")
        api_lay = QVBoxLayout(self.api_card)
        api_lay.setContentsMargins(12, 10, 12, 10)
        api_lay.setSpacing(8)

        prov_row = QHBoxLayout()
        prov_row.addWidget(QLabel("Provider:"))
        self.provider_combo = QComboBox()
        presets = list(self._config.get("api", {}).get("presets", {}).keys())
        if not presets:
            presets = ["gemini", "openrouter", "openai", "megallm", "ollama", "ollama_local"]
        self.provider_combo.addItems(presets)
        prov_row.addWidget(self.provider_combo, 1)
        api_lay.addLayout(prov_row)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:    "))
        self.api_model_edit = QLineEdit()
        self.api_model_edit.setPlaceholderText("e.g. gemini-2.5-flash, gpt-4o-mini")
        model_row.addWidget(self.api_model_edit, 1)
        api_lay.addLayout(model_row)

        key_row = QHBoxLayout()
        key_row.addWidget(QLabel("API Key:  "))
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("Paste your API key (saved safely to .env)")
        key_row.addWidget(self.api_key_edit, 1)
        self.toggle_key_btn = QPushButton("Show")
        self.toggle_key_btn.setFixedWidth(54)
        self.toggle_key_btn.clicked.connect(self._toggle_key_visibility)
        key_row.addWidget(self.toggle_key_btn)
        api_lay.addLayout(key_row)

        test_row = QHBoxLayout()
        self.test_btn = QPushButton("Test Connection")
        self.test_btn.setObjectName("testBtn")
        self.test_btn.clicked.connect(self._run_api_test)
        test_row.addWidget(self.test_btn)
        self.test_status = QLabel("")
        self.test_status.setObjectName("hint")
        test_row.addWidget(self.test_status, 1)
        api_lay.addLayout(test_row)
        lay.addWidget(self.api_card)

        # Local GPU Card
        self.local_card = QFrame()
        self.local_card.setObjectName("card")
        loc_lay = QVBoxLayout(self.local_card)
        loc_lay.setContentsMargins(12, 10, 12, 10)
        loc_lay.setSpacing(8)

        m_row = QHBoxLayout()
        m_row.addWidget(QLabel("GGUF Model:"))
        self.local_model_edit = QLineEdit()
        self.local_model_edit.setPlaceholderText("Select any .gguf model file...")
        m_row.addWidget(self.local_model_edit, 1)
        browse_m = QPushButton("Browse...")
        browse_m.clicked.connect(self._browse_model)
        m_row.addWidget(browse_m)
        loc_lay.addLayout(m_row)

        e_row = QHBoxLayout()
        e_row.addWidget(QLabel("llama-server:"))
        self.local_exe_edit = QLineEdit()
        self.local_exe_edit.setPlaceholderText("Path to llama-server.exe")
        e_row.addWidget(self.local_exe_edit, 1)
        browse_e = QPushButton("Browse...")
        browse_e.clicked.connect(self._browse_exe)
        e_row.addWidget(browse_e)
        self.get_llama_btn = QPushButton("Get Prebuilt ▾")
        self.get_llama_btn.setToolTip("Open Witnull custom MTP/DFlash build or official llama.cpp releases")
        self.get_llama_btn.clicked.connect(self._open_prebuilt_menu)
        e_row.addWidget(self.get_llama_btn)
        loc_lay.addLayout(e_row)

        vram = detect_gpu_vram_mb()
        if vram:
            gpu_text = (
                f"Detected GPU VRAM: {vram[1]} MiB free / {vram[0]} MiB total. "
                "Tip: Matching MTP / DFlash draft models are auto-discovered when switching models."
            )
        else:
            gpu_text = "No NVIDIA GPU detected — Cloud API mode is recommended for fastest speed."
        gpu_lbl = QLabel(gpu_text)
        gpu_lbl.setObjectName("hint")
        gpu_lbl.setWordWrap(True)
        loc_lay.addWidget(gpu_lbl)
        lay.addWidget(self.local_card)
        lay.addStretch()

        self.tabs.addTab(tab, "Backend")

    def _build_translation_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(10)

        # Translation quality card
        tr_card = QFrame()
        tr_card.setObjectName("card")
        tr_lay = QVBoxLayout(tr_card)
        tr_lay.setContentsMargins(12, 10, 12, 10)
        tr_lay.setSpacing(8)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Target Language:"))
        self.lang_combo = QComboBox()
        for code, name, _ in LANGUAGE_LIST:
            self.lang_combo.addItem(f"{name} ({code.upper()})", code)
        row1.addWidget(self.lang_combo, 1)

        row1.addWidget(QLabel("Style:"))
        self.style_combo = QComboBox()
        self.style_combo.addItem("Natural / Manga", "natural")
        self.style_combo.addItem("Concise UI", "concise")
        self.style_combo.addItem("Accurate / Literal", "literal")
        row1.addWidget(self.style_combo, 1)
        tr_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Temperature:"))
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 1.2)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setDecimals(2)
        self.temp_spin.setToolTip("Higher (0.4-0.6) = smoother, more natural wording; lower (0.1-0.25) = stricter/more literal")
        row2.addWidget(self.temp_spin)

        row2.addSpacing(12)
        row2.addWidget(QLabel("Max Batch Size:"))
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 24)
        row2.addWidget(self.batch_spin)
        row2.addStretch()
        tr_lay.addLayout(row2)

        temp_hint = QLabel("Tip: 0.40–0.55 gives smoother, less rough translations for manga & dialogue.")
        temp_hint.setObjectName("hint")
        tr_lay.addWidget(temp_hint)
        lay.addWidget(tr_card)

        # Live Watch card
        live_card = QFrame()
        live_card.setObjectName("card")
        lv_lay = QVBoxLayout(live_card)
        lv_lay.setContentsMargins(12, 10, 12, 10)
        lv_lay.setSpacing(8)

        lrow = QHBoxLayout()
        lrow.addWidget(QLabel("Live Poll (ms):"))
        self.live_poll_spin = QSpinBox()
        self.live_poll_spin.setRange(120, 2000)
        self.live_poll_spin.setSingleStep(50)
        lrow.addWidget(self.live_poll_spin)

        lrow.addSpacing(12)
        lrow.addWidget(QLabel("API Min Interval (s):"))
        self.live_cooldown_spin = QDoubleSpinBox()
        self.live_cooldown_spin.setRange(0.2, 10.0)
        self.live_cooldown_spin.setSingleStep(0.2)
        self.live_cooldown_spin.setDecimals(1)
        lrow.addWidget(self.live_cooldown_spin)
        lrow.addStretch()
        lv_lay.addLayout(lrow)

        lhint = QLabel("Live Watch uses dirty-tile tracking to re-OCR only changed screen regions.")
        lhint.setObjectName("hint")
        lv_lay.addWidget(lhint)
        lay.addWidget(live_card)
        lay.addStretch()

        self.tabs.addTab(tab, "Translation & Live")

    def _build_speed_overlay_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(10)

        # Speculative decoding & local server speed
        sp_card = QFrame()
        sp_card.setObjectName("card")
        sp_lay = QVBoxLayout(sp_card)
        sp_lay.setContentsMargins(12, 10, 12, 10)
        sp_lay.setSpacing(8)

        srow1 = QHBoxLayout()
        srow1.addWidget(QLabel("Speculative Mode:"))
        self.spec_combo = QComboBox()
        for val, label in (
            ("auto", "Auto (detect MTP / DFlash)"),
            ("draft-mtp", "MTP (draft-mtp)"),
            ("draft-dflash", "DFlash (draft-dflash)"),
            ("draft-simple", "Draft Model (draft-simple)"),
            ("ngram-cache", "N-gram Cache (no draft file)"),
            ("none", "Disabled (none)"),
        ):
            self.spec_combo.addItem(label, val)
        srow1.addWidget(self.spec_combo, 1)

        srow1.addWidget(QLabel("N-Max:"))
        self.draft_nmax_spin = QSpinBox()
        self.draft_nmax_spin.setRange(1, 16)
        srow1.addWidget(self.draft_nmax_spin)
        sp_lay.addLayout(srow1)

        drow = QHBoxLayout()
        drow.addWidget(QLabel("Draft Model:"))
        self.draft_model_edit = QLineEdit()
        self.draft_model_edit.setPlaceholderText("Optional: auto-discovered if left blank")
        drow.addWidget(self.draft_model_edit, 1)
        browse_d = QPushButton("Browse...")
        browse_d.clicked.connect(self._browse_draft)
        drow.addWidget(browse_d)
        sp_lay.addLayout(drow)

        srow2 = QHBoxLayout()
        srow2.addWidget(QLabel("Context:"))
        self.ctx_combo = QComboBox()
        for c in ("1536", "2048", "4096", "8192"):
            self.ctx_combo.addItem(c, int(c))
        srow2.addWidget(self.ctx_combo)

        srow2.addWidget(QLabel("Slots:"))
        self.slots_combo = QComboBox()
        for s in ("auto", "1", "2", "4"):
            self.slots_combo.addItem(s, s)
        srow2.addWidget(self.slots_combo)

        srow2.addWidget(QLabel("KV Cache:"))
        self.kv_combo = QComboBox()
        for k in ("q8_0", "f16", "q4_0"):
            self.kv_combo.addItem(k, k)
        srow2.addWidget(self.kv_combo)
        sp_lay.addLayout(srow2)
        lay.addWidget(sp_card)

        # Overlay display card
        ov_card = QFrame()
        ov_card.setObjectName("card")
        ov_lay = QHBoxLayout(ov_card)
        ov_lay.setContentsMargins(12, 10, 12, 10)
        ov_lay.setSpacing(10)

        ov_lay.addWidget(QLabel("Font Size:"))
        self.font_spin = QSpinBox()
        self.font_spin.setRange(9, 16)
        ov_lay.addWidget(self.font_spin)

        ov_lay.addSpacing(8)
        ov_lay.addWidget(QLabel("Padding:"))
        self.pad_spin = QSpinBox()
        self.pad_spin.setRange(1, 6)
        ov_lay.addWidget(self.pad_spin)

        ov_lay.addSpacing(8)
        ov_lay.addWidget(QLabel("Opacity:"))
        self.opacity_spin = QSpinBox()
        self.opacity_spin.setRange(100, 255)
        self.opacity_spin.setSingleStep(15)
        ov_lay.addWidget(self.opacity_spin)
        ov_lay.addStretch()
        lay.addWidget(ov_card)
        lay.addStretch()

        self.tabs.addTab(tab, "Speed & Overlay")

    def _populate_from_config(self):
        cur_provider = (self._config.get("api", {}).get("provider") or "local").strip().lower()
        if cur_provider == "local":
            self.rb_local.setChecked(True)
        else:
            self.rb_api.setChecked(True)
            idx = self.provider_combo.findText(cur_provider)
            if idx >= 0:
                self.provider_combo.setCurrentIndex(idx)
        self._load_preset_fields(self.provider_combo.currentText())

        srv = self._config.get("server", {})
        self.local_model_edit.setText(str(srv.get("model_path", "")))
        self.local_exe_edit.setText(str(srv.get("exe_path", "")))
        self.draft_model_edit.setText(str(srv.get("draft_model_path", "")))

        spec = str(srv.get("spec_type", "auto")).strip().lower()
        sp_idx = self.spec_combo.findData(spec)
        self.spec_combo.setCurrentIndex(sp_idx if sp_idx >= 0 else 0)
        self.draft_nmax_spin.setValue(int(srv.get("spec_draft_n_max", 4)))

        ctx_idx = self.ctx_combo.findData(int(srv.get("ctx_size", 4096)))
        self.ctx_combo.setCurrentIndex(ctx_idx if ctx_idx >= 0 else 2)

        slots_idx = self.slots_combo.findData(str(srv.get("parallel_slots", "auto")))
        self.slots_combo.setCurrentIndex(slots_idx if slots_idx >= 0 else 0)

        kv_idx = self.kv_combo.findData(str(srv.get("kv_cache_type", "q8_0")))
        self.kv_combo.setCurrentIndex(kv_idx if kv_idx >= 0 else 0)

        tr_cfg = self._config.get("translation", {})
        lang = normalize_lang_code(tr_cfg.get("target_language", "vi"))
        lang_idx = self.lang_combo.findData(lang)
        self.lang_combo.setCurrentIndex(lang_idx if lang_idx >= 0 else 0)

        st_idx = self.style_combo.findData(str(tr_cfg.get("style", "natural")).lower())
        self.style_combo.setCurrentIndex(st_idx if st_idx >= 0 else 0)
        self.temp_spin.setValue(float(tr_cfg.get("temperature", 0.4)))
        self.batch_spin.setValue(int(tr_cfg.get("max_batch_size", 12)))

        lv_cfg = self._config.get("live", {})
        self.live_poll_spin.setValue(int(lv_cfg.get("poll_interval_ms", 250)))
        self.live_cooldown_spin.setValue(float(lv_cfg.get("api_min_interval_s", 1.2)))

        ov_cfg = self._config.get("overlay", {})
        self.font_spin.setValue(int(ov_cfg.get("font_size", 12)))
        self.pad_spin.setValue(int(ov_cfg.get("padding", 2)))
        bg = ov_cfg.get("bg_color", [18, 22, 30, 225])
        self.opacity_spin.setValue(int(bg[3]) if isinstance(bg, list) and len(bg) >= 4 else 225)
        self._sync_backend_cards()

    def _sync_backend_cards(self):
        is_api = self.rb_api.isChecked()
        self.api_card.setVisible(is_api)
        self.local_card.setVisible(not is_api)

    def _load_preset_fields(self, provider: str):
        _, model, api_key, key_env = resolve_provider_settings(self._config, provider)
        self.api_model_edit.setText(model)
        self.api_key_edit.setText(api_key)
        self.api_key_edit.setEnabled(bool(key_env) or provider != "ollama_local")
        self.api_key_edit.setPlaceholderText(
            f"Paste {key_env} (saved to .env)" if key_env else "No API key required"
        )
        self.test_status.setText("")

    def _toggle_key_visibility(self):
        if self.api_key_edit.echoMode() == QLineEdit.EchoMode.Password:
            self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal)
            self.toggle_key_btn.setText("Hide")
        else:
            self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
            self.toggle_key_btn.setText("Show")

    def _browse_model(self):
        start_dir = str(Path(self.local_model_edit.text()).parent) if self.local_model_edit.text() else str(ROOT_DIR / "model")
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Local GGUF Model", start_dir, "GGUF Models (*.gguf);;All Files (*)"
        )
        if path:
            self.local_model_edit.setText(os.path.normpath(path))

    def _browse_draft(self):
        start_dir = str(Path(self.draft_model_edit.text()).parent) if self.draft_model_edit.text() else str(ROOT_DIR / "model")
        path, _ = QFileDialog.getOpenFileName(
            self, "Select MTP / DFlash Draft GGUF Model", start_dir, "GGUF Models (*.gguf);;All Files (*)"
        )
        if path:
            self.draft_model_edit.setText(os.path.normpath(path))

    def _browse_exe(self):
        start_dir = str(Path(self.local_exe_edit.text()).parent) if self.local_exe_edit.text() else str(ROOT_DIR / "exe")
        path, _ = QFileDialog.getOpenFileName(
            self, "Select llama-server.exe", start_dir, "Executables (*.exe);;All Files (*)"
        )
        if path:
            self.local_exe_edit.setText(os.path.normpath(path))

    def _open_prebuilt_menu(self):
        menu = QMenu(self)
        act_witnull = menu.addAction("Witnull Prebuilt (MTP + DFlash)")
        act_witnull.triggered.connect(
            lambda: webbrowser.open("https://github.com/Witnull/llama.cpp/actions/runs/48510870064")
        )
        act_official = menu.addAction("Official ggml-org/llama.cpp Releases")
        act_official.triggered.connect(
            lambda: webbrowser.open("https://github.com/ggml-org/llama.cpp/releases/latest")
        )
        menu.exec(self.get_llama_btn.mapToGlobal(self.get_llama_btn.rect().bottomLeft()))

    def _run_api_test(self):
        if self._testing:
            return
        provider = self.provider_combo.currentText().strip().lower()
        base_url, _, _, key_env = resolve_provider_settings(self._config, provider)
        model = self.api_model_edit.text().strip()
        api_key = self.api_key_edit.text().strip()

        if not base_url:
            self.test_status.setText("No base_url configured for this preset.")
            self.test_status.setStyleSheet("color: #FF6B6B; font-size: 11px;")
            return
        if key_env and not api_key:
            self.test_status.setText(f"Please paste your {key_env} first.")
            self.test_status.setStyleSheet("color: #F2CC60; font-size: 11px;")
            return

        self._testing = True
        self.test_btn.setEnabled(False)
        self.test_status.setText("Testing connection...")
        self.test_status.setStyleSheet("color: #F2CC60; font-size: 11px;")

        def _worker():
            tr = LLMTranslator(base_url=base_url, provider=provider, model=model, api_key=api_key)
            try:
                ok, dt, err = tr.test_connection(timeout_s=12.0)
                msg = f"Connected in {dt:.2f}s" if ok else (err.detail if err else "Connection failed")
                self._probe_finished.emit(ok, dt, msg)
            finally:
                tr.close()

        threading.Thread(target=_worker, daemon=True, name="settings-probe").start()

    def _on_probe_result(self, ok: bool, dt: float, msg: str):
        self._testing = False
        self.test_btn.setEnabled(True)
        self.test_status.setText(msg if len(msg) <= 75 else msg[:72] + "...")
        self.test_status.setToolTip(msg)
        self.test_status.setStyleSheet(
            f"color: {'#7EE787' if ok else '#FF6B6B'}; font-size: 11px;"
        )

    def _save_and_apply(self):
        srv = self._config.setdefault("server", {})
        srv["model_path"] = self.local_model_edit.text().strip()
        if self.local_exe_edit.text().strip():
            srv["exe_path"] = self.local_exe_edit.text().strip()
        srv["draft_model_path"] = self.draft_model_edit.text().strip()
        srv["spec_type"] = self.spec_combo.currentData()
        srv["spec_draft_n_max"] = int(self.draft_nmax_spin.value())
        srv["ctx_size"] = int(self.ctx_combo.currentData())
        slots_val = self.slots_combo.currentData()
        srv["parallel_slots"] = int(slots_val) if str(slots_val).isdigit() else "auto"
        srv["kv_cache_type"] = self.kv_combo.currentData()

        if self.rb_local.isChecked():
            self._config.setdefault("api", {})["provider"] = "local"
        else:
            provider = self.provider_combo.currentText().strip().lower()
            self._config.setdefault("api", {})["provider"] = provider
            preset = self._config.setdefault("api", {}).setdefault("presets", {}).setdefault(provider, {})
            if self.api_model_edit.text().strip():
                preset["model"] = self.api_model_edit.text().strip()
            key_env = (preset.get("api_key_env") or "").strip()
            key_val = self.api_key_edit.text().strip()
            if key_env and key_val:
                set_env_var(key_env, key_val, ROOT_DIR)

        tr_cfg = self._config.setdefault("translation", {})
        tr_cfg["target_language"] = self.lang_combo.currentData()
        tr_cfg["style"] = self.style_combo.currentData()
        tr_cfg["temperature"] = round(float(self.temp_spin.value()), 2)
        tr_cfg["max_batch_size"] = int(self.batch_spin.value())

        lv_cfg = self._config.setdefault("live", {})
        lv_cfg["poll_interval_ms"] = int(self.live_poll_spin.value())
        lv_cfg["api_min_interval_s"] = round(float(self.live_cooldown_spin.value()), 1)

        ov_cfg = self._config.setdefault("overlay", {})
        ov_cfg["font_size"] = int(self.font_spin.value())
        ov_cfg["padding"] = int(self.pad_spin.value())
        bg = list(ov_cfg.get("bg_color", [18, 22, 30, 225]))
        while len(bg) < 4:
            bg.append(225)
        bg[3] = int(self.opacity_spin.value())
        ov_cfg["bg_color"] = bg

        save_config(self._config, ROOT_DIR)
        self.settings_applied.emit(self._config)
        self.accept()
