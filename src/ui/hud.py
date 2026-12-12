from PyQt6.QtCore import Qt, QPoint, pyqtSignal
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QPushButton, QLabel, QMenu, QApplication

from languages import LANGUAGE_LIST, get_language_name, normalize_lang_code
from models import DisplayMode


class MiniHud(QWidget):
    """
    Compact, draggable floating HUD pill.
    Controls: Snip, Live, Mode toggle (Overlay / Point), Direct Text dropdown,
    Target Language menu, Status, Clear, Settings (⚙), and Exit (✕).
    """

    snip_clicked = pyqtSignal()
    live_clicked = pyqtSignal()
    mode_selected = pyqtSignal(object)  # DisplayMode
    direct_toggled = pyqtSignal(bool)
    lang_selected = pyqtSignal(str)
    clear_clicked = pyqtSignal()
    settings_clicked = pyqtSignal()
    quit_clicked = pyqtSignal()
    moved = pyqtSignal()
    move_finished = pyqtSignal(int, int)

    def __init__(
        self,
        initial_mode: DisplayMode = DisplayMode.OVERLAY,
        initial_lang: str = "vi",
        initial_pos: tuple[int, int] | None = None,
    ):
        super().__init__()
        self._drag_pos: QPoint | None = None
        self._direct_open = False
        self._live_active = False
        self._current_mode = initial_mode
        self._current_lang = normalize_lang_code(initial_lang)

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self.pill = QWidget(self)
        self.pill.setObjectName("hudPill")
        self.pill.setStyleSheet("""
            QWidget#hudPill {
                background-color: rgba(18, 22, 32, 238);
                border: 1px solid rgba(78, 138, 248, 185);
                border-radius: 16px;
            }
            QLabel#grip {
                color: #6B7C99;
                font-size: 12px;
                padding: 0 2px;
            }
            QLabel#status {
                font-family: 'Segoe UI';
                font-size: 10px;
                font-weight: bold;
                min-width: 44px;
            }
            QPushButton {
                background-color: rgba(42, 52, 74, 190);
                color: #CBD6EC;
                border: none;
                border-radius: 9px;
                padding: 4px 8px;
                font-family: 'Segoe UI';
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(68, 98, 162, 230);
                color: #FFFFFF;
            }
            QPushButton#snipBtn {
                background-color: rgba(58, 120, 240, 235);
                color: #FFFFFF;
            }
            QPushButton#snipBtn:hover {
                background-color: rgba(82, 144, 255, 255);
            }
            QPushButton#liveBtn {
                background-color: rgba(42, 72, 62, 200);
                color: #9CF2B8;
            }
            QPushButton#liveBtn:hover {
                background-color: rgba(52, 108, 86, 235);
                color: #FFFFFF;
            }
            QPushButton#liveBtn[live="true"] {
                background-color: rgba(40, 155, 92, 240);
                color: #FFFFFF;
            }
            QPushButton[active="true"] {
                background-color: rgba(74, 134, 245, 235);
                color: #FFFFFF;
            }
            QPushButton#clearBtn {
                background-color: rgba(65, 78, 108, 185);
                color: #DDE6F7;
                padding: 4px 8px;
            }
            QPushButton#clearBtn:hover {
                background-color: rgba(90, 110, 155, 235);
                color: #FFFFFF;
            }
            QPushButton#quitBtn {
                background-color: rgba(160, 48, 58, 175);
                color: #FFD6DA;
                padding: 4px 7px;
                font-weight: bold;
            }
            QPushButton#quitBtn:hover {
                background-color: rgba(220, 58, 72, 240);
                color: #FFFFFF;
            }
        """)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.pill)

        row = QHBoxLayout(self.pill)
        row.setContentsMargins(10, 5, 8, 5)
        row.setSpacing(4)

        grip = QLabel("⋮⋮")
        grip.setObjectName("grip")
        grip.setToolTip("Drag HUD")
        row.addWidget(grip)

        self.snip_btn = QPushButton("✂ Snip")
        self.snip_btn.setObjectName("snipBtn")
        self.snip_btn.setToolTip("Snip region to translate once (Alt+Q)")
        self.snip_btn.clicked.connect(self.snip_clicked.emit)
        row.addWidget(self.snip_btn)

        self.live_btn = QPushButton("▶ Live")
        self.live_btn.setObjectName("liveBtn")
        self.live_btn.setToolTip("Realtime subtitle snip: watch a zone for changes (Alt+W)")
        self.live_btn.clicked.connect(self.live_clicked.emit)
        row.addWidget(self.live_btn)

        self.mode_btn = QPushButton()
        self.mode_btn.setToolTip("Toggle Overlay / Point display mode (Ctrl+Alt+M)")
        self.mode_btn.clicked.connect(
            lambda: self.mode_selected.emit(self._current_mode.next_mode())
        )
        row.addWidget(self.mode_btn)

        self.direct_btn = QPushButton("Text ▾")
        self.direct_btn.setToolTip("Open direct text translation box")
        self.direct_btn.clicked.connect(self._toggle_direct)
        row.addWidget(self.direct_btn)

        self.lang_btn = QPushButton(f"{self._current_lang.upper()} ▾")
        self.lang_btn.setFixedWidth(44)
        self.lang_btn.setToolTip(f"Target language: {get_language_name(self._current_lang)} (Click to pick, Ctrl+Alt+L to cycle)")
        self.lang_btn.clicked.connect(self._open_lang_menu)
        row.addWidget(self.lang_btn)

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("status")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(self.status_label)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setObjectName("clearBtn")
        self.clear_btn.setToolTip("Clear active overlay / translation (Ctrl+Alt+C)")
        self.clear_btn.clicked.connect(self.clear_clicked.emit)
        row.addWidget(self.clear_btn)

        self.settings_btn = QPushButton("⚙")
        self.settings_btn.setObjectName("clearBtn")
        self.settings_btn.setToolTip("Open Settings & Setup (API keys, Local GGUF model, Language)")
        self.settings_btn.clicked.connect(self.settings_clicked.emit)
        row.addWidget(self.settings_btn)

        self.quit_btn = QPushButton("✕")
        self.quit_btn.setObjectName("quitBtn")
        self.quit_btn.setToolTip("Exit ScreenHelper (Ctrl+C)")
        self.quit_btn.clicked.connect(self.quit_clicked.emit)
        row.addWidget(self.quit_btn)

        self.set_mode(initial_mode)
        self.set_status("Loading", "#F2CC60")
        self.setFixedSize(self.sizeHint())
        self._place_initial(initial_pos)

    def _place_initial(self, initial_pos: tuple[int, int] | None):
        if initial_pos is not None and len(initial_pos) == 2:
            vgeom = QApplication.primaryScreen().virtualGeometry()
            x = max(vgeom.left() + 6, min(int(initial_pos[0]), vgeom.right() - self.width() - 6))
            y = max(vgeom.top() + 6, min(int(initial_pos[1]), vgeom.bottom() - self.height() - 6))
            self.move(x, y)
            return
        self._place_default()

    def _place_default(self):
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(max(10, screen.right() - self.width() - 20), max(10, screen.top() + 16))

    def _toggle_direct(self):
        self.set_direct_open(not self._direct_open)
        self.direct_toggled.emit(self._direct_open)

    def set_direct_open(self, is_open: bool):
        self._direct_open = is_open
        self.direct_btn.setText("Text ▴" if is_open else "Text ▾")
        self.direct_btn.setProperty("active", is_open)
        self.direct_btn.style().unpolish(self.direct_btn)
        self.direct_btn.style().polish(self.direct_btn)

    def set_live_active(self, active: bool):
        self._live_active = active
        self.live_btn.setText("■ Live" if active else "▶ Live")
        self.live_btn.setProperty("live", active)
        self.live_btn.style().unpolish(self.live_btn)
        self.live_btn.style().polish(self.live_btn)

    def set_mode(self, mode: DisplayMode):
        self._current_mode = mode
        self.mode_btn.setText("Overlay" if mode == DisplayMode.OVERLAY else "Point")

    def set_language(self, lang: str):
        self._current_lang = normalize_lang_code(lang)
        self.lang_btn.setText(f"{self._current_lang.upper()} ▾")
        self.lang_btn.setToolTip(
            f"Target language: {get_language_name(self._current_lang)} (Click to pick, Ctrl+Alt+L to cycle)"
        )

    def _open_lang_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu {
                background-color: #141824;
                color: #E2ECFF;
                border: 1px solid #4E8AF8;
                border-radius: 6px;
                padding: 4px;
                font-family: 'Segoe UI';
                font-size: 11px;
            }
            QMenu::item {
                padding: 4px 14px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background-color: #3A78F0;
                color: #FFFFFF;
            }
        """)
        for code, name, _ in LANGUAGE_LIST:
            prefix = "● " if code == self._current_lang else "   "
            act = menu.addAction(f"{prefix}{name} ({code.upper()})")
            act.triggered.connect(lambda _=False, c=code: self.lang_selected.emit(c))
        menu.exec(self.lang_btn.mapToGlobal(QPoint(0, self.lang_btn.height() + 4)))

    def set_status(self, text: str, color: str = "#7EE787", tooltip: str = ""):
        self.status_label.setText(text)
        self.status_label.setToolTip(tooltip or text)
        self.status_label.setStyleSheet(
            f"color: {color}; font-family: 'Segoe UI'; font-size: 10px; font-weight: bold; min-width: 44px;"
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            self.moved.emit()

    def mouseReleaseEvent(self, event):
        was_dragging = self._drag_pos is not None
        self._drag_pos = None
        if was_dragging:
            pos = self.pos()
            self.move_finished.emit(pos.x(), pos.y())
