import ctypes
import threading
from typing import Tuple, Optional
import cv2
import mss
import numpy as np


def capture_qt_region(global_rect) -> Optional[np.ndarray]:
    """
    DPI-exact screen region capture using Qt6's native QScreen.grabWindow().
    Must be called on the Qt main thread.
    Handles 100%/125%/150%/200% Windows DPI scaling and multi-monitor offsets
    with zero coordinate drift. Returns a contiguous BGR numpy array.
    """
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtGui import QImage

    if global_rect.width() <= 0 or global_rect.height() <= 0:
        return None

    screen = QApplication.screenAt(global_rect.center()) or QApplication.primaryScreen()
    if screen is None:
        return None

    sg = screen.geometry()
    local_x = global_rect.x() - sg.x()
    local_y = global_rect.y() - sg.y()

    pixmap = screen.grabWindow(0, local_x, local_y, global_rect.width(), global_rect.height())
    if pixmap.isNull():
        return None

    qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = qimg.width(), qimg.height()
    if w <= 0 or h <= 0:
        return None

    ptr = qimg.constBits()
    ptr.setsize(qimg.sizeInBytes())
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, qimg.bytesPerLine() // 4, 4))[:, :w, :]
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)


class ScreenCapturer:
    """
    Thread-safe mss-based screen capturer kept for CLI tests and non-Qt callers.
    """

    def __init__(self, monitor_idx: int = 1, diff_threshold: float = 2.0):
        self.monitor_idx = monitor_idx
        self.diff_threshold = diff_threshold
        self._tls = threading.local()
        self._instances: list[mss.MSS] = []
        self._instances_lock = threading.Lock()
        self._last_thumbnail: Optional[np.ndarray] = None
        self._diff_lock = threading.Lock()
        self.user32 = ctypes.windll.user32

    def _get_sct(self) -> Optional[mss.MSS]:
        sct = getattr(self._tls, "sct", None)
        if sct is None:
            try:
                sct = mss.MSS()
                self._tls.sct = sct
                with self._instances_lock:
                    self._instances.append(sct)
            except Exception:
                return None
        return sct

    def get_monitor_geometry(self) -> Tuple[int, int, int, int]:
        try:
            sct = self._get_sct()
            if sct and len(sct.monitors) > 1:
                idx = self.monitor_idx if self.monitor_idx < len(sct.monitors) else 1
                mon = sct.monitors[idx]
                return (mon["left"], mon["top"], mon["width"], mon["height"])
        except Exception:
            pass
        return (0, 0, self.user32.GetSystemMetrics(0), self.user32.GetSystemMetrics(1))

    def capture_frame(self) -> Tuple[Optional[np.ndarray], bool]:
        try:
            sct = self._get_sct()
            if sct is None:
                return None, False
            idx = self.monitor_idx if self.monitor_idx < len(sct.monitors) else 1
            raw = sct.grab(sct.monitors[idx])
        except Exception:
            return None, False

        try:
            bgra = np.frombuffer(raw.bgra, dtype=np.uint8).reshape(raw.height, raw.width, 4)
            thumb = np.ascontiguousarray(bgra[::32, ::32, :3])
            has_changed = True
            with self._diff_lock:
                if self._last_thumbnail is not None and self._last_thumbnail.shape == thumb.shape:
                    if cv2.absdiff(thumb, self._last_thumbnail).mean() < self.diff_threshold:
                        has_changed = False
                if has_changed:
                    self._last_thumbnail = thumb
            if not has_changed:
                return None, False
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR), True
        except Exception:
            return None, False

    def close(self):
        with self._instances_lock:
            for sct in self._instances:
                try:
                    sct.close()
                except Exception:
                    pass
            self._instances.clear()
        self._tls = threading.local()
