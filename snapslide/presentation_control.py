"""Safe presentation keyboard control and global emergency-stop hotkey.

Sends arrow keys ONLY when the active foreground window is a supported
presentation (PowerPoint Slide Show / Presenter View, Google Slides, or
LibreOffice Impress including F5 fullscreen ``SALTMPSUBFRAME``).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
from typing import Callable

import pyautogui
import pygetwindow as gw

from snapslide import config


@dataclass(frozen=True, slots=True)
class ActiveWindowInfo:
    title: str
    win_class: str
    is_fullscreen: bool


def _is_window_fullscreen(hwnd: int) -> bool:
    """Return True if hwnd covers its monitor (handles multi-monitor setups)."""
    try:
        user32 = ctypes.windll.user32

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long),
            ]

        class MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", ctypes.c_ulong), ("rcMonitor", RECT),
                ("rcWork", RECT), ("dwFlags", ctypes.c_ulong),
            ]

        win_rect = RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(win_rect)):
            return False
        monitor = user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)
        if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            return False
        m = info.rcMonitor
        return (
            win_rect.left <= m.left + 8
            and win_rect.top <= m.top + 8
            and win_rect.right >= m.right - 8
            and win_rect.bottom >= m.bottom - 8
        )
    except Exception:
        return False


def get_active_window_info() -> ActiveWindowInfo:
    """Inspect the currently focused window without changing focus."""
    title = ""
    win_class = ""
    is_fullscreen = False
    try:
        title = gw.getActiveWindowTitle() or ""
    except Exception:
        title = ""

    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if hwnd:
                buf = ctypes.create_unicode_buffer(256)
                user32.GetClassNameW(hwnd, buf, 256)
                win_class = buf.value
                is_fullscreen = _is_window_fullscreen(hwnd)
        except Exception:
            win_class = ""
            is_fullscreen = False

    return ActiveWindowInfo(title=title, win_class=win_class, is_fullscreen=is_fullscreen)


def is_slideshow_window(
    title: str,
    win_class: str = "",
    is_fullscreen: bool = False,
) -> bool:
    """True for PowerPoint Slide Show / Presenter View, Google Slides, or LibreOffice Impress."""
    if win_class in config.POWERPOINT_SLIDESHOW_CLASSES:
        return True
    lower_title = (title or "").lower()
    if any(keyword.lower() in lower_title for keyword in config.SLIDESHOW_TITLE_KEYWORDS):
        return True
    if win_class == "SALTMPSUBFRAME" and is_fullscreen:
        return True
    if win_class in config.LIBREOFFICE_FRAME_CLASSES and is_fullscreen and not lower_title:
        return True
    return False


def send_slide_key(direction: str) -> tuple[bool, str, ActiveWindowInfo]:
    """Send 'right' (next) or 'left' (previous) only if a slideshow is focused."""
    if direction not in ("right", "left"):
        raise ValueError(f"Unsupported slide direction: {direction!r}")

    info = get_active_window_info()
    if not is_slideshow_window(info.title, info.win_class, info.is_fullscreen):
        return (
            False,
            f"Ignored (not a slideshow: {info.title or info.win_class or 'unknown'})",
            info,
        )

    pyautogui.PAUSE = 0.0
    pyautogui.FAILSAFE = False
    pyautogui.press(direction)
    label = "Next Slide" if direction == "right" else "Previous Slide"
    return True, f"{label} -> {info.title or info.win_class}", info


class EmergencyStopListener:
    """Global hotkey listener (Ctrl+Shift+X) that works even during fullscreen F5."""

    def __init__(
        self,
        on_trigger: Callable[[], None],
        hotkey: str = config.EMERGENCY_STOP_HOTKEY,
    ) -> None:
        self._on_trigger = on_trigger
        self._hotkey = hotkey
        self._listener = None

    def start(self) -> bool:
        if self._listener is not None:
            return True
        try:
            from pynput import keyboard

            listener = keyboard.GlobalHotKeys({self._hotkey: self._on_trigger})
            listener.daemon = True
            listener.start()
            self._listener = listener
            return True
        except Exception:
            self._listener = None
            return False

    def stop(self) -> None:
        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass
