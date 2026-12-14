"""Lightweight Windows 11 call-detection monitor via CapabilityAccessManager.

Polls HKCU microphone ConsentStore (~0.2 ms per check, zero external processes)
to detect when WhatsApp, Discord, Telegram, Phone Link, or browser calls open
and close the microphone, firing callbacks on call start and hangup.
"""

from __future__ import annotations

import threading
import time
from typing import Callable
import winreg


MIC_CONSENT_PATH = r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"

_IGNORE_TOKENS = (
    "PYTHON",
    "DDVOICECHANGER",
    "AUDIOSWITCH",
    "SCREENSKETCH",
    "VOICEACCESS",
    "XBOXGAMINGOVERLAY",
    "QUICKLOOK",
    "WINDOWSCAMERA",
    "CLIENT.CBS",
    "LOCKAPP",
    "SHELLEXPERIENCE",
    "STARTMENU",
    "IMMERSIVECONTROLPANEL",
    "COPILOT",
    "SOUNDDRECORDER",
    "WINDOWSSOUNDRECORDER",
    "ANTIGRAVITY",
)

_FRIENDLY_APPS: list[tuple[str, str]] = [
    ("WHATSAPP", "WhatsApp"),
    ("DISCORD", "Discord"),
    ("TELEGRAM", "Telegram"),
    ("PHONEEXPERIENCEHOST", "Phone Link"),
    ("YOURPHONE", "Phone Link"),
    ("TEAMS", "Microsoft Teams"),
    ("ZOOM", "Zoom"),
    ("SKYPE", "Skype"),
    ("CHROME.EXE", "Chrome Call"),
    ("MSEDGE.EXE", "Edge Call"),
    ("BRAVE.EXE", "Brave Call"),
    ("FIREFOX.EXE", "Firefox Call"),
]


def _friendly_name(raw_key: str) -> str | None:
    upper = raw_key.upper()
    if any(tok in upper for tok in _IGNORE_TOKENS):
        return None
    for tok, label in _FRIENDLY_APPS:
        if tok in upper:
            return label
    # Fallback for other calling/communication apps
    tail = raw_key.replace("#", "\\").rsplit("\\", 1)[-1]
    if "_" in tail and "." in tail:
        tail = tail.split("_")[0]
    return tail or None


def get_active_mic_apps() -> list[tuple[str, str]]:
    """Return list of (raw_key, friendly_name) currently holding microphone capture."""
    active: list[tuple[str, str]] = []
    try:
        root = winreg.OpenKey(winreg.HKEY_CURRENT_USER, MIC_CONSENT_PATH)
    except OSError:
        return active

    def _check_subkey(parent_key, sub_name: str, full_id: str) -> None:
        try:
            sub = winreg.OpenKey(parent_key, sub_name)
            start_val, _ = winreg.QueryValueEx(sub, "LastUsedTimeStart")
            stop_val, _ = winreg.QueryValueEx(sub, "LastUsedTimeStop")
            winreg.CloseKey(sub)
            if int(start_val) > 0 and int(stop_val) == 0:
                label = _friendly_name(full_id)
                if label:
                    active.append((full_id, label))
        except OSError:
            pass

    try:
        i = 0
        while True:
            try:
                name = winreg.EnumKey(root, i)
                i += 1
            except OSError:
                break

            if name == "NonPackaged":
                try:
                    np_key = winreg.OpenKey(root, "NonPackaged")
                    j = 0
                    while True:
                        try:
                            np_name = winreg.EnumKey(np_key, j)
                            j += 1
                            _check_subkey(np_key, np_name, np_name)
                        except OSError:
                            break
                    winreg.CloseKey(np_key)
                except OSError:
                    pass
            else:
                _check_subkey(root, name, name)
    finally:
        winreg.CloseKey(root)

    return active


class CallMonitor:
    """Background watcher that notifies when a call starts or hangs up."""

    def __init__(
        self,
        on_call_started: Callable[[str], None],
        on_call_ended: Callable[[str], None],
        poll_sec: float = 0.75,
        hangup_grace_sec: float = 1.6,
    ) -> None:
        self._on_started = on_call_started
        self._on_ended = on_call_ended
        self._poll_sec = poll_sec
        self._hangup_grace = hangup_grace_sec

        self._running = False
        self._thread: threading.Thread | None = None
        self.active_call_app: str | None = None
        self._last_seen_ts: float = 0.0
        self._dismissed_for_session = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def dismiss_current(self) -> None:
        self._dismissed_for_session = True

    def _loop(self) -> None:
        while self._running:
            apps = get_active_mic_apps()
            now = time.monotonic()
            if apps:
                app_label = apps[0][1]
                self._last_seen_ts = now
                if self.active_call_app is None:
                    self.active_call_app = app_label
                    self._dismissed_for_session = False
                    try:
                        self._on_started(app_label)
                    except Exception:
                        pass
            else:
                if self.active_call_app is not None and (now - self._last_seen_ts) >= self._hangup_grace:
                    ended_app = self.active_call_app
                    self.active_call_app = None
                    self._dismissed_for_session = False
                    try:
                        self._on_ended(ended_app)
                    except Exception:
                        pass
            time.sleep(self._poll_sec)
