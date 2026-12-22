"""FastAPI backend, background call-detection, auto-mic switcher, and Edge UI launcher."""

from __future__ import annotations

import asyncio
import atexit
from contextlib import asynccontextmanager
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser

# pythonw.exe sets stdout/stderr to None, which crashes uvicorn's DefaultFormatter.isatty()
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
import numpy as np
from pydantic import BaseModel
from scipy import signal as sig
import sounddevice as sd
import soundfile as sf
import uvicorn

from src.audio_router import (
    AudioRouter,
    find_virtual_cable_output,
    get_windows_default_mic,
    get_windows_default_output_name,
    is_windows_default_mic_virtual,
    is_windows_default_output_virtual,
    list_audio_devices,
    refresh_portaudio,
    restore_normal_mic,
    restore_windows_speaker_default,
    set_cable_as_default_mic,
)
from src.audio_io import configure_laptop_threads
from src.call_monitor import CallMonitor
from src.call_popup import CallOverlayManager
from src.dsp_engine import DSP_PRESETS, DSPEngine, DSPPreset
from src.hinglish_tts_engine import HinglishTtsEngine
from src.seedvc_engine import SeedVCCloneEngine
from src.rvc_xpu_engine import RVC_V2_PRESETS, RVCXpuEngine
from src.speaker_diarizer import SpeakerDiarizer

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"
VBCABLE_EXE = ROOT_DIR / "drivers" / "vbcable" / "VBCABLE_Setup_x64.exe"
RVC_MODES = set(RVC_V2_PRESETS.keys())

MODE_LABELS = {
    "indian_female": "Indian Female (RVC v2)",
    "deep_bass": "Deep Bass Male (RVC v2)",
    "broadcast": "Broadcast Studio",
    "indian_female_ai": "Indian Female AI (RVC v2)",
    "genz_cutie": "GenZ Cutie (16yo AI)",
    "bypass": "Clean Mic (DF3 Denoise)",
}


class EngineState:
    def __init__(self) -> None:
        configure_laptop_threads()
        self.router = AudioRouter()
        self.dsp = DSPEngine(sample_rate=48000)
        self.clone_vc = SeedVCCloneEngine(MODELS_DIR, ROOT_DIR / "voices")
        self.clone_vc.load_saved_voices()
        self.diarizer = SpeakerDiarizer(ROOT_DIR, clone_engine=self.clone_vc)
        self.hinglish_tts = HinglishTtsEngine(MODELS_DIR)
        self.last_tts_wav_path = ROOT_DIR / "voices" / "_last_hinglish_msg.wav"
        self.last_rec_wav_path = ROOT_DIR / "voices" / "_last_recorded_voice.wav"
        self.last_rec_wav_path.unlink(missing_ok=True)
        self.last_rec_mode: str = ""
        self.last_rec_label: str = ""
        self.last_rec_duration_sec: float = 0.0
        self.last_rec_filename: str = ""
        self._auto_started_for_rec: bool = False
        self._auto_started_for_mon: bool = False
        dl_dir = Path.home() / "Downloads"
        self.last_save_dir: str = str(dl_dir if dl_dir.exists() else Path.home())
        self.rvc: RVCXpuEngine | None = None
        self.rvc_status = "loading"
        self.rvc_provider = ""
        self.rvc_error: str | None = None
        self.loading_mode: str = ""
        self.loading_label: str = ""
        self._switch_seq: int = 0
        self._switch_lock = threading.Lock()

        self.mode = "deep_bass"
        self.pitch = DSP_PRESETS["deep_bass"].pitch_semitones
        self.formant = DSP_PRESETS["deep_bass"].formant_semitones
        self.gate_db = -54.0
        self.block_ms = 200
        self.monitor_enabled = False
        self.denoise_enabled = True
        self.auto_switch_mic = True
        self.keep_in_background = True

        self.input_idx: int | None = None
        self.output_idx: int | None = None
        self.monitor_idx: int | None = None
        self.input_name: str | None = None
        self.output_name: str | None = None
        self.monitor_name: str | None = None

        # Call-aware switching state
        self.saved_normal_mic_id: str | None = None
        self.saved_normal_mic_name: str = ""
        self.default_mic_is_virtual: bool = False
        self.active_call_app: str | None = None
        self.call_prompt_pending: bool = False
        self.switched_for_call: bool = False

        self.port: int = 8765
        self._edge_proc: subprocess.Popen | None = None
        self._state_lock = threading.Lock()
        self._shutting_down = False

        # Ensure Windows default mic & speaker start on normal hardware devices (never CABLE)
        if is_windows_default_mic_virtual():
            restore_normal_mic()
        if is_windows_default_output_virtual():
            restore_windows_speaker_default()

        self._snapshot_normal_mic()
        self._select_default_devices()

        self.overlay = CallOverlayManager(
            on_switch_to_cable=lambda mode_override: self.activate_cable_mode(mode_override, for_call=True),
            on_switch_to_normal=lambda: self.deactivate_cable_mode(reason="manual"),
            on_dismiss=self._dismiss_call_prompt,
            on_open_studio=self.open_studio_window,
            on_quit=self.quit_application,
        )
        self.call_monitor = CallMonitor(
            on_call_started=self._on_call_started,
            on_call_ended=self._on_call_ended,
        )

    def _snapshot_normal_mic(self) -> None:
        mic_id, mic_name = get_windows_default_mic()
        if mic_name and "CABLE" not in mic_name.upper():
            self.saved_normal_mic_id = mic_id
            self.saved_normal_mic_name = mic_name
        self.default_mic_is_virtual = is_windows_default_mic_virtual()

    def _select_default_devices(self) -> None:
        inputs, outputs = list_audio_devices()
        if inputs:
            matched = next((d for d in inputs if self.input_name and d.name == self.input_name), None)
            if matched is None:
                matched = next((d for d in inputs if d.index == self.input_idx), None) or inputs[0]
            self.input_idx = matched.index
            self.input_name = matched.name
        vc = find_virtual_cable_output()
        if outputs:
            matched_out = next((d for d in outputs if self.output_name and d.name == self.output_name), None)
            if matched_out is None:
                matched_out = vc or next((d for d in outputs if d.index == self.output_idx), None) or outputs[0]
            self.output_idx = matched_out.index
            self.output_name = matched_out.name

            non_vc = [d for d in outputs if not d.is_virtual_cable]
            def_out_name = get_windows_default_output_name()
            matched_mon = next((d for d in outputs if self.monitor_name and d.name == self.monitor_name), None)
            if matched_mon is None:
                matched_mon = (
                    next((d for d in outputs if d.index == self.monitor_idx), None)
                    or next(
                        (
                            d
                            for d in non_vc
                            if def_out_name
                            and (d.name == def_out_name or def_out_name in d.name or d.name in def_out_name)
                        ),
                        None,
                    )
                    or (non_vc[0] if non_vc else outputs[0])
                )
            self.monitor_idx = matched_mon.index
            self.monitor_name = matched_mon.name

    def preload_rvc(self) -> None:
        required = (
            "fcpe.onnx",
            "rvc_v2/hubert_base.bin",
            "rvc_v2/tamil_female_v2.pth",
            "rvc_v2/ne_rvc_f01.pth",
            "rvc_v2/ne_rvc_f02.pth",
            "rvc_v2/ne_rvc_m01.pth",
        )
        if any(not (MODELS_DIR / f).exists() for f in required):
            self.rvc_status = "optional"
            return

        def _run() -> None:
            try:
                eng = RVCXpuEngine(MODELS_DIR)
                init_pid = self.mode if self.mode in RVC_MODES else "deep_bass"
                eng.set_preset(init_pid, apply_defaults=False)
                self.rvc = eng
                self.rvc_provider = eng.provider_name
                if self.mode in RVC_MODES:
                    self._apply_mode_sync(self.mode)
                # Warm remaining presets so ALL 4 AI cards switch in <5 ms once AI Ready
                for pid in RVC_MODES:
                    if pid != init_pid and not self._shutting_down:
                        try:
                            eng.ensure_loaded(pid)
                        except Exception:
                            pass
                self.rvc_status = "ready"
            except Exception as exc:
                self.rvc_error = str(exc)
                self.rvc_status = "error"
            # Warm MeanVC2 in background if saved cloned voices exist
            if len(self.clone_vc.profiles) > 0 and not self._shutting_down:
                try:
                    self.clone_vc.ensure_loaded()
                except Exception:
                    pass

        threading.Thread(target=_run, daemon=True).start()

    def get_mode_label(self, mode: str) -> str:
        if mode.startswith("clone:"):
            vid = mode.split(":", 1)[1]
            prof = self.clone_vc.profiles.get(vid)
            return f"{prof.name} (Clone)" if prof else "Cloned Voice"
        return MODE_LABELS.get(mode, mode)

    def _mode_needs_async_load(self, mode: str) -> bool:
        if mode.startswith("clone:"):
            vid = mode.split(":", 1)[1]
            return (not self.clone_vc.is_ready) or (vid not in self.clone_vc._prompt_cache)
        if mode in RVC_MODES:
            if self.rvc is None:
                return self.rvc_status == "loading"
            return mode not in self.rvc._synthesizers
        return False

    def _apply_mode_sync(self, mode: str) -> None:
        self.router.last_error = None
        if mode.startswith("clone:"):
            vid = mode.split(":", 1)[1]
            if self.mode != mode:
                self.clone_vc.update_config(pitch_shift=0.0, formant_shift=0.0)
            self.clone_vc.select_voice(vid)
            self.mode = mode
            self.pitch = self.clone_vc.pitch_shift
            self.formant = self.clone_vc.formant_shift
            self.gate_db = self.clone_vc.gate_db
            self.block_ms = self.clone_vc.block_ms
            self.router.set_gate_db(self.gate_db)
            self.router.set_processor(self.clone_vc.process, prebuffer_ms=480)
            return
        if mode not in MODE_LABELS:
            raise ValueError(f"Unknown mode: {mode}")
        if mode in RVC_MODES:
            if self.rvc is not None:
                self.rvc.set_preset(mode, apply_defaults=True)
                if self.block_ms in (120, 160, 200):
                    self.rvc.update_config(block_ms=self.block_ms)
                self.mode = mode
                self.pitch = self.rvc.pitch_shift
                self.formant = self.rvc.formant_shift
                self.gate_db = self.rvc.gate_db
                self.block_ms = self.rvc.block_ms
                self.router.set_gate_db(self.gate_db)
                self.router.set_processor(self.rvc.process, prebuffer_ms=300)
                return
            if self.rvc_status == "error":
                raise ValueError(self.rvc_error or "Neural RVC v2 engine failed to initialize.")
        # Broadcast, Clean Mic, or temporary DSP fallback while RVC warms up
        dsp_key = mode if mode in DSP_PRESETS else "broadcast"
        p = DSP_PRESETS[dsp_key]
        self.mode = mode
        self.pitch = p.pitch_semitones
        self.formant = p.formant_semitones
        self.gate_db = p.gate_threshold_db
        self.dsp.reset()
        self.dsp.set_preset(DSPPreset(**vars(p)))
        self.router.set_gate_db(self.gate_db)
        self.router.set_processor(self.dsp.process, prebuffer_ms=80)

    def apply_mode(self, mode: str, blocking: bool = True) -> bool:
        """Apply voice mode cleanly; returns True if still warming up asynchronously."""
        if not mode.startswith("clone:") and mode not in MODE_LABELS:
            raise ValueError(f"Unknown mode: {mode}")
        if mode.startswith("clone:") and mode.split(":", 1)[1] not in self.clone_vc.profiles:
            raise ValueError(f"Unknown cloned voice: {mode}")

        with self._switch_lock:
            self._switch_seq += 1
            seq = self._switch_seq

        if blocking or not self._mode_needs_async_load(mode):
            self.loading_mode = ""
            self.loading_label = ""
            self._apply_mode_sync(mode)
            return False

        self.loading_mode = mode
        self.loading_label = self.get_mode_label(mode)

        def _bg() -> None:
            try:
                # Wait briefly if initial RVC preload is in progress
                deadline = time.time() + 25.0
                while mode in RVC_MODES and self.rvc is None and self.rvc_status == "loading" and time.time() < deadline:
                    if seq != self._switch_seq or self._shutting_down:
                        return
                    time.sleep(0.08)
                if seq != self._switch_seq or self._shutting_down:
                    return
                self._apply_mode_sync(mode)
                if self.router.running and self.active_call_app:
                    self.overlay.show_active_pill(self.active_call_app, self.get_mode_label(self.mode))
            except Exception as exc:
                self.router.last_error = str(exc)
            finally:
                if seq == self._switch_seq:
                    self.loading_mode = ""
                    self.loading_label = ""

        threading.Thread(target=_bg, daemon=True).start()
        return True

    def update_params(
        self,
        pitch: float | None = None,
        formant: float | None = None,
        gate_db: float | None = None,
        block_ms: int | None = None,
        monitor_enabled: bool | None = None,
        denoise_enabled: bool | None = None,
        auto_switch_mic: bool | None = None,
        keep_in_background: bool | None = None,
    ) -> None:
        if pitch is not None:
            self.pitch = float(pitch)
        if formant is not None:
            self.formant = float(formant)
        if gate_db is not None:
            self.gate_db = float(gate_db)
            self.router.set_gate_db(self.gate_db)
        if block_ms is not None:
            self.block_ms = int(block_ms)
        if monitor_enabled is not None:
            self.monitor_enabled = bool(monitor_enabled)
            self.router.set_monitor_enabled(self.monitor_enabled)
        if denoise_enabled is not None:
            self.denoise_enabled = bool(denoise_enabled)
            self.router.set_denoise_enabled(self.denoise_enabled)
        if auto_switch_mic is not None:
            self.auto_switch_mic = bool(auto_switch_mic)
        if keep_in_background is not None:
            self.keep_in_background = bool(keep_in_background)

        if self.mode.startswith("clone:"):
            self.clone_vc.update_config(pitch_shift=self.pitch, formant_shift=self.formant, gate_db=self.gate_db)
        elif self.mode in RVC_MODES and self.rvc is not None:
            self.rvc.update_config(
                pitch_shift=self.pitch,
                formant_shift=self.formant,
                gate_db=self.gate_db,
                block_ms=self.block_ms,
            )
        else:
            dsp_key = self.mode if self.mode in DSP_PRESETS else "broadcast"
            base = DSP_PRESETS[dsp_key]
            custom = DSPPreset(**vars(base))
            custom.pitch_semitones = self.pitch
            custom.formant_semitones = self.formant
            custom.gate_threshold_db = self.gate_db
            self.dsp.set_preset(custom)

    def reset_defaults(self) -> None:
        """Restore optimal factory tuning for the active voice and automation flags."""
        self.block_ms = 200
        self.auto_switch_mic = True
        self.keep_in_background = True
        self.monitor_enabled = False
        self.router.set_monitor_enabled(False)
        self._auto_started_for_rec = False
        self._auto_started_for_mon = False
        self.denoise_enabled = True
        self.router.set_denoise_enabled(True)
        if self.mode.startswith("clone:"):
            self.clone_vc.update_config(pitch_shift=0.0, formant_shift=0.0)
        if self.rvc is not None:
            self.rvc.update_config(block_ms=200)
        self.apply_mode(self.mode, blocking=True)

    def reset_pitch(self) -> float:
        """Reset only Pitch Shift to the active voice's default."""
        if self.mode.startswith("clone:"):
            default_p = 0.0
        elif self.mode in RVC_MODES:
            default_p = RVC_V2_PRESETS[self.mode].pitch_shift
        else:
            dsp_key = self.mode if self.mode in DSP_PRESETS else "broadcast"
            default_p = DSP_PRESETS[dsp_key].pitch_semitones
        self.update_params(pitch=default_p)
        return self.pitch

    def reset_deepness(self) -> float:
        """Reset only Voice Deepness (formant_shift) to the active voice's default."""
        if self.mode.startswith("clone:"):
            default_d = 0.0
        elif self.mode in RVC_MODES:
            default_d = RVC_V2_PRESETS[self.mode].formant_shift
        else:
            dsp_key = self.mode if self.mode in DSP_PRESETS else "broadcast"
            default_d = DSP_PRESETS[dsp_key].formant_semitones
        self.update_params(formant=default_d)
        return self.formant

    # ---------------------------------------------- Call & Mic Auto-Switch --
    def activate_cable_mode(
        self, mode_override: str | None = None, for_call: bool = False, switch_system_mic: bool = True
    ) -> None:
        with self._state_lock:
            if mode_override and (mode_override in MODE_LABELS or mode_override.startswith("clone:")):
                self.apply_mode(mode_override)
            else:
                self.apply_mode(self.mode)

            self._snapshot_normal_mic()
            self._select_default_devices()
            if self.input_idx is None or self.output_idx is None:
                raise RuntimeError("No valid microphone or CABLE Input device found.")

            prebuf = (
                480 if self.mode.startswith("clone:")
                else (300 if (self.mode in RVC_MODES and self.rvc is not None) else 80)
            )
            self.router.start(
                input_device=self.input_idx,
                output_device=self.output_idx,
                monitor_device=self.monitor_idx,
                block_size=960,
                monitor_enabled=self.monitor_enabled,
                input_name=self.input_name,
                output_name=self.output_name,
                monitor_name=self.monitor_name,
                prebuffer_ms=prebuf,
            )
            if (self.auto_switch_mic and switch_system_mic) or for_call:
                set_cable_as_default_mic()
                self.default_mic_is_virtual = True
            self.call_prompt_pending = False
            self.switched_for_call = for_call or (self.active_call_app is not None)
            if self.active_call_app:
                self.overlay.show_active_pill(self.active_call_app, self.get_mode_label(self.mode))

    def deactivate_cable_mode(self, reason: str = "manual") -> str:
        with self._state_lock:
            was_switched = self.router.running or is_windows_default_mic_virtual()
            self.router.stop()
            self.call_prompt_pending = False
            self.switched_for_call = False
            _, restored_name = restore_normal_mic(self.saved_normal_mic_id)
            self.default_mic_is_virtual = is_windows_default_mic_virtual()
            if restored_name and "CABLE" not in restored_name.upper():
                self.saved_normal_mic_name = restored_name

            if reason == "hangup" and was_switched:
                self.overlay.show_restored_notice(self.saved_normal_mic_name or "Normal Microphone")
            else:
                self.overlay.hide_popup()
            return self.saved_normal_mic_name

    def _on_call_started(self, app_name: str) -> None:
        self.active_call_app = app_name
        if self.router.running:
            if self.auto_switch_mic and not is_windows_default_mic_virtual():
                self._snapshot_normal_mic()
                set_cable_as_default_mic()
                self.default_mic_is_virtual = True
            self.switched_for_call = True
            self.overlay.show_active_pill(app_name, self.get_mode_label(self.mode))
            return

        # Keep default on normal mic and ask user whether to switch this call to CABLE
        self._snapshot_normal_mic()
        if is_windows_default_mic_virtual():
            restore_normal_mic(self.saved_normal_mic_id)
            self.default_mic_is_virtual = False
        self.call_prompt_pending = True
        self.overlay.show_call_prompt(app_name, self.mode)

    def _on_call_ended(self, app_name: str) -> None:
        self.active_call_app = None
        if self.switched_for_call or is_windows_default_mic_virtual():
            self.deactivate_cable_mode(reason="hangup")
        else:
            self.call_prompt_pending = False
            self.overlay.hide_popup()

    def _dismiss_call_prompt(self) -> None:
        self.call_prompt_pending = False
        self.call_monitor.dismiss_current()

    def open_studio_window(self) -> None:
        if self._edge_proc is not None and self._edge_proc.poll() is None:
            try:
                user32 = ctypes.windll.user32
                @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
                def _bring(hwnd, _):
                    pid = ctypes.c_ulong()
                    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                    if user32.IsWindowVisible(hwnd):
                        buf = ctypes.create_unicode_buffer(256)
                        user32.GetWindowTextW(hwnd, buf, 256)
                        if "ddvoicechanger" in buf.value.lower():
                            user32.ShowWindow(hwnd, 9)
                            user32.SetForegroundWindow(hwnd)
                            return False
                    return True
                user32.EnumWindows(_bring, 0)
            except Exception:
                pass
            return
        url = f"http://127.0.0.1:{self.port}"
        edge_paths = [
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        ]
        for edge in edge_paths:
            if os.path.exists(edge):
                user_data = ROOT_DIR / ".edge_profile"
                proc = subprocess.Popen(
                    [
                        edge,
                        f"--app={url}",
                        "--window-size=1000,790",
                        f"--user-data-dir={user_data}",
                        "--no-first-run",
                    ]
                )
                self._edge_proc = proc

                def _watch() -> None:
                    proc.wait()
                    self._edge_proc = None
                    # Always ensure normal mic is restored when user closes the window
                    if self.router.running or is_windows_default_mic_virtual():
                        self.deactivate_cable_mode(reason="window_close")
                    if not self.keep_in_background and not self._shutting_down:
                        self.quit_application()

                threading.Thread(target=_watch, daemon=True).start()
                return
        webbrowser.open(url)

    def quit_application(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        try:
            self.clone_vc.cleanup_temp_voices()
            self.last_rec_wav_path.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            self.call_monitor.stop()
        except Exception:
            pass
        try:
            self.deactivate_cable_mode(reason="quit")
        except Exception:
            pass
        try:
            if self._edge_proc is not None and self._edge_proc.poll() is None:
                self._edge_proc.terminate()
        except Exception:
            pass
        try:
            self.overlay.stop()
        except Exception:
            pass
        os._exit(0)


STATE = EngineState()


def _cleanup_on_exit(*_args) -> None:
    try:
        STATE.router.stop()
        if is_windows_default_mic_virtual():
            restore_normal_mic(STATE.saved_normal_mic_id)
    except Exception:
        pass


atexit.register(_cleanup_on_exit)
for _sig in (signal.SIGINT, signal.SIGTERM):
    try:
        signal.signal(_sig, lambda *_: STATE.quit_application())
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE.preload_rvc()
    STATE.apply_mode(STATE.mode, blocking=False)
    STATE.overlay.start()
    STATE.call_monitor.start()
    yield
    _cleanup_on_exit()
    STATE.call_monitor.stop()
    STATE.overlay.stop()


app = FastAPI(title="ddvoicechanger", lifespan=lifespan)


class ModeReq(BaseModel):
    mode: str


class ParamsReq(BaseModel):
    pitch: float | None = None
    formant: float | None = None
    gate_db: float | None = None
    block_ms: int | None = None
    monitor_enabled: bool | None = None
    denoise_enabled: bool | None = None
    auto_switch_mic: bool | None = None
    keep_in_background: bool | None = None


class StartReq(BaseModel):
    input_idx: int | None = None
    output_idx: int | None = None
    monitor_idx: int | None = None
    input_name: str | None = None
    output_name: str | None = None
    monitor_name: str | None = None
    monitor_enabled: bool = False


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(WEB_INDEX.read_text(encoding="utf-8"))


@app.get("/api/state")
def get_state() -> dict:
    inputs, outputs = list_audio_devices()
    vc = find_virtual_cable_output()
    _, def_mic_name = get_windows_default_mic()
    return {
        "running": STATE.router.running,
        "mode": STATE.mode,
        "mode_label": STATE.get_mode_label(STATE.mode),
        "cloned_voices": _serialize_voices(),
        "pitch": STATE.pitch,
        "formant": STATE.formant,
        "gate_db": STATE.gate_db,
        "block_ms": STATE.block_ms,
        "monitor_enabled": STATE.monitor_enabled,
        "denoise_enabled": STATE.denoise_enabled,
        "auto_switch_mic": STATE.auto_switch_mic,
        "keep_in_background": STATE.keep_in_background,
        "rvc_status": STATE.rvc_status,
        "rvc_provider": STATE.rvc_provider,
        "rvc_error": STATE.rvc_error,
        "loading_mode": STATE.loading_mode,
        "loading_label": STATE.loading_label,
        "vbcable_installed": vc is not None,
        "default_output_name": get_windows_default_output_name(),
        "default_output_is_virtual": is_windows_default_output_virtual(),
        "default_mic_name": def_mic_name or STATE.saved_normal_mic_name,
        "default_mic_is_virtual": is_windows_default_mic_virtual(),
        "active_call_app": STATE.active_call_app,
        "call_prompt_pending": STATE.call_prompt_pending,
        "input_idx": STATE.input_idx,
        "output_idx": STATE.output_idx,
        "monitor_idx": STATE.monitor_idx,
        "input_name": STATE.input_name,
        "output_name": STATE.output_name,
        "monitor_name": STATE.monitor_name,
        "recording": STATE.router.running and STATE.router.recording,
        "recording_mode": STATE.router.recording_mode,
        "recording_label": STATE.router.recording_label,
        "recording_sec": round(STATE.router.recording_sec, 1),
        "last_recording": (
            {
                "mode": STATE.last_rec_mode,
                "label": STATE.last_rec_label,
                "duration_sec": STATE.last_rec_duration_sec,
                "filename": STATE.last_rec_filename,
                "audio_url": f"/api/recording/audio?t={int(time.time()*1000)}",
            }
            if STATE.last_rec_wav_path.exists() and STATE.last_rec_duration_sec > 0
            else None
        ),
        "inputs": [{"index": d.index, "name": d.name, "hostapi": d.hostapi} for d in inputs],
        "outputs": [
            {"index": d.index, "name": d.name, "hostapi": d.hostapi, "is_vc": d.is_virtual_cable}
            for d in outputs
        ],
    }


@app.post("/api/mode")
def set_mode(req: ModeReq) -> dict:
    try:
        loading = STATE.apply_mode(req.mode, blocking=False)
        if not loading and STATE.router.running and STATE.active_call_app:
            STATE.overlay.show_active_pill(STATE.active_call_app, STATE.get_mode_label(STATE.mode))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "ok": True,
        "loading": loading,
        "loading_mode": STATE.loading_mode,
        "loading_label": STATE.loading_label,
        "mode": STATE.mode,
        "mode_label": STATE.get_mode_label(STATE.mode),
        "pitch": STATE.pitch,
        "formant": STATE.formant,
        "gate_db": STATE.gate_db,
        "block_ms": STATE.block_ms,
    }


@app.post("/api/params")
def set_params(req: ParamsReq) -> dict:
    STATE.update_params(
        pitch=req.pitch,
        formant=req.formant,
        gate_db=req.gate_db,
        block_ms=req.block_ms,
        monitor_enabled=req.monitor_enabled,
        denoise_enabled=req.denoise_enabled,
        auto_switch_mic=req.auto_switch_mic,
        keep_in_background=req.keep_in_background,
    )
    return {"ok": True}


@app.post("/api/reset-defaults")
def reset_defaults_endpoint() -> dict:
    STATE.reset_defaults()
    return get_state()


@app.post("/api/reset-deepness")
def reset_deepness_endpoint() -> dict:
    d = STATE.reset_deepness()
    return {"ok": True, "mode": STATE.mode, "formant": d}


@app.post("/api/reset-pitch")
def reset_pitch_endpoint() -> dict:
    p = STATE.reset_pitch()
    return {"ok": True, "mode": STATE.mode, "pitch": p}


@app.post("/api/start")
def start_audio(req: StartReq) -> dict:
    if req.input_idx is not None:
        STATE.input_idx = req.input_idx
    if req.output_idx is not None:
        STATE.output_idx = req.output_idx
    if req.monitor_idx is not None:
        STATE.monitor_idx = req.monitor_idx
    if req.input_name:
        STATE.input_name = req.input_name
    if req.output_name:
        STATE.output_name = req.output_name
    if req.monitor_name:
        STATE.monitor_name = req.monitor_name
    STATE.monitor_enabled = req.monitor_enabled
    STATE._auto_started_for_mon = False
    STATE._auto_started_for_rec = False
    try:
        STATE.activate_cable_mode(for_call=STATE.active_call_app is not None)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "default_mic_is_virtual": is_windows_default_mic_virtual()}


@app.post("/api/stop")
def stop_audio() -> dict:
    STATE._auto_started_for_mon = False
    STATE._auto_started_for_rec = False
    restored = STATE.deactivate_cable_mode(reason="manual")
    return {"ok": True, "restored_mic": restored}


class MonitorToggleReq(BaseModel):
    enabled: bool


@app.post("/api/monitor/toggle")
def toggle_monitor(req: MonitorToggleReq) -> dict:
    want = bool(req.enabled)
    try:
        STATE.update_params(monitor_enabled=want)
        if want and not STATE.router.running:
            STATE._auto_started_for_mon = True
            STATE.activate_cable_mode(
                for_call=STATE.active_call_app is not None,
                switch_system_mic=STATE.active_call_app is not None,
            )
        elif not want and STATE._auto_started_for_mon and not STATE.router.recording and STATE.active_call_app is None:
            STATE._auto_started_for_mon = False
            STATE.deactivate_cable_mode(reason="mon_stop")
        return {"ok": True, "monitor_enabled": STATE.monitor_enabled, "running": STATE.router.running}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/call-switch-cable")
def call_switch_cable() -> dict:
    try:
        STATE.activate_cable_mode(for_call=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True}


@app.post("/api/call-keep-normal")
def call_keep_normal() -> dict:
    STATE.deactivate_cable_mode(reason="manual")
    STATE._dismiss_call_prompt()
    return {"ok": True}


@app.post("/api/fix-speakers")
def fix_speakers() -> dict:
    restored = restore_windows_speaker_default()
    if not STATE.router.running:
        refresh_portaudio()
    return {
        "ok": True,
        "restored_to": restored,
        "default_output_name": get_windows_default_output_name(),
        "default_output_is_virtual": is_windows_default_output_virtual(),
    }


@app.post("/api/fix-mic")
def fix_mic() -> dict:
    _, restored = restore_normal_mic(STATE.saved_normal_mic_id)
    return {
        "ok": True,
        "restored_to": restored,
        "default_mic_is_virtual": is_windows_default_mic_virtual(),
    }


@app.post("/api/install-vbcable")
def install_vbcable() -> dict:
    if not VBCABLE_EXE.exists():
        raise HTTPException(status_code=404, detail=f"VB-Cable installer not found at {VBCABLE_EXE}")
    subprocess.Popen(
        ["powershell", "-Command", f'Start-Process "{VBCABLE_EXE}" -Verb RunAs'],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return {"ok": True}


@app.post("/api/refresh-devices")
def refresh_devices() -> dict:
    if not STATE.router.running:
        refresh_portaudio()
    STATE._select_default_devices()
    return get_state()


@app.post("/api/open-window")
def open_window_endpoint() -> dict:
    STATE.open_studio_window()
    return {"ok": True}


@app.post("/api/quit")
def quit_app() -> dict:
    threading.Timer(0.15, STATE.quit_application).start()
    return {"ok": True}


# ---------------------------------------------- Added Voices & Hinglish TTS --
def _serialize_voices() -> list[dict]:
    items = []
    for p in sorted(STATE.clone_vc.profiles.values(), key=lambda v: v.created_at, reverse=True):
        items.append(
            {
                "voice_id": p.voice_id,
                "name": p.name,
                "permanent": p.permanent,
                "ref_text": p.ref_text,
                "duration_sec": round(p.duration_sec, 1),
            }
        )
    return items


@app.get("/api/cloner/voices")
def list_cloned_voices() -> dict:
    tts_dev = torch_dev_name()
    dev_name = f"Seed-VC XLS-R ({tts_dev}) · IndicF5 ({tts_dev})"
    return {
        "voices": _serialize_voices(),
        "active_mode": STATE.mode,
        "seed_loaded": STATE.clone_vc.is_loaded,
        "tts_loaded": STATE.hinglish_tts.is_ready,
        "device": dev_name,
        "has_last_tts": STATE.last_tts_wav_path.exists(),
    }


def torch_dev_name() -> str:
    try:
        import torch
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.xpu.get_device_name(0)
    except Exception:
        pass
    return "Arc"


@app.post("/api/cloner/analyze")
async def analyze_call_recording(
    audio: UploadFile = File(...),
    force_split: bool = Form(False),
) -> dict:
    """Detect whether uploaded audio contains 1 speaker or 2 speakers (Voice A vs Voice B)."""
    suffix = Path(audio.filename or "recording.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(await audio.read())
    try:
        res = STATE.diarizer.analyze_recording(tmp_path, force_split=force_split)
        return {
            "ok": True,
            "analysis_id": res.analysis_id,
            "total_duration_sec": res.total_duration_sec,
            "two_speakers": res.two_speakers,
            "separation_score": res.separation_score,
            "reason": res.reason,
            "candidates": [
                {
                    "key": c.key,
                    "label": c.label,
                    "hint": c.hint,
                    "f0_hz": c.f0_hz,
                    "duration_sec": c.duration_sec,
                    "preview_url": f"/api/cloner/analysis-preview/{res.analysis_id}/{c.key}?t={int(time.time()*1000)}",
                }
                for c in res.candidates
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/cloner/analysis-preview/{analysis_id}/{speaker_key}")
def get_analysis_preview(analysis_id: str, speaker_key: str) -> FileResponse:
    try:
        wav_path = STATE.diarizer.get_candidate_path(analysis_id, speaker_key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return FileResponse(wav_path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.post("/api/cloner/add")
async def add_cloned_voice(
    audio: UploadFile | None = File(None),
    name: str = Form("Custom Hindi Voice"),
    permanent: bool = Form(False),
    ref_text: str = Form(""),
    steps: int = Form(3),
    analysis_id: str = Form(""),
    speaker_key: str = Form("full"),
) -> dict:
    tmp_path: Path | None = None
    try:
        STATE.clone_vc.update_config(diffusion_steps=steps)
        if analysis_id.strip():
            sample_src = STATE.diarizer.get_candidate_path(analysis_id.strip(), speaker_key.strip() or "full")
        elif audio is not None:
            suffix = Path(audio.filename or "sample.wav").suffix or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(await audio.read())
            sample_src = tmp_path
        else:
            raise ValueError("Upload an audio sample or select an analyzed voice (Voice A / Voice B).")

        prof = STATE.clone_vc.add_voice(
            name=name,
            sample_path=sample_src,
            permanent=permanent,
            ref_text=ref_text,
            transcribe_fn=STATE.hinglish_tts.transcribe_hindi,
        )
        STATE.apply_mode(f"clone:{prof.voice_id}", blocking=True)
        return {"ok": True, "voice": prof.voice_id, "voices": _serialize_voices(), "mode": STATE.mode}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


class VoiceIdReq(BaseModel):
    voice_id: str


class ClonerQualityReq(BaseModel):
    steps: int = 3


@app.post("/api/cloner/quality")
def set_cloner_quality(req: ClonerQualityReq) -> dict:
    STATE.clone_vc.update_config(diffusion_steps=req.steps)
    return {"ok": True, "steps": STATE.clone_vc.diffusion_steps}


@app.post("/api/cloner/make-permanent")
def promote_voice_permanent(req: VoiceIdReq) -> dict:
    try:
        prof = STATE.clone_vc.make_permanent(req.voice_id)
        if STATE.mode == f"clone:{req.voice_id}":
            STATE.mode = f"clone:{prof.voice_id}"
        return {"ok": True, "voice_id": prof.voice_id, "voices": _serialize_voices(), "mode": STATE.mode}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/cloner/delete")
def delete_cloned_voice(req: VoiceIdReq) -> dict:
    was_active = STATE.mode == f"clone:{req.voice_id}"
    STATE.clone_vc.remove_voice(req.voice_id)
    if was_active:
        STATE.apply_mode("deep_bass")
    return {"ok": True, "voices": _serialize_voices(), "mode": STATE.mode}


@app.get("/api/cloner/sample/{voice_id}")
def get_cloned_sample(voice_id: str) -> FileResponse:
    prof = STATE.clone_vc.profiles.get(voice_id)
    if not prof or not prof.ref_wav_path.exists():
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(prof.ref_wav_path, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.post("/api/cloner/record-mic")
def record_mic_sample(
    name: str = Form("My Recorded Voice"),
    permanent: bool = Form(False),
    seconds: int = Form(5),
) -> dict:
    if STATE.router.running:
        raise HTTPException(status_code=409, detail="Stop Voice Changer first before recording a new mic sample.")
    if STATE.input_idx is None:
        raise HTTPException(status_code=400, detail="No physical microphone selected.")
    dur = max(3, min(10, int(seconds)))
    refresh_portaudio()
    dev = STATE.input_idx
    info = sd.query_devices(dev)
    sr = int(round(float(info.get("default_samplerate") or 48000)))
    ch = min(2, max(1, int(info["max_input_channels"])))
    rec = sd.rec(int(dur * sr), samplerate=sr, channels=ch, dtype="float32", device=dev)
    sd.wait()
    mono = rec.mean(axis=1) if ch > 1 else rec[:, 0]
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp_path = Path(tmp.name)
    try:
        sf.write(str(tmp_path), mono, sr, subtype="PCM_16")
        prof = STATE.clone_vc.add_voice(
            name=name,
            sample_path=tmp_path,
            permanent=permanent,
            ref_text="",
            transcribe_fn=STATE.hinglish_tts.transcribe_hindi,
        )
        STATE.apply_mode(f"clone:{prof.voice_id}", blocking=True)
        return {"ok": True, "voice": prof.voice_id, "voices": _serialize_voices(), "mode": STATE.mode}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        tmp_path.unlink(missing_ok=True)


class HinglishTtsReq(BaseModel):
    voice_id: str
    text: str
    ref_text: str = ""
    speed: float = 1.0
    nfe_step: int = 24
    play_in_call: bool = False


@app.post("/api/cloner/tts")
def generate_hinglish_tts(req: HinglishTtsReq) -> dict:
    prof = STATE.clone_vc.profiles.get(req.voice_id)
    if prof is None:
        raise HTTPException(status_code=404, detail="Select or add a cloned voice first.")
    try:
        ref_txt = req.ref_text.strip() or prof.ref_text
        wav24, sr24, norm_gen, norm_ref, elapsed = STATE.hinglish_tts.synthesize(
            text=req.text,
            ref_audio_path=prof.ref_wav_path,
            ref_text=ref_txt,
            speed=req.speed,
            nfe_step=req.nfe_step,
        )
        # Cache detected reference transcript back to meta.json for instant future generations
        if not prof.ref_text and norm_ref:
            prof.ref_text = norm_ref
            meta_file = prof.ref_wav_path.parent / "meta.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                meta["ref_text"] = norm_ref
                meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        STATE.last_tts_wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(STATE.last_tts_wav_path), wav24, sr24, subtype="PCM_16")

        if req.play_in_call and STATE.router.running:
            wav48 = sig.resample_poly(wav24, 2, 1).astype(np.float32)
            STATE.router.inject_clip(wav48)

        return {
            "ok": True,
            "duration_sec": round(len(wav24) / sr24, 2),
            "elapsed_sec": round(elapsed, 2),
            "normalized_text": norm_gen,
            "ref_text_used": norm_ref,
            "audio_url": f"/api/cloner/tts-audio?t={int(time.time()*1000)}",
            "injected_to_call": bool(req.play_in_call and STATE.router.running),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/cloner/tts-audio")
def download_hinglish_tts() -> FileResponse:
    if not STATE.last_tts_wav_path.exists():
        raise HTTPException(status_code=404, detail="No Hinglish voice message generated yet.")
    return FileResponse(
        STATE.last_tts_wav_path,
        media_type="audio/wav",
        filename="hinglish_voice_message.wav",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/cloner/play-call")
def play_last_tts_to_call() -> dict:
    if not STATE.last_tts_wav_path.exists():
        raise HTTPException(status_code=404, detail="Generate a Hinglish voice message first.")
    wav, sr = sf.read(str(STATE.last_tts_wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if STATE.router.running:
        g = int(np.gcd(48000, sr))
        wav48 = sig.resample_poly(wav, 48000 // g, sr // g).astype(np.float32)
        STATE.router.inject_clip(wav48)
        return {"ok": True, "mode": "call_injected", "duration_sec": round(len(wav) / sr, 2)}
    sd.play(wav, sr, device=STATE.monitor_idx)
    return {"ok": True, "mode": "speaker_preview", "duration_sec": round(len(wav) / sr, 2)}


# ------------------------------------ Live Voice Translation Recorder --
class RecordStartReq(BaseModel):
    mode: str | None = None
    hear_myself: bool | None = None


class SaveFolderReq(BaseModel):
    folder: str
    filename: str | None = None


def _suggest_rec_filename(mode: str, label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (label or mode).lower()).strip("_")[:28] or "voice"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"ddvc_{slug}_{stamp}.wav"


@app.post("/api/recording/start")
def start_voice_recording(req: RecordStartReq) -> dict:
    target_mode = (req.mode or STATE.mode).strip()
    try:
        if req.hear_myself is not None:
            STATE.update_params(monitor_enabled=bool(req.hear_myself))
        if STATE.router.recording:
            STATE.router.stop_recording()
        if not STATE.router.running:
            STATE._auto_started_for_rec = True
            STATE.activate_cable_mode(
                mode_override=target_mode,
                for_call=STATE.active_call_app is not None,
                switch_system_mic=STATE.active_call_app is not None,
            )
        else:
            STATE._auto_started_for_rec = False
            if target_mode != STATE.mode:
                STATE.apply_mode(target_mode, blocking=True)
        STATE.last_rec_wav_path.unlink(missing_ok=True)
        STATE.last_rec_duration_sec = 0.0
        label = STATE.get_mode_label(STATE.mode)
        STATE.router.start_recording(STATE.mode, label)
        return {
            "ok": True,
            "recording": True,
            "mode": STATE.mode,
            "label": label,
            "pitch": STATE.pitch,
            "formant": STATE.formant,
            "gate_db": STATE.gate_db,
            "monitor_enabled": STATE.monitor_enabled,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/recording/stop")
def stop_voice_recording() -> dict:
    wav, rec_mode, rec_label, dur = STATE.router.stop_recording()
    if STATE._auto_started_for_rec and not STATE._auto_started_for_mon and STATE.active_call_app is None:
        STATE._auto_started_for_rec = False
        try:
            STATE.deactivate_cable_mode(reason="rec_stop")
        except Exception:
            pass
    else:
        STATE._auto_started_for_rec = False
    if dur < 0.08 or len(wav) == 0:
        STATE.last_rec_wav_path.unlink(missing_ok=True)
        STATE.last_rec_duration_sec = 0.0
        raise HTTPException(
            status_code=400,
            detail="No transformed voice captured yet. Speak clearly for a moment while recording.",
        )

    STATE.last_rec_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(STATE.last_rec_wav_path), wav, 48000, subtype="PCM_16")
    STATE.last_rec_mode = rec_mode or STATE.mode
    STATE.last_rec_label = rec_label or STATE.get_mode_label(STATE.mode)
    STATE.last_rec_duration_sec = round(dur, 2)
    STATE.last_rec_filename = _suggest_rec_filename(STATE.last_rec_mode, STATE.last_rec_label)
    return {
        "ok": True,
        "running": STATE.router.running,
        "recording": False,
        "mode": STATE.last_rec_mode,
        "label": STATE.last_rec_label,
        "duration_sec": STATE.last_rec_duration_sec,
        "filename": STATE.last_rec_filename,
        "audio_url": f"/api/recording/audio?t={int(time.time()*1000)}",
    }


@app.get("/api/recording/audio")
def get_recorded_audio() -> FileResponse:
    if not STATE.last_rec_wav_path.exists():
        raise HTTPException(status_code=404, detail="No recorded voice translation ready yet.")
    fname = STATE.last_rec_filename or "ddvoicechanger_recording.wav"
    return FileResponse(
        STATE.last_rec_wav_path,
        media_type="audio/wav",
        filename=fname,
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/recording/save-dialog")
def save_recording_via_dialog() -> dict:
    if not STATE.last_rec_wav_path.exists():
        raise HTTPException(status_code=404, detail="Record a transformed voice clip first.")
    init_dir = STATE.last_save_dir if os.path.isdir(STATE.last_save_dir) else str(Path.home())
    init_name = STATE.last_rec_filename or _suggest_rec_filename(STATE.last_rec_mode, STATE.last_rec_label)
    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms\n"
        "[System.Windows.Forms.Application]::EnableVisualStyles()\n"
        "$owner = New-Object System.Windows.Forms.Form\n"
        "$owner.TopMost = $true\n"
        "$dlg = New-Object System.Windows.Forms.SaveFileDialog\n"
        "$dlg.Title = 'Save Translated Voice Recording'\n"
        "$dlg.Filter = 'WAV Audio (*.wav)|*.wav'\n"
        "$dlg.DefaultExt = 'wav'\n"
        "$dlg.AddExtension = $true\n"
        "$dlg.InitialDirectory = $env:DDVC_INIT_DIR\n"
        "$dlg.FileName = $env:DDVC_INIT_FILE\n"
        "if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {\n"
        "    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n"
        "    Write-Output $dlg.FileName\n"
        "}\n"
        "$owner.Dispose()\n"
    )
    env = os.environ.copy()
    env["DDVC_INIT_DIR"] = init_dir
    env["DDVC_INIT_FILE"] = init_name
    res = subprocess.run(
        ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=180,
    )
    chosen = res.stdout.strip()
    if not chosen:
        return {"ok": True, "cancelled": True}
    dest = Path(chosen)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(STATE.last_rec_wav_path, dest)
    STATE.last_save_dir = str(dest.parent)
    return {"ok": True, "cancelled": False, "saved_path": str(dest), "folder": str(dest.parent)}


@app.post("/api/recording/save-to-folder")
def save_recording_to_folder(req: SaveFolderReq) -> dict:
    if not STATE.last_rec_wav_path.exists():
        raise HTTPException(status_code=404, detail="Record a transformed voice clip first.")
    folder = Path(req.folder).expanduser()
    if not str(folder).strip():
        raise HTTPException(status_code=400, detail="Folder path cannot be empty.")
    folder.mkdir(parents=True, exist_ok=True)
    raw_name = (req.filename or STATE.last_rec_filename or _suggest_rec_filename(STATE.last_rec_mode, STATE.last_rec_label)).strip()
    if not raw_name.lower().endswith(".wav"):
        raw_name += ".wav"
    dest = folder / Path(raw_name).name
    shutil.copy2(STATE.last_rec_wav_path, dest)
    STATE.last_save_dir = str(folder)
    return {"ok": True, "saved_path": str(dest), "folder": str(folder)}


@app.post("/api/recording/discard")
def discard_recording() -> dict:
    STATE.last_rec_wav_path.unlink(missing_ok=True)
    STATE.last_rec_duration_sec = 0.0
    STATE.last_rec_mode = ""
    STATE.last_rec_label = ""
    return {"ok": True}


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            r = STATE.router
            if STATE.mode.startswith("clone:"):
                proc_ms = STATE.clone_vc.last_infer_ms
                blk_ms = STATE.clone_vc.block_ms
            elif STATE.mode in RVC_MODES and STATE.rvc is not None and STATE.rvc.is_ready:
                proc_ms = STATE.rvc.last_infer_ms
                blk_ms = STATE.block_ms
            else:
                proc_ms = r.avg_proc_ms
                blk_ms = 10
            await ws.send_json(
                {
                    "running": r.running,
                    "mode": STATE.mode,
                    "mode_label": STATE.get_mode_label(STATE.mode),
                    "loading_mode": STATE.loading_mode,
                    "loading_label": STATE.loading_label,
                    "pitch": STATE.pitch,
                    "formant": STATE.formant,
                    "gate_db": STATE.gate_db,
                    "in_db": round(r.input_level_db, 1),
                    "out_db": round(r.output_level_db, 1),
                    "spectrum": r.spectrum if r.running else [0.0] * 24,
                    "proc_ms": round(proc_ms, 2),
                    "block_ms": blk_ms,
                    "rvc_status": STATE.rvc_status,
                    "rvc_provider": STATE.rvc_provider,
                    "active_call_app": STATE.active_call_app,
                    "call_prompt_pending": STATE.call_prompt_pending,
                    "default_mic_is_virtual": STATE.default_mic_is_virtual,
                    "monitor_enabled": STATE.monitor_enabled,
                    "recording": r.running and r.recording,
                    "recording_mode": r.recording_mode if r.recording else "",
                    "recording_sec": round(r.recording_sec, 1) if r.recording else 0.0,
                    "error": r.last_error,
                }
            )
            await asyncio.sleep(0.04)
    except WebSocketDisconnect:
        pass


def _find_free_port(start: int = 8765) -> int:
    for port in range(start, start + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return 8765


def _wait_and_open_window(port: int) -> None:
    for _ in range(100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                STATE.open_studio_window()
                return
        time.sleep(0.1)


_SINGLE_INSTANCE_MUTEX = None


def _focus_existing_instance(timeout_sec: float = 10.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        for port in range(8765, 8775):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=0.4) as r:
                    if r.status == 200:
                        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/open-window", data=b"{}", method="POST")
                        urllib.request.urlopen(req, timeout=1.0)
                        return True
            except Exception:
                pass
        time.sleep(0.25)
    return False


def main() -> None:
    global _SINGLE_INSTANCE_MUTEX
    kernel32 = ctypes.windll.kernel32
    _SINGLE_INSTANCE_MUTEX = kernel32.CreateMutexW(None, False, "Local\\ddvoicechanger_SingleInstance")
    already_exists = kernel32.GetLastError() == 183  # ERROR_ALREADY_EXISTS
    if already_exists:
        _focus_existing_instance(10.0)
        return

    # Fallback check if another process started without this mutex
    if _focus_existing_instance(0.5):
        return

    STATE.port = _find_free_port(8765)
    threading.Thread(target=_wait_and_open_window, args=(STATE.port,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=STATE.port, log_config=None, log_level="warning")


if __name__ == "__main__":
    main()
