"""FastAPI backend, background call-detection, auto-mic switcher, and Edge UI launcher."""

from __future__ import annotations

import asyncio
import atexit
from contextlib import asynccontextmanager
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

# pythonw.exe sets stdout/stderr to None, which crashes uvicorn's DefaultFormatter.isatty()
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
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
from src.call_monitor import CallMonitor
from src.call_popup import CallOverlayManager
from src.dsp_engine import DSP_PRESETS, DSPEngine, DSPPreset
from src.rvc_engine import RVCOnnxEngine
from src.world_engine import WorldFemaleEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"
VBCABLE_EXE = ROOT_DIR / "drivers" / "vbcable" / "VBCABLE_Setup_x64.exe"

MODE_LABELS = {
    "indian_female": "Indian Female (Crystal HD)",
    "deep_bass": "Deep Bass Male",
    "broadcast": "Broadcast Studio",
    "indian_female_ai": "Indian Female AI (RVC)",
    "genz_cutie": "GenZ Cutie (Indian AI)",
    "bypass": "Clean Mic",
}


class EngineState:
    def __init__(self) -> None:
        self.router = AudioRouter()
        self.dsp = DSPEngine(sample_rate=48000)
        self.world_female = WorldFemaleEngine()
        self.rvc: RVCOnnxEngine | None = None
        self.rvc_status = "loading"
        self.rvc_provider = ""
        self.rvc_error: str | None = None

        self.mode = "deep_bass"
        self.pitch = DSP_PRESETS["deep_bass"].pitch_semitones
        self.formant = DSP_PRESETS["deep_bass"].formant_semitones
        self.gate_db = DSP_PRESETS["deep_bass"].gate_threshold_db
        self.block_ms = 200
        self.monitor_enabled = False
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
            matched_mon = next((d for d in outputs if self.monitor_name and d.name == self.monitor_name), None)
            if matched_mon is None:
                matched_mon = next((d for d in outputs if d.index == self.monitor_idx), None) or (non_vc[0] if non_vc else outputs[0])
            self.monitor_idx = matched_mon.index
            self.monitor_name = matched_mon.name

    def preload_rvc(self) -> None:
        required = ("contentvec.onnx", "fcpe.onnx", "indian_female.onnx")
        if any(not (MODELS_DIR / f).exists() for f in required):
            self.rvc_status = "optional"
            return

        def _run() -> None:
            try:
                eng = RVCOnnxEngine(MODELS_DIR, "indian_female")
                self.rvc = eng
                self.rvc_provider = "Intel Arc DirectML" if "Dml" in eng.active_provider else eng.active_provider
                self.rvc_status = "ready"
                if self.mode in ("indian_female_ai", "genz_cutie"):
                    self.apply_mode(self.mode)
            except Exception as exc:
                self.rvc_error = str(exc)
                self.rvc_status = "error"

        threading.Thread(target=_run, daemon=True).start()

    def apply_mode(self, mode: str) -> None:
        if mode not in MODE_LABELS:
            raise ValueError(f"Unknown mode: {mode}")
        if mode == "indian_female_ai" and self.rvc is None:
            if self.rvc_status == "optional":
                raise ValueError("Indian Female AI (RVC) models are not installed on this device.")
            raise ValueError(self.rvc_error or "Indian Female AI (RVC) model is not ready yet.")
        self.mode = mode
        if mode == "indian_female":
            self.world_female.update_config(pitch_shift=6.2, formant_shift=2.0, gate_db=-62.0)
            self.pitch = self.world_female.cfg.pitch_shift
            self.formant = self.world_female.cfg.formant_shift
            self.gate_db = self.world_female.cfg.gate_db
            self.world_female.reset()
            self.router.set_processor(self.world_female.process)
        elif mode in ("indian_female_ai", "genz_cutie"):
            if self.rvc is not None:
                profile = "genz_cutie" if mode == "genz_cutie" else "indian_female"
                self.rvc.set_profile(profile)
                self.pitch = self.rvc.cfg.pitch_shift
                self.gate_db = self.rvc.cfg.gate_db
                self.block_ms = self.rvc.cfg.block_ms
                self.rvc.reset()
                self.router.set_processor(self.rvc.process)
            else:
                # Friend-PC optional fallback for GenZ Cutie without RVC weights
                self.world_female.update_config(pitch_shift=8.2, formant_shift=3.2, gate_db=-62.0)
                self.pitch = self.world_female.cfg.pitch_shift
                self.formant = self.world_female.cfg.formant_shift
                self.gate_db = self.world_female.cfg.gate_db
                self.world_female.reset()
                self.router.set_processor(self.world_female.process)
        else:
            p = DSP_PRESETS[mode]
            self.pitch = p.pitch_semitones
            self.formant = p.formant_semitones
            self.gate_db = p.gate_threshold_db
            self.dsp.reset()
            self.dsp.set_preset(DSPPreset(**vars(p)))
            self.router.set_processor(self.dsp.process)

    def update_params(
        self,
        pitch: float | None = None,
        formant: float | None = None,
        gate_db: float | None = None,
        block_ms: int | None = None,
        monitor_enabled: bool | None = None,
        auto_switch_mic: bool | None = None,
        keep_in_background: bool | None = None,
    ) -> None:
        if pitch is not None:
            self.pitch = float(pitch)
        if formant is not None:
            self.formant = float(formant)
        if gate_db is not None:
            self.gate_db = float(gate_db)
        if block_ms is not None:
            self.block_ms = int(block_ms)
        if monitor_enabled is not None:
            self.monitor_enabled = bool(monitor_enabled)
            self.router.monitor_enabled = self.monitor_enabled
        if auto_switch_mic is not None:
            self.auto_switch_mic = bool(auto_switch_mic)
        if keep_in_background is not None:
            self.keep_in_background = bool(keep_in_background)

        if self.mode == "indian_female":
            self.world_female.update_config(pitch_shift=self.pitch, formant_shift=self.formant, gate_db=self.gate_db)
        elif self.mode in ("indian_female_ai", "genz_cutie") and self.rvc is not None:
            self.rvc.update_config(pitch_shift=self.pitch, block_ms=self.block_ms, gate_db=self.gate_db)
        elif self.mode == "genz_cutie":
            self.world_female.update_config(pitch_shift=self.pitch, formant_shift=self.formant, gate_db=self.gate_db)
        else:
            base = DSP_PRESETS[self.mode]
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
        self.router.monitor_enabled = False
        self.world_female.update_config(pitch_shift=6.2, formant_shift=2.0, gate_db=-62.0)
        if self.rvc is not None:
            self.rvc.update_config(block_ms=200)
        self.apply_mode(self.mode)

    # ---------------------------------------------- Call & Mic Auto-Switch --
    def activate_cable_mode(self, mode_override: str | None = None, for_call: bool = False) -> None:
        with self._state_lock:
            if mode_override and mode_override in MODE_LABELS:
                self.apply_mode(mode_override)
            else:
                self.apply_mode(self.mode)

            self._snapshot_normal_mic()
            self._select_default_devices()
            if self.input_idx is None or self.output_idx is None:
                raise RuntimeError("No valid microphone or CABLE Input device found.")

            prebuf = 200 if (self.mode in ("indian_female_ai", "genz_cutie") and self.rvc is not None) else (100 if self.mode in ("indian_female", "genz_cutie") else 60)
            self.router.start(
                input_device=self.input_idx,
                output_device=self.output_idx,
                monitor_device=self.monitor_idx,
                block_size=480,
                monitor_enabled=self.monitor_enabled,
                input_name=self.input_name,
                output_name=self.output_name,
                monitor_name=self.monitor_name,
                prebuffer_ms=prebuf,
            )
            if self.auto_switch_mic or for_call:
                set_cable_as_default_mic()
                self.default_mic_is_virtual = True
            self.call_prompt_pending = False
            self.switched_for_call = for_call or (self.active_call_app is not None)
            if self.active_call_app:
                self.overlay.show_active_pill(self.active_call_app, MODE_LABELS.get(self.mode, self.mode))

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
            self.overlay.show_active_pill(app_name, MODE_LABELS.get(self.mode, self.mode))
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
    STATE.apply_mode(STATE.mode)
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
        "pitch": STATE.pitch,
        "formant": STATE.formant,
        "gate_db": STATE.gate_db,
        "block_ms": STATE.block_ms,
        "monitor_enabled": STATE.monitor_enabled,
        "auto_switch_mic": STATE.auto_switch_mic,
        "keep_in_background": STATE.keep_in_background,
        "rvc_status": STATE.rvc_status,
        "rvc_provider": STATE.rvc_provider,
        "rvc_error": STATE.rvc_error,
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
        "inputs": [{"index": d.index, "name": d.name, "hostapi": d.hostapi} for d in inputs],
        "outputs": [
            {"index": d.index, "name": d.name, "hostapi": d.hostapi, "is_vc": d.is_virtual_cable}
            for d in outputs
        ],
    }


@app.post("/api/mode")
def set_mode(req: ModeReq) -> dict:
    if req.mode in ("indian_female_ai", "genz_cutie") and STATE.rvc is None and STATE.rvc_status == "loading":
        raise HTTPException(status_code=409, detail="AI voice model is still warming up on DirectML...")
    try:
        STATE.apply_mode(req.mode)
        if STATE.router.running and STATE.active_call_app:
            STATE.overlay.show_active_pill(STATE.active_call_app, MODE_LABELS.get(STATE.mode, STATE.mode))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "mode": STATE.mode, "pitch": STATE.pitch, "formant": STATE.formant, "gate_db": STATE.gate_db}


@app.post("/api/params")
def set_params(req: ParamsReq) -> dict:
    STATE.update_params(
        pitch=req.pitch,
        formant=req.formant,
        gate_db=req.gate_db,
        block_ms=req.block_ms,
        monitor_enabled=req.monitor_enabled,
        auto_switch_mic=req.auto_switch_mic,
        keep_in_background=req.keep_in_background,
    )
    return {"ok": True}


@app.post("/api/reset-defaults")
def reset_defaults_endpoint() -> dict:
    STATE.reset_defaults()
    return get_state()


@app.post("/api/start")
def start_audio(req: StartReq) -> dict:
    if STATE.mode in ("indian_female_ai", "genz_cutie") and STATE.rvc is None and STATE.rvc_status == "loading":
        raise HTTPException(status_code=409, detail="AI voice model still warming up. Wait 2 seconds and try again.")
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
    try:
        STATE.activate_cable_mode(for_call=STATE.active_call_app is not None)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "default_mic_is_virtual": is_windows_default_mic_virtual()}


@app.post("/api/stop")
def stop_audio() -> dict:
    restored = STATE.deactivate_cable_mode(reason="manual")
    return {"ok": True, "restored_mic": restored}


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


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            r = STATE.router
            if STATE.mode == "indian_female" or (STATE.mode == "genz_cutie" and STATE.rvc is None):
                proc_ms = STATE.world_female.last_infer_ms
                blk_ms = STATE.world_female.cfg.block_ms
            elif STATE.mode in ("indian_female_ai", "genz_cutie") and STATE.rvc is not None:
                proc_ms = STATE.rvc.last_infer_ms
                blk_ms = STATE.block_ms
            else:
                proc_ms = r.avg_proc_ms
                blk_ms = 10
            await ws.send_json(
                {
                    "running": r.running,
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


def main() -> None:
    # If already running in tray on default port, bring up existing window and exit
    try:
        with urllib.request.urlopen("http://127.0.0.1:8765/api/state", timeout=0.6) as r:
            if r.status == 200:
                req = urllib.request.Request("http://127.0.0.1:8765/api/open-window", data=b"{}", method="POST")
                urllib.request.urlopen(req, timeout=1.0)
                return
    except Exception:
        pass

    STATE.port = _find_free_port(8765)
    threading.Thread(target=_wait_and_open_window, args=(STATE.port,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=STATE.port, log_config=None, log_level="warning")


if __name__ == "__main__":
    main()
