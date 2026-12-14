"""FastAPI backend + standalone Edge app launcher for ddvoicechanger (VoxForge)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
import webbrowser

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

from src.audio_router import (
    AudioRouter,
    find_virtual_cable_output,
    get_windows_default_output_name,
    is_windows_default_output_virtual,
    list_audio_devices,
    refresh_portaudio,
    restore_windows_speaker_default,
)
from src.dsp_engine import DSP_PRESETS, DSPEngine, DSPPreset
from src.rvc_engine import RVCOnnxEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"
VBCABLE_EXE = ROOT_DIR / "drivers" / "vbcable" / "VBCABLE_Setup_x64.exe"


class EngineState:
    def __init__(self) -> None:
        self.router = AudioRouter()
        self.dsp = DSPEngine(sample_rate=48000)
        self.rvc: RVCOnnxEngine | None = None
        self.rvc_status = "loading"
        self.rvc_provider = ""
        self.rvc_error: str | None = None

        self.mode = "deep_bass"
        self.pitch = DSP_PRESETS["deep_bass"].pitch_semitones
        self.formant = DSP_PRESETS["deep_bass"].formant_semitones
        self.gate_db = DSP_PRESETS["deep_bass"].gate_threshold_db
        self.block_ms = 160
        self.monitor_enabled = False
        self.input_idx: int | None = None
        self.output_idx: int | None = None
        self.monitor_idx: int | None = None

        self._select_default_devices()

    def _select_default_devices(self) -> None:
        inputs, outputs = list_audio_devices()
        if inputs and (self.input_idx is None or all(d.index != self.input_idx for d in inputs)):
            self.input_idx = inputs[0].index
        vc = find_virtual_cable_output()
        if outputs:
            if self.output_idx is None or all(d.index != self.output_idx for d in outputs):
                self.output_idx = vc.index if vc else outputs[0].index
            non_vc = [d for d in outputs if not d.is_virtual_cable]
            if self.monitor_idx is None or all(d.index != self.monitor_idx for d in outputs):
                self.monitor_idx = non_vc[0].index if non_vc else outputs[0].index

    def preload_rvc(self) -> None:
        def _run() -> None:
            try:
                eng = RVCOnnxEngine(MODELS_DIR, "indian_female")
                self.rvc = eng
                self.rvc_provider = "Intel Arc DirectML" if "Dml" in eng.active_provider else eng.active_provider
                self.rvc_status = "ready"
                if self.mode == "indian_female":
                    self.apply_mode("indian_female")
            except Exception as exc:
                self.rvc_error = str(exc)
                self.rvc_status = "error"

        threading.Thread(target=_run, daemon=True).start()

    def apply_mode(self, mode: str) -> None:
        if mode not in ("indian_female", "deep_bass", "broadcast", "bypass"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        if mode == "indian_female":
            if self.rvc is not None:
                self.pitch = self.rvc.cfg.pitch_shift
                self.gate_db = self.rvc.cfg.gate_db
                self.block_ms = self.rvc.cfg.block_ms
                self.rvc.reset()
                self.router.set_processor(self.rvc.process)
            else:
                self.pitch = 10.0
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

        if self.mode == "indian_female":
            if self.rvc is not None:
                self.rvc.update_config(pitch_shift=self.pitch, block_ms=self.block_ms, gate_db=self.gate_db)
        else:
            base = DSP_PRESETS[self.mode]
            custom = DSPPreset(**vars(base))
            custom.pitch_semitones = self.pitch
            custom.formant_semitones = self.formant
            custom.gate_threshold_db = self.gate_db
            self.dsp.set_preset(custom)


STATE = EngineState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE.preload_rvc()
    STATE.apply_mode(STATE.mode)
    yield
    STATE.router.stop()


app = FastAPI(title="ddvoicechanger", lifespan=lifespan)


class ModeReq(BaseModel):
    mode: str


class ParamsReq(BaseModel):
    pitch: float | None = None
    formant: float | None = None
    gate_db: float | None = None
    block_ms: int | None = None
    monitor_enabled: bool | None = None


class StartReq(BaseModel):
    input_idx: int
    output_idx: int
    monitor_idx: int | None = None
    monitor_enabled: bool = False


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(WEB_INDEX.read_text(encoding="utf-8"))


@app.get("/api/state")
def get_state() -> dict:
    inputs, outputs = list_audio_devices()
    vc = find_virtual_cable_output()
    return {
        "running": STATE.router.running,
        "mode": STATE.mode,
        "pitch": STATE.pitch,
        "formant": STATE.formant,
        "gate_db": STATE.gate_db,
        "block_ms": STATE.block_ms,
        "monitor_enabled": STATE.monitor_enabled,
        "rvc_status": STATE.rvc_status,
        "rvc_provider": STATE.rvc_provider,
        "rvc_error": STATE.rvc_error,
        "vbcable_installed": vc is not None,
        "default_output_name": get_windows_default_output_name(),
        "default_output_is_virtual": is_windows_default_output_virtual(),
        "input_idx": STATE.input_idx,
        "output_idx": STATE.output_idx,
        "monitor_idx": STATE.monitor_idx,
        "inputs": [{"index": d.index, "name": d.name, "hostapi": d.hostapi} for d in inputs],
        "outputs": [
            {"index": d.index, "name": d.name, "hostapi": d.hostapi, "is_vc": d.is_virtual_cable}
            for d in outputs
        ],
    }


@app.post("/api/mode")
def set_mode(req: ModeReq) -> dict:
    if req.mode == "indian_female" and STATE.rvc is None:
        if STATE.rvc_status == "error":
            raise HTTPException(status_code=500, detail=STATE.rvc_error or "AI model failed to load")
        raise HTTPException(status_code=409, detail="Indian Female AI model is still warming up on DirectML...")
    try:
        STATE.apply_mode(req.mode)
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
    )
    return {"ok": True}


@app.post("/api/start")
def start_audio(req: StartReq) -> dict:
    if STATE.mode == "indian_female" and STATE.rvc is None:
        raise HTTPException(status_code=409, detail="AI model still warming up. Wait 2 seconds and try again.")
    STATE.input_idx = req.input_idx
    STATE.output_idx = req.output_idx
    STATE.monitor_idx = req.monitor_idx
    STATE.monitor_enabled = req.monitor_enabled
    STATE.apply_mode(STATE.mode)
    try:
        STATE.router.start(
            input_device=req.input_idx,
            output_device=req.output_idx,
            monitor_device=req.monitor_idx,
            block_size=480,
            monitor_enabled=req.monitor_enabled,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True}


@app.post("/api/stop")
def stop_audio() -> dict:
    STATE.router.stop()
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


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            r = STATE.router
            proc_ms = (
                STATE.rvc.last_infer_ms
                if (STATE.mode == "indian_female" and STATE.rvc is not None)
                else r.avg_proc_ms
            )
            await ws.send_json(
                {
                    "running": r.running,
                    "in_db": round(r.input_level_db, 1),
                    "out_db": round(r.output_level_db, 1),
                    "spectrum": r.spectrum if r.running else [0.0] * 24,
                    "proc_ms": round(proc_ms, 2),
                    "block_ms": STATE.block_ms if STATE.mode == "indian_female" else 10,
                    "rvc_status": STATE.rvc_status,
                    "rvc_provider": STATE.rvc_provider,
                    "error": r.last_error,
                }
            )
            await asyncio.sleep(0.033)  # ~30 FPS telemetry push
    except WebSocketDisconnect:
        pass


def _find_free_port(start: int = 8765) -> int:
    for port in range(start, start + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return 8765


def _launch_app_window(url: str) -> None:
    time.sleep(0.7)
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
                    "--window-size=980,760",
                    f"--user-data-dir={user_data}",
                    "--no-first-run",
                ]
            )
            proc.wait()
            os._exit(0)
    webbrowser.open(url)


def main() -> None:
    port = _find_free_port(8765)
    url = f"http://127.0.0.1:{port}"
    threading.Thread(target=_launch_app_window, args=(url,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
