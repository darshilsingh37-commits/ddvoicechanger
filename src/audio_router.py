"""Low-latency Windows audio routing engine using sounddevice (WASAPI).

Prevents virtual-cable feedback loops, detects hijacked Windows default playback
devices, smooths clock-drift/underruns with jitter pre-buffering, and provides
live level/spectrum telemetry for the UI.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
from pathlib import Path
import queue
import subprocess
import threading
import time
from typing import Callable

import numpy as np
from scipy import signal
import sounddevice as sd

from src.input_denoiser import RealtimeInputDenoiser


SAMPLE_RATE = 48000
AUDIO_SWITCH_EXE = Path(__file__).resolve().parent / "bin" / "AudioSwitch.exe"


def _run_audio_switch(*args: str) -> tuple[str, str]:
    """Run compiled CoreAudio helper (<30ms) and return (device_id, device_name)."""
    if not AUDIO_SWITCH_EXE.exists():
        return "", ""
    res = subprocess.run(
        [str(AUDIO_SWITCH_EXE), *args],
        capture_output=True,
        text=True,
        timeout=5,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
    if "|" in line:
        dev_id, dev_name = line.split("|", 1)
        return dev_id.strip(), dev_name.strip()
    return "", line


@dataclass
class AudioDeviceInfo:
    index: int
    name: str
    hostapi: str
    max_inputs: int
    max_outputs: int
    default_sr: float
    is_virtual_cable: bool = False


def _is_virtual_name(name: str) -> bool:
    u = name.upper()
    return any(k in u for k in ("CABLE", "VB-AUDIO", "VOICEMEETER"))


def list_audio_devices() -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    """Return physical (input_devices, output_devices), using WASAPI when available."""
    hostapis = {i: a["name"] for i, a in enumerate(sd.query_hostapis())}
    all_devs = sd.query_devices()
    has_wasapi = any("WASAPI" in hostapis.get(d["hostapi"], "") for d in all_devs)

    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []

    for idx, dev in enumerate(all_devs):
        api = hostapis.get(dev["hostapi"], "")
        if has_wasapi:
            if "WASAPI" not in api:
                continue
        elif "DirectSound" not in api:
            continue

        name = dev["name"]
        is_vc = _is_virtual_name(name)
        info = AudioDeviceInfo(
            index=idx,
            name=name,
            hostapi=api,
            max_inputs=int(dev["max_input_channels"]),
            max_outputs=int(dev["max_output_channels"]),
            default_sr=float(dev["default_samplerate"]),
            is_virtual_cable=is_vc,
        )
        # Never expose virtual cable as a normal mic input (prevents instant feedback loops)
        if info.max_inputs > 0 and not is_vc:
            inputs.append(info)
        if info.max_outputs > 0 and "CABLE IN 16CH" not in name.upper():
            outputs.append(info)

    # Prefer wideband (>=44.1 kHz) physical microphones over narrowband 16 kHz Bluetooth HFP headsets
    inputs.sort(
        key=lambda d: (
            0 if ("MICROPHONE" in d.name.upper() and d.default_sr >= 44100.0) else (1 if d.default_sr >= 44100.0 else 2),
            0 if "HEADSET" not in d.name.upper() else 1,
            d.name,
        )
    )
    outputs.sort(key=lambda d: (0 if "CABLE INPUT" in d.name.upper() else (1 if d.is_virtual_cable else 2), d.name))
    return inputs, outputs


def find_virtual_cable_output() -> AudioDeviceInfo | None:
    """Find 'CABLE Input' (playback endpoint that feeds 'CABLE Output' virtual mic)."""
    _, outputs = list_audio_devices()
    for dev in outputs:
        if "CABLE INPUT" in dev.name.upper():
            return dev
    for dev in outputs:
        if dev.is_virtual_cable:
            return dev
    return None


def get_windows_default_output_name() -> str:
    """Return the name of the current Windows default playback device."""
    _, name = _run_audio_switch("get-default-speaker")
    if name:
        return name
    try:
        _, out_idx = sd.default.device
        if out_idx is not None and out_idx >= 0:
            return str(sd.query_devices(out_idx)["name"])
    except Exception:
        pass
    return ""


def get_windows_default_mic() -> tuple[str, str]:
    """Return (endpoint_id, friendly_name) of current Windows default communications mic."""
    return _run_audio_switch("get-default-mic")


def is_windows_default_mic_virtual() -> bool:
    _, name = get_windows_default_mic()
    return _is_virtual_name(name)


def set_cable_as_default_mic() -> tuple[str, str]:
    """Switch Windows default recording & communications mic to CABLE Output."""
    return _run_audio_switch("set-cable-mic")


def restore_normal_mic(preferred_id: str | None = None) -> tuple[str, str]:
    """Restore Windows default recording & communications mic to real mic/earphone."""
    if preferred_id:
        return _run_audio_switch("restore-mic", preferred_id)
    return _run_audio_switch("restore-mic")


_pa_lock = threading.Lock()


def refresh_portaudio() -> None:
    """Safely re-initialize PortAudio to pick up newly plugged/installed devices."""
    with _pa_lock:
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass


def resolve_device_by_name(name: str | None, is_input: bool, api_substr: str = "WASAPI") -> int | None:
    """Find live PortAudio device index matching name and host API."""
    if not name:
        return None
    target = name.upper()
    prefix = target[:18]
    hostapis = {i: a["name"] for i, a in enumerate(sd.query_hostapis())}
    fallback_idx: int | None = None
    for idx, d in enumerate(sd.query_devices()):
        api = hostapis.get(d["hostapi"], "")
        if is_input and d["max_input_channels"] <= 0:
            continue
        if not is_input and d["max_output_channels"] <= 0:
            continue
        d_upper = d["name"].upper()
        if d_upper == target or prefix in d_upper or d_upper[:18] in target:
            if api_substr.upper() in api.upper():
                return idx
            if fallback_idx is None:
                fallback_idx = idx
    return fallback_idx


def is_windows_default_output_virtual() -> bool:
    """Return True if Windows default playback device is stuck on VB-Cable."""
    return _is_virtual_name(get_windows_default_output_name())


def restore_windows_speaker_default() -> str:
    """Restore Windows default playback endpoint to real speakers/headphones."""
    _, name = _run_audio_switch("restore-speaker")
    return name


class AudioRouter:
    """Manages real-time audio capture, processing, virtual cable output, and monitoring."""

    def __init__(self) -> None:
        self.running = False
        self._in_stream: sd.InputStream | None = None
        self._out_stream: sd.OutputStream | None = None
        self._mon_stream: sd.OutputStream | None = None

        self._processor: Callable[[np.ndarray], np.ndarray] | None = None
        self._lock = threading.Lock()
        self._worker_thread: threading.Thread | None = None
        self._in_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)

        self._out_buf = np.zeros(0, dtype=np.float32)
        self._mon_buf = np.zeros(0, dtype=np.float32)
        self._buf_lock = threading.Lock()
        self._out_primed = False
        self._mon_primed = False
        self._last_out_sample = 0.0
        self._last_mon_sample = 0.0

        # Live telemetry
        self.input_level_db: float = -60.0
        self.output_level_db: float = -60.0
        self.spectrum: list[float] = [0.0] * 24
        self.last_proc_ms: float = 0.0
        self.avg_proc_ms: float = 0.0
        self.block_ms: float = 10.0
        self.monitor_enabled: bool = False
        self.last_error: str | None = None
        self.underruns: int = 0
        self._in_sr: int = SAMPLE_RATE
        self._mon_sr: int = SAMPLE_RATE
        self._max_buf_samples: int = int(SAMPLE_RATE * 0.70)
        self._inject_buf = np.zeros(0, dtype=np.float32)
        self._denoiser = RealtimeInputDenoiser(SAMPLE_RATE, 480, gate_db=-54.0)
        self._rec_lock = threading.Lock()
        self.recording: bool = False
        self.recording_mode: str = ""
        self.recording_label: str = ""
        self._rec_chunks: list[np.ndarray] = []
        self._rec_samples: int = 0

    def set_monitor_enabled(self, enabled: bool) -> None:
        with self._buf_lock:
            self._mon_buf = np.zeros(0, dtype=np.float32)
            self._mon_primed = False
            self._last_mon_sample = 0.0
        self.monitor_enabled = bool(enabled)

    def start_recording(self, mode: str, label: str) -> None:
        with self._rec_lock:
            self._rec_chunks = []
            self._rec_samples = 0
            self.recording_mode = mode
            self.recording_label = label
            self.recording = True

    def stop_recording(self) -> tuple[np.ndarray, str, str, float]:
        with self._rec_lock:
            self.recording = False
            mode = self.recording_mode
            label = self.recording_label
            chunks = self._rec_chunks
            self._rec_chunks = []
            self._rec_samples = 0
        if not chunks:
            return np.zeros(0, dtype=np.float32), mode, label, 0.0
        wav = np.concatenate(chunks).astype(np.float32)
        # Trim excessive silent lead-in/tail beyond 80 ms so saved clips start crisply
        nz = np.flatnonzero(np.abs(wav) > 3e-4)
        if len(nz) > 0:
            pad = int(SAMPLE_RATE * 0.08)
            lo = max(0, int(nz[0]) - pad)
            hi = min(len(wav), int(nz[-1]) + pad)
            wav = np.ascontiguousarray(wav[lo:hi], dtype=np.float32)
        return wav, mode, label, len(wav) / float(SAMPLE_RATE)

    @property
    def recording_sec(self) -> float:
        return self._rec_samples / float(SAMPLE_RATE)

    def set_gate_db(self, gate_db: float) -> None:
        self._denoiser.set_gate_db(gate_db)

    def set_denoise_enabled(self, enabled: bool) -> None:
        self._denoiser.set_enabled(enabled)

    @property
    def denoise_enabled(self) -> bool:
        return self._denoiser.enabled

    def inject_clip(self, clip_48k: np.ndarray) -> None:
        """Queue a 48 kHz mono float32 voice clip to play directly into the call stream."""
        with self._buf_lock:
            self._inject_buf = np.concatenate([self._inject_buf, np.asarray(clip_48k, dtype=np.float32)])

    def clear_injected_clip(self) -> None:
        with self._buf_lock:
            self._inject_buf = np.zeros(0, dtype=np.float32)

    def set_processor(self, fn: Callable[[np.ndarray], np.ndarray], prebuffer_ms: int | None = None) -> None:
        with self._lock:
            self._processor = fn
        if prebuffer_ms is not None:
            self.set_prebuffer_ms(prebuffer_ms)

    def set_prebuffer_ms(self, prebuffer_ms: int) -> None:
        target = max(960 * 4, int(round(prebuffer_ms * SAMPLE_RATE / 1000.0)))
        with self._buf_lock:
            self._prebuffer_samples = target
            self._max_buf_samples = max(int(SAMPLE_RATE * 1.10), int(round((prebuffer_ms + 500) * SAMPLE_RATE / 1000.0)))
            if len(self._out_buf) < target:
                self._out_primed = False
            if len(self._mon_buf) < target:
                self._mon_primed = False

    def start(
        self,
        input_device: int | None = None,
        output_device: int | None = None,
        monitor_device: int | None = None,
        block_size: int = 960,
        monitor_enabled: bool = False,
        input_name: str | None = None,
        output_name: str | None = None,
        monitor_name: str | None = None,
        prebuffer_ms: int = 120,
    ) -> None:
        """Start glitch-free audio routing with dynamic device resolution & fallbacks."""
        self.stop()
        self.last_error = None
        self.underruns = 0
        self.monitor_enabled = monitor_enabled
        self.block_ms = (block_size / SAMPLE_RATE) * 1000.0
        self._max_buf_samples = max(int(SAMPLE_RATE * 1.10), int(round((prebuffer_ms + 500) * SAMPLE_RATE / 1000.0)))
        self._inject_buf = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._mon_buf = np.zeros(0, dtype=np.float32)
        self._out_primed = False
        self._mon_primed = False
        self._last_out_sample = 0.0
        self._last_mon_sample = 0.0
        self._denoiser.reset()
        self.input_level_db = -60.0
        self.output_level_db = -60.0
        self.spectrum = [0.0] * 24

        # Refresh PortAudio so newly connected Bluetooth headsets / USB mics have fresh indices
        refresh_portaudio()

        if input_name:
            resolved = resolve_device_by_name(input_name, True, "WASAPI")
            if resolved is not None:
                input_device = resolved
        if output_name:
            resolved = resolve_device_by_name(output_name, False, "WASAPI")
            if resolved is not None:
                output_device = resolved
        if monitor_name:
            resolved = resolve_device_by_name(monitor_name, False, "WASAPI")
            if resolved is not None:
                monitor_device = resolved

        if input_device is None or output_device is None:
            raise ValueError("Missing valid input or output audio device.")

        in_info = sd.query_devices(input_device)
        out_info = sd.query_devices(output_device)
        in_resolved_name = input_name or in_info["name"]
        out_resolved_name = output_name or out_info["name"]
        mon_resolved_name = monitor_name or (sd.query_devices(monitor_device)["name"] if monitor_device is not None else None)

        if _is_virtual_name(in_resolved_name) and _is_virtual_name(out_resolved_name):
            raise ValueError(
                "Input and Output are both set to a Virtual Cable, which causes a feedback loop. "
                "Select your real Microphone as Input."
            )

        while not self._in_queue.empty():
            try:
                self._in_queue.get_nowait()
            except queue.Empty:
                break

        prebuffer_samples = max(block_size * 4, int(round(prebuffer_ms * SAMPLE_RATE / 1000.0)))
        self._prebuffer_samples = prebuffer_samples

        def _in_cb(indata: np.ndarray, frames: int, time_info, status) -> None:
            mono = indata.mean(axis=1).astype(np.float32) if indata.shape[1] > 1 else indata[:, 0].copy()
            try:
                self._in_queue.put_nowait(mono)
            except queue.Full:
                try:
                    self._in_queue.get_nowait()
                    self._in_queue.put_nowait(mono)
                except queue.Empty:
                    pass

        def _drain(buf_attr: str, primed_attr: str, last_attr: str, frames: int) -> np.ndarray:
            with self._buf_lock:
                buf: np.ndarray = getattr(self, buf_attr)
                primed: bool = getattr(self, primed_attr)
                if not primed:
                    if len(buf) < self._prebuffer_samples:
                        return np.zeros(frames, dtype=np.float32)
                    setattr(self, primed_attr, True)

                avail = len(buf)
                if avail >= frames:
                    chunk = buf[:frames]
                    setattr(self, buf_attr, buf[frames:])
                    setattr(self, last_attr, float(chunk[-1]))
                    return chunk
                elif avail > 0:
                    self.underruns += 1
                    chunk = np.zeros(frames, dtype=np.float32)
                    chunk[:avail] = buf
                    # Smoothly ramp down last sample over up to 32 samples to avoid clicks
                    fade_len = min(32, frames - avail)
                    if fade_len > 0:
                        chunk[avail : avail + fade_len] = float(buf[-1]) * np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                    setattr(self, buf_attr, np.zeros(0, dtype=np.float32))
                    setattr(self, last_attr, 0.0)
                    return chunk
                else:
                    self.underruns += 1
                    setattr(self, primed_attr, False)
                    last_val = getattr(self, last_attr)
                    chunk = np.zeros(frames, dtype=np.float32)
                    if abs(last_val) > 1e-5:
                        fade_len = min(32, frames)
                        chunk[:fade_len] = last_val * np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                        setattr(self, last_attr, 0.0)
                    return chunk

        def _out_cb(outdata: np.ndarray, frames: int, time_info, status) -> None:
            chunk = _drain("_out_buf", "_out_primed", "_last_out_sample", frames)
            outdata[:] = chunk[:, None] if outdata.shape[1] == 1 else np.repeat(chunk[:, None], outdata.shape[1], axis=1)

        def _mon_cb(outdata: np.ndarray, frames: int, time_info, status) -> None:
            if not self.monitor_enabled:
                outdata.fill(0.0)
                return
            if self._mon_sr == SAMPLE_RATE or self._mon_sr <= 0:
                chunk = _drain("_mon_buf", "_mon_primed", "_last_mon_sample", frames)
            else:
                need_48 = max(64, int(round(frames * SAMPLE_RATE / self._mon_sr)))
                raw_chunk = _drain("_mon_buf", "_mon_primed", "_last_mon_sample", need_48)
                g = int(np.gcd(self._mon_sr, SAMPLE_RATE))
                up, down = self._mon_sr // g, SAMPLE_RATE // g
                pad_in = down * 4
                pad_out = up * 4
                padded = np.pad(raw_chunk, (pad_in, pad_in), mode="edge")
                res = signal.resample_poly(padded, up, down)[pad_out:-pad_out].astype(np.float32)
                chunk = res[:frames] if len(res) >= frames else np.pad(res, (0, frames - len(res)), mode="edge")
            outdata[:] = chunk[:, None] if outdata.shape[1] == 1 else np.repeat(chunk[:, None], outdata.shape[1], axis=1)

        def _open_and_start(in_dev: int, out_dev: int, mon_dev: int | None, lat: str) -> None:
            in_i = sd.query_devices(in_dev)
            out_i = sd.query_devices(out_dev)
            ic = min(2, max(1, int(in_i["max_input_channels"])))
            oc = min(2, max(1, int(out_i["max_output_channels"])))
            native_in_sr = int(round(float(in_i.get("default_samplerate") or SAMPLE_RATE)))
            try_in_rates = [SAMPLE_RATE] if native_in_sr < 32000 else [SAMPLE_RATE, native_in_sr]
            if native_in_sr not in try_in_rates and native_in_sr > 0:
                try_in_rates.append(native_in_sr)

            in_opened = False
            in_exc: Exception | None = None
            for sr_try in try_in_rates:
                try:
                    blk_try = max(64, int(round(block_size * sr_try / SAMPLE_RATE)))
                    self._in_stream = sd.InputStream(
                        device=in_dev, samplerate=sr_try, channels=ic, dtype="float32",
                        blocksize=blk_try, latency=lat, callback=_in_cb,
                    )
                    self._in_sr = sr_try
                    in_opened = True
                    break
                except Exception as exc_sr:
                    in_exc = exc_sr
            if not in_opened and in_exc is not None:
                raise in_exc

            self._out_stream = sd.OutputStream(
                device=out_dev, samplerate=SAMPLE_RATE, channels=oc, dtype="float32",
                blocksize=block_size, latency=lat, callback=_out_cb,
            )
            if mon_dev is not None and mon_dev != out_dev:
                self._mon_stream = None
                self._mon_sr = SAMPLE_RATE
                try:
                    mi = sd.query_devices(mon_dev)
                    mc = min(2, max(1, int(mi["max_output_channels"])))
                    native_mon_sr = int(round(float(mi.get("default_samplerate") or SAMPLE_RATE)))
                    try_mon_rates = [SAMPLE_RATE]
                    if native_mon_sr > 0 and native_mon_sr not in try_mon_rates:
                        try_mon_rates.append(native_mon_sr)
                    for msr in try_mon_rates:
                        for mlat in (lat, "high"):
                            try:
                                mblk = max(64, int(round(block_size * msr / SAMPLE_RATE)))
                                st = sd.OutputStream(
                                    device=mon_dev, samplerate=msr, channels=mc, dtype="float32",
                                    blocksize=mblk, latency=mlat, callback=_mon_cb,
                                )
                                st.start()
                                self._mon_stream = st
                                self._mon_sr = msr
                                break
                            except Exception:
                                self._mon_stream = None
                        if self._mon_stream is not None:
                            break
                except Exception:
                    # Monitor headphones failing should never block the voice call output
                    self._mon_stream = None
            self._out_stream.start()
            self._in_stream.start()

        attempts = [
            (input_device, output_device, monitor_device, "high"),
            (input_device, output_device, monitor_device, "low"),
            (
                resolve_device_by_name(in_resolved_name, True, "DirectSound") or input_device,
                resolve_device_by_name(out_resolved_name, False, "DirectSound") or output_device,
                resolve_device_by_name(mon_resolved_name, False, "DirectSound") if mon_resolved_name else None,
                "high",
            ),
            (
                resolve_device_by_name(in_resolved_name, True, "MME") or input_device,
                resolve_device_by_name(out_resolved_name, False, "MME") or output_device,
                resolve_device_by_name(mon_resolved_name, False, "MME") if mon_resolved_name else None,
                "high",
            ),
        ]

        last_exc: Exception | None = None
        for idx_try, (i_d, o_d, m_d, lat) in enumerate(attempts):
            try:
                _open_and_start(i_d, o_d, m_d, lat)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                for s_attr in ("_in_stream", "_out_stream", "_mon_stream"):
                    st = getattr(self, s_attr)
                    if st is not None:
                        try:
                            st.stop(); st.close()
                        except Exception:
                            pass
                        setattr(self, s_attr, None)
                if idx_try < len(attempts) - 1:
                    time.sleep(0.15)
        if last_exc is not None:
            self.last_error = str(last_exc)
            self.stop()
            raise last_exc

        self.running = True
        self._worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._worker_thread.start()

    def _process_loop(self) -> None:
        try:
            # Raise worker thread priority on Windows so audio never starves behind UI/OS tasks
            k32 = ctypes.windll.kernel32
            k32.SetThreadPriority(k32.GetCurrentThread(), 2)  # THREAD_PRIORITY_HIGHEST
        except Exception:
            pass
        max_buf = self._max_buf_samples
        while self.running:
            try:
                chunk = self._in_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            if self._in_sr != SAMPLE_RATE and self._in_sr > 0:
                g = int(np.gcd(SAMPLE_RATE, self._in_sr))
                up, down = SAMPLE_RATE // g, self._in_sr // g
                pad_in = down * 4
                pad_out = up * 4
                padded = np.pad(chunk, (pad_in, pad_in), mode="edge")
                chunk = signal.resample_poly(padded, up, down)[pad_out:-pad_out].astype(np.float32)

            chunk = self._denoiser.process(chunk)
            in_rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
            self.input_level_db = max(-60.0, 20.0 * float(np.log10(in_rms + 1e-9)))

            injected: np.ndarray | None = None
            with self._buf_lock:
                if len(self._inject_buf) > 0:
                    take = min(len(chunk), len(self._inject_buf))
                    part = self._inject_buf[:take]
                    self._inject_buf = self._inject_buf[take:]
                    if take < len(chunk):
                        injected = np.pad(part, (0, len(chunk) - take))
                    else:
                        injected = part

            t0 = time.perf_counter()
            if injected is not None:
                out = injected
            else:
                with self._lock:
                    proc = self._processor
                try:
                    out = proc(chunk) if proc is not None else chunk
                except Exception as exc:
                    self.last_error = str(exc)
                    out = np.zeros_like(chunk)

            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.last_proc_ms = dt_ms
            self.avg_proc_ms = 0.85 * self.avg_proc_ms + 0.15 * dt_ms

            rms = float(np.sqrt(np.mean(out * out) + 1e-12))
            self.output_level_db = max(-60.0, 20.0 * float(np.log10(rms + 1e-9)))

            # Lightweight 24-band spectrum for live UI visualizer
            if rms < 5e-5:
                self.spectrum = [0.0] * 24
            elif len(out) >= 256:
                spec = np.abs(np.fft.rfft(out[:256] * np.hanning(256)))[1:73]
                bands = spec.reshape(24, 3).mean(axis=1)
                norm = np.clip(np.log10(bands + 1.0) * 1.4, 0.0, 1.0)
                self.spectrum = [round(float(v), 3) for v in norm]

            with self._rec_lock:
                if self.recording and injected is None and self._rec_samples < SAMPLE_RATE * 1800:
                    self._rec_chunks.append(out.copy())
                    self._rec_samples += len(out)

            with self._buf_lock:
                self._out_buf = np.concatenate([self._out_buf, out])
                if len(self._out_buf) > max_buf:
                    drop_n = len(self._out_buf) - max_buf
                    tail = self._out_buf[drop_n:].copy()
                    xf = min(128, len(tail) // 2, drop_n)
                    if xf > 8:
                        w = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                        tail[:xf] = self._out_buf[drop_n - xf : drop_n] * (1.0 - w) + tail[:xf] * w
                    self._out_buf = tail
                if self.monitor_enabled:
                    self._mon_buf = np.concatenate([self._mon_buf, out])
                    if len(self._mon_buf) > max_buf:
                        drop_n = len(self._mon_buf) - max_buf
                        tail = self._mon_buf[drop_n:].copy()
                        xf = min(128, len(tail) // 2, drop_n)
                        if xf > 8:
                            w = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                            tail[:xf] = self._mon_buf[drop_n - xf : drop_n] * (1.0 - w) + tail[:xf] * w
                        self._mon_buf = tail

    def stop(self) -> None:
        self.running = False
        with self._rec_lock:
            self.recording = False
        self.input_level_db = -60.0
        self.output_level_db = -60.0
        self.spectrum = [0.0] * 24
        for stream_attr in ("_in_stream", "_out_stream", "_mon_stream"):
            stream = getattr(self, stream_attr)
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
                setattr(self, stream_attr, None)
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=0.5)
        self._worker_thread = None
