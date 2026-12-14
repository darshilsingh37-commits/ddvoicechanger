"""Low-latency Windows audio routing engine using sounddevice (WASAPI / DirectSound).

Captures microphone input at 48 kHz mono float32, processes via the active voice
engine (instant DSP or AI RVC), and routes to the selected virtual microphone
output (e.g. VB-Audio Virtual Cable 'CABLE Input') plus optional local monitor.
"""

from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd


SAMPLE_RATE = 48000


@dataclass
class AudioDeviceInfo:
    index: int
    name: str
    hostapi: str
    max_inputs: int
    max_outputs: int
    default_sr: float
    is_virtual_cable: bool = False


def list_audio_devices() -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    """Return (input_devices, output_devices), preferring WASAPI then DirectSound."""
    hostapis = {i: a["name"] for i, a in enumerate(sd.query_hostapis())}
    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []

    for idx, dev in enumerate(sd.query_devices()):
        api = hostapis.get(dev["hostapi"], "")
        if "WASAPI" not in api and "DirectSound" not in api:
            continue
        name = dev["name"]
        is_vc = any(k in name.upper() for k in ("CABLE INPUT", "CABLE OUTPUT", "VB-AUDIO", "VOICEMEETER"))
        info = AudioDeviceInfo(
            index=idx,
            name=name,
            hostapi=api,
            max_inputs=int(dev["max_input_channels"]),
            max_outputs=int(dev["max_output_channels"]),
            default_sr=float(dev["default_samplerate"]),
            is_virtual_cable=is_vc,
        )
        if info.max_inputs > 0:
            inputs.append(info)
        if info.max_outputs > 0:
            outputs.append(info)

    # Sort WASAPI first, virtual cable prioritized for outputs
    inputs.sort(key=lambda d: (0 if "WASAPI" in d.hostapi else 1, d.name))
    outputs.sort(key=lambda d: (0 if d.is_virtual_cable else 1, 0 if "WASAPI" in d.hostapi else 1, d.name))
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
        self._in_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=24)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._mon_buf = np.zeros(0, dtype=np.float32)
        self._buf_lock = threading.Lock()

        # Live telemetry
        self.input_level_db: float = -60.0
        self.output_level_db: float = -60.0
        self.last_proc_ms: float = 0.0
        self.avg_proc_ms: float = 0.0
        self.block_ms: float = 10.0
        self.monitor_enabled: bool = False
        self.last_error: str | None = None

    def set_processor(self, fn: Callable[[np.ndarray], np.ndarray]) -> None:
        with self._lock:
            self._processor = fn

    def start(
        self,
        input_device: int,
        output_device: int,
        monitor_device: int | None = None,
        block_size: int = 480,
        monitor_enabled: bool = False,
    ) -> None:
        """Start low-latency audio routing."""
        self.stop()
        self.last_error = None
        self.monitor_enabled = monitor_enabled
        self.block_ms = (block_size / SAMPLE_RATE) * 1000.0
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._mon_buf = np.zeros(0, dtype=np.float32)
        while not self._in_queue.empty():
            try:
                self._in_queue.get_nowait()
            except queue.Empty:
                break

        self.running = True
        self._worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._worker_thread.start()

        in_info = sd.query_devices(input_device)
        out_info = sd.query_devices(output_device)
        in_ch = min(2, max(1, int(in_info["max_input_channels"])))
        out_ch = min(2, max(1, int(out_info["max_output_channels"])))

        def _in_cb(indata: np.ndarray, frames: int, time_info, status) -> None:
            mono = indata.mean(axis=1).astype(np.float32) if indata.shape[1] > 1 else indata[:, 0].copy()
            rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
            self.input_level_db = max(-60.0, 20.0 * float(np.log10(rms + 1e-9)))
            try:
                self._in_queue.put_nowait(mono)
            except queue.Full:
                try:
                    self._in_queue.get_nowait()
                    self._in_queue.put_nowait(mono)
                except queue.Empty:
                    pass

        def _out_cb(outdata: np.ndarray, frames: int, time_info, status) -> None:
            with self._buf_lock:
                avail = len(self._out_buf)
                if avail >= frames:
                    chunk = self._out_buf[:frames]
                    self._out_buf = self._out_buf[frames:]
                elif avail > 0:
                    chunk = np.pad(self._out_buf, (0, frames - avail))
                    self._out_buf = np.zeros(0, dtype=np.float32)
                else:
                    chunk = np.zeros(frames, dtype=np.float32)
            outdata[:] = chunk[:, None] if outdata.shape[1] == 1 else np.repeat(chunk[:, None], outdata.shape[1], axis=1)

        def _mon_cb(outdata: np.ndarray, frames: int, time_info, status) -> None:
            if not self.monitor_enabled:
                outdata.fill(0.0)
                return
            with self._buf_lock:
                avail = len(self._mon_buf)
                if avail >= frames:
                    chunk = self._mon_buf[:frames]
                    self._mon_buf = self._mon_buf[frames:]
                elif avail > 0:
                    chunk = np.pad(self._mon_buf, (0, frames - avail))
                    self._mon_buf = np.zeros(0, dtype=np.float32)
                else:
                    chunk = np.zeros(frames, dtype=np.float32)
            outdata[:] = chunk[:, None] if outdata.shape[1] == 1 else np.repeat(chunk[:, None], outdata.shape[1], axis=1)

        try:
            self._in_stream = sd.InputStream(
                device=input_device,
                samplerate=SAMPLE_RATE,
                channels=in_ch,
                dtype="float32",
                blocksize=block_size,
                latency="low",
                callback=_in_cb,
            )
            self._out_stream = sd.OutputStream(
                device=output_device,
                samplerate=SAMPLE_RATE,
                channels=out_ch,
                dtype="float32",
                blocksize=block_size,
                latency="low",
                callback=_out_cb,
            )
            if monitor_device is not None and monitor_device != output_device:
                mon_info = sd.query_devices(monitor_device)
                mon_ch = min(2, max(1, int(mon_info["max_output_channels"])))
                self._mon_stream = sd.OutputStream(
                    device=monitor_device,
                    samplerate=SAMPLE_RATE,
                    channels=mon_ch,
                    dtype="float32",
                    blocksize=block_size,
                    latency="low",
                    callback=_mon_cb,
                )
                self._mon_stream.start()
            self._out_stream.start()
            self._in_stream.start()
        except Exception as exc:
            self.last_error = str(exc)
            self.stop()
            raise

    def _process_loop(self) -> None:
        max_buf = SAMPLE_RATE // 2  # Cap jitter buffer at 500 ms
        while self.running:
            try:
                chunk = self._in_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            t0 = time.perf_counter()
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

            with self._buf_lock:
                self._out_buf = np.concatenate([self._out_buf, out])
                if len(self._out_buf) > max_buf:
                    self._out_buf = self._out_buf[-max_buf:]
                if self.monitor_enabled:
                    self._mon_buf = np.concatenate([self._mon_buf, out])
                    if len(self._mon_buf) > max_buf:
                        self._mon_buf = self._mon_buf[-max_buf:]

    def stop(self) -> None:
        self.running = False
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
