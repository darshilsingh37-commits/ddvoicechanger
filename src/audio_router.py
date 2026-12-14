"""Low-latency Windows audio routing engine using sounddevice (WASAPI).

Prevents virtual-cable feedback loops, detects hijacked Windows default playback
devices, smooths clock-drift/underruns with jitter pre-buffering, and provides
live level/spectrum telemetry for the UI.
"""

from __future__ import annotations

from dataclasses import dataclass
import queue
import subprocess
import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd


SAMPLE_RATE = 48000

_RESTORE_SPEAKER_PS = r"""
$cs = @'
using System;
using System.Runtime.InteropServices;

public class AudioHelper {
    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
    private class MMDeviceEnumerator {}

    [Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDeviceEnumerator {
        int EnumAudioEndpoints(int dataFlow, int dwStateMask, out IMMDeviceCollection ppDevices);
        int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice ppEndpoint);
    }

    [Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDeviceCollection {
        int GetCount(out uint pcDevices);
        int Item(uint nDevice, out IMMDevice ppDevice);
    }

    [Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDevice {
        int Activate(ref Guid iid, int dwClsCtx, IntPtr pActivationParams, [MarshalAs(UnmanagedType.IUnknown)] out object ppInterface);
        int OpenPropertyStore(int stgmAccess, out IPropertyStore ppProperties);
        int GetId([MarshalAs(UnmanagedType.LPWStr)] out string ppstrId);
    }

    [Guid("886d8eeb-8cf2-4446-8d02-cdba1dbdcf99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPropertyStore {
        int GetCount(out uint cProps);
        int GetAt(uint iProp, out PropertyKey pkey);
        int GetValue(ref PropertyKey key, out PropVariant pv);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PropertyKey { public Guid fmtid; public uint pid; }

    [StructLayout(LayoutKind.Explicit)]
    private struct PropVariant {
        [FieldOffset(0)] public ushort vt;
        [FieldOffset(8)] public IntPtr pwszVal;
    }

    [ComImport, Guid("870af99c-171d-4f9e-af0d-e63df40c2bc9")]
    private class PolicyConfigClient {}

    [Guid("f8679f50-850a-41cf-9c72-430f290290c8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPolicyConfig {
        int GetMixFormat(string pszDeviceName, IntPtr ppFormat);
        int GetDeviceFormat(string pszDeviceName, int bDefault, IntPtr ppFormat);
        int ResetDeviceFormat(string pszDeviceName);
        int SetDeviceFormat(string pszDeviceName, IntPtr pEndpointFormat, IntPtr mixFormat);
        int GetProcessingPeriod(string pszDeviceName, int bDefault, IntPtr pmftDefaultPeriod, IntPtr pmftMinimumPeriod);
        int SetProcessingPeriod(string pszDeviceName, IntPtr pmftPeriod);
        int GetShareMode(string pszDeviceName, IntPtr pMode);
        int SetShareMode(string pszDeviceName, IntPtr mode);
        int GetPropertyValue(string pszDeviceName, int bFxStore, IntPtr key, IntPtr pv);
        int SetPropertyValue(string pszDeviceName, int bFxStore, IntPtr key, IntPtr pv);
        int SetDefaultEndpoint([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, int role);
        int SetEndpointVisibility(string pszDeviceName, int bVisible);
    }

    private static string GetName(IMMDevice dev) {
        IPropertyStore store;
        dev.OpenPropertyStore(0, out store);
        var key = new PropertyKey { fmtid = new Guid("a45c254e-df1c-4efd-8020-67d146a850e0"), pid = 14 };
        PropVariant pv;
        store.GetValue(ref key, out pv);
        return pv.pwszVal != IntPtr.Zero ? Marshal.PtrToStringUni(pv.pwszVal) : "";
    }

    public static string RestoreRealSpeaker() {
        var enumObj = (IMMDeviceEnumerator)(new MMDeviceEnumerator());
        IMMDeviceCollection col;
        enumObj.EnumAudioEndpoints(0, 1, out col);
        uint count;
        col.GetCount(out count);
        string chosenId = null;
        string chosenName = null;
        for (uint i = 0; i < count; i++) {
            IMMDevice dev;
            col.Item(i, out dev);
            string id;
            dev.GetId(out id);
            string name = GetName(dev);
            string u = name.ToUpperInvariant();
            if (!u.Contains("CABLE") && !u.Contains("VB-AUDIO") && !u.Contains("VOICEMEETER")) {
                if (chosenId == null || u.Contains("HEADPHONE") || u.Contains("SPEAKER") || u.Contains("REALTEK")) {
                    chosenId = id;
                    chosenName = name;
                    if (u.Contains("HEADPHONE")) break;
                }
            }
        }
        if (chosenId != null) {
            var pc = (IPolicyConfig)(new PolicyConfigClient());
            pc.SetDefaultEndpoint(chosenId, 0);
            pc.SetDefaultEndpoint(chosenId, 1);
            pc.SetDefaultEndpoint(chosenId, 2);
        }
        return chosenName ?? "";
    }
}
'@
Add-Type -TypeDefinition $cs
[AudioHelper]::RestoreRealSpeaker()
"""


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

    # Sort physical mics by Microphone/Headset first; outputs by CABLE Input first
    inputs.sort(key=lambda d: (0 if ("MICROPHONE" in d.name.upper() or "HEADSET" in d.name.upper()) else 1, d.name))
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
    try:
        _, out_idx = sd.default.device
        if out_idx is not None and out_idx >= 0:
            return str(sd.query_devices(out_idx)["name"])
    except Exception:
        pass
    return ""


def refresh_portaudio() -> None:
    """Safely re-initialize PortAudio to pick up newly plugged/installed devices."""
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass


def is_windows_default_output_virtual() -> bool:
    """Return True if Windows default playback device is stuck on VB-Cable."""
    return _is_virtual_name(get_windows_default_output_name())


def restore_windows_speaker_default() -> str:
    """Restore Windows default playback endpoint to real speakers/headphones."""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", _RESTORE_SPEAKER_PS],
        capture_output=True,
        text=True,
        timeout=15,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return res.stdout.strip()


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
        """Start low-latency audio routing with feedback-loop protection."""
        self.stop()
        self.last_error = None
        self.underruns = 0
        self.monitor_enabled = monitor_enabled
        self.block_ms = (block_size / SAMPLE_RATE) * 1000.0
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._mon_buf = np.zeros(0, dtype=np.float32)
        self._out_primed = False
        self._mon_primed = False
        self._last_out_sample = 0.0
        self._last_mon_sample = 0.0

        in_info = sd.query_devices(input_device)
        out_info = sd.query_devices(output_device)
        if _is_virtual_name(in_info["name"]) and _is_virtual_name(out_info["name"]):
            raise ValueError(
                "Input and Output are both set to a Virtual Cable, which causes a feedback loop. "
                "Select your real Microphone as Input."
            )

        while not self._in_queue.empty():
            try:
                self._in_queue.get_nowait()
            except queue.Empty:
                break

        self.running = True
        self._worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._worker_thread.start()

        in_ch = min(2, max(1, int(in_info["max_input_channels"])))
        out_ch = min(2, max(1, int(out_info["max_output_channels"])))
        prebuffer_samples = block_size * 4  # 40 ms jitter shield absorbs WASAPI burst timing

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

        def _drain(buf_attr: str, primed_attr: str, last_attr: str, frames: int) -> np.ndarray:
            with self._buf_lock:
                buf: np.ndarray = getattr(self, buf_attr)
                primed: bool = getattr(self, primed_attr)
                if not primed:
                    if len(buf) < prebuffer_samples:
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
            chunk = _drain("_mon_buf", "_mon_primed", "_last_mon_sample", frames)
            outdata[:] = chunk[:, None] if outdata.shape[1] == 1 else np.repeat(chunk[:, None], outdata.shape[1], axis=1)

        def _open_and_start(in_dev: int, out_dev: int, mon_dev: int | None, lat: str) -> None:
            in_i = sd.query_devices(in_dev)
            out_i = sd.query_devices(out_dev)
            ic = min(2, max(1, int(in_i["max_input_channels"])))
            oc = min(2, max(1, int(out_i["max_output_channels"])))
            self._in_stream = sd.InputStream(
                device=in_dev, samplerate=SAMPLE_RATE, channels=ic, dtype="float32",
                blocksize=block_size, latency=lat, callback=_in_cb,
            )
            self._out_stream = sd.OutputStream(
                device=out_dev, samplerate=SAMPLE_RATE, channels=oc, dtype="float32",
                blocksize=block_size, latency=lat, callback=_out_cb,
            )
            if mon_dev is not None and mon_dev != out_dev:
                mi = sd.query_devices(mon_dev)
                mc = min(2, max(1, int(mi["max_output_channels"])))
                self._mon_stream = sd.OutputStream(
                    device=mon_dev, samplerate=SAMPLE_RATE, channels=mc, dtype="float32",
                    blocksize=block_size, latency=lat, callback=_mon_cb,
                )
                self._mon_stream.start()
            self._out_stream.start()
            self._in_stream.start()

        def _find_directsound_match(dev_idx: int | None, is_input: bool) -> int | None:
            if dev_idx is None:
                return None
            target = sd.query_devices(dev_idx)["name"].upper()
            hostapis = {i: a["name"] for i, a in enumerate(sd.query_hostapis())}
            for idx, d in enumerate(sd.query_devices()):
                if "DirectSound" in hostapis.get(d["hostapi"], ""):
                    if is_input and d["max_input_channels"] > 0 and target[:16] in d["name"].upper():
                        return idx
                    if not is_input and d["max_output_channels"] > 0 and target[:16] in d["name"].upper():
                        return idx
            return dev_idx

        last_exc: Exception | None = None
        attempts = [
            (input_device, output_device, monitor_device, "low"),
            (input_device, output_device, monitor_device, "high"),
            (
                _find_directsound_match(input_device, True) or input_device,
                _find_directsound_match(output_device, False) or output_device,
                _find_directsound_match(monitor_device, False),
                "low",
            ),
        ]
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

    def _process_loop(self) -> None:
        max_buf = int(SAMPLE_RATE * 0.28)  # Keep latency tightly bounded (<280 ms)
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

            # Lightweight 24-band spectrum for live UI visualizer
            if len(out) >= 256:
                spec = np.abs(np.fft.rfft(out[:256] * np.hanning(256)))[1:73]
                bands = spec.reshape(24, 3).mean(axis=1)
                norm = np.clip(np.log10(bands + 1.0) * 1.4, 0.0, 1.0)
                self.spectrum = [round(float(v), 3) for v in norm]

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
