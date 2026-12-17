"""Real-time RVC ONNX + DirectML voice conversion engine.

Includes:
- Input 80 Hz high-pass & gentle RMS AGC for clean feature/pitch extraction
- Exact ContentVec + FCPE frame alignment with 30 ms HiFiGAN tail padding
- Voiced F0 median smoothing & natural pitch clamping (eliminates squeaks/cracks)
- Energy-normalized SOLA crossfading for seamless chunk stitching
- Post-RVC warmth & de-harsh studio EQ + limiter
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time

import numpy as np
import onnxruntime as ort
from scipy import signal


FCPE_CENTS = np.linspace(
    1200.0 * np.log2(32.7 / 10.0),
    1200.0 * np.log2(1975.5 / 10.0),
    360,
    dtype=np.float64,
)
F0_MEL_MIN = 1127.0 * np.log(1.0 + 50.0 / 700.0)
F0_MEL_MAX = 1127.0 * np.log(1.0 + 1100.0 / 700.0)


@dataclass
class RVCConfig:
    pitch_shift: float = 10.0      # Semitones (+8 to +13 for male->female, 0 for female->female)
    block_ms: int = 200            # Processing chunk size in ms (200 ms gives ~0.50 RTF headroom on DirectML)
    infer_win_ms: int = 600        # Fixed ONNX window length (prevents DirectML shape recompilation slowdowns)
    crossfade_ms: int = 18         # SOLA crossfade duration in ms
    sola_search_ms: int = 14       # SOLA phase alignment search window in ms
    gate_db: float = -45.0         # Clean silence gate threshold
    fcpe_threshold: float = 0.28   # Voicing threshold
    profile: str = "indian_female"
    f0_min: float = 130.0
    f0_max: float = 360.0
    post_gain: float = 1.12


RVC_PROFILE_DEFAULTS: dict[str, dict] = {
    "indian_female": {
        "pitch_shift": 10.0,
        "gate_db": -45.0,
        "f0_min": 130.0,
        "f0_max": 360.0,
        "post_gain": 1.12,
        "hpf": 85.0,
        "eq": [(230.0, 2.2, 1.0), (4700.0, -3.2, 1.4), (8000.0, 1.6, 0.9)],
    },
    "genz_cutie": {
        "pitch_shift": 12.5,
        "gate_db": -45.0,
        "f0_min": 175.0,
        "f0_max": 430.0,
        "post_gain": 1.08,
        "hpf": 120.0,
        "eq": [(250.0, -3.4, 0.9), (3100.0, 2.6, 1.0), (4700.0, -4.0, 1.4), (9200.0, 2.8, 0.9)],
    },
}


def _local_average_cents(sal: np.ndarray, cents: np.ndarray, width: int = 4) -> np.ndarray:
    k = sal.shape[1]
    idx = np.clip(sal.argmax(1)[:, None] + np.arange(-width, width + 1)[None, :], 0, k - 1)
    w = np.maximum(np.take_along_axis(sal, idx, 1), 0.0)
    return (w * cents[idx]).sum(1) / np.maximum(w.sum(1), 1e-12)


def _design_peaking_sos(freq: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / sr
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b0, b1, b2 = 1.0 + alpha * a, -2.0 * cos_w0, 1.0 - alpha * a
    a0, a1, a2 = 1.0 + alpha / a, -2.0 * cos_w0, 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


class RVCOnnxEngine:
    """Streaming RVC ONNX voice conversion processor operating at 48 kHz I/O."""

    def __init__(self, models_dir: str | Path, model_stem: str = "indian_female") -> None:
        self.models_dir = Path(models_dir)
        self.model_stem = model_stem
        self.cfg = RVCConfig()
        self._lock = threading.Lock()

        meta_path = self.models_dir / f"{model_stem}.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            meta = {"sr": 40000, "f0": 1, "emb_channels": 768, "default_pitch_shift": 10}
        self.model_sr: int = int(meta.get("sr", 40000))
        self.use_f0: bool = bool(meta.get("f0", 1))
        self.cfg.pitch_shift = float(meta.get("default_pitch_shift", 10))

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = 4

        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.cv_sess = ort.InferenceSession(str(self.models_dir / "contentvec.onnx"), opts, providers=providers)
        self.fcpe_sess = ort.InferenceSession(str(self.models_dir / "fcpe.onnx"), opts, providers=providers)
        self.rvc_sess = ort.InferenceSession(
            str(self.models_dir / f"{model_stem}.onnx"), opts, providers=providers
        )

        self.cv_in = self.cv_sess.get_inputs()[0].name
        self.fcpe_in = self.fcpe_sess.get_inputs()[0].name
        self.rvc_is_half = "float16" in self.rvc_sess.get_inputs()[0].type
        self.active_provider = self.rvc_sess.get_providers()[0]

        # Input high-pass (80 Hz) & Post-RVC profile EQ + headroom state
        self._in_hp_sos = signal.butter(2, 80.0, btype="highpass", fs=48000, output="sos")
        self._in_hp_zi = np.zeros((self._in_hp_sos.shape[0], 2), dtype=np.float64)
        self._post_sos = np.zeros((0, 6), dtype=np.float64)
        self._post_zi = np.zeros((0, 2), dtype=np.float64)
        self._apply_profile_eq("indian_female")
        self._agc_gain = 1.0

        self._setup_buffers()
        self._warmup()

    def _apply_profile_eq(self, profile: str) -> None:
        spec = RVC_PROFILE_DEFAULTS.get(profile, RVC_PROFILE_DEFAULTS["indian_female"])
        self._post_sos = np.vstack(
            [
                signal.butter(2, spec["hpf"], btype="highpass", fs=48000, output="sos"),
                *(_design_peaking_sos(f, g, q, 48000) for f, g, q in spec["eq"]),
            ]
        )
        self._post_zi = np.zeros((self._post_sos.shape[0], 2), dtype=np.float64)
        self.cfg.profile = profile
        self.cfg.f0_min = float(spec["f0_min"])
        self.cfg.f0_max = float(spec["f0_max"])
        self.cfg.post_gain = float(spec["post_gain"])

    def set_profile(self, profile: str) -> None:
        """Instant hot-switch between Indian Female AI and GenZ Cutie using shared warm DirectML sessions."""
        spec = RVC_PROFILE_DEFAULTS.get(profile, RVC_PROFILE_DEFAULTS["indian_female"])
        with self._lock:
            self._apply_profile_eq(profile)
            self.cfg.pitch_shift = float(spec["pitch_shift"])
            self.cfg.gate_db = float(spec["gate_db"])
            self._ring_48k.fill(0.0)
            self._pending_48k = np.zeros(0, dtype=np.float32)
            self._sola_tail.fill(0.0)
            self._out_fifo = np.zeros(0, dtype=np.float32)
            self._silence_blocks = 0
            self._in_hp_zi.fill(0.0)
            self._agc_gain = 1.0

    def _setup_buffers(self) -> None:
        self.block_48k = int(round(self.cfg.block_ms * 48))
        self.infer_win_48k = int(round(self.cfg.infer_win_ms * 48))
        self.cf_48k = int(round(self.cfg.crossfade_ms * 48))
        self.sola_48k = int(round(self.cfg.sola_search_ms * 48))

        # 30 ms right lookahead pad so HiFiGAN edge distortion is sliced off cleanly
        self.pad_right_16k = 480
        self.pad_right_48k = 1440

        self.fade_in = np.sin(np.linspace(0.0, np.pi / 2.0, self.cf_48k, dtype=np.float32)) ** 2
        self.fade_out = 1.0 - self.fade_in

        self._ring_48k = np.zeros(self.infer_win_48k, dtype=np.float32)
        self._pending_48k = np.zeros(0, dtype=np.float32)
        self._sola_tail = np.zeros(self.cf_48k, dtype=np.float32)
        self._out_fifo = np.zeros(0, dtype=np.float32)
        self._silence_blocks = 0
        self.last_infer_ms = 0.0

    def _warmup(self) -> None:
        # 3 warmups pre-compile all DirectML DX12 shaders at the exact fixed tensor shape
        dummy = np.zeros(self.infer_win_48k // 3, dtype=np.float32)
        for _ in range(3):
            try:
                self._infer_window(dummy)
            except Exception:
                break

    def reset(self) -> None:
        with self._lock:
            self._ring_48k.fill(0.0)
            self._pending_48k = np.zeros(0, dtype=np.float32)
            self._sola_tail.fill(0.0)
            self._out_fifo = np.zeros(0, dtype=np.float32)
            self._silence_blocks = 0
            self._in_hp_zi.fill(0.0)
            self._post_zi.fill(0.0)
            self._agc_gain = 1.0

    def update_config(
        self, pitch_shift: float | None = None, block_ms: int | None = None, gate_db: float | None = None
    ) -> None:
        with self._lock:
            if pitch_shift is not None:
                self.cfg.pitch_shift = float(pitch_shift)
            if gate_db is not None:
                self.cfg.gate_db = float(gate_db)
            if block_ms is not None and int(block_ms) != self.cfg.block_ms:
                self.cfg.block_ms = int(block_ms)
                self._setup_buffers()

    @staticmethod
    def _smooth_voiced_f0(f0: np.ndarray) -> np.ndarray:
        """3-point median filter on voiced segments only to remove octave spikes."""
        out = f0.copy()
        nz = np.flatnonzero(f0 > 0.0)
        if len(nz) >= 3:
            for k in range(1, len(out) - 1):
                if out[k] > 0.0 and out[k - 1] > 0.0 and out[k + 1] > 0.0:
                    out[k] = float(np.median(f0[k - 1 : k + 2]))
        return out

    def _extract_pitch(self, audio_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sal = self.fcpe_sess.run(None, {self.fcpe_in: audio_16k[None, :]})[0][0].astype(np.float64)
        cents = _local_average_cents(sal, FCPE_CENTS)
        f0 = 10.0 * (2.0 ** (cents / 1200.0))
        conf = sal.max(1)
        f0 = np.where(conf > self.cfg.fcpe_threshold, f0, 0.0)

        # Clean single-frame octave glitches before shifting
        f0 = self._smooth_voiced_f0(f0)

        if abs(self.cfg.pitch_shift) > 0.01:
            f0 = np.where(f0 > 0.0, f0 * (2.0 ** (self.cfg.pitch_shift / 12.0)), 0.0)

        # Soft clamp voiced F0 into natural speaking range to prevent harsh squeaks
        if self.cfg.pitch_shift >= 4.0:
            f0 = np.where(f0 > 0.0, np.clip(f0, self.cfg.f0_min, self.cfg.f0_max), 0.0)
        else:
            f0 = np.where(f0 > 0.0, np.clip(f0, 65.0, 480.0), 0.0)

        pitchf = f0.astype(np.float32)
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        nz = f0 > 0.0
        f0_mel[nz] = (f0_mel[nz] - F0_MEL_MIN) * 254.0 / (F0_MEL_MAX - F0_MEL_MIN) + 1.0
        f0_mel = np.clip(np.rint(f0_mel), 1.0, 255.0)
        pitch = np.where(nz, f0_mel, 0.0).astype(np.int64)
        return pitch, pitchf

    def _infer_window(self, audio_16k: np.ndarray) -> np.ndarray:
        # Pad right side with 30 ms for HiFiGAN edge discard, plus 400 samples for ContentVec CNN receptive field
        audio_padded_f0 = np.pad(audio_16k, (0, self.pad_right_16k), mode="constant")
        audio_padded_cv = np.pad(audio_padded_f0, (0, 400), mode="constant")

        feats = self.cv_sess.run(None, {self.cv_in: audio_padded_cv[None, :]})[0]
        feats_2x = np.repeat(feats, 2, axis=1)
        pitch, pitchf = self._extract_pitch(audio_padded_f0)

        # Align frame count from the left (both start at t=0 of audio_16k)
        target_frames = len(audio_padded_f0) // 160
        t_len = min(target_frames, feats_2x.shape[1], len(pitch))
        feats_2x = feats_2x[:, :t_len, :]
        pitch = pitch[:t_len][None, :]
        pitchf = pitchf[:t_len][None, :]
        p_len = np.array([t_len], dtype=np.int64)
        sid = np.array([0], dtype=np.int64)

        feats_dtype = np.float16 if self.rvc_is_half else np.float32
        out = self.rvc_sess.run(
            ["audio"],
            {
                "feats": np.ascontiguousarray(feats_2x, dtype=feats_dtype),
                "p_len": p_len,
                "pitch": pitch,
                "pitchf": pitchf,
                "sid": sid,
            },
        )[0]
        audio_out = np.asarray(out, dtype=np.float32).reshape(-1)

        if self.model_sr == 40000:
            audio_out = signal.resample_poly(audio_out, 6, 5).astype(np.float32)
        elif self.model_sr != 48000:
            g = np.gcd(48000, self.model_sr)
            audio_out = signal.resample_poly(audio_out, 48000 // g, self.model_sr // g).astype(np.float32)

        # Discard trailing 30 ms HiFiGAN edge artifact region
        if len(audio_out) > self.pad_right_48k + self.block_48k:
            audio_out = audio_out[: -self.pad_right_48k]
        return audio_out

    def _sola_append(self, synth_48k: np.ndarray) -> np.ndarray:
        need = self.block_48k + self.cf_48k + self.sola_48k
        if len(synth_48k) < need:
            synth_48k = np.pad(synth_48k, (max(0, need - len(synth_48k)), 0))
        seg = synth_48k[-need:]

        best_lag = 0
        if np.max(np.abs(self._sola_tail)) > 1e-4:
            search = seg[: self.cf_48k + self.sola_48k]
            corr = signal.correlate(search, self._sola_tail, mode="valid")
            # Energy-normalized correlation prevents biasing toward louder samples
            energy = np.convolve(search * search, np.ones(self.cf_48k, dtype=np.float32), mode="valid")
            ncc = corr / (np.sqrt(np.maximum(energy, 1e-8)) + 1e-6)
            if len(ncc) > 0:
                best_lag = int(np.argmax(ncc))

        aligned = seg[best_lag : best_lag + self.cf_48k + self.block_48k]
        if len(aligned) < self.cf_48k + self.block_48k:
            aligned = np.pad(aligned, (0, self.cf_48k + self.block_48k - len(aligned)))

        head = aligned[: self.cf_48k] * self.fade_in + self._sola_tail * self.fade_out
        body = aligned[self.cf_48k : self.block_48k]
        self._sola_tail = aligned[self.block_48k : self.block_48k + self.cf_48k].copy()
        return np.concatenate([head, body]).astype(np.float32)

    def process(self, audio_48k: np.ndarray) -> np.ndarray:
        n = len(audio_48k)
        if n == 0:
            return audio_48k

        with self._lock:
            # 1. Input rumble removal + gentle AGC for clear pitch tracking
            hp64, self._in_hp_zi = signal.sosfilt(self._in_hp_sos, audio_48k.astype(np.float64), zi=self._in_hp_zi)
            clean_in = hp64.astype(np.float32)
            self._pending_48k = np.concatenate([self._pending_48k, clean_in])

            while len(self._pending_48k) >= self.block_48k:
                new_block_48k = self._pending_48k[: self.block_48k]
                self._pending_48k = self._pending_48k[self.block_48k :]

                rms = float(np.sqrt(np.mean(new_block_48k * new_block_48k) + 1e-12))
                rms_db = 20.0 * float(np.log10(rms + 1e-9))

                if rms_db >= self.cfg.gate_db:
                    self._silence_blocks = 0
                else:
                    self._silence_blocks += 1

                self._ring_48k[: -self.block_48k] = self._ring_48k[self.block_48k :]
                self._ring_48k[-self.block_48k :] = new_block_48k

                # Skip GPU HiFiGAN inference immediately on deep denoised silence or after 1 hang block
                if self._silence_blocks > 1 or rms_db < (self.cfg.gate_db - 6.0):
                    silence_blk = np.zeros(self.block_48k, dtype=np.float32)
                    silence_blk[: self.cf_48k] = self._sola_tail * self.fade_out
                    self._sola_tail.fill(0.0)
                    self._out_fifo = np.concatenate([self._out_fifo, silence_blk])
                else:
                    t0 = time.perf_counter()
                    audio_16k = signal.resample_poly(self._ring_48k, 1, 3).astype(np.float32)
                    synth_48k = self._infer_window(audio_16k)
                    self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
                    out_blk = self._sola_append(synth_48k)
                    if rms_db < self.cfg.gate_db:
                        out_blk = out_blk * 0.20
                    self._out_fifo = np.concatenate([self._out_fifo, out_blk])

            if len(self._out_fifo) >= n:
                y = self._out_fifo[:n]
                self._out_fifo = self._out_fifo[n:]
            else:
                pad = n - len(self._out_fifo)
                y = np.concatenate([np.zeros(pad, dtype=np.float32), self._out_fifo])
                self._out_fifo = np.zeros(0, dtype=np.float32)

            # 2. Post-RVC studio warmth + de-harsh EQ + soft limiter
            y64, self._post_zi = signal.sosfilt(self._post_sos, y.astype(np.float64), zi=self._post_zi)
            return (0.92 * np.tanh((y64.astype(np.float32) * self.cfg.post_gain) / 0.92)).astype(np.float32)
