"""Real-time RVC ONNX + DirectML voice conversion engine with SOLA overlap-add.

Runs ContentVec, FCPE pitch extraction, and RVC v1/v2 ONNX synthesis on
DirectML (Intel Arc / AMD / NVIDIA GPU) with automatic CPU fallback, using
zero PyTorch dependencies at runtime.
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
    pitch_shift: float = 10.0      # Semitones (+9 to +12 for male->female, 0 for female->female)
    block_ms: int = 160            # Processing chunk size in ms (120-240 ms)
    context_ms: int = 480          # Past audio context in ms
    crossfade_ms: int = 15         # SOLA crossfade duration in ms
    sola_search_ms: int = 10       # SOLA phase alignment search window in ms
    gate_db: float = -45.0         # Silence skip gate (saves GPU when not speaking)
    fcpe_threshold: float = 0.28   # Voicing threshold


def _local_average_cents(sal: np.ndarray, cents: np.ndarray, width: int = 4) -> np.ndarray:
    k = sal.shape[1]
    idx = np.clip(sal.argmax(1)[:, None] + np.arange(-width, width + 1)[None, :], 0, k - 1)
    w = np.maximum(np.take_along_axis(sal, idx, 1), 0.0)
    return (w * cents[idx]).sum(1) / np.maximum(w.sum(1), 1e-12)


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

        self._setup_buffers()
        self._warmup()

    def _setup_buffers(self) -> None:
        # 16 kHz internal analysis rates; 48 kHz external I/O rate
        self.block_16k = int(round(self.cfg.block_ms * 16))
        self.ctx_16k = int(round(self.cfg.context_ms * 16))
        self.pad_16k = 1600  # 100 ms trailing pad for clean edge frames
        self.total_16k = self.ctx_16k + self.block_16k + self.pad_16k

        self.block_48k = int(round(self.cfg.block_ms * 48))
        self.cf_48k = int(round(self.cfg.crossfade_ms * 48))
        self.sola_48k = int(round(self.cfg.sola_search_ms * 48))
        self.fade_in = np.sin(np.linspace(0.0, np.pi / 2.0, self.cf_48k, dtype=np.float32)) ** 2
        self.fade_out = 1.0 - self.fade_in

        self._ring_16k = np.zeros(self.ctx_16k + self.block_16k, dtype=np.float32)
        self._pending_16k = np.zeros(0, dtype=np.float32)
        self._sola_tail = np.zeros(self.cf_48k, dtype=np.float32)
        self._out_fifo = np.zeros(0, dtype=np.float32)
        self._silence_blocks = 0
        self.last_infer_ms = 0.0

    def _warmup(self) -> None:
        """Warm up DirectML shader compilation so first spoken words have no stall."""
        dummy = np.zeros(self.ctx_16k + self.block_16k, dtype=np.float32)
        try:
            self._infer_window(dummy)
        except Exception:
            pass

    def reset(self) -> None:
        with self._lock:
            self._ring_16k.fill(0.0)
            self._pending_16k = np.zeros(0, dtype=np.float32)
            self._sola_tail.fill(0.0)
            self._out_fifo = np.zeros(0, dtype=np.float32)
            self._silence_blocks = 0

    def update_config(self, pitch_shift: float | None = None, block_ms: int | None = None, gate_db: float | None = None) -> None:
        with self._lock:
            if pitch_shift is not None:
                self.cfg.pitch_shift = float(pitch_shift)
            if gate_db is not None:
                self.cfg.gate_db = float(gate_db)
            if block_ms is not None and int(block_ms) != self.cfg.block_ms:
                self.cfg.block_ms = int(block_ms)
                self._setup_buffers()

    def _extract_pitch(self, audio_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sal = self.fcpe_sess.run(None, {self.fcpe_in: audio_16k[None, :]})[0][0].astype(np.float64)
        cents = _local_average_cents(sal, FCPE_CENTS)
        f0 = 10.0 * (2.0 ** (cents / 1200.0))
        conf = sal.max(1)
        f0 = np.where(conf > self.cfg.fcpe_threshold, f0, 0.0)

        if abs(self.cfg.pitch_shift) > 0.01:
            f0 = np.where(f0 > 0.0, f0 * (2.0 ** (self.cfg.pitch_shift / 12.0)), 0.0)

        pitchf = f0.astype(np.float32)
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        nz = f0 > 0.0
        f0_mel[nz] = (f0_mel[nz] - F0_MEL_MIN) * 254.0 / (F0_MEL_MAX - F0_MEL_MIN) + 1.0
        f0_mel = np.clip(np.rint(f0_mel), 1.0, 255.0)
        pitch = np.where(nz, f0_mel, 0.0).astype(np.int64)
        return pitch, pitchf

    def _infer_window(self, audio_16k: np.ndarray) -> np.ndarray:
        """Run ContentVec + FCPE + RVC ONNX on a 16 kHz buffer and return 48 kHz audio."""
        # ContentVec feature extraction (50 Hz frames)
        wav_norm = audio_16k
        feats = self.cv_sess.run(None, {self.cv_in: wav_norm[None, :]})[0]
        # Upsample 2x along time axis to 100 Hz (10 ms hop)
        feats_2x = np.repeat(feats, 2, axis=1)

        pitch, pitchf = self._extract_pitch(audio_16k)

        t_len = min(feats_2x.shape[1], len(pitch))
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

        # Resample from model_sr (e.g., 40 kHz) to 48 kHz
        if self.model_sr == 40000:
            audio_out = signal.resample_poly(audio_out, 6, 5).astype(np.float32)
        elif self.model_sr != 48000:
            g = np.gcd(48000, self.model_sr)
            audio_out = signal.resample_poly(audio_out, 48000 // g, self.model_sr // g).astype(np.float32)
        return np.clip(audio_out, -0.98, 0.98)

    def _sola_append(self, synth_48k: np.ndarray) -> np.ndarray:
        """Align new synthesized block with previous tail using SOLA cross-correlation."""
        need = self.block_48k + self.cf_48k + self.sola_48k
        if len(synth_48k) < need:
            synth_48k = np.pad(synth_48k, (max(0, need - len(synth_48k)), 0))
        seg = synth_48k[-need:]

        # Find lag in [0, sola_48k] maximizing correlation between _sola_tail and seg[lag : lag+cf_48k]
        best_lag = 0
        if np.max(np.abs(self._sola_tail)) > 1e-4:
            corr = signal.correlate(seg[: self.cf_48k + self.sola_48k], self._sola_tail, mode="valid")
            if len(corr) > 0:
                best_lag = int(np.argmax(corr))

        aligned = seg[best_lag : best_lag + self.cf_48k + self.block_48k]
        if len(aligned) < self.cf_48k + self.block_48k:
            aligned = np.pad(aligned, (0, self.cf_48k + self.block_48k - len(aligned)))

        head = aligned[: self.cf_48k] * self.fade_in + self._sola_tail * self.fade_out
        body = aligned[self.cf_48k : self.block_48k]
        self._sola_tail = aligned[self.block_48k : self.block_48k + self.cf_48k].copy()
        return np.concatenate([head, body]).astype(np.float32)

    def process(self, audio_48k: np.ndarray) -> np.ndarray:
        """Accept 48 kHz mono float32 chunk and return same-length 48 kHz converted audio."""
        n = len(audio_48k)
        if n == 0:
            return audio_48k

        with self._lock:
            audio_16k = signal.resample_poly(audio_48k, 1, 3).astype(np.float32)
            self._pending_16k = np.concatenate([self._pending_16k, audio_16k])

            while len(self._pending_16k) >= self.block_16k:
                new_block = self._pending_16k[: self.block_16k]
                self._pending_16k = self._pending_16k[self.block_16k :]

                # Shift 16 kHz context ring buffer
                self._ring_16k[: -self.block_16k] = self._ring_16k[self.block_16k :]
                self._ring_16k[-self.block_16k :] = new_block

                # Check RMS over active block + short tail to skip GPU on silence
                rms_db = 20.0 * float(np.log10(np.sqrt(np.mean(new_block * new_block) + 1e-12) + 1e-9))
                if rms_db < self.cfg.gate_db:
                    self._silence_blocks += 1
                else:
                    self._silence_blocks = 0

                if self._silence_blocks > 2:
                    # Smoothly decay SOLA tail to silence, skip neural inference
                    silence_blk = np.zeros(self.block_48k, dtype=np.float32)
                    silence_blk[: self.cf_48k] = self._sola_tail * self.fade_out
                    self._sola_tail.fill(0.0)
                    self._out_fifo = np.concatenate([self._out_fifo, silence_blk])
                else:
                    t0 = time.perf_counter()
                    synth_48k = self._infer_window(self._ring_16k)
                    self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
                    out_blk = self._sola_append(synth_48k)
                    self._out_fifo = np.concatenate([self._out_fifo, out_blk])

            if len(self._out_fifo) >= n:
                y = self._out_fifo[:n]
                self._out_fifo = self._out_fifo[n:]
            else:
                pad = n - len(self._out_fifo)
                y = np.concatenate([np.zeros(pad, dtype=np.float32), self._out_fifo])
                self._out_fifo = np.zeros(0, dtype=np.float32)
            return y
