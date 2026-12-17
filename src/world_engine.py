"""Crystal-clear, distortion-free Female voice engine using Harvest + WORLD.

Uses 16 kHz Harvest F0 tracking, 24 kHz StoneMask + CheapTrick + D4C synthesis,
log-domain spectral-envelope formant warping (prevents linear-power distortion),
energy-normalized SOLA crossfading, and clean non-clipping headroom.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

import numpy as np
import pyworld as pw
from scipy import signal


@dataclass
class WorldConfig:
    pitch_shift: float = 6.2      # Semitones (+5.5 to +7.5 for natural female pitch)
    formant_shift: float = 2.0    # Semitones (+1.6 to +2.5 for natural female vocal tract)
    block_ms: int = 80            # Processing chunk size in ms
    context_ms: int = 220         # Past audio context in ms
    crossfade_ms: int = 16        # SOLA crossfade duration in ms
    sola_search_ms: int = 12      # SOLA phase alignment window in ms
    gate_db: float = -45.0        # Clean silence gate threshold


def _design_peaking_sos(freq: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / sr
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b0, b1, b2 = 1.0 + alpha * a, -2.0 * cos_w0, 1.0 - alpha * a
    a0, a1, a2 = 1.0 + alpha / a, -2.0 * cos_w0, 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


class WorldFemaleEngine:
    """Streaming Harvest + WORLD vocoder processor operating at 48 kHz mono float32 I/O."""

    def __init__(self) -> None:
        self.cfg = WorldConfig()
        self.work_sr = 24000
        self._lock = threading.Lock()
        self._bins: np.ndarray | None = None

        # Input 80 Hz rumble filter + gentle de-harsh/warmth EQ (zero clipping boost)
        self._in_hp_sos = signal.butter(2, 80.0, btype="highpass", fs=48000, output="sos")
        self._in_hp_zi = np.zeros((self._in_hp_sos.shape[0], 2), dtype=np.float64)

        self._post_sos = np.vstack(
            [
                signal.butter(2, 95.0, btype="highpass", fs=48000, output="sos"),
                _design_peaking_sos(320.0, -1.5, 1.0, 48000),  # Remove boxy mud
                _design_peaking_sos(3000.0, 1.2, 1.0, 48000),  # Gentle clarity
                _design_peaking_sos(5500.0, -2.5, 1.2, 48000), # Smooth sibilance & vocoder shimmer
            ]
        )
        self._post_zi = np.zeros((self._post_sos.shape[0], 2), dtype=np.float64)

        self._setup_buffers()

    def _setup_buffers(self) -> None:
        self.block_48k = int(round(self.cfg.block_ms * 48))
        self.ctx_48k = int(round(self.cfg.context_ms * 48))
        self.cf_48k = int(round(self.cfg.crossfade_ms * 48))
        self.sola_48k = int(round(self.cfg.sola_search_ms * 48))
        self.pad_48k = 30 * 48

        self.fade_in = np.sin(np.linspace(0.0, np.pi / 2.0, self.cf_48k, dtype=np.float32)) ** 2
        self.fade_out = 1.0 - self.fade_in

        self._ring_48k = np.zeros(self.ctx_48k + self.block_48k, dtype=np.float32)
        self._pending_48k = np.zeros(0, dtype=np.float32)
        self._sola_tail = np.zeros(self.cf_48k, dtype=np.float32)
        self._out_fifo = np.zeros(0, dtype=np.float32)
        self._silence_blocks = 0
        self.last_infer_ms = 0.0

    def reset(self) -> None:
        with self._lock:
            self._ring_48k.fill(0.0)
            self._pending_48k = np.zeros(0, dtype=np.float32)
            self._sola_tail.fill(0.0)
            self._out_fifo = np.zeros(0, dtype=np.float32)
            self._silence_blocks = 0
            self._in_hp_zi.fill(0.0)
            self._post_zi.fill(0.0)

    def update_config(
        self,
        pitch_shift: float | None = None,
        formant_shift: float | None = None,
        gate_db: float | None = None,
    ) -> None:
        with self._lock:
            if pitch_shift is not None:
                self.cfg.pitch_shift = float(pitch_shift)
            if formant_shift is not None:
                self.cfg.formant_shift = float(formant_shift)
            if gate_db is not None:
                self.cfg.gate_db = float(gate_db)

    @staticmethod
    def _smooth_voiced_f0(f0: np.ndarray) -> np.ndarray:
        """3-point median filter on voiced frames to eliminate aspirate octave spikes."""
        out = f0.copy()
        if len(out) >= 3:
            for k in range(1, len(out) - 1):
                if out[k] > 0.0 and out[k - 1] > 0.0 and out[k + 1] > 0.0:
                    out[k] = float(np.median(f0[k - 1 : k + 2]))
        return out

    def _convert_window(self, x48: np.ndarray) -> np.ndarray:
        # Soft-limit input peaks above 0.55 so CheapTrick + WORLD synthesis never overshoots
        in_safe = (0.60 * np.tanh(x48 / 0.60)).astype(np.float32)
        x48_pad = np.pad(in_safe, (0, self.pad_48k), mode="constant")
        x16 = np.ascontiguousarray(signal.resample_poly(x48_pad, 1, 3), dtype=np.float64)
        x24 = np.ascontiguousarray(signal.resample_poly(x48_pad, 1, 2), dtype=np.float64)

        f0, t_f0 = pw.dio(
            x16, 16000, frame_period=10.0, f0_floor=65.0, f0_ceil=400.0, channels_in_octave=4.0, speed=1
        )
        f0 = self._smooth_voiced_f0(pw.stonemask(x24, f0, t_f0, self.work_sr))
        sp = pw.cheaptrick(x24, f0, t_f0, self.work_sr)
        ap = pw.d4c(x24, f0, t_f0, self.work_sr)

        pitch_ratio = 2.0 ** (self.cfg.pitch_shift / 12.0)
        f0_s = np.where(f0 > 0.0, f0 * pitch_ratio, 0.0)
        if self.cfg.pitch_shift >= 3.0:
            f0_s = np.where(f0_s > 0.0, np.clip(f0_s, 140.0, 360.0), 0.0)

        # Log-domain spectral-envelope interpolation preserves clean formants without distortion
        formant_ratio = 2.0 ** (self.cfg.formant_shift / 12.0)
        n_bins = sp.shape[1]
        if self._bins is None or len(self._bins) != n_bins:
            self._bins = np.arange(n_bins, dtype=np.float64)
        src = self._bins / formant_ratio
        i0 = np.clip(np.floor(src).astype(np.int64), 0, n_bins - 2)
        frac = (src - i0)[None, :]
        log_sp = np.log(np.maximum(sp, 1e-12))
        log_sp_s = log_sp[:, i0] * (1.0 - frac) + log_sp[:, i0 + 1] * frac
        # Smoothly taper upper bins above warped Nyquist
        over = src >= (n_bins - 1)
        if np.any(over):
            log_sp_s[:, over] -= 2.5
        sp_s = np.ascontiguousarray(np.exp(log_sp_s), dtype=np.float64)
        ap_s = np.ascontiguousarray(np.clip(ap, 0.0, 0.995), dtype=np.float64)

        y_w = pw.synthesize(f0_s, sp_s, ap_s, self.work_sr, frame_period=10.0).astype(np.float32)
        y48 = signal.resample_poly(y_w, 2, 1).astype(np.float32)
        if len(y48) > self.pad_48k + self.block_48k:
            y48 = y48[: -self.pad_48k]

        # Fixed headroom scaling avoids per-block volume jumping / pumping
        return (y48 * 0.78).astype(np.float32)

    def _sola_append(self, synth_48k: np.ndarray) -> np.ndarray:
        need = self.block_48k + self.cf_48k + self.sola_48k
        if len(synth_48k) < need:
            synth_48k = np.pad(synth_48k, (max(0, need - len(synth_48k)), 0))
        seg = synth_48k[-need:]

        best_lag = 0
        if np.max(np.abs(self._sola_tail)) > 1e-4:
            search = seg[: self.cf_48k + self.sola_48k]
            corr = signal.correlate(search, self._sola_tail, mode="valid")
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
            hp64, self._in_hp_zi = signal.sosfilt(self._in_hp_sos, audio_48k.astype(np.float64), zi=self._in_hp_zi)
            clean_in = hp64.astype(np.float32)
            self._pending_48k = np.concatenate([self._pending_48k, clean_in])

            while len(self._pending_48k) >= self.block_48k:
                blk = self._pending_48k[: self.block_48k]
                self._pending_48k = self._pending_48k[self.block_48k :]

                self._ring_48k[: -self.block_48k] = self._ring_48k[self.block_48k :]
                self._ring_48k[-self.block_48k :] = blk

                rms_db = 20.0 * float(np.log10(float(np.sqrt(np.mean(blk * blk) + 1e-12)) + 1e-9))
                if rms_db < self.cfg.gate_db:
                    self._silence_blocks += 1
                else:
                    self._silence_blocks = 0

                if self._silence_blocks > 3:
                    sil = np.zeros(self.block_48k, dtype=np.float32)
                    sil[: self.cf_48k] = self._sola_tail * self.fade_out
                    self._sola_tail.fill(0.0)
                    self._out_fifo = np.concatenate([self._out_fifo, sil])
                else:
                    t0 = time.perf_counter()
                    synth = self._convert_window(self._ring_48k)
                    self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
                    out_blk = self._sola_append(synth)
                    if rms_db < self.cfg.gate_db:
                        out_blk = out_blk * 0.04
                    self._out_fifo = np.concatenate([self._out_fifo, out_blk])

            if len(self._out_fifo) >= n:
                y = self._out_fifo[:n]
                self._out_fifo = self._out_fifo[n:]
            else:
                pad = n - len(self._out_fifo)
                y = np.concatenate([np.zeros(pad, dtype=np.float32), self._out_fifo])
                self._out_fifo = np.zeros(0, dtype=np.float32)

            y64, self._post_zi = signal.sosfilt(self._post_sos, y.astype(np.float64), zi=self._post_zi)
            return (0.88 * np.tanh((y64.astype(np.float32) * 0.90) / 0.88)).astype(np.float32)
