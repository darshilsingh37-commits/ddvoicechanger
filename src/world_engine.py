"""Crystal-clear, word-accurate real-time Female voice engine using Harvest + WORLD.

Uses 16 kHz Harvest F0 tracking (captures soft syllables & vocal fry without
dropping voiced frames to whisper static), 24 kHz StoneMask + CheapTrick + D4C
synthesis, 80 ms chunking with 30 ms right lookahead pad, energy-normalized SOLA,
and a non-chopping soft noise gate.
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
    block_ms: int = 80            # Processing chunk size in ms (low latency + smooth)
    context_ms: int = 220         # Past audio context in ms
    crossfade_ms: int = 16        # SOLA crossfade duration in ms
    sola_search_ms: int = 12      # SOLA phase alignment window in ms
    gate_db: float = -62.0        # Gentle silence skip threshold (never chops soft words)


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

        # Input 75 Hz rumble filter + smooth output vocal presence EQ
        self._in_hp_sos = signal.butter(2, 75.0, btype="highpass", fs=48000, output="sos")
        self._in_hp_zi = np.zeros((self._in_hp_sos.shape[0], 2), dtype=np.float64)

        self._post_sos = np.vstack(
            [
                signal.butter(2, 90.0, btype="highpass", fs=48000, output="sos"),
                _design_peaking_sos(230.0, 1.8, 1.0, 48000),
                _design_peaking_sos(3300.0, 2.4, 1.1, 48000),
                _design_peaking_sos(8200.0, 1.4, 0.9, 48000),
            ]
        )
        self._post_zi = np.zeros((self._post_sos.shape[0], 2), dtype=np.float64)

        self._setup_buffers()

    def _setup_buffers(self) -> None:
        self.block_48k = int(round(self.cfg.block_ms * 48))
        self.ctx_48k = int(round(self.cfg.context_ms * 48))
        self.cf_48k = int(round(self.cfg.crossfade_ms * 48))
        self.sola_48k = int(round(self.cfg.sola_search_ms * 48))
        self.pad_48k = 30 * 48  # 30 ms right lookahead pad discarded after synthesis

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

    def _convert_window(self, x48: np.ndarray) -> np.ndarray:
        x48_pad = np.pad(x48, (0, self.pad_48k), mode="constant")
        x16 = np.ascontiguousarray(signal.resample_poly(x48_pad, 1, 3), dtype=np.float64)
        x24 = np.ascontiguousarray(signal.resample_poly(x48_pad, 1, 2), dtype=np.float64)

        # Harvest at 16 kHz preserves soft vowels & prevents whisper-static dropouts
        f0, t_f0 = pw.harvest(x16, 16000, frame_period=10.0, f0_floor=65.0, f0_ceil=400.0)
        f0 = pw.stonemask(x24, f0, t_f0, self.work_sr)
        sp = pw.cheaptrick(x24, f0, t_f0, self.work_sr)
        ap = pw.d4c(x24, f0, t_f0, self.work_sr)

        pitch_ratio = 2.0 ** (self.cfg.pitch_shift / 12.0)
        f0_s = np.where(f0 > 0.0, f0 * pitch_ratio, 0.0)
        if self.cfg.pitch_shift >= 3.0:
            f0_s = np.where(f0_s > 0.0, np.clip(f0_s, 135.0, 360.0), 0.0)

        formant_ratio = 2.0 ** (self.cfg.formant_shift / 12.0)
        n_bins = sp.shape[1]
        if self._bins is None or len(self._bins) != n_bins:
            self._bins = np.arange(n_bins, dtype=np.float64)
        src = self._bins / formant_ratio
        i0 = np.clip(np.floor(src).astype(np.int64), 0, n_bins - 2)
        frac = (src - i0)[None, :]
        sp_s = np.ascontiguousarray(sp[:, i0] * (1.0 - frac) + sp[:, i0 + 1] * frac, dtype=np.float64)
        sp_s[:, src >= n_bins - 1] *= 0.2

        y_w = pw.synthesize(f0_s, sp_s, ap, self.work_sr, frame_period=10.0).astype(np.float32)
        y48 = signal.resample_poly(y_w, 2, 1).astype(np.float32)
        if len(y48) > self.pad_48k + self.block_48k:
            y48 = y48[: -self.pad_48k]
        return y48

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

                # Use peak-based check + long 10-block (~800ms) hold so brief word pauses NEVER chop speech
                peak_db = 20.0 * float(np.log10(float(np.max(np.abs(blk))) + 1e-9))
                if peak_db < self.cfg.gate_db:
                    self._silence_blocks += 1
                else:
                    self._silence_blocks = 0

                if self._silence_blocks > 10:
                    sil = np.zeros(self.block_48k, dtype=np.float32)
                    sil[: self.cf_48k] = self._sola_tail * self.fade_out
                    self._sola_tail.fill(0.0)
                    self._out_fifo = np.concatenate([self._out_fifo, sil])
                else:
                    t0 = time.perf_counter()
                    synth = self._convert_window(self._ring_48k)
                    self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
                    out_blk = self._sola_append(synth)
                    # Gentle attenuation only when below gate threshold (smoothly fades background noise)
                    if peak_db < self.cfg.gate_db:
                        out_blk = out_blk * 0.15
                    self._out_fifo = np.concatenate([self._out_fifo, out_blk])

            if len(self._out_fifo) >= n:
                y = self._out_fifo[:n]
                self._out_fifo = self._out_fifo[n:]
            else:
                pad = n - len(self._out_fifo)
                y = np.concatenate([np.zeros(pad, dtype=np.float32), self._out_fifo])
                self._out_fifo = np.zeros(0, dtype=np.float32)

            y64, self._post_zi = signal.sosfilt(self._post_sos, y.astype(np.float64), zi=self._post_zi)
            # Clean headroom (no aggressive overdrive/clipping)
            return np.clip(y64.astype(np.float32) * 0.85, -0.95, 0.95)
