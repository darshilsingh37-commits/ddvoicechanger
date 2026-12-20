"""Zero-Latency Studio Broadcast Mastering & Clean Mic DSP Engine (48 kHz).

Note: All voice-morphing presets (`indian_female`, `indian_female_ai`, `genz_cutie`, `deep_bass`)
now run natively through 48 kHz neural RVC v2 + FCPE in `RVCXpuEngine` — ZERO robotic WSOLA.
`DSPEngine` powers the ultra-fast (< 1 ms) `broadcast` mastering chain and `bypass` Clean Mic mode.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading

import numpy as np
from scipy import signal


@dataclass
class DSPPreset:
    name: str
    pitch_semitones: float
    formant_semitones: float
    bass_db: float
    presence_db: float
    gate_threshold_db: float
    highpass_hz: float
    compression_ratio: float
    bypass: bool = False


DSP_PRESETS: dict[str, DSPPreset] = {
    "indian_female": DSPPreset("Indian Female · Sweet", 9.0, 1.0, -2.5, 3.0, -54.0, 100.0, 2.2),
    "indian_female_ai": DSPPreset("Indian Girl · Soft AI", 9.5, 0.5, -2.0, 2.5, -54.0, 100.0, 2.2),
    "genz_cutie": DSPPreset("GenZ Cutie (16yo Girl)", 11.5, 2.0, -3.5, 3.5, -54.0, 100.0, 2.2),
    "deep_bass": DSPPreset("Deep Bass Male", -5.0, -1.5, 4.5, 2.0, -54.0, 75.0, 2.5),
    "broadcast": DSPPreset("Broadcast Studio", 0.0, 1.2, 3.5, 3.8, -54.0, 82.0, 3.2),
    "bypass": DSPPreset("Clean Mic (DF3 Denoise)", 0.0, 0.0, 0.0, 0.0, -54.0, 75.0, 1.0, bypass=True),
}


def _peaking_sos(sr: float, f0: float, q: float, gain_db: float) -> np.ndarray:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    alpha = math.sin(w0) / (2.0 * q)
    cosw = math.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cosw
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cosw
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def build_deepness_sos(sr: float, deepness: float) -> np.ndarray | None:
    """Build lightweight SOS EQ cascade: negative = deeper/chest bass, positive = lighter/less deep."""
    d = float(np.clip(deepness, -6.0, 6.0))
    if abs(d) < 0.25:
        return None
    stages: list[np.ndarray] = []
    if d > 0.0:
        stages.append(signal.butter(2, min(175.0, 75.0 + d * 15.0), btype="highpass", fs=sr, output="sos"))
        stages.append(_peaking_sos(sr, 195.0, 0.8, -d * 0.9))
        stages.append(_peaking_sos(sr, 2200.0, 0.7, d * 0.95))
    else:
        stages.append(_peaking_sos(sr, 150.0, 0.8, -d * 1.1))
        stages.append(_peaking_sos(sr, 2400.0, 0.7, d * 0.75))
    return np.vstack(stages)


def wsola_pitch_shift(wav: np.ndarray, semitones: float, sr: int = 22050) -> np.ndarray:
    """Fast (<1.5 ms) WSOLA + resample pitch shifter preserving tempo and clarity."""
    n = len(wav)
    if n < 320 or abs(semitones) < 0.15:
        return wav
    alpha = float(2.0 ** (np.clip(semitones, -12.0, 12.0) / 12.0))
    win_n = max(128, int(round(sr * 0.024)) & ~1)
    hop_o = win_n // 2
    hop_i = hop_o / alpha
    search = max(16, int(round(sr * 0.008)))
    hann = np.hanning(win_n + 1)[:-1].astype(np.float32)

    l_st = max(n // 2, int(round(n * alpha)))
    st_len = l_st + win_n
    acc = np.zeros(st_len, dtype=np.float32)
    in_pos = 0.0
    out_pos = 0
    prev_natural = 0

    while out_pos + win_n <= st_len:
        target_i = int(round(in_pos))
        lo = max(0, target_i - search // 2)
        hi = min(n - win_n, target_i + search // 2)
        if hi > lo and out_pos > 0:
            ref = acc[out_pos : out_pos + hop_o]
            ref_e = float(np.sum(ref * ref)) + 1e-8
            best_i = target_i
            best_s = -1e9
            for cand in range(lo, hi + 1, 2):
                seg_c = wav[cand : cand + hop_o]
                den = float(np.sqrt(ref_e * (float(np.sum(seg_c * seg_c)) + 1e-8)))
                sc = float(np.sum(ref * seg_c)) / den
                if sc > best_s:
                    best_s = sc
                    best_i = cand
            chosen = best_i
        else:
            chosen = max(0, min(n - win_n, prev_natural))

        acc[out_pos : out_pos + win_n] += wav[chosen : chosen + win_n] * hann
        prev_natural = chosen + hop_o
        in_pos += hop_i
        out_pos += hop_o

    stretched = acc[:l_st]
    if l_st == n:
        return stretched
    return np.interp(
        np.linspace(0.0, float(l_st - 1), n, dtype=np.float32),
        np.arange(l_st, dtype=np.float32),
        stretched,
    ).astype(np.float32)


class DSPEngine:
    """Zero-distortion <1 ms studio broadcast EQ + dynamic leveler + gentle limiter."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sr = int(sample_rate)
        self._lock = threading.Lock()
        self.preset = DSPPreset(**vars(DSP_PRESETS["broadcast"]))
        self._sos: np.ndarray | None = None
        self._zi: np.ndarray | None = None
        self._env_rms = 0.0
        self._rebuild_filters()

    def set_preset(self, preset: DSPPreset) -> None:
        with self._lock:
            self.preset = preset
            self._rebuild_filters()

    def reset(self) -> None:
        with self._lock:
            self._env_rms = 0.0
            if self._zi is not None:
                self._zi.fill(0.0)

    def _rebuild_filters(self) -> None:
        if self.preset.bypass:
            self._sos = None
            self._zi = None
            return

        stages: list[np.ndarray] = []
        if self.preset.highpass_hz > 20.0:
            stages.append(signal.butter(2, self.preset.highpass_hz, btype="highpass", fs=self.sr, output="sos"))
        bass = float(np.clip(self.preset.bass_db + (-self.preset.formant_semitones * 0.6), -8.0, 8.0))
        if abs(bass) >= 0.25:
            stages.append(_peaking_sos(self.sr, 120.0, 0.9, bass))
        pres = float(np.clip(self.preset.presence_db + self.preset.formant_semitones * 0.9, -6.0, 8.0))
        if abs(pres) >= 0.25:
            stages.append(_peaking_sos(self.sr, 3100.0, 1.0, pres))
        # Subtle 7 kHz sibilance tame for crystal broadcast smoothness
        stages.append(_peaking_sos(self.sr, 7000.0, 2.0, -2.0))

        self._sos = np.vstack(stages)
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def process(self, block: np.ndarray) -> np.ndarray:
        if len(block) == 0 or self.preset.bypass or self._sos is None:
            return block

        with self._lock:
            y64, self._zi = signal.sosfilt(self._sos, block.astype(np.float64), zi=self._zi)
            y = y64.astype(np.float32)

            rms = float(np.sqrt(np.mean(y * y) + 1e-12))
            alpha = 0.35 if rms > self._env_rms else 0.08
            self._env_rms = (1.0 - alpha) * self._env_rms + alpha * rms

            # Smooth broadcast upward/downward leveling only when voice is active (> -48 dB)
            if self._env_rms > 0.004:
                db = 20.0 * math.log10(self._env_rms + 1e-9)
                thresh = -18.0
                if db > thresh and self.preset.compression_ratio > 1.0:
                    over = db - thresh
                    target_db = thresh + over / self.preset.compression_ratio
                    gain = 10.0 ** ((target_db - db + 1.5) / 20.0)
                else:
                    gain = 1.15
                y = (y * float(np.clip(gain, 0.5, 1.6))).astype(np.float32)

            return np.tanh(y * 0.94).astype(np.float32)
