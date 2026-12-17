"""Crystal-clear, ultra-low-latency DSP voice engine using TD-WSOLA + Studio EQ.

Uses time-domain Waveform Similarity Overlap-Add (WSOLA) with linear/cubic
resampling for natural, artifact-free pitch and vocal-tract shifting without
metallic FFT phase-vocoder smearing, followed by stateful studio biquad EQ
and soft-knee dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import signal


@dataclass
class DSPPreset:
    """Configuration for a real-time DSP voice preset."""

    name: str
    pitch_semitones: float = 0.0
    formant_semitones: float = 0.0
    low_shelf_db: float = 0.0
    mid_cut_db: float = 0.0
    presence_db: float = 0.0
    air_db: float = 0.0
    comp_threshold_db: float = -20.0
    comp_ratio: float = 2.8
    makeup_db: float = 4.5
    gate_threshold_db: float = -45.0


DSP_PRESETS: dict[str, DSPPreset] = {
    "deep_bass": DSPPreset(
        name="Deep Bass Male",
        pitch_semitones=-3.4,
        formant_semitones=-2.5,
        low_shelf_db=3.2,
        mid_cut_db=-2.0,
        presence_db=2.2,
        air_db=1.2,
        comp_threshold_db=-18.0,
        comp_ratio=2.4,
        makeup_db=2.5,
        gate_threshold_db=-45.0,
    ),
    "broadcast": DSPPreset(
        name="Broadcast Studio",
        pitch_semitones=-0.9,
        formant_semitones=-0.5,
        low_shelf_db=3.0,
        mid_cut_db=-2.2,
        presence_db=3.2,
        air_db=2.0,
        comp_threshold_db=-18.0,
        comp_ratio=2.6,
        makeup_db=3.0,
        gate_threshold_db=-45.0,
    ),
    "bypass": DSPPreset(
        name="Clean Mic",
        pitch_semitones=0.0,
        formant_semitones=0.0,
        low_shelf_db=0.0,
        mid_cut_db=0.0,
        presence_db=0.0,
        air_db=0.0,
        comp_threshold_db=-12.0,
        comp_ratio=1.2,
        makeup_db=0.0,
        gate_threshold_db=-45.0,
    ),
}


def _design_peaking_sos(freq: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 0.05:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / sr
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _design_shelf_sos(freq: float, gain_db: float, slope: float, sr: int, high: bool = False) -> np.ndarray:
    if abs(gain_db) < 0.05:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / 2.0 * np.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * np.sqrt(a) * alpha
    if high:
        b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
        b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
        a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha
    else:
        b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)
        b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)
        a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


class DSPEngine:
    """Real-time stateful TD-WSOLA + Studio EQ DSP processor at 48 kHz mono float32."""

    def __init__(self, sample_rate: int = 48000, n_fft: int = 1024, hop_size: int = 256) -> None:
        self.sr = sample_rate
        # WSOLA parameters: 20 ms synthesis frame, 10 ms overlap, 7 ms correlation search
        self.win_len = int(round(sample_rate * 0.020))  # 960 samples
        self.overlap = self.win_len // 2                 # 480 samples (10 ms)
        self.search_rad = int(round(sample_rate * 0.007))  # 336 samples
        self.fade_in = np.sin(np.linspace(0.0, np.pi / 2.0, self.overlap, dtype=np.float32)) ** 2
        self.fade_out = 1.0 - self.fade_in

        # Contiguous input buffer & fractional read pointer for smooth time-scaling
        self._in_fifo = np.zeros(self.win_len + self.search_rad * 2, dtype=np.float32)
        self._read_pos = float(self.search_rad)
        self._wsola_tail = np.zeros(self.overlap, dtype=np.float32)
        self._stretched_fifo = np.zeros(self.win_len, dtype=np.float32)
        self._pos_frac = 0.0
        self._out_fifo = np.zeros(0, dtype=np.float32)
        self._prev_tail_sample = 0.0

        # High-pass rumble filter (85 Hz)
        self._hp_sos = signal.butter(2, 85.0, btype="highpass", fs=sample_rate, output="sos")
        self._hp_zi = np.zeros((self._hp_sos.shape[0], 2), dtype=np.float64)

        self.preset = DSP_PRESETS["deep_bass"]
        self._eq_sos: np.ndarray = np.empty((0, 6), dtype=np.float64)
        self._eq_zi: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._gate_gain = 1.0
        self._gate_hold = 0
        self._comp_env = 0.0
        self._comp_gain = 1.0

        self.set_preset(self.preset)

    def set_preset(self, preset: DSPPreset) -> None:
        """Apply a DSPPreset and rebuild biquad EQ (including formant warmth compensation)."""
        self.preset = preset
        # Extra throat warmth tilt if formant_semitones differs from pitch_semitones
        formant_diff = preset.formant_semitones - preset.pitch_semitones
        throat_db = float(np.clip(-formant_diff * 1.4, -5.0, 5.0))
        sos = np.vstack(
            [
                _design_shelf_sos(115.0, preset.low_shelf_db + max(0.0, throat_db), 0.75, self.sr, high=False),
                _design_peaking_sos(380.0, preset.mid_cut_db, 1.2, self.sr),
                _design_peaking_sos(3400.0, preset.presence_db - max(0.0, throat_db * 0.4), 1.1, self.sr),
                _design_shelf_sos(9500.0, preset.air_db, 0.75, self.sr, high=True),
            ]
        )
        if self._eq_zi.shape[0] != sos.shape[0]:
            self._eq_zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
        self._eq_sos = sos

    def reset(self) -> None:
        self._in_fifo = np.zeros(self.win_len + self.search_rad * 2, dtype=np.float32)
        self._read_pos = float(self.search_rad)
        self._wsola_tail.fill(0.0)
        self._stretched_fifo = np.zeros(self.win_len, dtype=np.float32)
        self._pos_frac = 0.0
        self._out_fifo = np.zeros(0, dtype=np.float32)
        self._prev_tail_sample = 0.0
        self._hp_zi.fill(0.0)
        self._eq_zi.fill(0.0)
        self._gate_gain = 1.0
        self._gate_hold = 0
        self._comp_env = 0.0
        self._comp_gain = 1.0

    def _wsola_pitch_shift(self, x: np.ndarray, pitch_ratio: float) -> np.ndarray:
        """Time-scale by 1/pitch_ratio via WSOLA, then resample by pitch_ratio -> exact length."""
        n = len(x)
        self._in_fifo = np.concatenate([self._in_fifo, x])

        # Time-stretch factor alpha = 1 / pitch_ratio; analysis hop = overlap / pitch_ratio
        # Wait: to pitch DOWN (pitch_ratio < 1), resampling stretches time by 1/pitch_ratio,
        # so WSOLA must compress time by pitch_ratio -> analysis_hop = overlap / pitch_ratio (> overlap)!
        # Let's verify: if pitch_ratio = 0.5 (octave down), we consume 2*overlap input per overlap output
        # (time compressed 2x -> stretched_len = 0.5*n), then resampling by 0.5 expands 2x -> n samples!
        analysis_hop = self.overlap / pitch_ratio
        need_end = self.win_len + self.search_rad

        out_blocks: list[np.ndarray] = []
        while self._read_pos + need_end <= len(self._in_fifo):
            nom = int(round(self._read_pos))
            lo = max(0, nom - self.search_rad)
            hi = min(len(self._in_fifo) - self.win_len, nom + self.search_rad)

            best_pos = nom
            if hi > lo and np.max(np.abs(self._wsola_tail)) > 1e-4:
                search_region = self._in_fifo[lo : hi + self.overlap]
                corr = signal.correlate(search_region, self._wsola_tail, mode="valid")
                energy = np.convolve(search_region * search_region, np.ones(self.overlap, dtype=np.float32), mode="valid")
                ncc = corr / (np.sqrt(np.maximum(energy, 1e-8)) + 1e-6)
                if len(ncc) > 0:
                    best_pos = lo + int(np.argmax(ncc))

            frame = self._in_fifo[best_pos : best_pos + self.win_len]
            head = frame[: self.overlap] * self.fade_in + self._wsola_tail * self.fade_out
            self._wsola_tail = frame[self.overlap :].copy()
            out_blocks.append(head)
            self._read_pos += analysis_hop

        # Discard already-consumed input while keeping search_rad history
        drop = max(0, int(self._read_pos) - self.search_rad)
        if drop > 0:
            self._in_fifo = self._in_fifo[drop:]
            self._read_pos -= drop

        if out_blocks:
            self._stretched_fifo = np.concatenate([self._stretched_fifo, *out_blocks])

        # Resample stretched audio back to original rate with fractional phase continuity
        need_stretched = int(np.ceil(self._pos_frac + n * pitch_ratio)) + 2
        if len(self._stretched_fifo) >= need_stretched:
            idx = self._pos_frac + np.arange(n, dtype=np.float64) * pitch_ratio
            i0 = np.floor(idx).astype(np.int64)
            frac = (idx - i0).astype(np.float32)
            y = self._stretched_fifo[i0] * (1.0 - frac) + self._stretched_fifo[i0 + 1] * frac
            end_pos = self._pos_frac + n * pitch_ratio
            consumed = int(np.floor(end_pos))
            self._pos_frac = end_pos - consumed
            self._stretched_fifo = self._stretched_fifo[consumed:]
            return y.astype(np.float32)

        return np.zeros(n, dtype=np.float32)

    def _apply_gate(self, x: np.ndarray, threshold_db: float) -> np.ndarray:
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        db = 20.0 * np.log10(rms + 1e-9)
        if db >= threshold_db:
            self._gate_hold = 15  # ~150 ms hold at 10ms hops
            target = 1.0
        elif self._gate_hold > 0:
            self._gate_hold -= 1
            target = 1.0
        else:
            target = max(0.001, 10.0 ** ((db - threshold_db) * 1.5 / 20.0))
        alpha = 0.55 if target > self._gate_gain else 0.14
        next_g = (1.0 - alpha) * self._gate_gain + alpha * target
        ramp = np.linspace(self._gate_gain, next_g, len(x), dtype=np.float32)
        self._gate_gain = next_g
        return x * ramp

    def _apply_compressor_limiter(self, x: np.ndarray) -> np.ndarray:
        p = self.preset
        if p.comp_ratio <= 1.05 and abs(p.makeup_db) < 0.05:
            return (0.95 * np.tanh(x / 0.95)).astype(np.float32)

        peak = float(np.max(np.abs(x)))
        alpha = 0.25 if peak > self._comp_env else 0.04
        self._comp_env = (1.0 - alpha) * self._comp_env + alpha * peak
        env_db = 20.0 * np.log10(self._comp_env + 1e-9)

        # Do not boost quiet room floor when gate is closed
        gate_scale = float(np.clip(self._gate_gain / 0.25, 0.0, 1.0))
        gain_db = p.makeup_db * gate_scale
        if env_db > p.comp_threshold_db:
            over = env_db - p.comp_threshold_db
            gain_db -= over * (1.0 - 1.0 / p.comp_ratio)

        target_gain = float(10.0 ** (gain_db / 20.0))
        gain_curve = np.linspace(self._comp_gain, target_gain, len(x), dtype=np.float32)
        self._comp_gain = target_gain
        y = x * gain_curve
        return (0.95 * np.tanh(y / 0.95)).astype(np.float32)

    def process(self, audio_in: np.ndarray) -> np.ndarray:
        n = len(audio_in)
        if n == 0:
            return audio_in

        x64, self._hp_zi = signal.sosfilt(self._hp_sos, audio_in.astype(np.float64), zi=self._hp_zi)
        x = self._apply_gate(x64.astype(np.float32), self.preset.gate_threshold_db)

        pitch_ratio = float(2.0 ** (self.preset.pitch_semitones / 12.0))
        if abs(self.preset.pitch_semitones) > 0.05:
            y = self._wsola_pitch_shift(x, pitch_ratio)
        else:
            y = x

        y64, self._eq_zi = signal.sosfilt(self._eq_sos, y.astype(np.float64), zi=self._eq_zi)
        return self._apply_compressor_limiter(y64.astype(np.float32))
