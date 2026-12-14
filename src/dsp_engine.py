"""Low-latency, crystal-clear DSP voice transformation engine.

Uses a stateful biquad pre-conditioning chain, smooth RMS noise gate,
phase-locked STFT pitch shifter with cepstral formant envelope warping,
and studio broadcast EQ + soft-knee dynamics.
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
    comp_threshold_db: float = -18.0
    comp_ratio: float = 2.5
    makeup_db: float = 2.0
    gate_threshold_db: float = -48.0


DSP_PRESETS: dict[str, DSPPreset] = {
    "deep_bass": DSPPreset(
        name="Deep Bass Male",
        pitch_semitones=-3.8,
        formant_semitones=-2.4,
        low_shelf_db=4.5,
        mid_cut_db=-2.5,
        presence_db=2.8,
        air_db=1.0,
        comp_threshold_db=-20.0,
        comp_ratio=3.2,
        makeup_db=3.5,
        gate_threshold_db=-46.0,
    ),
    "broadcast": DSPPreset(
        name="Broadcast Studio",
        pitch_semitones=-0.9,
        formant_semitones=-0.4,
        low_shelf_db=4.0,
        mid_cut_db=-3.0,
        presence_db=4.2,
        air_db=2.5,
        comp_threshold_db=-21.0,
        comp_ratio=3.5,
        makeup_db=4.0,
        gate_threshold_db=-46.0,
    ),
    "bypass": DSPPreset(
        name="Clean Passthrough",
        pitch_semitones=0.0,
        formant_semitones=0.0,
        low_shelf_db=0.0,
        mid_cut_db=0.0,
        presence_db=0.0,
        air_db=0.0,
        comp_threshold_db=-12.0,
        comp_ratio=1.2,
        makeup_db=0.0,
        gate_threshold_db=-55.0,
    ),
}


def _design_peaking_sos(freq: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """Design a single RBJ peaking EQ biquad as a 1x6 SOS array."""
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
    """Design an RBJ low-shelf or high-shelf biquad as a 1x6 SOS array."""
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
    """Real-time stateful DSP processor operating at 48 kHz mono float32."""

    def __init__(self, sample_rate: int = 48000, n_fft: int = 1024, hop_size: int = 256) -> None:
        self.sr = sample_rate
        self.n_fft = n_fft
        self.hop = hop_size
        self.n_bins = n_fft // 2 + 1

        # Hann analysis/synthesis window normalized for COLA at 4x overlap
        self.win = np.hanning(n_fft).astype(np.float32)
        self.ola_norm = float(np.sum(self.win ** 2) / hop_size)

        # Streaming ring buffers for STFT overlap-add
        self._in_buf = np.zeros(n_fft, dtype=np.float32)
        self._out_accum = np.zeros(n_fft + hop_size * 4, dtype=np.float32)
        self._in_pos = 0
        self._out_fifo = np.zeros(0, dtype=np.float32)

        # Phase vocoder state
        self._prev_phase = np.zeros(self.n_bins, dtype=np.float64)
        self._synth_phase = np.zeros(self.n_bins, dtype=np.float64)
        self._omega = 2.0 * np.pi * hop_size * np.arange(self.n_bins, dtype=np.float64) / n_fft
        self._bins = np.arange(self.n_bins, dtype=np.float64)

        # Cepstral lifter for smooth vocal tract formant envelope (~36 quefrency bins at 48kHz)
        self._ceps_lifter = np.zeros(n_fft, dtype=np.float64)
        cutoff_q = max(16, int(round(36 * (sample_rate / 48000.0))))
        self._ceps_lifter[0] = 1.0
        self._ceps_lifter[1:cutoff_q] = 2.0
        self._ceps_lifter[cutoff_q] = 1.0

        # High-pass rumble filter (75 Hz)
        self._hp_sos = signal.butter(2, 75.0, btype="highpass", fs=sample_rate, output="sos")
        self._hp_zi = np.zeros((self._hp_sos.shape[0], 2), dtype=np.float64)

        # Preset & EQ filter state
        self.preset = DSP_PRESETS["deep_bass"]
        self._eq_sos: np.ndarray = np.empty((0, 6), dtype=np.float64)
        self._eq_zi: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._gate_gain = 1.0
        self._comp_env = 0.0

        self.set_preset(self.preset)

    def set_preset(self, preset: DSPPreset) -> None:
        """Apply a DSPPreset and rebuild biquad EQ coefficients cleanly."""
        self.preset = preset
        sos = np.vstack(
            [
                _design_shelf_sos(115.0, preset.low_shelf_db, 0.75, self.sr, high=False),
                _design_peaking_sos(380.0, preset.mid_cut_db, 1.2, self.sr),
                _design_peaking_sos(3400.0, preset.presence_db, 1.1, self.sr),
                _design_shelf_sos(9500.0, preset.air_db, 0.75, self.sr, high=True),
            ]
        )
        if self._eq_zi.shape[0] != sos.shape[0]:
            self._eq_zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
        self._eq_sos = sos

    def reset(self) -> None:
        """Reset all stateful buffers and filters."""
        self._in_buf.fill(0.0)
        self._out_accum.fill(0.0)
        self._in_pos = 0
        self._out_fifo = np.zeros(0, dtype=np.float32)
        self._prev_phase.fill(0.0)
        self._synth_phase.fill(0.0)
        self._hp_zi.fill(0.0)
        self._eq_zi.fill(0.0)
        self._gate_gain = 1.0
        self._comp_env = 0.0

    def _process_stft_frame(self, frame: np.ndarray, pitch_ratio: float, formant_ratio: float) -> np.ndarray:
        """Transform one windowed STFT frame with identity phase locking and formant warping."""
        windowed = frame * self.win
        spec = np.fft.rfft(windowed)
        mag = np.abs(spec).astype(np.float64)
        phase = np.angle(spec).astype(np.float64)

        # Skip heavy spectral manipulation if frame is near-silence
        if np.max(mag) < 1e-6:
            self._prev_phase = phase
            return windowed / self.ola_norm

        # 1. Estimate smooth spectral envelope via real cepstrum
        log_mag = np.log(np.maximum(mag, 1e-6))
        ceps = np.fft.irfft(log_mag, n=self.n_fft)
        env_log = np.fft.rfft(ceps * self._ceps_lifter)[: self.n_bins].real
        env = np.exp(np.clip(env_log, -14.0, 14.0))
        exc_mag = mag / np.maximum(env, 1e-6)

        # 2. Phase vocoder analysis (instantaneous frequency)
        delta_phi = phase - self._prev_phase - self._omega
        delta_phi -= 2.0 * np.pi * np.round(delta_phi / (2.0 * np.pi))
        inst_freq = self._omega + delta_phi
        self._prev_phase = phase

        # 3. Shift excitation harmonics by pitch_ratio with identity phase locking
        if abs(pitch_ratio - 1.0) > 1e-3:
            src_bins = self._bins / pitch_ratio
            shifted_exc = np.interp(src_bins, self._bins, exc_mag, left=0.0, right=0.0)
            # Peak-guided phase propagation for crisp, non-phasey speech
            is_peak = np.zeros(self.n_bins, dtype=bool)
            is_peak[1:-1] = (mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:])
            peak_indices = np.flatnonzero(is_peak)
            if len(peak_indices) > 0:
                # Map each peak's instantaneous phase increment to its target bin
                target_peaks = np.clip(np.round(peak_indices * pitch_ratio).astype(np.int64), 0, self.n_bins - 1)
                self._synth_phase[target_peaks] = (
                    self._synth_phase[target_peaks] + inst_freq[peak_indices] * pitch_ratio
                )
                # Lock neighboring bins to nearest peak's phase offset (Laroche & Dolson)
                pos = np.searchsorted(target_peaks, self._bins)
                left = np.clip(pos - 1, 0, len(target_peaks) - 1)
                right = np.clip(pos, 0, len(target_peaks) - 1)
                choose_right = np.abs(target_peaks[right] - self._bins) < np.abs(self._bins - target_peaks[left])
                nearest_idx = np.where(choose_right, right, left)
                tp = target_peaks[nearest_idx]
                sp = peak_indices[nearest_idx]
                rel = np.clip(sp + (np.arange(self.n_bins) - tp), 0, self.n_bins - 1)
                new_phase = self._synth_phase[tp] + (phase[rel] - phase[sp])
                self._synth_phase = np.angle(np.exp(1j * new_phase))
            else:
                self._synth_phase = np.angle(np.exp(1j * (self._synth_phase + inst_freq * pitch_ratio)))
            synth_phase = self._synth_phase
        else:
            shifted_exc = exc_mag
            synth_phase = phase

        # 4. Warp vocal-tract formant envelope independently by formant_ratio
        if abs(formant_ratio - 1.0) > 1e-3:
            env_src = self._bins / formant_ratio
            warped_env = np.interp(env_src, self._bins, env, left=env[0], right=0.0)
        else:
            warped_env = env

        out_mag = shifted_exc * warped_env
        out_spec = out_mag * np.exp(1j * synth_phase)
        out_frame = np.fft.irfft(out_spec, n=self.n_fft).astype(np.float32)
        return (out_frame * self.win) / self.ola_norm

    def _apply_gate(self, x: np.ndarray, threshold_db: float) -> np.ndarray:
        """Smooth RMS noise gate with fast attack and gentle release."""
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        db = 20.0 * np.log10(rms + 1e-9)
        target = 1.0 if db >= threshold_db else max(0.04, 10.0 ** ((db - threshold_db) / 20.0))
        alpha = 0.35 if target > self._gate_gain else 0.08
        self._gate_gain = (1.0 - alpha) * self._gate_gain + alpha * target
        return x * self._gate_gain

    def _apply_compressor_limiter(self, x: np.ndarray) -> np.ndarray:
        """Fast block-level soft-knee compressor + smooth tanh brickwall limiter."""
        p = self.preset
        if p.comp_ratio <= 1.05 and abs(p.makeup_db) < 0.05:
            return np.tanh(x * 0.95).astype(np.float32)

        abs_x = np.abs(x)
        peak = float(np.max(abs_x))
        alpha = 0.25 if peak > self._comp_env else 0.04
        self._comp_env = (1.0 - alpha) * self._comp_env + alpha * peak
        env_db = 20.0 * np.log10(self._comp_env + 1e-9)

        gain_db = p.makeup_db
        if env_db > p.comp_threshold_db:
            over = env_db - p.comp_threshold_db
            gain_db -= over * (1.0 - 1.0 / p.comp_ratio)

        linear_gain = float(10.0 ** (gain_db / 20.0))
        y = x * linear_gain
        # Soft clip safety above -1 dBFS (~0.89)
        return (0.92 * np.tanh(y / 0.92)).astype(np.float32)

    def process(self, audio_in: np.ndarray) -> np.ndarray:
        """Process a 1D float32 mono chunk and return exact same length float32 array."""
        n = len(audio_in)
        if n == 0:
            return audio_in

        # 1. Stateful High-Pass Filter
        x64, self._hp_zi = signal.sosfilt(self._hp_sos, audio_in.astype(np.float64), zi=self._hp_zi)
        x = x64.astype(np.float32)

        # 2. Smooth Noise Gate
        x = self._apply_gate(x, self.preset.gate_threshold_db)

        p = self.preset
        pitch_ratio = float(2.0 ** (p.pitch_semitones / 12.0))
        formant_ratio = float(2.0 ** (p.formant_semitones / 12.0))

        # 3. Pitch + Formant Vocoder (bypassed when both are ~0 for zero extra latency)
        if abs(p.pitch_semitones) > 0.05 or abs(p.formant_semitones) > 0.05:
            # Feed incoming samples hop-by-hop into STFT OLA
            idx = 0
            out_chunks: list[np.ndarray] = []
            while idx < n:
                take = min(self.hop - self._in_pos, n - idx)
                start = self.n_fft - self.hop + self._in_pos
                self._in_buf[start : start + take] = x[idx : idx + take]
                self._in_pos += take
                idx += take

                if self._in_pos == self.hop:
                    synth = self._process_stft_frame(self._in_buf, pitch_ratio, formant_ratio)
                    self._out_accum[: self.n_fft] += synth
                    out_chunks.append(self._out_accum[: self.hop].copy())
                    # Slide buffers by hop
                    self._out_accum[: -self.hop] = self._out_accum[self.hop :]
                    self._out_accum[-self.hop :] = 0.0
                    self._in_buf[: -self.hop] = self._in_buf[self.hop :]
                    self._in_buf[-self.hop :] = 0.0
                    self._in_pos = 0

            if out_chunks:
                self._out_fifo = np.concatenate([self._out_fifo, *out_chunks])

            if len(self._out_fifo) >= n:
                y = self._out_fifo[:n]
                self._out_fifo = self._out_fifo[n:]
            else:
                # Startup padding for the very first <n_fft samples
                pad = n - len(self._out_fifo)
                y = np.concatenate([np.zeros(pad, dtype=np.float32), self._out_fifo])
                self._out_fifo = np.zeros(0, dtype=np.float32)
        else:
            y = x

        # 4. Broadcast EQ
        y64, self._eq_zi = signal.sosfilt(self._eq_sos, y.astype(np.float64), zi=self._eq_zi)
        y = y64.astype(np.float32)

        # 5. Dynamics + Limiter
        return self._apply_compressor_limiter(y)
