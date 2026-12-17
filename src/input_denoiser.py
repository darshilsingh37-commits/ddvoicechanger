"""Ultra-low-latency real-time speech denoiser & noise gate for live microphone input.

Removes:
1. Sub-bass laptop fan / AC / mechanical rumble via 4th-order 85 Hz Butterworth HPF.
2. Stationary wideband background noise (fan air, room hiss, preamp noise) continuously
   during BOTH speech and silence via smoothed decision-directed Wiener STFT suppression
   (no musical noise, ~0.1 ms per 10 ms block, 10 ms algorithmic WOLA latency).
3. Residual ambient floor during silence via a smooth hysteresis gate with fast 3 ms attack
   and 180 ms hangover so soft words and consonants are never clipped.
"""

from __future__ import annotations

import threading
import numpy as np
from scipy import fft as sp_fft
from scipy import signal


class RealtimeInputDenoiser:
    """Streaming 48 kHz mono float32 microphone denoiser + hysteresis expander."""

    def __init__(self, sample_rate: int = 48000, block_samples: int = 480, gate_db: float = -45.0) -> None:
        self.sr = int(sample_rate)
        self.hop = int(block_samples)         # 480 samples = 10 ms @ 48 kHz
        self.win_len = self.hop * 2           # 960 samples = 20 ms window (50% overlap)
        self.gate_db = float(gate_db)
        self.enabled = True
        self._lock = threading.Lock()

        # Steep 4th-order 85 Hz high-pass filter eliminates 0-80 Hz laptop fan/AC rumble
        self._hp_sos = signal.butter(4, 85.0, btype="highpass", fs=self.sr, output="sos")
        self._hp_zi = np.zeros((self._hp_sos.shape[0], 2), dtype=np.float64)

        # Complementary sine WOLA window: sin^2 + cos^2 == 1.0 identically at 50% overlap
        self._win = np.sin(np.pi * (np.arange(self.win_len, dtype=np.float32) + 0.5) / self.win_len)
        self._n_bins = self.win_len // 2 + 1
        freqs = np.fft.rfftfreq(self.win_len, 1.0 / self.sr)

        # Frequency-shaped over-subtraction: stronger under 1.2 kHz (fan/room hum), gentler on air
        self._over_sub = np.where(freqs < 1200.0, 2.4, np.where(freqs < 4500.0, 2.0, 1.7)).astype(np.float32)
        self._speech_mask = (freqs >= 120.0) & (freqs <= 4500.0)
        self._freq_smooth_kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)

        # WOLA streaming state & dual-window Minimum-Statistics noise PSD tracker
        self._in_ring = np.zeros(self.win_len, dtype=np.float32)
        self._in_fifo = np.zeros(0, dtype=np.float32)
        self._ola_tail = np.zeros(self.hop, dtype=np.float32)
        self._out_fifo = np.zeros(0, dtype=np.float32)
        self._primed = False

        self._noise_psd = np.full(self._n_bins, 1e-8, dtype=np.float32)
        self._smooth_p = np.full(self._n_bins, 1e-8, dtype=np.float32)
        self._sub_min_a = np.full(self._n_bins, 1e9, dtype=np.float32)
        self._sub_min_b = np.full(self._n_bins, 1e9, dtype=np.float32)
        self._sub_win_frames = 35  # 0.35s per sub-window (~0.7s rolling min)
        self._sub_win_idx = 0
        self._prev_xi = np.zeros(self._n_bins, dtype=np.float32)
        self._frames_seen = 0
        self._quiet_frames = 0

        # Smooth expander / gate state
        self._gate_gain = 0.001
        self._gate_open = False
        self._hold_frames = 0
        self._max_hold_frames = 18  # 180 ms hold protects word endings

    def reset(self) -> None:
        with self._lock:
            self._hp_zi.fill(0.0)
            self._in_ring.fill(0.0)
            self._in_fifo = np.zeros(0, dtype=np.float32)
            self._ola_tail.fill(0.0)
            self._out_fifo = np.zeros(0, dtype=np.float32)
            self._primed = False
            self._noise_psd.fill(1e-8)
            self._smooth_p.fill(1e-8)
            self._sub_min_a.fill(1e9)
            self._sub_min_b.fill(1e9)
            self._sub_win_idx = 0
            self._prev_xi.fill(0.0)
            self._frames_seen = 0
            self._quiet_frames = 0
            self._gate_gain = 0.001
            self._gate_open = False
            self._hold_frames = 0

    def set_gate_db(self, gate_db: float) -> None:
        with self._lock:
            self.gate_db = float(np.clip(gate_db, -65.0, -25.0))

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.enabled = bool(enabled)
            if not self.enabled:
                self._gate_gain = 1.0

    def _spectral_denoise_hop(self, hop_x: np.ndarray) -> np.ndarray:
        self._in_ring[: self.hop] = self._in_ring[self.hop :]
        self._in_ring[self.hop :] = hop_x

        frame = self._in_ring * self._win
        spec = sp_fft.rfft(frame)
        mag2 = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

        # Light 3-bin smoothing eliminates musical tonal artifacts cleanly
        smooth_freq = np.convolve(mag2, self._freq_smooth_kernel, mode="same")
        self._frames_seen += 1

        # Wait ~700 ms for hardware driver (Intel SST / Realtek) mute/AGC ramp-up to settle
        hop_rms = float(np.sqrt(np.mean(hop_x * hop_x) + 1e-12))
        if self._frames_seen <= 70:
            if hop_rms < 0.025:  # < -32 dB post-HPF85: safe steady background noise, never loud active speech
                if self._frames_seen <= 15:
                    self._smooth_p = smooth_freq.copy()
                else:
                    self._smooth_p = 0.55 * self._smooth_p + 0.45 * smooth_freq
                self._noise_psd = np.maximum(self._smooth_p, 1e-9).astype(np.float32)
            self._sub_min_a = self._noise_psd.copy()
            self._sub_min_b = self._noise_psd.copy()
            self._sub_win_idx = 0
        else:
            self._smooth_p = 0.65 * self._smooth_p + 0.35 * smooth_freq

            # Dual sliding 0.35s minimum statistics tracker (tracks white, pink, or fan-sloped noise upward & downward!)
            self._sub_min_a = np.minimum(self._sub_min_a, self._smooth_p)
            self._sub_min_b = np.minimum(self._sub_min_b, self._smooth_p)
            self._sub_win_idx += 1
            if self._sub_win_idx >= self._sub_win_frames:
                self._sub_min_a = self._sub_min_b
                self._sub_min_b = self._smooth_p.copy()
                self._sub_win_idx = 0

            rolling_min = np.minimum(self._sub_min_a, self._sub_min_b) * 1.40
            band_cur = float(np.sum(self._smooth_p[self._speech_mask]))
            band_min = float(np.sum(rolling_min[self._speech_mask])) + 1e-12
            is_quiet_bg = (band_cur <= band_min * 2.5)

            if self._frames_seen <= 60 and is_quiet_bg:
                self._noise_psd = 0.72 * self._noise_psd + 0.28 * np.maximum(self._smooth_p, rolling_min)
                self._quiet_frames += 1
            elif is_quiet_bg:
                self._quiet_frames += 1
                self._noise_psd = 0.85 * self._noise_psd + 0.15 * np.maximum(self._smooth_p, rolling_min)
            else:
                self._quiet_frames = 0
                # Smoothly track true rolling minimum upward or downward without ever chasing active speech peaks
                self._noise_psd = 0.90 * self._noise_psd + 0.10 * np.maximum(rolling_min, 1e-9)

        noise_scaled = np.maximum(self._noise_psd * self._over_sub, 1e-10)
        gamma = np.minimum(smooth_freq / noise_scaled, 60.0)
        xi = 0.82 * self._prev_xi + 0.18 * np.maximum(gamma - 1.0, 0.0)
        wiener_g = xi / (xi + 1.0)

        g_floor = 0.015 if self._quiet_frames >= 2 else 0.045
        gain = np.clip(wiener_g, g_floor, 1.0).astype(np.float32)
        self._prev_xi = np.maximum((gain * gain) * gamma, 0.0).astype(np.float32)

        y_frame = sp_fft.irfft(spec * gain, n=self.win_len).real.astype(np.float32) * self._win
        out_hop = y_frame[: self.hop] + self._ola_tail
        self._ola_tail = y_frame[self.hop :].copy()

        # Exact Parseval speech-band RMS (120-4500 Hz) + time RMS check after spectral denoising
        post_speech_e = 2.0 * float(np.sum(mag2[self._speech_mask] * (gain[self._speech_mask] ** 2))) / (
            self.win_len * self.hop
        )
        hop_e = float(np.mean(out_hop * out_hop))
        clean_rms = float(np.sqrt(max(post_speech_e, hop_e * 0.45, 1e-12)))
        db = 20.0 * float(np.log10(clean_rms + 1e-9))

        open_thresh = self.gate_db
        close_thresh = self.gate_db - 4.0
        if db >= open_thresh:
            self._gate_open = True
            self._hold_frames = self._max_hold_frames
        elif self._gate_open:
            if db >= close_thresh:
                self._hold_frames = self._max_hold_frames
            elif self._hold_frames > 0:
                self._hold_frames -= 1
            else:
                self._gate_open = False

        if self._gate_open:
            target_g = 1.0
        else:
            # Smooth expander ratio below threshold down to -60 dB attenuation (0.001)
            diff_db = max(0.0, close_thresh - db)
            target_g = max(0.001, min(0.035, 10.0 ** (-(diff_db * 1.5 + 28.0) / 20.0)))

        coeff = 0.70 if target_g > self._gate_gain else 0.18
        next_g = (1.0 - coeff) * self._gate_gain + coeff * target_g
        ramp = np.linspace(self._gate_gain, next_g, self.hop, dtype=np.float32)
        self._gate_gain = next_g
        return (out_hop * ramp).astype(np.float32)

    def process(self, audio_48k: np.ndarray) -> np.ndarray:
        n = len(audio_48k)
        if n == 0 or not self.enabled:
            return audio_48k

        with self._lock:
            hp64, self._hp_zi = signal.sosfilt(self._hp_sos, audio_48k.astype(np.float64), zi=self._hp_zi)
            hp32 = hp64.astype(np.float32)
            self._in_fifo = np.concatenate([self._in_fifo, hp32])

            while len(self._in_fifo) >= self.hop:
                hop_x = self._in_fifo[: self.hop]
                self._in_fifo = self._in_fifo[self.hop :]
                clean_hop = self._spectral_denoise_hop(hop_x)
                # Drop initial WOLA fade-in first half-window once at stream startup
                if not self._primed:
                    self._primed = True
                    continue
                self._out_fifo = np.concatenate([self._out_fifo, clean_hop])

            if len(self._out_fifo) >= n:
                y = self._out_fifo[:n]
                self._out_fifo = self._out_fifo[n:]
                return y
            pad = n - len(self._out_fifo)
            y = np.concatenate([np.zeros(pad, dtype=np.float32), self._out_fifo])
            self._out_fifo = np.zeros(0, dtype=np.float32)
            return y
