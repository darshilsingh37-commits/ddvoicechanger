"""Shared audio file loading (WAV, MP3, M4A, AAC, OGG, OPUS, WEBM, FLAC, MP4),
short/long clip optimization, and device helpers."""

from __future__ import annotations

import math
from pathlib import Path

import av
import librosa
import numpy as np
from scipy import signal
import soundfile as sf
import torch


def pick_torch_device() -> torch.device:
    """Select Intel Arc XPU, CUDA GPU, or CPU fallback."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def configure_laptop_threads() -> None:
    """Cap PyTorch intra-op CPU threads so live WASAPI audio callbacks never starve."""
    cpu_cnt = 4
    try:
        import os
        cpu_cnt = os.cpu_count() or 4
    except Exception:
        pass
    target = max(2, min(4, cpu_cnt // 3))
    try:
        torch.set_num_threads(target)
    except Exception:
        pass


def _resample_1d(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(wav) == 0:
        return wav.astype(np.float32, copy=False)
    g = math.gcd(int(target_sr), int(orig_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return signal.resample_poly(wav.astype(np.float64, copy=False), up, down).astype(np.float32)


def decode_audio_channels(path: str | Path, target_sr: int) -> tuple[np.ndarray, int]:
    """Decode audio file preserving channels `(channels, samples)` float32 PCM at `target_sr`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    if p.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"}:
        try:
            data, orig_sr = sf.read(str(p), dtype="float32", always_2d=True)
            ch_cnt = data.shape[1]
            chs = [_resample_1d(data[:, c], int(orig_sr), target_sr) for c in range(ch_cnt)]
            min_len = min(len(x) for x in chs)
            arr = np.stack([x[:min_len] for x in chs], axis=0).astype(np.float32)
            return arr, ch_cnt
        except Exception:
            pass

    errors: list[str] = []
    try:
        with av.open(str(p)) as container:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream is None:
                raise ValueError(f"No audio track found in '{p.name}'.")
            src_ch = int(getattr(audio_stream.channels, "channels", audio_stream.channels) or 1)
            layout = "stereo" if src_ch >= 2 else "mono"
            resampler = av.AudioResampler(format="flt", layout=layout, rate=target_sr)
            chunks: list[np.ndarray] = []
            for frame in container.decode(audio_stream):
                for out_frame in resampler.resample(frame):
                    # Interleaved flt shape: (1, samples * ch) or packed
                    raw = out_frame.to_ndarray()
                    out_ch = 2 if layout == "stereo" else 1
                    arr = raw.reshape(-1, out_ch).T.astype(np.float32)
                    if arr.shape[1]:
                        chunks.append(arr)
            for out_frame in resampler.resample(None):
                raw = out_frame.to_ndarray()
                out_ch = 2 if layout == "stereo" else 1
                arr = raw.reshape(-1, out_ch).T.astype(np.float32)
                if arr.shape[1]:
                    chunks.append(arr)
            if not chunks:
                return np.zeros((1, 0), dtype=np.float32), 1
            cat = np.concatenate(chunks, axis=1).astype(np.float32)
            return cat, cat.shape[0]
    except Exception as exc:
        errors.append(f"PyAV: {exc}")

    try:
        wav, _ = librosa.load(str(p), sr=target_sr, mono=False)
        if wav.ndim == 1:
            wav = wav[None, :]
        return np.asarray(wav, dtype=np.float32), int(wav.shape[0])
    except Exception as exc:
        errors.append(f"librosa: {exc}")

    raise ValueError(f"Could not decode '{p.name}' ({'; '.join(errors)}). Try M4A, MP3, WAV, or OGG.")


def decode_audio_mono(path: str | Path, target_sr: int) -> np.ndarray:
    """Decode any audio/video file into mono float32 PCM at `target_sr`."""
    chs, _ = decode_audio_channels(path, target_sr)
    if chs.shape[1] == 0:
        return np.zeros(0, dtype=np.float32)
    return chs.mean(axis=0).astype(np.float32)


def select_best_speech_excerpt(wav: np.ndarray, sr: int, max_sec: float) -> np.ndarray:
    """Pick the richest, cleanest voiced speech window from long (e.g. 10-15 min) recordings."""
    max_samples = int(sr * max_sec)
    if len(wav) <= max_samples:
        return wav

    win = max(1, int(sr * 0.25))
    hop = win
    scores: list[float] = []
    # Score 250ms windows by moderate speech RMS & natural speech energy consistency
    for i in range(0, len(wav) - win + 1, hop):
        seg = wav[i : i + win]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if rms < 0.006:
            scores.append(0.0)
        else:
            pk = float(np.max(np.abs(seg)))
            # Reward clean non-clipped speech energy
            crest = pk / (rms + 1e-6)
            scores.append(rms * (1.0 if crest > 2.2 else 0.35))

    sc = np.asarray(scores, dtype=np.float32)
    win_blocks = max(1, int(round(max_sec / 0.25)))
    if len(sc) <= win_blocks:
        return wav[:max_samples]

    csum = np.concatenate([[0.0], np.cumsum(sc, dtype=np.float64)])
    sums = csum[win_blocks:] - csum[:-win_blocks]
    best_blk = int(np.argmax(sums))
    start = best_blk * hop
    end = min(len(wav), start + max_samples)
    return np.ascontiguousarray(wav[start:end], dtype=np.float32)


def prepare_short_prompt(
    wav: np.ndarray,
    sr: int,
    min_target_sec: float = 2.0,
    pause_ms: int = 85,
) -> tuple[np.ndarray, int]:
    """Smoothly loop a very short (0.5s-1.8s) clip once or twice with soft fades & natural pause.

    Returns `(padded_wav, repeat_count)` so prompt conditioning & F5-Hindi don't starve on 0.9s clips.
    """
    dur = len(wav) / float(sr)
    if dur >= min_target_sec or dur < 0.35:
        return wav, 1

    # Edge-taper 10ms so joins never click
    w = wav.copy()
    fade_len = min(len(w) // 6, int(sr * 0.012))
    if fade_len > 4:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        w[:fade_len] *= ramp
        w[-fade_len:] *= ramp[::-1]

    gap = np.zeros(int(sr * pause_ms / 1000.0), dtype=np.float32)
    reps = 2 if (dur * 2.0 >= 1.65) else 3
    parts: list[np.ndarray] = []
    for idx in range(reps):
        if idx > 0:
            parts.append(gap)
        parts.append(w)
    return np.concatenate(parts).astype(np.float32), reps


def load_clean_audio(
    path: str | Path,
    target_sr: int = 24000,
    min_sec: float = 0.45,
    max_sec: float | None = 9.0,
    trim_db: float = 30.0,
    pad_tail_ms: int = 0,
) -> np.ndarray:
    """Decode, mono-mix, pick best excerpt on long files, trim silences, and clip to max_sec."""
    raw = decode_audio_mono(path, target_sr)
    if len(raw) == 0:
        raise ValueError("Uploaded reference audio is empty.")

    wav, _ = librosa.effects.trim(raw, top_db=trim_db)
    min_samples = int(target_sr * min_sec)
    if len(wav) < min_samples and len(raw) >= min_samples:
        wav, _ = librosa.effects.trim(raw, top_db=max(trim_db + 12.0, 44.0))
    if len(wav) < min_samples and len(raw) >= min_samples:
        wav = raw
    if len(wav) < min_samples:
        raise ValueError("Voice sample is too short (need at least ~0.5s of speech).")

    if max_sec is not None:
        wav = select_best_speech_excerpt(wav, target_sr, max_sec)

    if pad_tail_ms > 0:
        tail = np.zeros(int(target_sr * (pad_tail_ms / 1000.0)), dtype=np.float32)
        wav = np.concatenate([wav, tail])
    return np.ascontiguousarray(wav, dtype=np.float32)
