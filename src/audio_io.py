"""Shared audio file loading (WAV, MP3, M4A, AAC, OGG, OPUS, WEBM, FLAC, MP4) & device helpers."""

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


def _resample_1d(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(wav) == 0:
        return wav.astype(np.float32, copy=False)
    g = math.gcd(int(target_sr), int(orig_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return signal.resample_poly(wav.astype(np.float64, copy=False), up, down).astype(np.float32)


def _decode_with_pyav(path: Path, target_sr: int) -> np.ndarray:
    """Decode arbitrary containers (M4A, AAC, OPUS, OGG, WEBM, MP4, WMA) via PyAV in-process."""
    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError(f"No audio track found in '{path.name}'.")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
        for frame in container.decode(audio_stream):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray().reshape(-1).astype(np.float32)
                if arr.size:
                    chunks.append(arr)
        for out_frame in resampler.resample(None):
            arr = out_frame.to_ndarray().reshape(-1).astype(np.float32)
            if arr.size:
                chunks.append(arr)
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def decode_audio_mono(path: str | Path, target_sr: int) -> np.ndarray:
    """Decode any audio/video file into mono float32 PCM at `target_sr`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    # Fast native path for WAV/FLAC/OGG/MP3, then PyAV for M4A/AAC/OPUS/MP4/WEBM
    if p.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"}:
        try:
            data, orig_sr = sf.read(str(p), dtype="float32", always_2d=False)
            wav = np.asarray(data, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            return _resample_1d(wav, int(orig_sr), target_sr)
        except Exception:
            pass

    errors: list[str] = []
    try:
        return _decode_with_pyav(p, target_sr)
    except Exception as exc:
        errors.append(f"PyAV: {exc}")

    try:
        wav, _ = librosa.load(str(p), sr=target_sr, mono=True)
        return np.asarray(wav, dtype=np.float32)
    except Exception as exc:
        errors.append(f"librosa: {exc}")

    raise ValueError(f"Could not decode '{p.name}' ({'; '.join(errors)}). Try M4A, MP3, WAV, or OGG.")


def load_clean_audio(
    path: str | Path,
    target_sr: int = 24000,
    min_sec: float = 0.8,
    max_sec: float | None = 9.0,
    trim_db: float = 28.0,
    pad_tail_ms: int = 0,
) -> np.ndarray:
    """Decode, mono-mix, trim leading/trailing silence cleanly, and clip to max_sec."""
    raw = decode_audio_mono(path, target_sr)
    if len(raw) == 0:
        raise ValueError("Uploaded reference audio is empty.")

    wav, _ = librosa.effects.trim(raw, top_db=trim_db)
    min_samples = int(target_sr * min_sec)
    if len(wav) < min_samples and len(raw) >= min_samples:
        wav, _ = librosa.effects.trim(raw, top_db=max(trim_db + 12.0, 40.0))
    if len(wav) < min_samples:
        raise ValueError("Voice sample is too short after trimming silence (need at least ~1.5s of speech).")

    if max_sec is not None:
        max_samples = int(target_sr * max_sec)
        if len(wav) > max_samples:
            wav = wav[:max_samples]

    if pad_tail_ms > 0:
        tail = np.zeros(int(target_sr * (pad_tail_ms / 1000.0)), dtype=np.float32)
        wav = np.concatenate([wav, tail])
    return np.ascontiguousarray(wav, dtype=np.float32)
