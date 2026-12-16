"""Hinglish Zero-Shot Voice Message Engine powered by SPRINGLab/F5-Hindi-24KHz on Intel Arc XPU.

Applies:
- Hinglish-to-Devanagari phonetic normalization (to_unified_devanagari)
- Script-agnostic character duration sizing (fixes upstream UTF-8 byte truncation bug)
- Lazy Whisper-tiny auto-transcription when reference transcript is omitted
- Studio 80 Hz HPF + clean non-clipping 0.88 headroom normalization
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import threading
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import librosa
import numpy as np
from safetensors.torch import load_file
from scipy import signal
import soundfile as sf
import torch
from vocos import Vocos

from f5_tts.model import CFM, DiT
from f5_tts.model.utils import get_tokenizer

from src.hinglish_normalizer import to_unified_devanagari


def _pick_device() -> torch.device:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class HinglishTtsEngine:
    """Zero-shot Hindi/Hinglish voice cloning TTS running on Intel Arc XPU (fp16)."""

    def __init__(self, models_dir: str | Path) -> None:
        self.models_dir = Path(models_dir)
        self.f5_dir = self.models_dir / "cloner" / "f5_hindi"
        self.device = _pick_device()
        self.use_half = self.device.type in ("xpu", "cuda")

        self._lock = threading.Lock()
        self._cfm: CFM | None = None
        self._vocoder: Vocos | None = None
        self._vocab_map: dict[str, int] = {}

        self._whisper_proc = None
        self._whisper_model = None

        self.status = "unloaded"
        self.error: str | None = None
        self.sr = 24000

    @property
    def is_ready(self) -> bool:
        return self._cfm is not None and self._vocoder is not None

    def ensure_loaded(self) -> None:
        with self._lock:
            if self.is_ready:
                return
            ckpt = self.f5_dir / "model_2500000.safetensors"
            vocab = self.f5_dir / "vocab.txt"
            if not ckpt.exists() or not vocab.exists():
                raise FileNotFoundError(
                    f"F5-Hindi checkpoints missing in {self.f5_dir}. Re-run setup or download SPRINGLab/F5-Hindi-24KHz."
                )

            self.status = "loading"
            vocab_lines = vocab.read_text(encoding="utf-8").splitlines()
            vocab_map = {ch: i for i, ch in enumerate(vocab_lines)}
            vocab_size = len(vocab_map)
            backbone = DiT(
                dim=768,
                depth=18,
                heads=12,
                ff_mult=2,
                text_dim=512,
                text_mask_padding=False,
                conv_layers=4,
                mel_dim=100,
                text_num_embeds=vocab_size,
                pe_attn_head=1,
            )
            cfm = CFM(
                transformer=backbone,
                mel_spec_kwargs=dict(
                    n_fft=1024,
                    hop_length=256,
                    win_length=1024,
                    n_mel_channels=100,
                    target_sample_rate=24000,
                    mel_spec_type="vocos",
                ),
                odeint_kwargs=dict(method="euler"),
                vocab_char_map=vocab_map,
            )
            raw_sd = load_file(str(ckpt))
            cleaned = {
                k[10:]: v
                for k, v in raw_sd.items()
                if k.startswith("ema_model.")
                and k
                not in (
                    "ema_model.mel_spec.mel_stft.mel_scale.fb",
                    "ema_model.mel_spec.mel_stft.spectrogram.window",
                )
            }
            cfm.load_state_dict(cleaned, strict=True)
            dtype = torch.float16 if self.use_half else torch.float32
            cfm = cfm.to(device=self.device, dtype=dtype).eval()

            vocoder = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device=self.device, dtype=torch.float32).eval()

            self._vocab_map = vocab_map
            self._cfm = cfm
            self._vocoder = vocoder
            self.status = "ready"

    def _ensure_whisper(self) -> tuple:
        if self._whisper_model is not None and self._whisper_proc is not None:
            return self._whisper_proc, self._whisper_model
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        model_id = "openai/whisper-small"
        proc = AutoProcessor.from_pretrained(model_id)
        # Keep Whisper on CPU so Intel XPU torch.isin suppress_tokens kernel bug is avoided (~0.3s on Core Ultra 9)
        mod = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float32).to("cpu").eval()
        self._whisper_proc = proc
        self._whisper_model = mod
        return proc, mod

    @staticmethod
    def load_clean_audio(audio_path: str | Path, target_sr: int = 24000, max_sec: float = 9.0) -> np.ndarray:
        """Load arbitrary WAV/MP3/FLAC/OGG, convert mono, trim edge silences, cap max_sec."""
        wav, sr = librosa.load(str(audio_path), sr=target_sr, mono=True)
        wav = np.asarray(wav, dtype=np.float32)
        if len(wav) == 0:
            raise ValueError("Uploaded reference audio is empty.")
        wav, _ = librosa.effects.trim(wav, top_db=28)
        if len(wav) < int(target_sr * 0.8):
            raise ValueError("Reference sample is too short after trimming silence (need >= 1.5s of speech).")
        max_samples = int(target_sr * max_sec)
        if len(wav) > max_samples:
            wav = wav[:max_samples]
        pad_tail = np.zeros(int(target_sr * 0.05), dtype=np.float32)
        return np.concatenate([wav, pad_tail])

    def transcribe_hindi(self, audio_path: str | Path) -> str:
        """Auto-transcribe uploaded reference audio into Devanagari Hindi via Whisper."""
        wav16 = self.load_clean_audio(audio_path, target_sr=16000, max_sec=12.0)
        proc, mod = self._ensure_whisper()
        inputs = proc(wav16, sampling_rate=16000, return_tensors="pt")
        feats = inputs.input_features.to(device="cpu", dtype=torch.float32)
        with torch.inference_mode():
            gen_ids = mod.generate(feats, language="hi", task="transcribe", max_new_tokens=160)
        txt = proc.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        return self._filter_vocab(to_unified_devanagari(txt))

    def _filter_vocab(self, text: str) -> str:
        if not self._vocab_map:
            vocab_file = self.f5_dir / "vocab.txt"
            if vocab_file.exists():
                vocab_lines = vocab_file.read_text(encoding="utf-8").splitlines()
                self._vocab_map = {ch: i for i, ch in enumerate(vocab_lines)}
        if not self._vocab_map:
            return text
        filtered = "".join(ch for ch in text if ch in self._vocab_map)
        return re.sub(r"\s+", " ", filtered).strip()

    @staticmethod
    def _split_chunks(dev_text: str, max_chars: int = 115) -> list[str]:
        parts = re.split(r"(?<=[।.!?])\s+", dev_text.strip())
        chunks: list[str] = []
        buf = ""
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if len(buf) + len(p) + 1 <= max_chars:
                buf = (buf + " " + p).strip()
            else:
                if buf:
                    chunks.append(buf)
                while len(p) > max_chars:
                    split_at = p.rfind(" ", 0, max_chars)
                    if split_at <= 20:
                        split_at = max_chars
                    chunks.append(p[:split_at].strip())
                    p = p[split_at:].strip()
                buf = p
        if buf:
            chunks.append(buf)
        return chunks or [dev_text]

    def synthesize(
        self,
        text: str,
        ref_audio_path: str | Path,
        ref_text: str = "",
        speed: float = 1.0,
        nfe_step: int = 24,
    ) -> tuple[np.ndarray, int, str, str, float]:
        """Generate clean 24 kHz Hinglish voice note matching the reference voice & accent.

        Returns (wav_24k, sample_rate, normalized_gen_text, used_ref_text, elapsed_sec).
        """
        if not text or not text.strip():
            raise ValueError("Please enter text in Hinglish or Hindi to generate speech.")

        self.ensure_loaded()
        assert self._cfm is not None and self._vocoder is not None

        t0 = time.perf_counter()
        ref_wav = self.load_clean_audio(ref_audio_path, target_sr=self.sr, max_sec=8.5)

        if not ref_text or not ref_text.strip():
            ref_text_norm = self.transcribe_hindi(ref_audio_path)
        else:
            ref_text_norm = self._filter_vocab(to_unified_devanagari(ref_text))

        if not ref_text_norm:
            ref_text_norm = "नमस्ते।"
        if ref_text_norm[-1] not in ("।", ".", "!", "?"):
            ref_text_norm += "।"

        gen_text_norm = self._filter_vocab(to_unified_devanagari(text))
        if not gen_text_norm:
            raise ValueError("Could not normalize text into speakable Hindi/Hinglish characters.")
        if gen_text_norm[-1] not in ("।", ".", "!", "?"):
            gen_text_norm += "।"

        rms = float(np.sqrt(np.mean(ref_wav * ref_wav) + 1e-12))
        target_rms = 0.1
        ref_scaled = ref_wav * (target_rms / rms) if rms < target_rms else ref_wav
        ref_t = torch.from_numpy(ref_scaled).to(device=self.device, dtype=torch.float32).unsqueeze(0)
        ref_frames = ref_t.shape[-1] // 256
        ref_bytes = max(4, len(ref_text_norm.encode("utf-8")))
        spd = max(0.65, min(1.5, float(speed)))

        chunks = self._split_chunks(gen_text_norm)
        rendered: list[np.ndarray] = []

        with self._lock:
            for ch_text in chunks:
                gen_bytes = max(2, len(ch_text.encode("utf-8")))
                local_spd = spd * 0.35 if gen_bytes < 10 else spd
                est_gen_frames = int(round((ref_frames / ref_bytes) * gen_bytes / local_spd)) + 4
                total_dur = max(ref_frames + 24, ref_frames + est_gen_frames)
                combined = list(ref_text_norm + " " + ch_text)

                with torch.inference_mode():
                    mel_out, _ = self._cfm.sample(
                        cond=ref_t,
                        text=[combined],
                        duration=total_dur,
                        steps=int(nfe_step),
                        cfg_strength=2.0,
                        sway_sampling_coef=-1.0,
                    )
                    mel_gen = mel_out[:, ref_frames:, :].permute(0, 2, 1).float()
                    wav_chunk = self._vocoder.decode(mel_gen).squeeze().detach().cpu().numpy().astype(np.float32)

                if rms < target_rms:
                    wav_chunk = wav_chunk * (rms / target_rms)
                if len(wav_chunk) > 480:
                    fade = np.linspace(0.0, 1.0, 240, dtype=np.float32)
                    wav_chunk[:240] *= fade
                    wav_chunk[-240:] *= fade[::-1]
                rendered.append(wav_chunk)

        if hasattr(torch, "xpu") and self.device.type == "xpu":
            torch.xpu.synchronize()

        gap = np.zeros(int(self.sr * 0.12), dtype=np.float32)
        full = rendered[0] if len(rendered) == 1 else np.concatenate([x for seg in rendered for x in (seg, gap)][:-1])

        sos_hp = signal.butter(2, 75.0, btype="highpass", fs=self.sr, output="sos")
        full = signal.sosfilt(sos_hp, full.astype(np.float64)).astype(np.float32)

        peak = float(np.max(np.abs(full)))
        if peak > 1e-5:
            full = full * (0.86 / max(peak, 0.86))
        full = (0.90 * np.tanh(full / 0.90)).astype(np.float32)

        elapsed = time.perf_counter() - t0
        return full, self.sr, gen_text_norm, ref_text_norm, elapsed
