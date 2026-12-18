"""Hinglish Zero-Shot Voice Message Engine powered by Saravananravi/indicf5-hinglish.

Uses vendored IndicF5-compatible DiT/CFM (`vendor/indicf5/indicf5_model`) in mixed
`bfloat16` autocast on Intel Arc XPU (`float32` mel_spec & CPU `float32` Vocos) so
Devanagari + Roman-English code-switched Hinglish speaks crisply without dropping words.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import threading
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from safetensors.torch import load_file
from scipy import signal
import torch
from vocos import Vocos

from src.audio_io import configure_laptop_threads, load_clean_audio, pick_torch_device
from src.hinglish_normalizer import to_unified_devanagari

_INDICF5_ROOT = str((Path(__file__).resolve().parent.parent / "vendor" / "indicf5").resolve())
if _INDICF5_ROOT not in sys.path:
    sys.path.insert(0, _INDICF5_ROOT)

from indicf5_model import CFM, DiT
from indicf5_model.utils import convert_char_to_pinyin, get_tokenizer

_pick_device = pick_torch_device


class HinglishTtsEngine:
    """Zero-shot Hindi/Hinglish voice cloning TTS running on Intel Arc XPU (bf16 autocast)."""

    def __init__(self, models_dir: str | Path) -> None:
        self.models_dir = Path(models_dir)
        self.f5_dir = self.models_dir / "cloner" / "indicf5_hinglish"
        self.device = _pick_device()
        self.use_bf16 = self.device.type in ("xpu", "cuda")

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
            ckpt = self.f5_dir / "model.safetensors"
            vocab = self.f5_dir / "vocab.txt"
            if not ckpt.exists() or not vocab.exists():
                raise FileNotFoundError(
                    f"IndicF5-Hinglish checkpoints missing in {self.f5_dir}. Re-run setup or bootstrap_models."
                )

            self.status = "loading"
            configure_laptop_threads()
            vocab_map, vocab_size = get_tokenizer(str(vocab), "custom")
            backbone = DiT(
                dim=1024,
                depth=22,
                heads=16,
                ff_mult=2,
                text_dim=512,
                conv_layers=4,
                text_num_embeds=vocab_size,
                mel_dim=100,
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
            clean_sd = {}
            for k, v in raw_sd.items():
                if k in ("initted", "step"):
                    continue
                k2 = k[len("ema_model.") :] if k.startswith("ema_model.") else k
                clean_sd[k2] = v
            cfm.load_state_dict(clean_sd, strict=False)
            cfm = cfm.to(self.device).float().eval()

            # Keep Vocos strictly float32 on CPU to avoid ComplexHalf ISTFT NaN on XPU
            vocoder = Vocos.from_pretrained("charactr/vocos-mel-24khz").to("cpu").float().eval()

            self._vocab_map = vocab_map
            self._cfm = cfm
            self._vocoder = vocoder
            self.status = "ready"
            self.error = None

    def _ensure_whisper(self) -> None:
        if self._whisper_model is not None and self._whisper_proc is not None:
            return
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        try:
            self._whisper_proc = AutoProcessor.from_pretrained("openai/whisper-small", local_files_only=True)
            self._whisper_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small", local_files_only=True).to("cpu").eval()
        except Exception:
            self._whisper_proc = AutoProcessor.from_pretrained("openai/whisper-small")
            self._whisper_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to("cpu").eval()

    def transcribe_hindi(self, wav: np.ndarray, sr: int) -> str:
        """Auto-transcribe speaker reference audio via Whisper-small on CPU with anti-repeat guard."""
        self._ensure_whisper()
        assert self._whisper_proc is not None and self._whisper_model is not None
        if sr != 16000:
            wav = signal.resample_poly(wav.astype(np.float64), 16000, int(sr)).astype(np.float32)
        if len(wav) == 0:
            return ""
        peak = float(np.max(np.abs(wav)))
        if peak > 1e-4:
            wav = (wav / max(peak, 1.0) * 0.90).astype(np.float32)
        inp = self._whisper_proc(wav.astype(np.float32), sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            ids = self._whisper_model.generate(
                inp,
                language="hi",
                task="transcribe",
                no_repeat_ngram_size=3,
                max_new_tokens=96,
            )
        return self._whisper_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    @staticmethod
    def _split_chunks(text: str, max_chars: int = 120) -> list[str]:
        parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", text) if p.strip()]
        if not parts:
            return [text.strip()]
        chunks: list[str] = []
        cur = ""
        for p in parts:
            if cur and len(cur) + len(p) + 1 > max_chars:
                chunks.append(cur)
                cur = p
            else:
                cur = (cur + " " + p).strip() if cur else p
        if cur:
            chunks.append(cur)
        return chunks

    def synthesize(
        self,
        text: str = "",
        ref_audio_path: str | Path = "",
        ref_text: str = "",
        speed: float = 1.0,
        nfe_step: int = 24,
        gen_text: str | None = None,
        ref_wav_path: str | Path | None = None,
        steps: int | None = None,
    ) -> tuple[np.ndarray, int, str, str, float]:
        """Generate Hinglish voice message mimicking `ref_audio_path` verbatim."""
        self.ensure_loaded()
        assert self._cfm is not None and self._vocoder is not None

        t0 = time.perf_counter()
        use_ref_path = ref_wav_path if ref_wav_path is not None else ref_audio_path
        use_gen_text = gen_text if gen_text is not None else text
        use_steps = steps if steps is not None else nfe_step

        ref_wav = load_clean_audio(use_ref_path, target_sr=24000, min_sec=0.45, max_sec=8.5, trim_db=42.0, pad_tail_ms=90)
        # Only trim true dead silence (<-48 dB) so consonants/soft breaths never get clipped
        nz = np.flatnonzero(np.abs(ref_wav) > 0.004)
        if len(nz):
            ref_wav = ref_wav[max(0, int(nz[0]) - 600) : min(len(ref_wav), int(nz[-1]) + 1800)]
        rms = float(np.sqrt(np.mean(ref_wav ** 2) + 1e-12))
        if rms < 0.08:
            ref_wav = ref_wav * (0.095 / max(rms, 1e-6))
        peak_r = float(np.max(np.abs(ref_wav)))
        if peak_r > 0.92:
            ref_wav = ref_wav / peak_r * 0.88

        if not ref_text.strip():
            ref_text = self.transcribe_hindi(ref_wav, 24000)
        norm_ref = to_unified_devanagari(ref_text) if not any("\u0900" <= c <= "\u097f" for c in ref_text) else ref_text.strip()
        # Transliterate any remaining inline ASCII English words in mixed ref_text cleanly for IndicF5
        if any(("a" <= c <= "z" or "A" <= c <= "Z") for c in norm_ref):
            norm_ref = to_unified_devanagari(norm_ref)
        if not norm_ref:
            norm_ref = "नमस्ते।"
        if norm_ref[-1] not in ".!?।":
            norm_ref += "।"
        norm_ref_p = norm_ref + " "

        norm_gen = to_unified_devanagari(use_gen_text)
        if not norm_gen:
            raise ValueError("Please enter some Hinglish, Hindi, or English text to speak.")

        chunks = self._split_chunks(norm_gen, max_chars=125)
        ref_t = torch.from_numpy(ref_wav.astype(np.float32)).unsqueeze(0).to(self.device)
        spd = float(np.clip(speed, 0.70, 1.35))
        nfe = int(np.clip(use_steps if steps is not None else max(nfe_step, 32), 24, 36))

        wav_segments: list[np.ndarray] = []
        with self._lock, torch.inference_mode():
            mel_ref = self._cfm.mel_spec(ref_t).permute(0, 2, 1)
            ref_frames = mel_ref.shape[1]
            ref_chars = max(len(norm_ref_p.strip()), 1)
            # Ensure generous natural cadence (>=7.4 frames/char) so IndicF5 never clips or drifts back to ref_text
            char_rate = max(ref_frames / ref_chars, 7.4)

            for chunk_txt in chunks:
                full_text = convert_char_to_pinyin([norm_ref_p + chunk_txt])
                gen_chars = max(len(chunk_txt), 1)
                est_gen_frames = max(int(char_rate * gen_chars * 1.22 / spd) + 24, 60)
                dur = ref_frames + est_gen_frames

                amp_ctx = (
                    torch.amp.autocast(self.device.type, dtype=torch.bfloat16)
                    if self.use_bf16
                    else torch.inference_mode()
                )
                with amp_ctx:
                    mel, _ = self._cfm.sample(
                        cond=mel_ref,
                        text=full_text,
                        duration=dur,
                        steps=nfe,
                        cfg_strength=2.0,
                        sway_sampling_coef=-1.0,
                    )
                if self.device.type == "xpu":
                    torch.xpu.synchronize()

                mel_gen = mel[:, ref_frames:, :].float().permute(0, 2, 1).cpu()
                wav_c = self._vocoder.decode(mel_gen).squeeze().detach().numpy().astype(np.float32)
                sos = signal.butter(2, 75.0, btype="highpass", fs=24000, output="sos")
                wav_c = signal.sosfilt(sos, wav_c.astype(np.float64)).astype(np.float32)
                # Trim silent trailing padding & apply soft 20ms taper so end doesn't pop
                nz_out = np.flatnonzero(np.abs(wav_c) > 0.015)
                if len(nz_out):
                    end_idx = min(len(wav_c), int(nz_out[-1]) + 2880)
                    wav_c = wav_c[:end_idx].copy()
                    fade = min(480, len(wav_c) // 6)
                    if fade > 8:
                        wav_c[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                wav_segments.append(wav_c)

        if len(wav_segments) == 1:
            final_wav = wav_segments[0]
        else:
            gap = np.zeros(int(0.10 * 24000), dtype=np.float32)
            joined = []
            for idx, seg in enumerate(wav_segments):
                if idx > 0:
                    joined.append(gap)
                joined.append(seg)
            final_wav = np.concatenate(joined).astype(np.float32)

        peak = float(np.max(np.abs(final_wav))) if len(final_wav) else 0.0
        if peak > 1e-4:
            final_wav = np.tanh(final_wav / max(peak, 1e-4) * 1.05).astype(np.float32) * 0.88

        elapsed = time.perf_counter() - t0
        return final_wav, 24000, norm_gen, norm_ref.strip(), round(elapsed, 2)
