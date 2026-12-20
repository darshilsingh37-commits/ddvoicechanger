"""Real-Time Zero-Shot Voice Cloner powered by Seed-VC (wav2vec2-xls-r-300m + DiT + HiFT) on Intel Arc XPU.

Replaces Chinese/English-only MeanVC2 ASR bottleneck with 128-language continuous
XLS-R acoustic-semantic features so Hindi, Hinglish, and English words are preserved
100% faithfully without word substitution or robotic timbre.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import uuid

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from scipy import signal
import soundfile as sf
import torch
import torchaudio
import yaml

from src.audio_io import configure_laptop_threads, load_clean_audio, pick_torch_device, prepare_short_prompt
from src.dsp_engine import build_deepness_sos, wsola_pitch_shift
from src.meanvc2_engine import _df3_denoise_offline


@dataclass
class CustomVoiceProfile:
    voice_id: str
    name: str
    permanent: bool
    ref_wav_path: Path
    prompt_pt_path: Path
    ref_text: str
    duration_sec: float
    created_at: float


class SeedVCCloneEngine:
    """Streaming 48 kHz I/O wrapper around Seed-VC XLS-R zero-shot voice conversion."""

    def __init__(self, models_dir: str | Path, voices_dir: str | Path) -> None:
        self.models_dir = Path(models_dir)
        self.seed_dir = self.models_dir / "cloner" / "seed_vc"
        self.vendor_dir = (Path(__file__).resolve().parent.parent / "vendor" / "seed_vc").resolve()
        self.voices_dir = Path(voices_dir)
        self.voices_dir.mkdir(parents=True, exist_ok=True)

        self.device = pick_torch_device()
        self.use_half = self.device.type in ("xpu", "cuda")
        self._lock = threading.Lock()

        self._loaded = False
        self._smodel = None
        self._hift = None
        self._camp = None
        self._w2v_ext = None
        self._w2v = None
        self._to_mel = None
        self.target_sr = 22050
        self.hop_length = 256

        self.profiles: dict[str, CustomVoiceProfile] = {}
        self.active_voice_id: str | None = None
        self._prompt_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        # Streaming state: 360 ms block + 640 ms context + 40 ms lookahead
        self.block_ms = 360
        self.ctx_ms = 640
        self.pad_ms = 40
        self.crossfade_ms = 20
        self.sola_search_ms = 14
        self.diffusion_steps = 4
        self.pitch_shift = 0.0
        self.formant_shift = 0.0
        self.gate_db = -54.0
        self.last_infer_ms = 0.0

        self._in_hp_sos = signal.butter(2, 80.0, btype="highpass", fs=48000, output="sos")
        self._in_hp_zi = np.zeros((self._in_hp_sos.shape[0], 2), dtype=np.float64)
        self._post_sos = signal.butter(2, 85.0, btype="highpass", fs=48000, output="sos")
        self._post_zi = np.zeros((self._post_sos.shape[0], 2), dtype=np.float64)
        self._deepness_sos: np.ndarray | None = None
        self._deepness_zi: np.ndarray | None = None

        self._setup_buffers()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_ready(self) -> bool:
        return self._loaded and self.active_voice_id is not None

    def _setup_buffers(self) -> None:
        self.block_48k = int(round(self.block_ms * 48))
        self.ctx_48k = int(round(self.ctx_ms * 48))
        self.pad_48k = int(round(self.pad_ms * 48))
        self.cf_48k = int(round(self.crossfade_ms * 48))
        self.sola_48k = int(round(self.sola_search_ms * 48))

        self.fade_in = np.sin(np.linspace(0.0, np.pi / 2.0, self.cf_48k, dtype=np.float32)) ** 2
        self.fade_out = 1.0 - self.fade_in

        self._ring_48k = np.zeros(self.ctx_48k + self.block_48k, dtype=np.float32)
        self._pending_48k = np.zeros(0, dtype=np.float32)
        self._sola_tail = np.zeros(self.cf_48k, dtype=np.float32)
        self._out_fifo = np.zeros(0, dtype=np.float32)
        self._silence_blocks = 0

    def _rebuild_deepness_eq(self) -> None:
        if abs(self.formant_shift) < 0.05:
            self._deepness_sos = None
            self._deepness_zi = None
        else:
            self._deepness_sos = build_deepness_sos(48000.0, self.formant_shift)
            self._deepness_zi = np.zeros((self._deepness_sos.shape[0], 2), dtype=np.float64)

    def reset(self) -> None:
        with self._lock:
            self._ring_48k.fill(0.0)
            self._pending_48k = np.zeros(0, dtype=np.float32)
            self._sola_tail.fill(0.0)
            self._out_fifo = np.zeros(0, dtype=np.float32)
            self._silence_blocks = 0
            self._in_hp_zi.fill(0.0)
            self._post_zi.fill(0.0)
            if self._deepness_zi is not None:
                self._deepness_zi.fill(0.0)

    def load_saved_voices(self) -> list[CustomVoiceProfile]:
        with self._lock:
            self.profiles.clear()
            for entry in list(self.voices_dir.iterdir()):
                if not entry.is_dir():
                    continue
                meta_file = entry / "meta.json"
                if entry.name.startswith("temp_") or not meta_file.exists():
                    shutil.rmtree(entry, ignore_errors=True)
                    continue
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    vid = meta["voice_id"]
                    ref_wav = entry / "ref_clean.wav"
                    prompt_pt = entry / "seed_prompt.pt"
                    if ref_wav.exists():
                        self.profiles[vid] = CustomVoiceProfile(
                            voice_id=vid,
                            name=meta["name"],
                            permanent=True,
                            ref_wav_path=ref_wav,
                            prompt_pt_path=prompt_pt,
                            ref_text=meta.get("ref_text", ""),
                            duration_sec=float(meta.get("duration_sec", 0.0)),
                            created_at=float(meta.get("created_at", 0.0)),
                        )
                except Exception:
                    continue
            return list(self.profiles.values())

    def cleanup_temp_voices(self) -> None:
        with self._lock:
            to_del = [vid for vid, p in self.profiles.items() if not p.permanent]
            for vid in to_del:
                p = self.profiles.pop(vid, None)
                self._prompt_cache.pop(vid, None)
                if p is not None:
                    shutil.rmtree(p.ref_wav_path.parent, ignore_errors=True)
            if self.active_voice_id in to_del:
                self.active_voice_id = None
            shutil.rmtree(self.voices_dir / "_analysis", ignore_errors=True)

    def cleanup_temporary(self) -> None:
        self.cleanup_temp_voices()

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            configure_laptop_threads()
            if not hasattr(torch.jit, "script"):
                torch.jit.script = lambda fn=None, *a, **kw: (fn if callable(fn) else (lambda f: f))

            vstr = str(self.vendor_dir)
            if vstr not in sys.path:
                sys.path.insert(0, vstr)

            from modules.audio import mel_spectrogram
            from modules.campplus.DTDNN import CAMPPlus
            from modules.commons import build_model, load_checkpoint, recursive_munch
            from modules.hifigan.f0_predictor import ConvRNNF0Predictor
            from modules.hifigan.generator import HiFTGenerator
            from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

            cfg_path = self.seed_dir / "config_dit_mel_seed_uvit_xlsr_tiny.yml"
            ckpt_path = self.seed_dir / "DiT_uvit_tat_xlsr_ema.pth"
            hift_cfg_path = self.seed_dir / "hifigan.yml"
            hift_path = self.seed_dir / "hift.pt"
            camp_path = self.vendor_dir / "campplus_cn_common.bin"

            for p in (cfg_path, ckpt_path, hift_cfg_path, hift_path):
                if not p.exists():
                    raise FileNotFoundError(f"Seed-VC model file missing: {p}. Run bootstrap_models.")

            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            self.target_sr = int(cfg["preprocess_params"]["sr"])
            self.hop_length = int(cfg["preprocess_params"]["spect_params"]["hop_length"])

            mp = recursive_munch(cfg["model_params"])
            mp.dit_type = "DiT"
            smodel = build_model(mp, stage="DiT")
            smodel, _, _, _ = load_checkpoint(
                smodel, None, str(ckpt_path), load_only_params=True, ignore_modules=[], is_distributed=False
            )
            for k in smodel:
                smodel[k].eval().to(self.device)
            smodel.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=4096)
            if self.use_half:
                smodel.cfm.estimator.half()
                smodel.length_regulator.half()

            hift_cfg = yaml.safe_load(hift_cfg_path.read_text(encoding="utf-8"))
            f0_pred = ConvRNNF0Predictor(**hift_cfg["f0_predictor"])
            hift = HiFTGenerator(**hift_cfg["hift"], f0_predictor=f0_pred)
            hift.load_state_dict(torch.load(str(hift_path), map_location="cpu", weights_only=True))
            hift.eval().to(self.device)

            if not camp_path.exists():
                from huggingface_hub import hf_hub_download
                camp_dl = hf_hub_download("funasr/campplus", filename="campplus_cn_common.bin")
                shutil.copy2(camp_dl, camp_path)

            camp = CAMPPlus(feat_dim=80, embedding_size=192)
            camp.load_state_dict(torch.load(str(camp_path), map_location="cpu", weights_only=True))
            camp.eval().to(self.device)

            try:
                w2v_ext = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m", local_files_only=True)
                w2v = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m", local_files_only=True)
            except Exception:
                w2v_ext = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m")
                w2v = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")
            w2v.eval().to(self.device)
            if self.use_half:
                w2v.half()

            sp = cfg["preprocess_params"]["spect_params"]

            def _to_mel(wav_t: torch.Tensor) -> torch.Tensor:
                return mel_spectrogram(
                    wav_t,
                    n_fft=sp["n_fft"],
                    num_mels=sp["n_mels"],
                    sampling_rate=self.target_sr,
                    hop_size=sp["hop_length"],
                    win_size=sp["win_length"],
                    fmin=0,
                    fmax=None,
                    center=False,
                )

            self._smodel = smodel
            self._hift = hift
            self._camp = camp
            self._w2v_ext = w2v_ext
            self._w2v = w2v
            self._to_mel = _to_mel
            self._loaded = True
            self._warmup_xpu()

    def _warmup_xpu(self) -> None:
        if self.device.type not in ("xpu", "cuda"):
            return
        try:
            win_16k = int(round((self.ctx_ms + self.block_ms + self.pad_ms) * 16))
            dummy_16k = np.zeros(win_16k, dtype=np.float32)
            w16 = torch.from_numpy(dummy_16k).unsqueeze(0).to(self.device)
            max_pf = int(2.2 * self.target_sr // self.hop_length)
            dt = torch.float16 if self.use_half else torch.float32
            mel2 = torch.zeros((1, 80, max_pf), device=self.device, dtype=dt)
            style2 = torch.zeros((1, 192), device=self.device, dtype=dt)
            p_cond = torch.zeros((1, max_pf, 512), device=self.device, dtype=dt)
            tlen = int((win_16k / 16000.0) * self.target_sr / self.hop_length)
            with torch.inference_mode():
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_half):
                    for _ in range(2):
                        s_alt = self._xlsr_semantic(w16).float()
                        cond = self._smodel.length_regulator(
                            s_alt, ylens=torch.LongTensor([tlen]).to(self.device), n_quantizers=3, f0=None
                        )[0]
                        cat_c = torch.cat([p_cond, cond], dim=1)
                        vc_t = self._smodel.cfm.inference(
                            cat_c, torch.LongTensor([cat_c.size(1)]).to(self.device),
                            mel2, style2, None, n_timesteps=self.diffusion_steps, inference_cfg_rate=0.3,
                        )
                        _ = self._hift(vc_t[:, :, mel2.size(2):].float())
            if self.device.type == "xpu":
                torch.xpu.synchronize()
        except Exception:
            pass

    def _xlsr_semantic(self, wav16_t: torch.Tensor) -> torch.Tensor:
        w2v_in = self._w2v_ext(
            wav16_t.squeeze(0).cpu().numpy(),
            sampling_rate=16000,
            return_tensors="pt",
        ).input_values.to(self.device)
        if self.use_half:
            w2v_in = w2v_in.half()
        feats = self._w2v(w2v_in).last_hidden_state
        return torch.nn.functional.pad(feats, (0, 0, 1, 0), "constant", 0)

    def _extract_prompt(self, ref_wav_path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.ensure_loaded()
        audio, sr = sf.read(str(ref_wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        a22 = signal.resample_poly(audio, self.target_sr, sr).astype(np.float32) if sr != self.target_sr else audio
        a16 = signal.resample_poly(audio, 16000, sr).astype(np.float32) if sr != 16000 else audio

        max_22 = self.target_sr * 12
        if len(a22) > max_22:
            a22 = a22[:max_22]
            a16 = a16[: 16000 * 12]

        w22 = torch.from_numpy(a22).unsqueeze(0).to(self.device)
        w16 = torch.from_numpy(a16).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            fbank = torchaudio.compliance.kaldi.fbank(w16, num_mel_bins=80, dither=0, sample_frequency=16000)
            fbank = fbank - fbank.mean(dim=0, keepdim=True)
            style = self._camp(fbank.unsqueeze(0))

            mel = self._to_mel(w22)
            s_ref = self._xlsr_semantic(w16)
            if self.use_half:
                mel = mel.half()
                style = style.half()
                s_ref = s_ref.half()

            prompt_cond = self._smodel.length_regulator(
                s_ref, ylens=torch.LongTensor([mel.size(2)]).to(self.device), n_quantizers=3, f0=None
            )[0]

        if hasattr(torch, "xpu") and self.device.type == "xpu":
            torch.xpu.synchronize()
        return mel.detach().cpu(), style.detach().cpu(), prompt_cond.detach().cpu()

    def _get_prompt_on_device(self, voice_id: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if voice_id not in self._prompt_cache:
            prof = self.profiles[voice_id]
            loaded = False
            if prof.prompt_pt_path.exists():
                try:
                    data = torch.load(str(prof.prompt_pt_path), map_location="cpu", weights_only=True)
                    if isinstance(data, dict) and "prompt_mel" in data:
                        self._prompt_cache[voice_id] = (data["prompt_mel"], data["style"], data["prompt_cond"])
                        loaded = True
                except Exception:
                    loaded = False
            if not loaded:
                triple = self._extract_prompt(prof.ref_wav_path)
                self._prompt_cache[voice_id] = triple
                try:
                    torch.save(
                        {"prompt_mel": triple[0], "style": triple[1], "prompt_cond": triple[2]},
                        str(prof.prompt_pt_path),
                    )
                except Exception:
                    pass
        m, s, c = self._prompt_cache[voice_id]
        return m.to(self.device), s.to(self.device), c.to(self.device)

    def add_voice(
        self,
        name: str,
        audio_path: str | Path,
        permanent: bool = False,
        ref_text: str = "",
    ) -> CustomVoiceProfile:
        self.ensure_loaded()
        clean_name = (name or "Cloned Voice").strip()[:36]
        slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_") or "voice"
        vid = f"{'' if permanent else 'temp_'}{slug}_{uuid.uuid4().hex[:6]}"
        vdir = self.voices_dir / vid
        vdir.mkdir(parents=True, exist_ok=True)

        audio, sr = load_clean_audio(audio_path, target_sr=24000, max_sec=12.0)
        audio = _df3_denoise_offline(audio, sr=sr)
        audio, duration_sec = prepare_short_prompt(audio, sr=sr, min_sec=2.6, max_sec=10.5)

        clean_wav = vdir / "ref_clean.wav"
        sf.write(str(clean_wav), audio, sr)

        triple = self._extract_prompt(clean_wav)
        prompt_pt = vdir / "seed_prompt.pt"
        torch.save(
            {"prompt_mel": triple[0], "style": triple[1], "prompt_cond": triple[2]},
            str(prompt_pt),
        )
        self._prompt_cache[vid] = triple

        prof = CustomVoiceProfile(
            voice_id=vid,
            name=clean_name,
            permanent=permanent,
            ref_wav_path=clean_wav,
            prompt_pt_path=prompt_pt,
            ref_text=(ref_text or "").strip(),
            duration_sec=duration_sec,
            created_at=time.time(),
        )
        if permanent:
            meta = {
                "voice_id": vid,
                "name": clean_name,
                "permanent": True,
                "ref_text": prof.ref_text,
                "duration_sec": duration_sec,
                "created_at": prof.created_at,
            }
            (vdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        with self._lock:
            self.profiles[vid] = prof
        return prof

    def load_voice_from_audio(
        self,
        name: str,
        audio_path: str | Path,
        permanent: bool = False,
        ref_text: str = "",
    ) -> CustomVoiceProfile:
        return self.add_voice(name, audio_path, permanent=permanent, ref_text=ref_text)

    def make_permanent(self, voice_id: str) -> CustomVoiceProfile:
        with self._lock:
            prof = self.profiles.get(voice_id)
            if prof is None:
                raise KeyError(f"Unknown voice_id: {voice_id}")
            if prof.permanent:
                return prof
            new_vid = voice_id[5:] if voice_id.startswith("temp_") else voice_id
            old_dir = prof.ref_wav_path.parent
            new_dir = self.voices_dir / new_vid
            if old_dir != new_dir:
                shutil.move(str(old_dir), str(new_dir))
            new_prof = CustomVoiceProfile(
                voice_id=new_vid,
                name=prof.name,
                permanent=True,
                ref_wav_path=new_dir / "ref_clean.wav",
                prompt_pt_path=new_dir / "seed_prompt.pt",
                ref_text=prof.ref_text,
                duration_sec=prof.duration_sec,
                created_at=prof.created_at,
            )
            meta = {
                "voice_id": new_vid,
                "name": new_prof.name,
                "permanent": True,
                "ref_text": new_prof.ref_text,
                "duration_sec": new_prof.duration_sec,
                "created_at": new_prof.created_at,
            }
            (new_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self.profiles.pop(voice_id, None)
            self.profiles[new_vid] = new_prof
            if voice_id in self._prompt_cache:
                self._prompt_cache[new_vid] = self._prompt_cache.pop(voice_id)
            if self.active_voice_id == voice_id:
                self.active_voice_id = new_vid
            return new_prof

    def save_permanent_voice(self, voice_id: str) -> CustomVoiceProfile:
        return self.make_permanent(voice_id)

    def remove_voice(self, voice_id: str) -> None:
        with self._lock:
            prof = self.profiles.pop(voice_id, None)
            self._prompt_cache.pop(voice_id, None)
            if self.active_voice_id == voice_id:
                self.active_voice_id = None
            if prof is not None:
                shutil.rmtree(prof.ref_wav_path.parent, ignore_errors=True)

    def delete_voice(self, voice_id: str) -> None:
        self.remove_voice(voice_id)

    def select_voice(self, voice_id: str, apply_defaults: bool = True) -> CustomVoiceProfile:
        if voice_id not in self.profiles:
            raise KeyError(f"Unknown cloned voice '{voice_id}'")
        self.ensure_loaded()
        self._get_prompt_on_device(voice_id)
        try:
            win_16k = int(round((self.ctx_ms + self.block_ms) * 16))
            self._infer_window(np.zeros(win_16k, dtype=np.float32), voice_id, self.diffusion_steps)
        except Exception:
            pass
        with self._lock:
            self.active_voice_id = voice_id
            if apply_defaults:
                self.pitch_shift = 0.0
                self.formant_shift = 0.0
                self.gate_db = -54.0
                self._rebuild_deepness_eq()
            self._ring_48k.fill(0.0)
            self._pending_48k = np.zeros(0, dtype=np.float32)
            self._sola_tail.fill(0.0)
            self._out_fifo = np.zeros(0, dtype=np.float32)
            self._silence_blocks = 0
        return self.profiles[voice_id]

    def update_config(
        self,
        pitch_shift: float | None = None,
        formant_shift: float | None = None,
        gate_db: float | None = None,
        diffusion_steps: int | None = None,
        n_steps: int | None = None,
        block_ms: int | None = None,
    ) -> None:
        with self._lock:
            if pitch_shift is not None:
                self.pitch_shift = float(np.clip(pitch_shift, -12.0, 12.0))
            if formant_shift is not None:
                self.formant_shift = float(np.clip(formant_shift, -6.0, 6.0))
                self._rebuild_deepness_eq()
            if gate_db is not None:
                self.gate_db = float(np.clip(gate_db, -65.0, -25.0))
            steps_val = diffusion_steps if diffusion_steps is not None else n_steps
            if steps_val is not None:
                self.diffusion_steps = int(max(3, min(8, int(steps_val))))

    def update_params(
        self,
        pitch_shift: float | None = None,
        formant_shift: float | None = None,
        gate_db: float | None = None,
        diffusion_steps: int | None = None,
    ) -> None:
        self.update_config(
            pitch_shift=pitch_shift,
            formant_shift=formant_shift,
            gate_db=gate_db,
            diffusion_steps=diffusion_steps,
        )

    def _infer_window(self, audio_16k: np.ndarray, voice_id: str, steps: int = 4, cfg_rate: float = 0.3) -> np.ndarray:
        if not self._loaded:
            self.ensure_loaded()
        mel2, style2, prompt_cond = self._get_prompt_on_device(voice_id)

        max_pf = int(2.2 * self.target_sr // self.hop_length)
        if mel2.size(2) > max_pf:
            mel2 = mel2[:, :, :max_pf]
            prompt_cond = prompt_cond[:, :max_pf, :]

        if self.pad_48k > 0:
            pad16 = int(round(self.pad_ms * 16))
            audio_16k = np.concatenate([audio_16k, np.zeros(pad16, dtype=np.float32)])

        w16 = torch.from_numpy(audio_16k).unsqueeze(0).to(self.device)
        target_len = int((len(audio_16k) / 16000.0) * self.target_sr / self.hop_length)
        eff_cfg = 0.3 if steps <= 4 else 0.0

        with torch.inference_mode():
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_half):
                s_alt = self._xlsr_semantic(w16).float()
                cond = self._smodel.length_regulator(
                    s_alt, ylens=torch.LongTensor([target_len]).to(self.device), n_quantizers=3, f0=None
                )[0]
                cat_c = torch.cat([prompt_cond, cond], dim=1)
                vc_t = self._smodel.cfm.inference(
                    cat_c,
                    torch.LongTensor([cat_c.size(1)]).to(self.device),
                    mel2,
                    style2,
                    None,
                    n_timesteps=steps,
                    inference_cfg_rate=eff_cfg,
                )
                vc_t = vc_t[:, :, mel2.size(2) :]
                vc_w = self._hift(vc_t.float()).squeeze()

        if hasattr(torch, "xpu") and self.device.type == "xpu":
            torch.xpu.synchronize()

        out22 = vc_w.detach().cpu().numpy().astype(np.float32)
        if abs(self.pitch_shift) >= 0.05:
            out22 = wsola_pitch_shift(out22, self.pitch_shift, self.target_sr)
        out48 = signal.resample_poly(out22, 320, 147).astype(np.float32)
        if len(out48) > self.pad_48k + self.block_48k:
            out48 = out48[: -self.pad_48k]
        return out48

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
        if n == 0 or not self.active_voice_id:
            return audio_48k

        with self._lock:
            hp64, self._in_hp_zi = signal.sosfilt(self._in_hp_sos, audio_48k.astype(np.float64), zi=self._in_hp_zi)
            clean_in = hp64.astype(np.float32)
            self._pending_48k = np.concatenate([self._pending_48k, clean_in])

            while len(self._pending_48k) >= self.block_48k:
                blk = self._pending_48k[: self.block_48k]
                self._pending_48k = self._pending_48k[self.block_48k :]

                rms = float(np.sqrt(np.mean(blk * blk) + 1e-12))
                rms_db = 20.0 * float(np.log10(rms + 1e-9))
                if rms_db >= self.gate_db:
                    self._silence_blocks = 0
                else:
                    self._silence_blocks += 1

                self._ring_48k[: -self.block_48k] = self._ring_48k[self.block_48k :]
                self._ring_48k[-self.block_48k :] = blk

                if self._silence_blocks > 1 or rms_db < (self.gate_db - 6.0):
                    sil = np.zeros(self.block_48k, dtype=np.float32)
                    sil[: self.cf_48k] = self._sola_tail * self.fade_out
                    self._sola_tail.fill(0.0)
                    self._out_fifo = np.concatenate([self._out_fifo, sil])
                else:
                    t0 = time.perf_counter()
                    a16 = signal.resample_poly(self._ring_48k, 1, 3).astype(np.float32)
                    synth48 = self._infer_window(a16, self.active_voice_id, self.diffusion_steps)
                    self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
                    out_blk = self._sola_append(synth48)
                    if rms_db < self.gate_db:
                        out_blk = out_blk * 0.20
                    self._out_fifo = np.concatenate([self._out_fifo, out_blk])

            if len(self._out_fifo) >= n:
                y = self._out_fifo[:n]
                self._out_fifo = self._out_fifo[n:]
            else:
                pad = n - len(self._out_fifo)
                y = np.concatenate([np.zeros(pad, dtype=np.float32), self._out_fifo])
                self._out_fifo = np.zeros(0, dtype=np.float32)

            y64, self._post_zi = signal.sosfilt(self._post_sos, y.astype(np.float64), zi=self._post_zi)
            if self._deepness_sos is not None and self._deepness_zi is not None:
                y64, self._deepness_zi = signal.sosfilt(self._deepness_sos, y64, zi=self._deepness_zi)
            return (0.88 * np.tanh(y64.astype(np.float32) / 0.88)).astype(np.float32)
