"""Zero-Shot Exact Voice & Accent Clone Engine powered by Seed-VC (Intel Arc XPU) + Custom Voice Store.

Features:
- Extracts & caches target speaker mel spectrogram, CAMPPlus style vector, and XLSR semantic prompt
- Supports Temporary (session-only, auto-cleaned) AND Permanent saved voice cards
- Real-time streaming conversion at 48 kHz mono I/O with energy-normalized SOLA crossfading
- Fast (4-step) vs Studio HD (8-step) diffusion modes + offline clip conversion preview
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

_pick_device = pick_torch_device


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
    """Real-time + offline Seed-VC zero-shot accent & voice replicator running on Intel Arc XPU."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.seed_dir = self.root_dir / "models" / "cloner" / "seed_vc"
        self.vendor_dir = self.root_dir / "vendor" / "seed_vc"
        self.voices_dir = self.root_dir / "voices"
        self.voices_dir.mkdir(parents=True, exist_ok=True)

        self.device = _pick_device()
        self.use_half = self.device.type in ("xpu", "cuda")
        self._lock = threading.Lock()

        # Model components (lazily loaded on first clone or activation)
        self._loaded = False
        self._smodel = None
        self._hift = None
        self._camp = None
        self._w2v_ext = None
        self._w2v = None
        self._to_mel = None
        self.target_sr = 22050
        self.hop_length = 256

        # Voice library
        self.profiles: dict[str, CustomVoiceProfile] = {}
        self.active_voice_id: str | None = None
        self._cached_prompts: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        # Streaming state (360 ms block + 640 ms context -> fixed ~1.04s window for zero-recomp speed)
        self.block_ms = 360
        self.ctx_ms = 640
        self.pad_ms = 40
        self.crossfade_ms = 20
        self.sola_search_ms = 14
        self.diffusion_steps = 4
        self.gate_db = -45.0
        self.last_infer_ms = 0.0

        self._in_hp_sos = signal.butter(2, 80.0, btype="highpass", fs=48000, output="sos")
        self._in_hp_zi = np.zeros((self._in_hp_sos.shape[0], 2), dtype=np.float64)
        self._post_sos = signal.butter(2, 85.0, btype="highpass", fs=48000, output="sos")
        self._post_zi = np.zeros((self._post_sos.shape[0], 2), dtype=np.float64)

        self._setup_buffers()
        self._load_saved_voices_index()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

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

    def reset(self) -> None:
        with self._lock:
            self._ring_48k.fill(0.0)
            self._pending_48k = np.zeros(0, dtype=np.float32)
            self._sola_tail.fill(0.0)
            self._out_fifo = np.zeros(0, dtype=np.float32)
            self._silence_blocks = 0
            self._in_hp_zi.fill(0.0)
            self._post_zi.fill(0.0)

    def _load_saved_voices_index(self) -> None:
        # Clean leftover temporary folders from prior runs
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

    def cleanup_temp_voices(self) -> None:
        with self._lock:
            to_del = [vid for vid, p in self.profiles.items() if not p.permanent]
            for vid in to_del:
                p = self.profiles.pop(vid, None)
                self._cached_prompts.pop(vid, None)
                if p is not None:
                    shutil.rmtree(p.ref_wav_path.parent, ignore_errors=True)
            if self.active_voice_id in to_del:
                self.active_voice_id = None
            shutil.rmtree(self.voices_dir / "_analysis", ignore_errors=True)

    def ensure_loaded(self) -> None:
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
            smodel.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=2048)

            hift_cfg = yaml.safe_load(hift_cfg_path.read_text(encoding="utf-8"))
            hift = HiFTGenerator(**hift_cfg["hift"], f0_predictor=ConvRNNF0Predictor(**hift_cfg["f0_predictor"]))
            hift.load_state_dict(torch.load(str(hift_path), map_location="cpu", weights_only=False))
            hift = hift.eval().to(self.device)

            camp = CAMPPlus(feat_dim=80, embedding_size=192)
            camp.load_state_dict(torch.load(str(camp_path), map_location="cpu", weights_only=False))
            camp = camp.eval().to(self.device)

            w2v_ext = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m")
            w2v = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m", use_safetensors=False)
            w2v.encoder.layers = w2v.encoder.layers[:12]
            w2v = w2v.to(self.device).eval()
            if self.use_half:
                w2v = w2v.half()

            mel_args = dict(
                n_fft=1024,
                win_size=1024,
                hop_size=self.hop_length,
                num_mels=80,
                sampling_rate=self.target_sr,
                fmin=0,
                fmax=8000,
                center=False,
            )
            self._to_mel = lambda x: mel_spectrogram(x, **mel_args)
            self._smodel = smodel
            self._hift = hift
            self._camp = camp
            self._w2v_ext = w2v_ext
            self._w2v = w2v
            self._loaded = True
            self._warmup_unlocked()

    def _warmup_unlocked(self) -> None:
        """Pre-compile XPU kernels at fixed window shape so first live mic block never stalls."""
        try:
            win_16k = np.zeros(int((self.ctx_ms + self.block_ms + self.pad_ms) * 16), dtype=np.float32)
            pf = int(2.2 * self.target_sr // self.hop_length)
            dummy_mel = torch.zeros((1, 80, pf), device=self.device, dtype=torch.float32)
            dummy_cond = torch.zeros((1, pf, 384), device=self.device, dtype=torch.float32)
            dummy_style = torch.zeros((1, 192), device=self.device, dtype=torch.float32)
            tlen = int(len(win_16k) / 16000.0 * self.target_sr // self.hop_length)
            dtype = torch.float16 if self.use_half else torch.float32
            with torch.inference_mode():
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_half):
                    inp = self._w2v_ext([win_16k], return_tensors="pt", sampling_rate=16000).input_values.to(
                        device=self.device, dtype=dtype
                    )
                    s_alt = self._w2v(inp).last_hidden_state.float()
                    cond = self._smodel.length_regulator(
                        s_alt, ylens=torch.LongTensor([tlen]).to(self.device), n_quantizers=3, f0=None
                    )[0]
                    cat_c = torch.cat([dummy_cond, cond], dim=1)
                    vc_t = self._smodel.cfm.inference(
                        cat_c,
                        torch.LongTensor([cat_c.size(1)]).to(self.device),
                        dummy_mel,
                        dummy_style,
                        None,
                        n_timesteps=4,
                        inference_cfg_rate=0.3,
                    )
                    _ = self._hift(vc_t[:, :, pf:].float())
            if hasattr(torch, "xpu") and self.device.type == "xpu":
                torch.xpu.synchronize()
        except Exception:
            pass

    def _extract_prompt(self, wav_path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.ensure_loaded()
        assert self._w2v_ext is not None and self._w2v is not None and self._camp is not None and self._smodel is not None

        raw22 = load_clean_audio(wav_path, target_sr=self.target_sr, min_sec=0.45, max_sec=2.2, trim_db=30.0)
        # For very short clips (< 1.4s), give Seed-VC DiT smoother prompt length while keeping timbre exact
        raw22_ctx, _ = prepare_short_prompt(raw22, self.target_sr, min_target_sec=1.55)
        raw16 = signal.resample_poly(raw22_ctx, 16000, self.target_sr).astype(np.float32)

        ref22_t = torch.from_numpy(raw22_ctx).unsqueeze(0).to(self.device)
        ref16_cpu = torch.from_numpy(raw16).unsqueeze(0)

        with torch.inference_mode():
            dtype = torch.float16 if self.use_half else torch.float32
            inp = self._w2v_ext([raw16], return_tensors="pt", sampling_rate=16000).input_values.to(
                device=self.device, dtype=dtype
            )
            s_ori = self._w2v(inp).last_hidden_state.float()

            fbank = torchaudio.compliance.kaldi.fbank(
                ref16_cpu, num_mel_bins=80, dither=0, sample_frequency=16000
            )
            fbank = fbank - fbank.mean(dim=0, keepdim=True)
            style2 = self._camp(fbank.unsqueeze(0).to(self.device))

            mel2 = self._to_mel(ref22_t.float())
            t_len = torch.LongTensor([mel2.size(2)]).to(self.device)
            prompt_cond = self._smodel.length_regulator(s_ori, ylens=t_len, n_quantizers=3, f0=None)[0]

        return style2.detach(), mel2.detach(), prompt_cond.detach()

    def _get_prompt_tensors(self, voice_id: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if voice_id in self._cached_prompts:
            return self._cached_prompts[voice_id]
        prof = self.profiles.get(voice_id)
        if prof is None:
            raise ValueError(f"Cloned voice '{voice_id}' not found.")
        if prof.prompt_pt_path.exists():
            blob = torch.load(str(prof.prompt_pt_path), map_location=self.device, weights_only=True)
            triple = (blob["style2"].to(self.device), blob["mel2"].to(self.device), blob["prompt_cond"].to(self.device))
        else:
            triple = self._extract_prompt(prof.ref_wav_path)
            torch.save(
                {
                    "style2": triple[0].cpu(),
                    "mel2": triple[1].cpu(),
                    "prompt_cond": triple[2].cpu(),
                },
                str(prof.prompt_pt_path),
            )
        self._cached_prompts[voice_id] = triple
        return triple

    def add_voice(
        self,
        name: str,
        sample_path: str | Path,
        permanent: bool = False,
        ref_text: str = "",
    ) -> CustomVoiceProfile:
        clean_name = re.sub(r"\s+", " ", name.strip()) or "Custom Voice"
        slug = re.sub(r"[^a-zA-Z0-9_-]", "", clean_name.lower().replace(" ", "_"))[:20] or "voice"
        uid = uuid.uuid4().hex[:6]
        voice_id = f"{'' if permanent else 'temp_'}{slug}_{uid}"

        vdir = self.voices_dir / voice_id
        vdir.mkdir(parents=True, exist_ok=True)
        clean_wav = vdir / "ref_clean.wav"
        prompt_pt = vdir / "seed_prompt.pt"

        try:
            wav = load_clean_audio(sample_path, target_sr=24000, min_sec=0.45, max_sec=10.0, trim_db=30.0)
            # Clean sub-80Hz laptop mic hum/rumble cleanly
            sos_hp = signal.butter(2, 80.0, btype="highpass", fs=24000, output="sos")
            wav = signal.sosfilt(sos_hp, wav.astype(np.float64)).astype(np.float32)
        except Exception:
            shutil.rmtree(vdir, ignore_errors=True)
            raise
        pk = float(np.max(np.abs(wav)))
        if pk > 1e-5:
            wav = wav * (0.75 / pk)
        sf.write(str(clean_wav), wav, 24000, subtype="PCM_16")
        dur = float(len(wav) / 24000.0)

        meta = {
            "voice_id": voice_id,
            "name": clean_name,
            "permanent": permanent,
            "ref_text": ref_text.strip(),
            "duration_sec": round(dur, 2),
            "created_at": time.time(),
        }
        (vdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        prof = CustomVoiceProfile(
            voice_id=voice_id,
            name=clean_name,
            permanent=permanent,
            ref_wav_path=clean_wav,
            prompt_pt_path=prompt_pt,
            ref_text=meta["ref_text"],
            duration_sec=dur,
            created_at=meta["created_at"],
        )
        with self._lock:
            self.profiles[voice_id] = prof

        # Precompute & cache prompt embedding immediately if Seed-VC is loaded or on background thread
        triple = self._extract_prompt(clean_wav)
        torch.save(
            {"style2": triple[0].cpu(), "mel2": triple[1].cpu(), "prompt_cond": triple[2].cpu()},
            str(prompt_pt),
        )
        self._cached_prompts[voice_id] = triple
        return prof

    def make_permanent(self, voice_id: str) -> CustomVoiceProfile:
        with self._lock:
            prof = self.profiles.get(voice_id)
            if prof is None:
                raise ValueError("Voice not found.")
            if prof.permanent:
                return prof
            new_id = voice_id.removeprefix("temp_")
            new_dir = self.voices_dir / new_id
            old_dir = prof.ref_wav_path.parent
            old_dir.rename(new_dir)
            new_prof = CustomVoiceProfile(
                voice_id=new_id,
                name=prof.name,
                permanent=True,
                ref_wav_path=new_dir / "ref_clean.wav",
                prompt_pt_path=new_dir / "seed_prompt.pt",
                ref_text=prof.ref_text,
                duration_sec=prof.duration_sec,
                created_at=prof.created_at,
            )
            meta_file = new_dir / "meta.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            meta["voice_id"] = new_id
            meta["permanent"] = True
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self.profiles.pop(voice_id, None)
            self.profiles[new_id] = new_prof
            if voice_id in self._cached_prompts:
                self._cached_prompts[new_id] = self._cached_prompts.pop(voice_id)
            if self.active_voice_id == voice_id:
                self.active_voice_id = new_id
            return new_prof

    def remove_voice(self, voice_id: str) -> None:
        with self._lock:
            prof = self.profiles.pop(voice_id, None)
            self._cached_prompts.pop(voice_id, None)
            if self.active_voice_id == voice_id:
                self.active_voice_id = None
            if prof is not None:
                shutil.rmtree(prof.ref_wav_path.parent, ignore_errors=True)

    def select_voice(self, voice_id: str) -> CustomVoiceProfile:
        if voice_id not in self.profiles:
            raise ValueError(f"Cloned voice '{voice_id}' not found.")
        self.ensure_loaded()
        self._get_prompt_tensors(voice_id)
        self.active_voice_id = voice_id
        self.reset()
        return self.profiles[voice_id]

    def update_config(self, diffusion_steps: int | None = None, gate_db: float | None = None) -> None:
        with self._lock:
            if diffusion_steps is not None:
                self.diffusion_steps = int(max(3, min(16, diffusion_steps)))
            if gate_db is not None:
                self.gate_db = float(gate_db)

    def _infer_window(self, audio_16k: np.ndarray, voice_id: str, steps: int) -> np.ndarray:
        if not self._loaded:
            self.ensure_loaded()
        style2, mel2, prompt_cond = self._get_prompt_tensors(voice_id)
        assert self._w2v_ext is not None and self._w2v is not None and self._smodel is not None and self._hift is not None

        # Keep prompt under ~2.2s (190 frames) so live Diffusion stays well inside real-time block budget
        max_pf = int(2.2 * self.target_sr // self.hop_length)
        if mel2.size(2) > max_pf:
            mel2 = mel2[:, :, :max_pf]
            prompt_cond = prompt_cond[:, :max_pf, :]

        pad_right_16k = int(self.pad_ms * 16)
        x16_pad = np.pad(audio_16k, (0, pad_right_16k), mode="constant")
        target_len = int(len(x16_pad) / 16000.0 * self.target_sr // self.hop_length)
        cfg_rate = 0.3 if steps <= 4 else 0.0

        with torch.inference_mode():
            dtype = torch.float16 if self.use_half else torch.float32
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_half):
                inp = self._w2v_ext([x16_pad], return_tensors="pt", sampling_rate=16000).input_values.to(
                    device=self.device, dtype=dtype
                )
                s_alt = self._w2v(inp).last_hidden_state.float()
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
                    inference_cfg_rate=cfg_rate,
                )
                vc_t = vc_t[:, :, mel2.size(2) :]
                vc_w = self._hift(vc_t.float()).squeeze()

        if hasattr(torch, "xpu") and self.device.type == "xpu":
            torch.xpu.synchronize()

        out22 = vc_w.detach().cpu().numpy().astype(np.float32)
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
            return (0.90 * np.tanh(y64.astype(np.float32) / 0.90)).astype(np.float32)
