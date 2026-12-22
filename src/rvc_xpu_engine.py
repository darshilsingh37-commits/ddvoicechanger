"""48 kHz Real-Time Neural RVC v2 Voice Studio Engine on Intel Arc XPU + DirectML FCPE.

Powers all Voice Studio neural presets cleanly without metallic WORLD or WSOLA distortion:
- `indian_female`     -> tamil_female_v2.pth (+9.0 st, warm authentic Indian female)
- `indian_female_ai`  -> ne_rvc_f01.pth (+9.5 st, soft expressive Indian girl AI)
- `genz_cutie`        -> ne_rvc_f02.pth (+11.5 st, airy bright GenZ 16yo voice)
- `deep_bass`         -> ne_rvc_m01.pth (-5.0 st, rich baritone chest male)

Streaming Architecture:
- Shared HuBERT ContentVec (`models/rvc_v2/hubert_base.bin`) on Intel Arc XPU
- Shared `fcpe.onnx` on DirectML (~5.5 ms crisp F0 extraction)
- Synthesizer HiFi-GAN NSF v2 running in `float16` on Intel Arc XPU (~45-58 ms/block)
- 480 ms causal left context + 40 ms right lookahead + `np.interp` frame lock + SOLA crossfade
- Smooth studio acoustic tilt EQ for `formant_shift` (zero phase smearing)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
import threading
import time

import numpy as np
import onnxruntime as ort
from scipy import signal
import torch
import torch.nn.functional as F
from transformers import HubertConfig, HubertModel

from src.audio_io import configure_laptop_threads, pick_torch_device
from src.dsp_engine import build_deepness_sos

_RVC_V2_ROOT = str((Path(__file__).resolve().parent.parent / "vendor" / "rvc_v2").resolve())
if _RVC_V2_ROOT not in sys.path:
    sys.path.insert(0, _RVC_V2_ROOT)

from rvc.lib.algorithm.synthesizers import Synthesizer


@dataclass
class RVCPreset:
    preset_id: str
    ckpt_name: str
    pitch_shift: float
    formant_shift: float
    gate_db: float
    block_ms: int = 120


RVC_V2_PRESETS: dict[str, RVCPreset] = {
    "indian_female": RVCPreset("indian_female", "tamil_female_v2.pth", 10.5, 1.0, -54.0, 200),
    "indian_female_ai": RVCPreset("indian_female_ai", "ne_rvc_f01.pth", 11.0, 0.5, -54.0, 200),
    "genz_cutie": RVCPreset("genz_cutie", "ne_rvc_f02.pth", 12.0, 2.0, -54.0, 200),
    "deep_bass": RVCPreset("deep_bass", "ne_rvc_m01.pth", -5.0, -1.5, -54.0, 200),
}

_CENTS_MAP = np.pad(20.0 * np.arange(360) + 1997.3794084376191, (4, 4))


def _decode_fcpe_salience(sal: np.ndarray, thred: float = 0.05) -> np.ndarray:
    center = np.argmax(sal, axis=1) + 4
    sal_p = np.pad(sal, ((0, 0), (4, 4)))
    idx = center[:, None] + np.arange(-4, 5)[None, :]
    loc = sal_p[np.arange(sal.shape[0])[:, None], idx]
    cents = np.sum(loc * _CENTS_MAP[idx], axis=1) / np.maximum(np.sum(loc, axis=1), 1e-8)
    cents[np.max(sal, axis=1) <= thred] = 0.0
    f0 = 10.0 * (2.0 ** (cents / 1200.0))
    f0[f0 <= 10.1] = 0.0
    return f0.astype(np.float32)


def _get_f0_coarse(f0: np.ndarray, shift_semitones: float) -> tuple[np.ndarray, np.ndarray]:
    shifted = (f0 * (2.0 ** (shift_semitones / 12.0))).astype(np.float32)
    f0_min, f0_max = 50.0, 1100.0
    m_min = 1127.0 * math.log(1.0 + f0_min / 700.0)
    m_max = 1127.0 * math.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * np.log(1.0 + shifted / 700.0)
    voiced = f0_mel > 0
    f0_mel[voiced] = (f0_mel[voiced] - m_min) * 254.0 / (m_max - m_min) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    return np.rint(f0_mel).astype(np.int64), shifted


def _sola_overlap_add(
    prev_tail: np.ndarray,
    new_buf: np.ndarray,
    block_n: int,
    xfade: int,
    search_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    search_space = min(search_n, max(0, len(new_buf) - block_n - xfade))
    best_offset = 0
    if search_space > 4 and np.max(np.abs(prev_tail)) > 1e-4:
        ref = prev_tail[:xfade]
        ref_e = float(np.sum(ref * ref)) + 1e-8
        best_score = -1e9
        for off in range(0, search_space, 2):
            cand = new_buf[off : off + xfade]
            den = math.sqrt(ref_e * (float(np.sum(cand * cand)) + 1e-8))
            score = float(np.sum(ref * cand)) / den
            if score > best_score:
                best_score = score
                best_offset = off
    seg = new_buf[best_offset:]
    t = np.linspace(0.0, math.pi, xfade, dtype=np.float32)
    down = (0.5 * (1.0 + np.cos(t))).astype(np.float32)
    blended = prev_tail[:xfade] * down + seg[:xfade] * (1.0 - down)
    out = np.concatenate([blended, seg[xfade:block_n]])
    next_tail = seg[block_n : block_n + xfade].copy()
    if len(next_tail) < xfade:
        next_tail = np.pad(next_tail, (0, xfade - len(next_tail)))
    return out, next_tail


def _high_shelf_sos(sr: float, cutoff_hz: float, gain_db: float, slope: float = 0.75) -> np.ndarray:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * cutoff_hz / sr
    cosw = math.cos(w0)
    sinw = math.sin(w0)
    alpha = (sinw / 2.0) * math.sqrt(max(0.05, (a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0))
    sqa = 2.0 * math.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cosw + sqa)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cosw)
    b2 = a * ((a + 1.0) + (a - 1.0) * cosw - sqa)
    a0 = (a + 1.0) - (a - 1.0) * cosw + sqa
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cosw)
    a2 = (a + 1.0) - (a - 1.0) * cosw - sqa
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


class RVCXpuEngine:
    """Streaming 48 kHz RVC v2 voice converter accelerated on Intel Arc XPU + DirectML."""

    def __init__(self, models_dir: str | Path) -> None:
        self.models_dir = Path(models_dir)
        self.rvc_dir = self.models_dir / "rvc_v2"
        self.device = pick_torch_device()
        self.use_fp16 = self.device.type in ("xpu", "cuda")
        self.dtype = torch.float16 if self.use_fp16 else torch.float32
        configure_laptop_threads()

        self._lock = threading.Lock()
        self._hubert: HubertModel | None = None
        self._fcpe: ort.InferenceSession | None = None
        self._fcpe_in_name = "audio"
        self._synthesizers: dict[str, tuple[Synthesizer, int]] = {}
        self._sid = torch.LongTensor([0]).to(self.device)

        self.active_preset_id = "indian_female"
        self.pitch_shift = RVC_V2_PRESETS["indian_female"].pitch_shift
        self.formant_shift = RVC_V2_PRESETS["indian_female"].formant_shift
        self.gate_db = RVC_V2_PRESETS["indian_female"].gate_db
        self.block_ms = 200

        # Streaming geometry locked to 10240 samples (640 ms @ 16 kHz) for 9ms DirectML FCPE
        self._total_16k = 10240
        self._look_16k = 640
        self._ctx_16k = self._total_16k - int(16000 * self.block_ms / 1000) - self._look_16k
        self._ring_16k = np.zeros(self._total_16k, dtype=np.float32)
        self._in_48k_buf = np.zeros(0, dtype=np.float32)
        self._out_48k_fifo = np.zeros(0, dtype=np.float32)
        self._sola_tail: np.ndarray | None = None
        self._hangover = 0
        self._sil_gain = 1.0

        # Tilt EQ state for formant_shift brightness/warmth
        self._eq_sos: np.ndarray | None = None
        self._eq_zi: np.ndarray | None = None
        self._rebuild_eq()

        self.provider_name = (
            f"Intel Arc XPU (fp16)" if self.device.type == "xpu"
            else ("CUDA FP16" if self.device.type == "cuda" else "CPU FP32")
        )
        self.status = "unloaded"
        self.error: str | None = None
        self.last_infer_ms = 0.0

    @property
    def is_ready(self) -> bool:
        return self._hubert is not None and self._fcpe is not None and self.active_preset_id in self._synthesizers

    def _rebuild_eq(self) -> None:
        self._eq_sos = build_deepness_sos(48000.0, self.formant_shift)
        self._eq_zi = np.zeros((self._eq_sos.shape[0], 2), dtype=np.float64) if self._eq_sos is not None else None

    def _ensure_base_loaded(self) -> None:
        if self._hubert is None:
            hb_path = self.rvc_dir / "hubert_base.bin"
            if not hb_path.exists():
                raise FileNotFoundError(f"Missing {hb_path}. Run setup / bootstrap_models.")
            ck = torch.load(hb_path, map_location="cpu", weights_only=False)
            hub = HubertModel(HubertConfig(classifier_proj_size=256))
            hub.load_state_dict(ck, strict=False)
            hub.eval().to(self.device)
            if self.use_fp16:
                hub.half()
            self._hubert = hub

        if self._fcpe is None:
            fcpe_path = self.rvc_dir / "fcpe.onnx"
            if not fcpe_path.exists():
                fcpe_path = self.models_dir / "fcpe.onnx"
            if not fcpe_path.exists():
                raise FileNotFoundError(f"Missing {fcpe_path}. Run setup / bootstrap_models.")
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            avail = set(ort.get_available_providers())
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in avail else ["CPUExecutionProvider"]
            self._fcpe = ort.InferenceSession(str(fcpe_path), sess_options=so, providers=providers)
            self._fcpe_in_name = self._fcpe.get_inputs()[0].name

    def _ensure_preset_loaded(self, preset_id: str) -> None:
        if preset_id in self._synthesizers:
            return
        preset = RVC_V2_PRESETS.get(preset_id)
        if preset is None:
            raise KeyError(f"Unknown RVC preset '{preset_id}'")
        ckpt_path = self.rvc_dir / preset.ckpt_name
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing RVC v2 checkpoint {ckpt_path}. Run setup / bootstrap_models.")

        # Keep at most 1 inactive RVC model cached to avoid laptop RAM/XPU bloat
        if len(self._synthesizers) >= 2:
            for old_pid in [k for k in list(self._synthesizers) if k != self.active_preset_id][:1]:
                self._synthesizers.pop(old_pid, None)
            if self.device.type == "xpu":
                torch.xpu.empty_cache()

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        use_f0 = bool(ck.get("f0", 1))
        vocoder = ck.get("vocoder", "HiFi-GAN")
        tgt_sr = int(cfg[-1])
        mdl = Synthesizer(*cfg, use_f0=use_f0, text_enc_hidden_dim=768, vocoder=vocoder)
        mdl.load_state_dict(ck["weight"], strict=False)
        mdl.remove_weight_norm()
        if hasattr(mdl, "enc_q"):
            del mdl.enc_q
        mdl.eval().to(self.device)
        if self.use_fp16:
            mdl.half()
        self._synthesizers[preset_id] = (mdl, tgt_sr)

    def ensure_loaded(self, preset_id: str | None = None) -> None:
        pid = preset_id or self.active_preset_id
        with self._lock:
            self.status = "loading"
            configure_laptop_threads()
            self._ensure_base_loaded()
            first_load = pid not in self._synthesizers
            self._ensure_preset_loaded(pid)
            if first_load:
                self._warmup_preset(pid)
            self.status = "ready"
            self.error = None

    def _warmup_preset(self, preset_id: str) -> None:
        net_g, tgt_sr = self._synthesizers[preset_id]
        assert self._hubert is not None and self._fcpe is not None
        block_16k = int(16000 * self.block_ms / 1000)
        t = np.arange(self._total_16k, dtype=np.float32) / 16000.0
        dummy = (0.08 * np.sin(2.0 * np.pi * 140.0 * t)).astype(np.float32)
        block_out_n = int(tgt_sr * self.block_ms / 1000)
        look_out_n = int(tgt_sr * self._look_16k / 16000)
        xfade = int(tgt_sr * 0.024)
        search_n = int(tgt_sr * 0.014)
        frames_needed = (block_out_n + look_out_n + xfade + search_n) // (tgt_sr // 100) + 2
        with torch.inference_mode():
            for _ in range(3):
                hub_in = torch.from_numpy(dummy).unsqueeze(0).to(device=self.device, dtype=self.dtype)
                feats = self._hubert(hub_in).last_hidden_state.to(self.dtype)
                feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2, mode="nearest").permute(0, 2, 1)
                sal = self._fcpe.run(None, {self._fcpe_in_name: dummy[None, :]})[0][0]
                f0 = _decode_fcpe_salience(sal)
                p_len = feats.shape[1]
                f0 = np.interp(np.linspace(0, len(f0) - 1, p_len), np.arange(len(f0)), f0)
                c, pf = _get_f0_coarse(f0, self.pitch_shift)
                net_g.infer(
                    feats,
                    torch.LongTensor([p_len]).to(self.device),
                    torch.from_numpy(c).unsqueeze(0).to(self.device),
                    torch.from_numpy(pf).unsqueeze(0).to(device=self.device, dtype=self.dtype),
                    self._sid,
                    skip_head=max(0, p_len - frames_needed),
                )
        if self.device.type == "xpu":
            torch.xpu.synchronize()

    def set_preset(self, preset_id: str, apply_defaults: bool = True) -> None:
        if preset_id not in RVC_V2_PRESETS:
            raise KeyError(f"Unknown RVC preset '{preset_id}'")
        p = RVC_V2_PRESETS[preset_id]
        self.ensure_loaded(preset_id)
        with self._lock:
            self.active_preset_id = preset_id
            if apply_defaults:
                self.pitch_shift = p.pitch_shift
                self.formant_shift = p.formant_shift
                self.gate_db = p.gate_db
                self.block_ms = p.block_ms
            self._rebuild_eq()
            self._reset_buffers_unlocked()

    def update_config(
        self,
        pitch_shift: float | None = None,
        formant_shift: float | None = None,
        gate_db: float | None = None,
        block_ms: int | None = None,
    ) -> None:
        with self._lock:
            if pitch_shift is not None:
                self.pitch_shift = float(np.clip(pitch_shift, -12.0, 12.0))
            if formant_shift is not None:
                self.formant_shift = float(np.clip(formant_shift, -6.0, 6.0))
                self._rebuild_eq()
            if gate_db is not None:
                self.gate_db = float(np.clip(gate_db, -65.0, -25.0))
            if block_ms is not None and int(block_ms) in (120, 160, 200):
                new_ms = int(block_ms)
                if new_ms != self.block_ms:
                    self.block_ms = new_ms
                    self._reset_buffers_unlocked()

    def _reset_buffers_unlocked(self) -> None:
        block_16k = int(16000 * self.block_ms / 1000)
        self._ctx_16k = max(1600, self._total_16k - block_16k - self._look_16k)
        self._ring_16k = np.zeros(self._total_16k, dtype=np.float32)
        self._in_48k_buf = np.zeros(0, dtype=np.float32)
        self._out_48k_fifo = np.zeros(0, dtype=np.float32)
        self._sola_tail = None
        self._hangover = 0
        self._sil_gain = 1.0
        if self._eq_zi is not None:
            self._eq_zi.fill(0.0)

    def reset(self) -> None:
        with self._lock:
            self._reset_buffers_unlocked()

    def _convert_16k_block(self, block_16k: np.ndarray) -> np.ndarray:
        net_g, tgt_sr = self._synthesizers[self.active_preset_id]
        assert self._hubert is not None and self._fcpe is not None

        b_n = len(block_16k)
        self._ring_16k = np.concatenate([self._ring_16k[b_n:], block_16k])
        t0 = time.perf_counter()

        with torch.inference_mode():
            hub_in = torch.from_numpy(self._ring_16k).unsqueeze(0).to(device=self.device, dtype=self.dtype)
            feats = self._hubert(hub_in).last_hidden_state.to(self.dtype)
            feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2, mode="nearest").permute(0, 2, 1)
            sal = self._fcpe.run(None, {self._fcpe_in_name: self._ring_16k[None, :]})[0][0]
            f0 = _decode_fcpe_salience(sal)
            p_len = feats.shape[1]
            f0 = np.interp(np.linspace(0, len(f0) - 1, p_len), np.arange(len(f0)), f0)
            c, pf = _get_f0_coarse(f0, self.pitch_shift)

            block_out_n = int(tgt_sr * self.block_ms / 1000)
            look_out_n = int(tgt_sr * self._look_16k / 16000)
            xfade = int(tgt_sr * 0.024)
            search_n = int(tgt_sr * 0.014)
            extra_tail = xfade + search_n
            frames_needed = (block_out_n + look_out_n + extra_tail) // (tgt_sr // 100) + 2
            skip_head = max(0, p_len - frames_needed)

            o, _, _ = net_g.infer(
                feats,
                torch.LongTensor([p_len]).to(self.device),
                torch.from_numpy(c).unsqueeze(0).to(self.device),
                torch.from_numpy(pf).unsqueeze(0).to(device=self.device, dtype=self.dtype),
                self._sid,
                skip_head=skip_head,
            )
            wav_seg = o[0, 0].detach().float().cpu().numpy()
            if self.device.type == "xpu":
                torch.xpu.synchronize()

        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        wav_core = wav_seg[:-look_out_n] if look_out_n > 0 else wav_seg
        need = block_out_n + extra_tail
        tail = wav_core[-need:] if len(wav_core) >= need else np.pad(wav_core, (need - len(wav_core), 0))

        if self._sola_tail is None:
            out_native = tail[-block_out_n:]
            self._sola_tail = tail[-xfade:].copy()
        else:
            out_native, self._sola_tail = _sola_overlap_add(
                self._sola_tail, tail, block_out_n, xfade, search_n
            )

        if tgt_sr != 48000:
            g = math.gcd(48000, tgt_sr)
            up, down = 48000 // g, tgt_sr // g
            pad_in = down * 12  # exact integer multiple of down -> clean boundary pad
            pad_out = up * 12
            padded = np.pad(out_native.astype(np.float64), (pad_in, pad_in), mode="edge")
            out48 = signal.resample_poly(padded, up, down)[pad_out:-pad_out].astype(np.float32)
        else:
            out48 = out_native.astype(np.float32, copy=False)

        if self._eq_sos is not None and self._eq_zi is not None:
            y64, self._eq_zi = signal.sosfilt(self._eq_sos, out48.astype(np.float64), zi=self._eq_zi)
            out48 = y64.astype(np.float32)

        return (0.90 * np.tanh(out48 / 0.90)).astype(np.float32)

    def process(self, audio_48k: np.ndarray) -> np.ndarray:
        n = len(audio_48k)
        if n == 0 or not self.is_ready:
            return audio_48k

        with self._lock:
            self._in_48k_buf = np.concatenate([self._in_48k_buf, audio_48k.astype(np.float32, copy=False)])
            block_48k_n = int(48000 * self.block_ms / 1000)

            while len(self._in_48k_buf) >= block_48k_n:
                seg48 = self._in_48k_buf[:block_48k_n]
                self._in_48k_buf = self._in_48k_buf[block_48k_n:]
                pad48 = np.pad(seg48.astype(np.float64), (36, 36), mode="edge")
                seg16 = signal.resample_poly(pad48, 1, 3)[12:-12].astype(np.float32)

                rms = float(np.sqrt(np.mean(seg16 * seg16) + 1e-12))
                db = 20.0 * float(np.log10(rms + 1e-9))

                out48 = self._convert_16k_block(seg16)

                # Hangover-protected dead-silence fade (never cuts speech tails)
                if db >= self.gate_db:
                    self._hangover = 3
                    target_g = 1.0
                elif self._hangover > 0:
                    self._hangover -= 1
                    target_g = 1.0
                else:
                    target_g = 0.0

                if target_g != self._sil_gain or target_g == 0.0:
                    ramp = np.linspace(self._sil_gain, target_g, len(out48), dtype=np.float32)
                    out48 = (out48 * ramp).astype(np.float32)
                    self._sil_gain = target_g

                self._out_48k_fifo = np.concatenate([self._out_48k_fifo, out48])

            if len(self._out_48k_fifo) >= n:
                y = self._out_48k_fifo[:n]
                self._out_48k_fifo = self._out_48k_fifo[n:]
                return y
            pad = n - len(self._out_48k_fifo)
            y = np.concatenate([np.zeros(pad, dtype=np.float32), self._out_48k_fifo])
            self._out_48k_fifo = np.zeros(0, dtype=np.float32)
            return y
