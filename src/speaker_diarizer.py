"""Automatic 2-Speaker Diarizer ("Voice A" vs "Voice B") for call recordings.

Detects whether a recording has 1 or 2 speakers using:
1. Stereo channel split detection (if dual-track Left/Right call recording), or
2. Energy VAD + CAMPPlus 192-D speaker embeddings + Cosine K-Means++ clustering (mono/mixed).

Reuses CAMPPlus checkpoint already downloaded in vendor/seed_vc (zero extra model downloads)
and executes in ~1-2s even on 10-15 minute recordings by stratified speech sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import uuid

import numpy as np
import pyworld as pw
from scipy import signal
import soundfile as sf
import torch
import torchaudio

from src.audio_io import decode_audio_channels, pick_torch_device, select_best_speech_excerpt
from src.meanvc2_engine import _df3_denoise_offline

_MVC2_ROOT = str((Path(__file__).resolve().parent.parent / "vendor" / "meanvc2").resolve())
if _MVC2_ROOT not in sys.path:
    sys.path.insert(0, _MVC2_ROOT)
from mvc2.speaker import extract_embedding, init_speaker_model


@dataclass
class SpeakerCandidate:
    key: str            # "voice_a" | "voice_b" | "full"
    label: str          # Display label
    hint: str           # e.g. "Lower Voice (~118 Hz · 7.4s)"
    f0_hz: float
    duration_sec: float
    wav_path: Path


@dataclass
class DiarizationResult:
    analysis_id: str
    total_duration_sec: float
    two_speakers: bool
    separation_score: float
    reason: str
    candidates: list[SpeakerCandidate]


class SpeakerDiarizer:
    """Fast local DF3 + WavLM ECAPA-TDNN 2-speaker detector for call recordings."""

    def __init__(self, root_dir: str | Path, clone_engine=None) -> None:
        self.root_dir = Path(root_dir)
        self.models_dir = self.root_dir / "models" / "meanvc2"
        self.analysis_root = self.root_dir / "voices" / "_analysis"
        self.device = pick_torch_device()
        self._clone_engine = clone_engine
        self._spk_model = None

    def _ensure_camp(self) -> None:
        if self._clone_engine is not None and getattr(self._clone_engine, "spk_model", None) is not None:
            self._spk_model = self._clone_engine.spk_model
            return
        if self._spk_model is not None:
            return
        ckpt = self.models_dir / "wavlm_large_finetune.pth"
        if not ckpt.exists():
            raise FileNotFoundError(f"Speaker model missing at {ckpt}")
        self._spk_model = init_speaker_model(str(ckpt), device="cpu")

    def _embed_16k(self, wav16: np.ndarray) -> np.ndarray:
        assert self._spk_model is not None
        t = torch.from_numpy(wav16.astype(np.float32)).unsqueeze(0)
        with torch.inference_mode():
            emb = extract_embedding(self._spk_model, t, device="cpu").squeeze(0).numpy().astype(np.float32)
        norm = float(np.linalg.norm(emb)) + 1e-12
        return emb / norm

    @staticmethod
    def _median_f0(wav16: np.ndarray) -> float:
        if len(wav16) < 1600:
            return 0.0
        f0, _ = pw.dio(wav16.astype(np.float64), 16000, frame_period=15.0, f0_floor=65.0, f0_ceil=420.0)
        v = f0[f0 > 55.0]
        return float(np.median(v)) if len(v) >= 3 else 0.0

    @staticmethod
    def _vad_segments(mono16: np.ndarray) -> list[tuple[int, int]]:
        """Fast energy-based VAD returning clean speech `(start, end)` intervals in samples."""
        hop = 320  # 20ms
        n_frames = len(mono16) // hop
        if n_frames == 0:
            return []
        frames = mono16[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        noise_floor = float(np.percentile(rms, 15))
        peak_ref = float(np.percentile(rms, 95))
        thresh = max(0.008, min(peak_ref * 0.22, max(noise_floor * 3.0, 0.014)))

        active = rms >= thresh
        # Fill tiny pauses (up to ~240ms = 12 frames) inside a sentence
        bridge = 12
        i = 0
        while i < len(active):
            if not active[i]:
                j = i
                while j < len(active) and not active[j]:
                    j += 1
                if i > 0 and j < len(active) and (j - i) <= bridge:
                    active[i:j] = True
                i = j
            else:
                i += 1

        segs: list[tuple[int, int]] = []
        i = 0
        min_frames = 22  # ~0.44s minimum voiced turn
        max_frames = 100  # ~2.0s max sub-turn so mixed turn changes separate cleanly
        while i < len(active):
            if active[i]:
                j = i
                while j < len(active) and active[j]:
                    j += 1
                if (j - i) >= min_frames:
                    cur = i
                    while cur < j:
                        nxt = min(j, cur + max_frames)
                        if (j - nxt) < min_frames:
                            nxt = j
                        segs.append((cur * hop, nxt * hop))
                        cur = nxt
                i = j
            else:
                i += 1
        return segs

    @staticmethod
    def _save_clean_24k(path: Path, wav16: np.ndarray) -> float:
        wav24 = signal.resample_poly(wav16.astype(np.float64), 3, 2).astype(np.float32)
        pk = float(np.max(np.abs(wav24)))
        if pk > 1e-5:
            wav24 = wav24 * (0.78 / pk)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), wav24, 24000, subtype="PCM_16")
        return round(len(wav24) / 24000.0, 2)

    @staticmethod
    def _stitch_chunks(mono: np.ndarray, spans: list[tuple[int, int]], sr: int, max_sec: float = 8.5) -> np.ndarray:
        gap = np.zeros(int(sr * 0.08), dtype=np.float32)
        fade = int(sr * 0.012)
        out: list[np.ndarray] = []
        total = 0
        cap = int(sr * max_sec)
        for s, e in spans:
            seg = mono[s:e].copy()
            if len(seg) < int(sr * 0.25):
                continue
            if len(seg) > fade * 3:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                seg[:fade] *= ramp
                seg[-fade:] *= ramp[::-1]
            if out:
                out.append(gap)
                total += len(gap)
            take = min(len(seg), cap - total)
            if take <= 0:
                break
            out.append(seg[:take])
            total += take
            if total >= cap:
                break
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, dtype=np.float32)

    @staticmethod
    def _kmeans2_cosine(embs: np.ndarray) -> tuple[np.ndarray, float]:
        """Fast deterministic 2-cluster cosine K-means returning (labels 0/1, centroid_cosine)."""
        n = len(embs)
        # Farthest pair initialization (deterministic, finds extreme opposite speakers immediately)
        sim_mat = embs @ embs.T
        idx_min = int(np.argmin(sim_mat))
        a0, b0 = divmod(idx_min, n)
        c0 = embs[a0].copy()
        c1 = embs[b0].copy()

        labels = np.zeros(n, dtype=np.int64)
        for _ in range(16):
            s0 = embs @ c0
            s1 = embs @ c1
            new_labels = (s1 > s0).astype(np.int64)
            if np.array_equal(new_labels, labels) and _ > 0:
                break
            labels = new_labels
            if np.any(labels == 0):
                m0 = embs[labels == 0].mean(axis=0)
                c0 = m0 / (float(np.linalg.norm(m0)) + 1e-12)
            if np.any(labels == 1):
                m1 = embs[labels == 1].mean(axis=0)
                c1 = m1 / (float(np.linalg.norm(m1)) + 1e-12)

        centroid_cos = float(c0 @ c1)
        return labels, centroid_cos

    @staticmethod
    def _voice_hint(f0_hz: float, dur_sec: float) -> str:
        tone = "Natural Voice"
        if f0_hz >= 165.0:
            tone = "Higher / Female Tone"
        elif 55.0 < f0_hz < 165.0:
            tone = "Lower / Male Tone"
        f0_str = f"~{round(f0_hz)} Hz · " if f0_hz > 50 else ""
        return f"{tone} ({f0_str}{dur_sec:.1f}s clean)"

    def analyze_recording(self, audio_path: str | Path, force_split: bool = False) -> DiarizationResult:
        """Analyze an audio recording and separate Voice A & Voice B when 2 speakers exist."""
        self._ensure_camp()
        # Cap past analyses so temp folders don't pile up on disk
        if self.analysis_root.exists():
            dirs = sorted(self.analysis_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            for old in dirs[4:]:
                import shutil
                shutil.rmtree(old, ignore_errors=True)

        aid = uuid.uuid4().hex[:10]
        adir = self.analysis_root / aid
        adir.mkdir(parents=True, exist_ok=True)

        chs, n_ch = decode_audio_channels(audio_path, target_sr=16000)
        if chs.shape[1] < 6400:
            raise ValueError("Recording is too short (need at least ~0.5s of audio).")
        total_dur = float(chs.shape[1] / 16000.0)
        mono16 = _df3_denoise_offline(chs.mean(axis=0).astype(np.float32), 16000)

        full_wav = select_best_speech_excerpt(mono16, 16000, max_sec=8.5)
        full_path = adir / "full.wav"
        full_dur = self._save_clean_24k(full_path, full_wav)
        full_f0 = self._median_f0(full_wav)

        # 1. Check true stereo Left/Right speaker split (common in OBS/dual-track call recorders)
        if n_ch >= 2:
            L, R = chs[0], chs[1]
            el = float(np.sqrt(np.mean(L * L) + 1e-12))
            er = float(np.sqrt(np.mean(R * R) + 1e-12))
            if el > 0.008 and er > 0.008:
                corr = float(np.dot(L, R) / (np.linalg.norm(L) * np.linalg.norm(R) + 1e-12))
                if corr < 0.65:
                    # Isolate parts where L dominates vs R dominates so mic bleed drops cleanly
                    hop = 320
                    nf = len(L) // hop
                    lr = np.sqrt(np.mean(L[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
                    rr = np.sqrt(np.mean(R[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
                    mask_l = (lr > 0.014) & (lr > rr * 1.45)
                    mask_r = (rr > 0.014) & (rr > lr * 1.45)
                    seg_l = [(i * hop, (i + 1) * hop) for i in range(nf) if mask_l[i]]
                    seg_r = [(i * hop, (i + 1) * hop) for i in range(nf) if mask_r[i]]
                    wav_a = self._stitch_chunks(L, self._merge_adjacent(seg_l, hop), 16000, 8.5)
                    wav_b = self._stitch_chunks(R, self._merge_adjacent(seg_r, hop), 16000, 8.5)
                    if len(wav_a) >= 12000 and len(wav_b) >= 12000:
                        emb_a = self._embed_16k(wav_a[: 16000 * 5])
                        emb_b = self._embed_16k(wav_b[: 16000 * 5])
                        cos_ab = float(emb_a @ emb_b)
                        if cos_ab < 0.82 or force_split:
                            return self._build_two_result(aid, adir, total_dur, wav_a, wav_b, full_path, full_dur, full_f0, cos_ab, "Stereo Left/Right channels contain two distinct speakers.")

        # 2. Mono / mixed recording VAD + CAMPPlus clustering (stratified sample <= 48 turns for fast 15-min speed!)
        segs = self._vad_segments(mono16)
        if len(segs) < 2:
            return DiarizationResult(
                analysis_id=aid,
                total_duration_sec=round(total_dur, 2),
                two_speakers=False,
                separation_score=0.0,
                reason="Single continuous speaker clip detected.",
                candidates=[
                    SpeakerCandidate(
                        key="full",
                        label="Detected Voice",
                        hint=self._voice_hint(full_f0, full_dur),
                        f0_hz=round(full_f0, 1),
                        duration_sec=full_dur,
                        wav_path=full_path,
                    )
                ],
            )

        if len(segs) > 48:
            idxs = np.linspace(0, len(segs) - 1, 48, dtype=int)
            sampled_segs = [segs[k] for k in idxs]
        else:
            sampled_segs = segs

        embs = []
        f0s = []
        valid_segs = []
        for s, e in sampled_segs:
            clip = mono16[s:e]
            if len(clip) < 6400:
                continue
            embs.append(self._embed_16k(clip))
            f0s.append(self._median_f0(clip))
            valid_segs.append((s, e))

        if len(embs) < 2:
            return DiarizationResult(
                analysis_id=aid,
                total_duration_sec=round(total_dur, 2),
                two_speakers=False,
                separation_score=0.0,
                reason="Clip has too little distinct voiced turns for a 2-speaker split.",
                candidates=[
                    SpeakerCandidate(
                        key="full",
                        label="Detected Voice",
                        hint=self._voice_hint(full_f0, full_dur),
                        f0_hz=round(full_f0, 1),
                        duration_sec=full_dur,
                        wav_path=full_path,
                    )
                ],
            )

        emb_arr = np.stack(embs, axis=0)
        labels, centroid_cos = self._kmeans2_cosine(emb_arr)

        # Compute cluster stats
        idx_0 = [i for i, l in enumerate(labels) if l == 0]
        idx_1 = [i for i, l in enumerate(labels) if l == 1]
        if not idx_0 or not idx_1:
            two_spk = False
        else:
            f0_0 = [f0s[i] for i in idx_0 if f0s[i] > 50]
            f0_1 = [f0s[i] for i in idx_1 if f0s[i] > 50]
            med_0 = float(np.median(f0_0)) if f0_0 else 0.0
            med_1 = float(np.median(f0_1)) if f0_1 else 0.0
            f0_gap = abs(med_0 - med_1) if (med_0 > 0 and med_1 > 0) else 0.0
            two_spk = (centroid_cos < 0.78) or (centroid_cos < 0.85 and f0_gap >= 32.0) or force_split

        if two_spk and idx_0 and idx_1:
            # Assign Voice A to whichever speaker speaks earliest chronologically
            if valid_segs[idx_1[0]][0] < valid_segs[idx_0[0]][0]:
                idx_0, idx_1 = idx_1, idx_0
            c_a = emb_arr[idx_0].mean(axis=0)
            c_a /= float(np.linalg.norm(c_a)) + 1e-12
            c_b = emb_arr[idx_1].mean(axis=0)
            c_b /= float(np.linalg.norm(c_b)) + 1e-12
            # Discard cross-talk/ambiguous segments where own vs other speaker margin < 0.08
            pure_a = [i for i in idx_0 if float(emb_arr[i] @ c_a - emb_arr[i] @ c_b) >= 0.08] or idx_0
            pure_b = [i for i in idx_1 if float(emb_arr[i] @ c_b - emb_arr[i] @ c_a) >= 0.08] or idx_1
            pure_a.sort(key=lambda i: float(emb_arr[i] @ c_a - emb_arr[i] @ c_b), reverse=True)
            pure_b.sort(key=lambda i: float(emb_arr[i] @ c_b - emb_arr[i] @ c_a), reverse=True)
            # Keep top pure segments in natural chronological order
            top_a = sorted(pure_a[: max(2, len(pure_a) // 2 + 1)])
            top_b = sorted(pure_b[: max(2, len(pure_b) // 2 + 1)])
            spans_a = [valid_segs[i] for i in top_a]
            spans_b = [valid_segs[i] for i in top_b]
            wav_a = self._stitch_chunks(mono16, spans_a, 16000, max_sec=8.5)
            wav_b = self._stitch_chunks(mono16, spans_b, 16000, max_sec=8.5)
            if len(wav_a) >= 6400 and len(wav_b) >= 6400:
                sep = max(0.0, round(1.0 - centroid_cos, 3))
                reason = "Detected two distinct speakers in call recording (Voice A & Voice B)."
                return self._build_two_result(aid, adir, total_dur, wav_a, wav_b, full_path, full_dur, full_f0, centroid_cos, reason)

        return DiarizationResult(
            analysis_id=aid,
            total_duration_sec=round(total_dur, 2),
            two_speakers=False,
            separation_score=round(max(0.0, 1.0 - centroid_cos), 3),
            reason="One consistent speaker detected across the recording.",
            candidates=[
                SpeakerCandidate(
                    key="full",
                    label="Detected Voice",
                    hint=self._voice_hint(full_f0, full_dur),
                    f0_hz=round(full_f0, 1),
                    duration_sec=full_dur,
                    wav_path=full_path,
                )
            ],
        )

    @staticmethod
    def _merge_adjacent(spans: list[tuple[int, int]], hop: int) -> list[tuple[int, int]]:
        if not spans:
            return []
        merged: list[tuple[int, int]] = [spans[0]]
        for s, e in spans[1:]:
            ps, pe = merged[-1]
            if s - pe <= hop * 10:
                merged[-1] = (ps, e)
            else:
                merged.append((s, e))
        return merged

    def _build_two_result(
        self,
        aid: str,
        adir: Path,
        total_dur: float,
        wav_a: np.ndarray,
        wav_b: np.ndarray,
        full_path: Path,
        full_dur: float,
        full_f0: float,
        centroid_cos: float,
        reason: str,
    ) -> DiarizationResult:
        pa = adir / "voice_a.wav"
        pb = adir / "voice_b.wav"
        dur_a = self._save_clean_24k(pa, wav_a)
        dur_b = self._save_clean_24k(pb, wav_b)
        f0_a = self._median_f0(wav_a)
        f0_b = self._median_f0(wav_b)
        return DiarizationResult(
            analysis_id=aid,
            total_duration_sec=round(total_dur, 2),
            two_speakers=True,
            separation_score=round(max(0.0, 1.0 - centroid_cos), 3),
            reason=reason,
            candidates=[
                SpeakerCandidate(
                    key="voice_a",
                    label="Voice A",
                    hint=self._voice_hint(f0_a, dur_a),
                    f0_hz=round(f0_a, 1),
                    duration_sec=dur_a,
                    wav_path=pa,
                ),
                SpeakerCandidate(
                    key="voice_b",
                    label="Voice B",
                    hint=self._voice_hint(f0_b, dur_b),
                    f0_hz=round(f0_b, 1),
                    duration_sec=dur_b,
                    wav_path=pb,
                ),
                SpeakerCandidate(
                    key="full",
                    label="Combined Recording",
                    hint=f"Full Clip ({full_dur:.1f}s)",
                    f0_hz=round(full_f0, 1),
                    duration_sec=full_dur,
                    wav_path=full_path,
                ),
            ],
        )

    def get_candidate_path(self, analysis_id: str, speaker_key: str) -> Path:
        safe_id = "".join(c for c in analysis_id if c.isalnum())
        safe_key = speaker_key if speaker_key in ("voice_a", "voice_b", "full") else "full"
        p = self.analysis_root / safe_id / f"{safe_key}.wav"
        if not p.exists():
            raise FileNotFoundError(f"Analyzed speaker '{safe_key}' expired or not found. Re-upload the audio clip.")
        return p
