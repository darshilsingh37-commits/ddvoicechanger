"""Comprehensive automated verification for DF3 denoiser, DSP, Neural RVC v2 XPU, MeanVC2, IndicF5-Hinglish, and FastAPI."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pyworld as pw
from scipy import signal
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_router import (
    is_windows_default_mic_virtual,
    is_windows_default_output_virtual,
    list_audio_devices,
)
from src.dsp_engine import DSP_PRESETS, DSPEngine
from src.hinglish_normalizer import to_unified_devanagari
from src.hinglish_tts_engine import HinglishTtsEngine
from src.input_denoiser import RealtimeInputDenoiser
from src.seedvc_engine import SeedVCCloneEngine
from src.rvc_xpu_engine import RVC_V2_PRESETS, RVCXpuEngine
from src.speaker_diarizer import SpeakerDiarizer


def _rms_db(seg: np.ndarray) -> float:
    return max(-60.0, 20.0 * float(np.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)) + 1e-9)))


def _median_f0(wav48: np.ndarray, sr: int = 48000) -> float:
    wav16 = signal.resample_poly(wav48.astype(np.float64), 1, 3).astype(np.float64)
    f0, _ = pw.dio(wav16, 16000, frame_period=10.0, f0_floor=55.0, f0_ceil=600.0)
    v = f0[f0 > 50.0]
    return float(np.median(v)) if len(v) >= 4 else 0.0


def _synth_voice_like(sr: int, sec: float, f0_hz: float = 132.0) -> np.ndarray:
    """Harmonic formant-modulated test voice wave."""
    t = np.arange(int(sr * sec), dtype=np.float32) / sr
    vib = 1.0 + 0.015 * np.sin(2.0 * np.pi * 5.0 * t)
    phase = np.cumsum(2.0 * np.pi * f0_hz * vib / sr)
    sig = sum((0.35 / k) * np.sin(k * phase) for k in range(1, 9)).astype(np.float32)
    env = (0.65 + 0.35 * np.sin(2.0 * np.pi * 2.5 * t)).astype(np.float32)
    return (sig * env * 0.45).astype(np.float32)


def test_audio_devices() -> None:
    inputs, outputs = list_audio_devices()
    assert len(inputs) >= 1, "No physical microphone inputs found"
    assert len(outputs) >= 1, "No playback outputs found"
    assert not is_windows_default_mic_virtual(), "Windows default mic must start normal (not CABLE)"
    assert not is_windows_default_output_virtual(), "Windows default speaker must start normal (not CABLE)"
    print(f"[PASS] Audio devices: {len(inputs)} inputs, {len(outputs)} outputs | Windows defaults clean")


def test_input_denoiser_and_silence() -> None:
    sr = 48000
    rng = np.random.default_rng(7)
    t = np.arange(sr * 3, dtype=np.float32) / sr
    fan = (0.018 * np.sin(2 * np.pi * 65.0 * t) + rng.normal(0.0, 0.012, size=len(t))).astype(np.float32)
    speech = _synth_voice_like(sr, 3.0, 145.0)
    sig = fan.copy()
    sig[int(sr * 1.1) : int(sr * 2.0)] += speech[int(sr * 1.1) : int(sr * 2.0)]

    den = RealtimeInputDenoiser(sr, 480, gate_db=-54.0)
    out = np.concatenate([den.process(sig[i : i + 480]) for i in range(0, len(sig), 480)])
    assert len(out) == len(sig)
    assert np.all(np.isfinite(out))

    sil_pre = _rms_db(out[int(sr * 0.6) : int(sr * 1.0)])
    sil_post = _rms_db(out[int(sr * 2.4) : int(sr * 2.9)])
    act = _rms_db(out[int(sr * 1.25) : int(sr * 1.85)])
    assert sil_pre <= -50.0, f"Pre-speech fan noise too high: {sil_pre:.1f} dB"
    assert sil_post <= -50.0, f"Post-speech fan noise too high: {sil_post:.1f} dB"
    assert act >= -24.0, f"Speech was over-attenuated: {act:.1f} dB"
    print(f"[PASS] DF3 Denoiser: pre={sil_pre:.1f} dB, active={act:.1f} dB, post={sil_post:.1f} dB")


def test_dsp_presets() -> None:
    sr = 48000
    sig = _synth_voice_like(sr, 1.0, 135.0)
    eng = DSPEngine(sample_rate=sr)
    for key in ("broadcast", "bypass"):
        eng.reset()
        eng.set_preset(DSP_PRESETS[key])
        t0 = time.perf_counter()
        out = np.concatenate([eng.process(sig[i : i + 480]) for i in range(0, len(sig), 480)])
        dt = time.perf_counter() - t0
        assert len(out) == len(sig)
        assert np.all(np.isfinite(out)) and np.max(np.abs(out)) <= 1.0
        assert dt < 0.10, f"DSP '{key}' too slow: {dt:.3f}s"
        print(f"[PASS] DSP '{key}': 1.0s audio in {dt*1000:.2f} ms")


def test_rvc_xpu_presets() -> None:
    sr = 48000
    eng = RVCXpuEngine(ROOT / "models")
    sig = _synth_voice_like(sr, 1.8, 130.0)
    silence = np.zeros(sr * 1, dtype=np.float32)

    f0s: dict[str, float] = {}
    for pid in RVC_V2_PRESETS:
        eng.set_preset(pid, apply_defaults=True)
        # Switch Latency check (cached preset switch should be nearly instant)
        t_sw0 = time.perf_counter()
        eng.set_preset(pid, apply_defaults=True)
        sw_ms = (time.perf_counter() - t_sw0) * 1000.0
        assert sw_ms < 25.0, f"Cached preset switch too slow: {sw_ms:.1f} ms"

        infers = []
        outs = []
        prev_ms = 0.0
        for i in range(0, len(sig), 480):
            y = eng.process(sig[i : i + 480])
            assert len(y) == 480
            outs.append(y)
            if eng.last_infer_ms > 0 and eng.last_infer_ms != prev_ms:
                infers.append(eng.last_infer_ms)
                prev_ms = eng.last_infer_ms
        out = np.concatenate(outs)
        assert np.all(np.isfinite(out)) and np.max(np.abs(out)) > 0.04
        # Drop steady state tail after initial block Latency
        avg_ms = sum(infers) / len(infers)
        assert avg_ms < eng.block_ms, f"RVC '{pid}' slower than real-time: {avg_ms:.1f} ms >= {eng.block_ms} ms"
        f0 = _median_f0(out[int(sr * 0.4) :], sr)
        f0s[pid] = f0

        # Silence hangover tail check
        sil_out = np.concatenate([eng.process(silence[i : i + 480]) for i in range(0, len(silence), 480)])
        sil_db = _rms_db(sil_out[int(sr * 0.5) :])
        assert sil_db <= -55.0, f"RVC '{pid}' emitted noise in silence: {sil_db:.1f} dB"
        print(f"[PASS] RVC v2 '{pid}' ({eng.provider_name}): avg={avg_ms:.1f} ms / {eng.block_ms} ms, f0={f0:.1f} Hz, sil={sil_db:.1f} dB")

    assert f0s["deep_bass"] < 140.0 < f0s["indian_female"], f"Pitch separation unexpected: {f0s}"


def test_meanvc2_and_diarizer() -> None:
    mvc = SeedVCCloneEngine(ROOT / "models", ROOT / "voices")
    mvc.load_saved_voices()
    assert len(mvc.profiles) >= 1, "Expected at least First Speaker (Refined) in voices/"
    vid = next(iter(mvc.profiles))
    mvc.select_voice(vid)
    assert mvc.is_loaded

    sr = 48000
    r24, r_sr = sf.read(str(mvc.profiles[vid].ref_wav_path), dtype="float32")
    sig = signal.resample_poly(r24.astype(np.float64), sr, r_sr).astype(np.float32)[: int(sr * 2.2)]
    mvc.reset()
    outs = []
    infers = []
    prev_ms = 0.0
    for i in range(0, len(sig), 480):
        y = mvc.process(sig[i : i + 480])
        assert len(y) == 480
        outs.append(y)
        if mvc.last_infer_ms > 0 and mvc.last_infer_ms != prev_ms:
            infers.append(mvc.last_infer_ms)
            prev_ms = mvc.last_infer_ms
    out = np.concatenate(outs)
    assert np.all(np.isfinite(out)) and np.max(np.abs(out)) > 0.02
    avg_ms = sum(infers) / len(infers)
    assert avg_ms < mvc.block_ms, f"MeanVC2 slower than real-time: {avg_ms:.1f} ms >= {mvc.block_ms} ms"
    mvc.update_config(pitch_shift=5.0)
    mvc.reset()
    out_hi = np.concatenate([mvc.process(sig[i : i + 480]) for i in range(0, len(sig), 480)])
    assert np.all(np.isfinite(out_hi)) and np.max(np.abs(out_hi)) > 0.02
    mvc.update_config(pitch_shift=-5.0)
    mvc.reset()
    out_lo = np.concatenate([mvc.process(sig[i : i + 480]) for i in range(0, len(sig), 480)])
    assert np.all(np.isfinite(out_lo)) and np.max(np.abs(out_lo)) > 0.02
    f0_hi = _median_f0(out_hi[int(sr * 0.4) :], sr)
    f0_lo = _median_f0(out_lo[int(sr * 0.4) :], sr)
    assert f0_hi > f0_lo + 25.0, f"Expected MeanVC2 pitch shift separation, got hi={f0_hi:.1f}, lo={f0_lo:.1f}"
    mvc.update_config(pitch_shift=0.0, formant_shift=4.0)
    out_light = np.concatenate([mvc.process(sig[i : i + 480]) for i in range(0, len(sig), 480)])
    assert np.all(np.isfinite(out_light)) and np.max(np.abs(out_light)) > 0.02
    mvc.update_config(formant_shift=-4.0)
    out_deep = np.concatenate([mvc.process(sig[i : i + 480]) for i in range(0, len(sig), 480)])
    assert np.all(np.isfinite(out_deep)) and np.max(np.abs(out_deep)) > 0.02
    mvc.update_config(pitch_shift=0.0, formant_shift=0.0)
    print(f"[PASS] Seed-VC XLS-R Cloner ('{vid}'): avg={avg_ms:.1f} ms / {mvc.block_ms} ms, f0_lo={f0_lo:.1f} Hz, f0_hi={f0_hi:.1f} Hz")

    # Test 2-speaker diarizer on a mixed 2-pitch recording (simulated call)
    diar = SpeakerDiarizer(ROOT, clone_engine=mvc)
    a = _synth_voice_like(16000, 1.5, 115.0)
    gap = np.zeros(4000, dtype=np.float32)
    b = _synth_voice_like(16000, 1.5, 225.0)
    mix = np.concatenate([a, gap, b, gap, a, gap, b])
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
        tmp_mix = Path(tf.name)
    try:
        sf.write(str(tmp_mix), mix, 16000)
        res = diar.analyze_recording(tmp_mix)
        assert res.total_duration_sec > 5.0
        assert len(res.candidates) >= 1
        print(f"[PASS] SpeakerDiarizer: two_speakers={res.two_speakers}, candidates={len(res.candidates)}")
    finally:
        tmp_mix.unlink(missing_ok=True)
        shutil.rmtree(ROOT / "voices" / "_analysis" / res.analysis_id, ignore_errors=True)


def test_hinglish_tts() -> None:
    norm = to_unified_devanagari("Hello bhai, aaj shaam ko office ke baad call par milte hain.")
    assert "ऑफिस" in norm and "कॉल" in norm and "भाई" in norm, f"Unexpected normalization: {norm}"

    mvc = SeedVCCloneEngine(ROOT / "models", ROOT / "voices")
    mvc.load_saved_voices()
    mvc.ensure_loaded()
    prof = next(iter(mvc.profiles.values()))

    tts = HinglishTtsEngine(ROOT / "models")
    wav24, sr24, norm_gen, norm_ref, dt = tts.synthesize(
        text="Hello bhai, aaj shaam ko office ke baad call par milte hain.",
        ref_audio_path=prof.ref_wav_path,
        ref_text=prof.ref_text,
        speed=1.0,
    )
    assert sr24 == 24000 and len(wav24) > 24000 * 1.5
    assert np.all(np.isfinite(wav24)) and np.max(np.abs(wav24)) > 0.1
    assert "ऑफिस" in norm_gen and norm_ref

    from mvc2.speaker import extract_embedding
    diar = SpeakerDiarizer(ROOT)
    diar._ensure_camp()
    g16 = signal.resample_poly(wav24.astype(np.float64), 2, 3).astype(np.float32)
    r24, _ = sf.read(str(prof.ref_wav_path), dtype="float32")
    r16 = signal.resample_poly(r24.astype(np.float64), 2, 3).astype(np.float32)
    with torch.no_grad():
        eg = extract_embedding(diar._spk_model, torch.from_numpy(g16).unsqueeze(0), device="cpu")
        er = extract_embedding(diar._spk_model, torch.from_numpy(r16).unsqueeze(0), device="cpu")
        cos = float(F.cosine_similarity(eg, er).item())
    assert cos >= 0.45, f"Speaker similarity too low: {cos:.3f}"
    print(f"[PASS] IndicF5-Hinglish TTS: dur={len(wav24)/24000:.2f}s in {dt}s, spk_cos={cos:.3f}")


def test_fastapi_endpoints() -> None:
    from fastapi.testclient import TestClient
    import src.server as srv

    with TestClient(srv.app) as client:
        # Wait for background RVC preload (all 4 XPU models + MeanVC2)
        deadline = time.time() + 30.0
        st = client.get("/api/state").json()
        while st.get("rvc_status") == "loading" and time.time() < deadline:
            time.sleep(0.25)
            st = client.get("/api/state").json()

        assert st["rvc_status"] == "ready", f"RVC did not load: {st}"
        assert st["block_ms"] == 200
        assert st["gate_db"] == -54.0
        assert not st["default_mic_is_virtual"]
        assert not st["default_output_is_virtual"]

        for m in ("indian_female", "indian_female_ai", "genz_cutie", "broadcast", "bypass", "deep_bass"):
            r = client.post("/api/mode", json={"mode": m})
            assert r.status_code == 200
            d = r.json()
            if d.get("loading"):
                wd = time.time() + 10.0
                while client.get("/api/state").json().get("loading_mode") and time.time() < wd:
                    time.sleep(0.1)
                d = client.get("/api/state").json()
            assert d["mode"] == m

        # Cloner voices check & clone mode switch
        r_vc = client.get("/api/cloner/voices")
        assert r_vc.status_code == 200 and len(r_vc.json()["voices"]) >= 1
        vid = r_vc.json()["voices"][0]["voice_id"]
        rc = client.post("/api/mode", json={"mode": f"clone:{vid}"})
        assert rc.status_code == 200
        wd = time.time() + 15.0
        while client.get("/api/state").json().get("loading_mode") and time.time() < wd:
            time.sleep(0.2)
        assert client.get("/api/state").json()["mode"] == f"clone:{vid}"

        # Voice Pitch Shift + Deepness adjust + reset checks on cloned voice
        client.post("/api/params", json={"pitch": 4.0, "formant": 4.5})
        st_cl = client.get("/api/state").json()
        assert st_cl["pitch"] == 4.0 and st_cl["formant"] == 4.5
        r_pit = client.post("/api/reset-pitch")
        assert r_pit.status_code == 200 and r_pit.json()["pitch"] == 0.0
        r_deep = client.post("/api/reset-deepness")
        assert r_deep.status_code == 200 and r_deep.json()["formant"] == 0.0
        client.post("/api/params", json={"pitch": 3.5, "formant": -2.5})
        r_cl_rst = client.post("/api/reset-defaults")
        assert r_cl_rst.status_code == 200 and r_cl_rst.json()["pitch"] == 0.0 and r_cl_rst.json()["formant"] == 0.0

        # Reset defaults check
        client.post("/api/mode", json={"mode": "deep_bass"})
        r_rst = client.post("/api/reset-defaults")
        assert r_rst.status_code == 200
        assert r_rst.json()["block_ms"] == 200
        q = client.post("/api/cloner/quality", json={"steps": 3})
        assert q.status_code == 200 and q.json()["steps"] == 3
        print(f"[PASS] FastAPI endpoints + non-blocking preload ({st['rvc_provider']})")


if __name__ == "__main__":
    test_audio_devices()
    test_input_denoiser_and_silence()
    test_dsp_presets()
    test_rvc_xpu_presets()
    test_meanvc2_and_diarizer()
    test_hinglish_tts()
    test_fastapi_endpoints()
    print("ALL TESTS PASSED")
