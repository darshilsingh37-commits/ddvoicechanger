"""Automated verification tests for DSP and RVC ONNX voice engines and GUI."""

from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_router import list_audio_devices
from src.dsp_engine import DSP_PRESETS, DSPEngine
from src.input_denoiser import RealtimeInputDenoiser
from src.rvc_engine import RVCOnnxEngine
from src.world_engine import WorldFemaleEngine


def test_dsp_presets() -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    sig = sum((0.25 / k) * np.sin(2 * np.pi * 135.0 * k * t) for k in range(1, 10)).astype(np.float32)
    eng = DSPEngine(sample_rate=sr, n_fft=1024, hop_size=256)

    for key, preset in DSP_PRESETS.items():
        eng.reset()
        eng.set_preset(preset)
        t0 = time.perf_counter()
        chunks = [eng.process(sig[i : i + 480]) for i in range(0, len(sig), 480)]
        dt = time.perf_counter() - t0
        out = np.concatenate(chunks)
        assert len(out) == len(sig), f"{key}: length mismatch"
        assert np.all(np.isfinite(out)), f"{key}: non-finite output"
        assert np.max(np.abs(out)) <= 1.0, f"{key}: clipped output"
        assert dt < 0.35, f"{key}: too slow ({dt:.3f}s for 1.0s audio)"
        print(f"[PASS] DSP '{key}': 1.0s audio in {dt*1000:.1f} ms (RTF={dt:.3f}), peak={np.max(np.abs(out)):.3f}")


def test_world_female() -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    sig = sum((0.25 / k) * np.sin(2 * np.pi * 135.0 * k * t) for k in range(1, 10)).astype(np.float32)

    eng = WorldFemaleEngine()
    infer_times = []
    chunks = []
    for i in range(0, len(sig), 480):
        y = eng.process(sig[i : i + 480])
        assert len(y) == 480
        chunks.append(y)
        if eng.last_infer_ms > 0:
            infer_times.append(eng.last_infer_ms)

    out = np.concatenate(chunks)
    assert len(out) == len(sig)
    assert np.all(np.isfinite(out))
    assert np.max(np.abs(out)) > 0.05
    avg_ms = sum(infer_times) / len(infer_times)
    blk_ms = float(eng.cfg.block_ms)
    assert avg_ms < blk_ms, f"WORLD Female slower than real-time: {avg_ms:.1f} ms"
    print(f"[PASS] WORLD 'indian_female': avg infer {avg_ms:.1f} ms / {int(blk_ms)} ms (RTF={avg_ms/blk_ms:.3f})")


def test_rvc_indian_female() -> None:
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    sig = sum((0.25 / k) * np.sin(2 * np.pi * 140.0 * k * t) for k in range(1, 10)).astype(np.float32)

    eng = RVCOnnxEngine(ROOT / "models", "indian_female")
    infer_times = []
    chunks = []
    for i in range(0, len(sig), 480):
        y = eng.process(sig[i : i + 480])
        assert len(y) == 480
        chunks.append(y)
        if eng.last_infer_ms > 0:
            infer_times.append(eng.last_infer_ms)

    out = np.concatenate(chunks)
    assert len(out) == len(sig)
    assert np.all(np.isfinite(out))
    assert np.max(np.abs(out)) > 0.05
    avg_ms = sum(infer_times) / len(infer_times)
    blk_ms = float(eng.cfg.block_ms)
    assert avg_ms < blk_ms, f"AI inference slower than real-time: {avg_ms:.1f} ms"
    print(f"[PASS] RVC 'indian_female' ({eng.active_provider}): avg infer {avg_ms:.1f} ms / {int(blk_ms)} ms (RTF={avg_ms/blk_ms:.3f})")

    eng.set_profile("genz_cutie")
    gz_chunks = [eng.process(sig[i : i + 480]) for i in range(0, len(sig), 480)]
    gz_out = np.concatenate(gz_chunks)
    assert len(gz_out) == len(sig)
    assert np.all(np.isfinite(gz_out))
    assert np.max(np.abs(gz_out)) > 0.05
    print(f"[PASS] RVC 'genz_cutie' ({eng.active_provider}): pitch={eng.cfg.pitch_shift} st, peak={np.max(np.abs(gz_out)):.3f}")


def test_audio_devices() -> None:
    inputs, outputs = list_audio_devices()
    assert len(inputs) >= 1, "No audio input devices found"
    assert len(outputs) >= 1, "No audio output devices found"
    print(f"[PASS] Audio devices enumerated: {len(inputs)} inputs, {len(outputs)} outputs")


def test_input_denoiser_and_silence() -> None:
    sr = 48000
    rng = np.random.default_rng(7)
    # Simulate ~-36 dB laptop fan + sub-80 Hz rumble
    t = np.arange(sr * 3, dtype=np.float32) / sr
    rumble = 0.016 * np.sin(2 * np.pi * 65.0 * t)
    hiss = rng.normal(0.0, 0.008, size=len(t)).astype(np.float32)
    fan_noise = (rumble + hiss).astype(np.float32)
    speech = sum((0.18 / k) * np.sin(2 * np.pi * 150.0 * k * t) for k in range(1, 7)).astype(np.float32)
    sig = fan_noise.copy()
    sig[int(sr * 1.2) : int(sr * 2.0)] += speech[int(sr * 1.2) : int(sr * 2.0)]

    den = RealtimeInputDenoiser(sr, 480, gate_db=-45.0)
    out = np.concatenate([den.process(sig[i : i + 480]) for i in range(0, len(sig), 480)])
    assert len(out) == len(sig)
    assert np.all(np.isfinite(out))

    def rms_db(seg: np.ndarray) -> float:
        return max(-60.0, 20.0 * float(np.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)) + 1e-9)))

    sil_pre = rms_db(out[int(sr * 0.75) : int(sr * 1.15)])
    sil_post = rms_db(out[int(sr * 2.3) : int(sr * 2.9)])
    act_speech = rms_db(out[int(sr * 1.35) : int(sr * 1.85)])
    assert sil_pre <= -58.0, f"Pre-speech fan noise leaked: {sil_pre:.1f} dB"
    assert sil_post <= -58.0, f"Post-speech fan noise leaked: {sil_post:.1f} dB"
    assert act_speech >= -22.0, f"Speech was over-attenuated: {act_speech:.1f} dB"

    # Also verify RVC outputs near-silence on denoised floor from block 0
    rvc = RVCOnnxEngine(ROOT / "models", "indian_female")
    rvc_sil = np.concatenate([rvc.process(out[i : i + 480]) for i in range(int(sr * 2.3), int(sr * 2.9), 480)])
    rvc_db = rms_db(rvc_sil)
    assert rvc_db <= -58.0, f"RVC emitted noise in silence: {rvc_db:.1f} dB"
    print(f"[PASS] Denoiser + Silence: pre={sil_pre:.1f} dB, active={act_speech:.1f} dB, post={sil_post:.1f} dB, rvc_sil={rvc_db:.1f} dB")


if __name__ == "__main__":
    test_audio_devices()
    test_input_denoiser_and_silence()
    test_dsp_presets()
    test_world_female()
    test_rvc_indian_female()
    print("ALL TESTS PASSED")
