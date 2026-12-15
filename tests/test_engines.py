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


if __name__ == "__main__":
    test_audio_devices()
    test_dsp_presets()
    test_world_female()
    test_rvc_indian_female()
    print("ALL TESTS PASSED")
