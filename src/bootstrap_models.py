"""Download any missing voice-changer or zero-shot cloner model weights cleanly."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import urllib.request


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ddvoicechanger-installer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 256)
    tmp.replace(dest)
    print(f"  Saved {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--cloner", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)

    # 1. Core DirectML RVC base models (FCPE pitch + ContentVec)
    fcpe = models / "fcpe.onnx"
    if not fcpe.exists():
        _download("https://huggingface.co/Scicom-intl/fcpe-onnx/resolve/main/fcpe.onnx", fcpe)
    cv = models / "contentvec.onnx"
    if not cv.exists():
        _download("https://huggingface.co/Yasuo414/ContentVec-ONNX/resolve/main/contentvec_756.onnx", cv)

    if not args.cloner:
        print("Core voice models ready.", flush=True)
        return 0

    # 2. Cloner models (F5-Hindi-24KHz + Seed-VC + CAMPPlus + HiFT + HF caches)
    from huggingface_hub import hf_hub_download

    f5_dir = models / "cloner" / "f5_hindi"
    f5_dir.mkdir(parents=True, exist_ok=True)
    if not (f5_dir / "model_2500000.safetensors").exists():
        p = hf_hub_download("SPRINGLab/F5-Hindi-24KHz", "model_2500000.safetensors")
        shutil.copy2(p, f5_dir / "model_2500000.safetensors")
    if not (f5_dir / "vocab.txt").exists():
        p = hf_hub_download("SPRINGLab/F5-Hindi-24KHz", "vocab.txt")
        shutil.copy2(p, f5_dir / "vocab.txt")

    seed_dir = models / "cloner" / "seed_vc"
    seed_dir.mkdir(parents=True, exist_ok=True)
    if not (seed_dir / "DiT_uvit_tat_xlsr_ema.pth").exists():
        p = hf_hub_download("Plachta/Seed-VC", "DiT_uvit_tat_xlsr_ema.pth")
        shutil.copy2(p, seed_dir / "DiT_uvit_tat_xlsr_ema.pth")
    if not (seed_dir / "config_dit_mel_seed_uvit_xlsr_tiny.yml").exists():
        p = hf_hub_download("Plachta/Seed-VC", "config_dit_mel_seed_uvit_xlsr_tiny.yml")
        shutil.copy2(p, seed_dir / "config_dit_mel_seed_uvit_xlsr_tiny.yml")
    if not (seed_dir / "hift.pt").exists():
        p = hf_hub_download("FunAudioLLM/CosyVoice-300M", "hift.pt")
        shutil.copy2(p, seed_dir / "hift.pt")

    camp = root / "vendor" / "seed_vc" / "campplus_cn_common.bin"
    if not camp.exists():
        camp.parent.mkdir(parents=True, exist_ok=True)
        p = hf_hub_download("funasr/campplus", "campplus_cn_common.bin")
        shutil.copy2(p, camp)

    # Pre-cache HuggingFace encoders & vocoder used offline during calls
    from transformers import AutoProcessor, Wav2Vec2FeatureExtractor, Wav2Vec2Model, WhisperForConditionalGeneration
    from vocos import Vocos

    print("Caching XLS-R, Vocos, and Whisper-small...", flush=True)
    Vocos.from_pretrained("charactr/vocos-mel-24khz")
    Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m")
    Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m", use_safetensors=False)
    AutoProcessor.from_pretrained("openai/whisper-small")
    WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    print("All AI Cloner & Voice Changer models ready!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
