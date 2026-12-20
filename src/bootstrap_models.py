"""Download any missing RVC v2, MeanVC2 real-time cloner, or IndicF5-Hinglish model weights."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import urllib.request


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ddvoicechanger-installer/2.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 256)
    tmp.replace(dest)
    print(f"  Saved {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)


def _hf_sync(repo_id: str, filename: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(repo_id, filename)
    shutil.copy2(cached, dest)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--cloner", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    models = root / "models"
    rvc_dir = models / "rvc_v2"
    mvc_dir = models / "meanvc2"
    f5_dir = models / "cloner" / "indicf5_hinglish"
    models.mkdir(parents=True, exist_ok=True)

    # 1. Core Neural RVC v2 + DirectML FCPE models (all 4 studio voices + Clean DF3)
    fcpe = models / "fcpe.onnx"
    if not fcpe.exists():
        _download("https://huggingface.co/Scicom-intl/fcpe-onnx/resolve/main/fcpe.onnx", fcpe)

    _hf_sync("lengyue233/content-vec-best", "pytorch_model.bin", rvc_dir / "hubert_base.bin")
    _hf_sync("lone17k/tamil-female-rvc-v2", "tamil_female_v2.pth", rvc_dir / "tamil_female_v2.pth")
    _hf_sync("ampixa/nepali-rvc-voices-v1", "voices/ne_rvc_f01/ne_rvc_f01_v1.pth", rvc_dir / "ne_rvc_f01.pth")
    _hf_sync("ampixa/nepali-rvc-voices-v1", "voices/ne_rvc_f02/ne_rvc_f02_v1.pth", rvc_dir / "ne_rvc_f02.pth")
    _hf_sync("ampixa/nepali-rvc-voices-v1", "voices/ne_rvc_m01/ne_rvc_m01_v1.pth", rvc_dir / "ne_rvc_m01.pth")

    # Pre-warm DeepFilterNet3 denoiser model cache
    try:
        from deepfilter_stream import DeepFilterModel
        DeepFilterModel()
    except Exception:
        pass

    if not args.cloner:
        print("Core neural voice models ready.", flush=True)
        return 0

    # 2. MeanVC2 Causal Real-Time Zero-Shot Cloner + IndicF5-Hinglish TTS
    _hf_sync("ASLP-lab/MeanVC2", "config_120ms_40ms.json", mvc_dir / "config_120ms_40ms.json")
    _hf_sync("ASLP-lab/MeanVC2", "meanvc2_120ms_40ms.safetensors", mvc_dir / "meanvc2_120ms_40ms.safetensors")
    _hf_sync("ASLP-lab/MeanVC2", "fastu2pp_160ms.pt", mvc_dir / "fastu2pp_160ms.pt")
    _hf_sync("ASLP-lab/MeanVC2", "vocos.pt", mvc_dir / "vocos.pt")
    _hf_sync("lmzjms/wavlm-large", "wavlm_large_finetune.pth", mvc_dir / "wavlm_large_finetune.pth")

    seed_dir = models / "cloner" / "seed_vc"
    _hf_sync("Plachta/Seed-VC", "DiT_uvit_tat_xlsr_ema.pth", seed_dir / "DiT_uvit_tat_xlsr_ema.pth")
    _hf_sync("Plachta/Seed-VC", "config_dit_mel_seed_uvit_xlsr_tiny.yml", seed_dir / "config_dit_mel_seed_uvit_xlsr_tiny.yml")
    _hf_sync("Plachta/Seed-VC", "hift.pt", seed_dir / "hift.pt")

    _hf_sync("Saravananravi/indicf5-hinglish", "config.json", f5_dir / "config.json")
    _hf_sync("Saravananravi/indicf5-hinglish", "model.safetensors", f5_dir / "model.safetensors")
    _hf_sync("Aditya02/IndicF5", "checkpoints/vocab.txt", f5_dir / "vocab.txt")

    # Pre-cache vocoder & speech recognizer used offline during calls
    from transformers import AutoProcessor, WhisperForConditionalGeneration
    from vocos import Vocos

    print("Caching Vocos-mel-24khz and Whisper-small...", flush=True)
    Vocos.from_pretrained("charactr/vocos-mel-24khz")
    AutoProcessor.from_pretrained("openai/whisper-small")
    WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    print("All Neural RVC v2, MeanVC2, and IndicF5-Hinglish models ready!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
