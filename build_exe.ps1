# Builds standalone self-installing ddvoicechanger.exe (Windows x64)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

New-Item -ItemType Directory -Force -Path "src\bin" | Out-Null

# 1. Ensure CoreAudio AudioSwitch.exe is fresh
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (!(Test-Path $csc)) { throw "NET Framework 4.x x64 csc.exe not found at $csc" }
Write-Host "[1/4] Compiling CoreAudio AudioSwitch.exe..." -ForegroundColor Cyan
& $csc /nologo /optimize /out:"src\bin\AudioSwitch.exe" "src\audio_switch.cs"
if ($LASTEXITCODE -ne 0) { throw "AudioSwitch.exe compile failed" }

# 2. Generate crisp multi-resolution ddvoicechanger.ico
Write-Host "[2/4] Generating multi-res ddvoicechanger.ico..." -ForegroundColor Cyan
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
@'
from PIL import Image, ImageDraw
imgs = []
for sz in (16, 32, 48, 64, 128, 256):
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = max(2, sz // 5)
    d.rounded_rectangle([1, 1, sz - 2, sz - 2], radius=r, fill=(37, 99, 235, 255))
    d.rounded_rectangle([sz // 8, sz // 8, sz - sz // 8, sz - sz // 8], radius=max(2, r // 2), fill=(109, 40, 217, 220))
    # Voice wave bars
    cx, cy = sz // 2, sz // 2
    bw = max(1, sz // 14)
    bars = [(-0.28, 0.34), (-0.14, 0.56), (0.0, 0.72), (0.14, 0.56), (0.28, 0.34)]
    for ox, hf in bars:
        x0 = int(cx + ox * sz - bw / 2)
        h2 = max(2, int(sz * hf / 2))
        d.rounded_rectangle([x0, cy - h2, x0 + bw, cy + h2], radius=max(1, bw // 2), fill=(255, 255, 255, 255))
    imgs.append(im)
imgs[-1].save("src/bin/ddvoicechanger.ico", format="ICO", sizes=[(s, s) for s in (16, 32, 48, 64, 128, 256)])
print("Saved src/bin/ddvoicechanger.ico")
'@ | & $py -
if ($LASTEXITCODE -ne 0) { throw "Icon generation failed" }

# 3. Zip self-contained app payload (source, UI, requirements, lightweight vendor code, drivers, tiny model metadata)
Write-Host "[3/4] Packaging self-contained app payload..." -ForegroundColor Cyan
$payloadZip = Join-Path $env:TEMP "ddvc_payload.zip"
Remove-Item -Force $payloadZip -ErrorAction SilentlyContinue

# Stage clean files using Python zipfile directly (fast, zero leftover __pycache__ or binaries >20MB)
@'
import zipfile, sys
from pathlib import Path

root = Path(".")
out_zip = Path(sys.argv[1])
skip_dirs = {"__pycache__", ".venv", ".edge_profile", "voices", "assets", "examples", ".git", "dist", "build"}
skip_exts = {".pyc", ".pyo", ".onnx", ".pt", ".pth", ".safetensors", ".bin", ".zip", ".log", ".wav"}

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for top in ("src", "tests", "drivers", "vendor"):
        p_top = root / top
        if not p_top.exists():
            continue
        for f in p_top.rglob("*"):
            if not f.is_file():
                continue
            if any(part in skip_dirs for part in f.parts):
                continue
            if f.suffix.lower() in skip_exts or f.name.lower() == "ddvoicechanger.exe":
                continue
            zf.write(f, f.relative_to(root).as_posix())
    # Include lightweight model metadata JSON & IndicF5 vocab configs
    meta_files = [
        root / "models" / "meanvc2" / "config_120ms_40ms.json",
        root / "models" / "cloner" / "indicf5_hinglish" / "config.json",
        root / "models" / "cloner" / "indicf5_hinglish" / "vocab.txt",
    ]
    for mf in meta_files:
        if mf.exists():
            zf.write(mf, mf.relative_to(root).as_posix())
    for rf in ("requirements.txt", "requirements-cloner.txt", "README.md", "setup.ps1", "setup.bat", "run_voice_changer.bat"):
        rp = root / rf
        if rp.exists():
            zf.write(rp, rp.relative_to(root).as_posix())

print(f"Built payload: {out_zip} ({out_zip.stat().st_size / (1024*1024):.2f} MB)")
'@ | & $py - $payloadZip
if ($LASTEXITCODE -ne 0) { throw "Payload ZIP build failed" }

# 4. Compile single executable ddvoicechanger.exe with embedded ZIP resource & icon
Write-Host "[4/4] Compiling standalone ddvoicechanger.exe..." -ForegroundColor Cyan
$fw = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319"
& $csc /nologo /platform:x64 /target:winexe /optimize `
    /win32icon:"src\bin\ddvoicechanger.ico" `
    /resource:"$payloadZip,ddvc_payload.zip" `
    /r:"$fw\System.Windows.Forms.dll" `
    /r:"$fw\System.Drawing.dll" `
    /r:"$fw\System.IO.Compression.dll" `
    /r:"$fw\System.IO.Compression.FileSystem.dll" `
    /r:"$fw\System.Management.dll" `
    /out:"ddvoicechanger.exe" `
    "src\installer_launcher.cs"
if ($LASTEXITCODE -ne 0) { throw "ddvoicechanger.exe compile failed" }

Remove-Item -Force $payloadZip -ErrorAction SilentlyContinue
$exeInfo = Get-Item "ddvoicechanger.exe"
Write-Host ("SUCCESS! Built {0} ({1:N2} MB)" -f $exeInfo.FullName, ($exeInfo.Length / 1MB)) -ForegroundColor Green
