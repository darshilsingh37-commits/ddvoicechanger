# One-click friend-proof setup for ddvoicechanger on Windows 10/11
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Ensure uv is installed (auto-installs standalone Python 3.12 too!)
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    $localUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (-not (Test-Path $localUv)) {
        Write-Host "[1/4] Installing uv package manager..." -ForegroundColor Cyan
        powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    }
    $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
}

# 2. Create Python 3.12 virtual environment and install dependencies
Write-Host "[2/4] Setting up Python 3.12 environment and audio packages..." -ForegroundColor Cyan
uv python install 3.12
if (!(Test-Path ".venv\Scripts\python.exe")) {
    uv venv --python 3.12 .venv
}
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 3. Compile native CoreAudio mic/speaker switcher
New-Item -ItemType Directory -Force -Path "models", "drivers\vbcable", "src\bin" | Out-Null
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if ((Test-Path $csc) -and !(Test-Path "src\bin\AudioSwitch.exe")) {
    Write-Host "[3/4] Compiling CoreAudio AudioSwitch helper..." -ForegroundColor Cyan
    & $csc /nologo /optimize /out:"src\bin\AudioSwitch.exe" "src\audio_switch.cs"
}

# 4. Download VB-Audio Virtual Cable driver pack
if (!(Test-Path "drivers\vbcable\VBCABLE_Setup_x64.exe")) {
    Write-Host "[4/4] Downloading VB-Audio Virtual Cable driver..." -ForegroundColor Cyan
    curl.exe -L "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack46.zip" -o "drivers\vbcable\VBCABLE_Driver_Pack46.zip"
    Expand-Archive -Path "drivers\vbcable\VBCABLE_Driver_Pack46.zip" -DestinationPath "drivers\vbcable" -Force
    Remove-Item "drivers\vbcable\VBCABLE_Driver_Pack46.zip" -Force
}

# Check if VB-Cable is already installed on this PC
$vcInstalled = Get-CimInstance Win32_SoundDevice | Where-Object { $_.Name -match "VB-Audio Virtual Cable" }
if (-not $vcInstalled) {
    $ansVc = Read-Host "VB-Audio Virtual Cable is not installed yet. Open installer now? [Y/n]"
    if ($ansVc -eq "" -or $ansVc -match "^[yY]") {
        Start-Process "drivers\vbcable\VBCABLE_Setup_x64.exe" -Verb RunAs
        Write-Host "Click 'Install Driver' in the VB-Cable window, then REBOOT Windows before calling." -ForegroundColor Yellow
    }
}

# Optional large AI RVC base models (~406 MB)
if (!(Test-Path "models\fcpe.onnx") -or !(Test-Path "models\contentvec.onnx")) {
    $ansAi = Read-Host "Download optional AI RVC base models (~406 MB)? Main Crystal HD Female/Male voices work WITHOUT this! [y/N]"
    if ($ansAi -match "^[yY]") {
        if (!(Test-Path "models\fcpe.onnx")) {
            Write-Host "Downloading FCPE pitch model..."
            curl.exe -L "https://huggingface.co/Scicom-intl/fcpe-onnx/resolve/main/fcpe.onnx" -o "models\fcpe.onnx"
        }
        if (!(Test-Path "models\contentvec.onnx")) {
            Write-Host "Downloading ContentVec ONNX model..."
            curl.exe -L "https://huggingface.co/Yasuo414/ContentVec-ONNX/resolve/main/contentvec_756.onnx" -o "models\contentvec.onnx"
        }
        Write-Host "Note: Place any RVC v2 .onnx model at models\indian_female.onnx to use the optional Female AI (RVC) card." -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "Setup complete! Double-click run_voice_changer.bat to launch ddvoicechanger." -ForegroundColor Green
