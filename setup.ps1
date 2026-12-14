# Setup script for a fresh clone of ddvoicechanger on Windows
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Creating Python 3.12 virtual environment with uv..."
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

New-Item -ItemType Directory -Force -Path "models", "drivers\vbcable", "src\bin" | Out-Null

$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if ((Test-Path $csc) -and !(Test-Path "src\bin\AudioSwitch.exe")) {
    Write-Host "Compiling CoreAudio AudioSwitch helper..."
    & $csc /nologo /optimize /out:"src\bin\AudioSwitch.exe" "src\audio_switch.cs"
}

if (!(Test-Path "models\fcpe.onnx")) {
    Write-Host "Downloading FCPE pitch ONNX model..."
    curl.exe -L "https://huggingface.co/Scicom-intl/fcpe-onnx/resolve/main/fcpe.onnx" -o "models\fcpe.onnx"
}
if (!(Test-Path "models\contentvec.onnx")) {
    Write-Host "Downloading ContentVec ONNX model..."
    curl.exe -L "https://huggingface.co/Yasuo414/ContentVec-ONNX/resolve/main/contentvec_756.onnx" -o "models\contentvec.onnx"
}
if (!(Test-Path "drivers\vbcable\VBCABLE_Setup_x64.exe")) {
    Write-Host "Downloading VB-Audio Virtual Cable driver pack..."
    curl.exe -L "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack46.zip" -o "drivers\vbcable\VBCABLE_Driver_Pack46.zip"
    Expand-Archive -Path "drivers\vbcable\VBCABLE_Driver_Pack46.zip" -DestinationPath "drivers\vbcable" -Force
    Remove-Item "drivers\vbcable\VBCABLE_Driver_Pack46.zip" -Force
}

Write-Host "Setup complete! Place any RVC v2 ONNX voice model as models\indian_female.onnx and run run_voice_changer.bat."
