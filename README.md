# ddvoicechanger (VoxForge)

Ultra-lightweight real-time voice changer built for **Windows 11**, combining an **instant DSP engine (<20 ms latency)** and an **ONNX Runtime DirectML RVC engine** accelerated on Intel Arc / AMD / NVIDIA GPUs (zero PyTorch runtime required).

## Included Voices
1. **Indian Female (AI RVC · DirectML)** — Neural RVC v2 voice conversion (`ContentVec` + `FCPE` + `indian_female.onnx`) with SOLA crossfading and automatic silence-skipping.
2. **Deep Bass Male (Instant DSP)** — `<20 ms` phase-locked STFT pitch shifter with cepstral formant warping, warm chest EQ, and limiter.
3. **Broadcast Studio (Instant DSP)** — `<10 ms` studio radio EQ, presence boost, noise gate, and soft-knee compressor.
4. **Clean Mic (Bypass + Gate)** — Clean passthrough with background noise gate.

## Quick Start (Pre-configured Local Folder)
1. Double-click `run_voice_changer.bat` (or run `.venv\Scripts\python.exe -m src.server`).
2. **First-time Call Routing Setup (VB-Audio Virtual Cable):**
   - If the amber banner appears at the top of the app, click **Install VB-Cable** (runs `drivers\vbcable\VBCABLE_Setup_x64.exe` as Administrator), click **Install Driver**, and reboot Windows.
   - In VoxForge, verify **Call Output** is set to `CABLE Input (VB-Audio Virtual Cable)` and click **Start Voice Changer**.
3. **Select `CABLE Output` as your Microphone in Call Apps:**
   - **Discord:** User Settings → Voice & Video → Input Device → `CABLE Output`. Disable Krisp Noise Suppression, Echo Cancellation, and Auto Gain Control.
   - **WhatsApp Desktop:** Settings → Video & Voice → Microphone → `CABLE Output`.
   - **Telegram Desktop:** Settings → Advanced / Speakers & Microphone → Input Device → `CABLE Output`.
   - **Phone Calls (Windows Phone Link):** Pair your phone via Bluetooth in Microsoft Phone Link, and set `CABLE Output` as your Windows default Input device in Settings → System → Sound.

## Fresh Clone Setup
```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```
Then place your RVC v2 `.onnx` voice model at `models\indian_female.onnx` and launch `run_voice_changer.bat`.
