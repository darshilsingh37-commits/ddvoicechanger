# ddvoicechanger (VoxForge)

Ultra-lightweight real-time voice changer built for **Windows 11**, combining an **instant TD-WSOLA DSP engine (<20 ms latency)**, an **ONNX Runtime DirectML RVC engine** (Intel Arc / AMD / NVIDIA), and **automatic call-aware mic switching**.

## Included Voices
1. **Indian Female (AI RVC · DirectML)** — Neural RVC v2 voice conversion (`ContentVec` + `FCPE` + `indian_female.onnx`) with SOLA crossfading and automatic silence-skipping.
2. **Deep Bass Male (Instant DSP)** — `<15 ms` TD-WSOLA baritone depth + chest warmth & limiter.
3. **Broadcast Studio (Instant DSP)** — `<10 ms` studio radio EQ, presence boost, noise gate, and soft-knee compressor.
4. **Clean Mic (Bypass + Gate)** — Clean passthrough with background noise gate.

## Smart Call Auto-Switching (How It Works)
- **Normal Mic by Default:** When `ddvoicechanger` is off, closed, or in standby, Windows Default Microphone stays on your **real Microphone / Earphones** (never `CABLE Output`).
- **Call Prompt in Background:** When running in the background/tray and a WhatsApp, Discord, Telegram, or Phone Link call starts, a floating prompt asks if you want to **Switch to CABLE**.
- **Auto-Restore on Hangup / Close:** Clicking **Switch to CABLE** starts voice conversion and switches your live call mic to `CABLE Output`. As soon as you **hang up** or **close/quit** `ddvoicechanger`, Windows immediately restores your **Normal Microphone / Earphones**.

## Quick Setup for Call Apps
Keep your Microphone & Speakers set to **`Default`** inside **Discord**, **WhatsApp Desktop**, **Telegram Desktop**, and **Microsoft Phone Link** (do not hardcode `CABLE Output`). That way calls automatically use your real mic whenever `ddvoicechanger` is closed, and switch seamlessly when you accept the popup!

## Fresh Clone Setup
```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```
Then place your RVC v2 `.onnx` voice model at `models\indian_female.onnx` and launch `run_voice_changer.bat`.
