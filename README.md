# ddvoicechanger

Ultra-lightweight real-time voice changer for **Windows 10/11**, built for **WhatsApp, Discord, Telegram, and Phone Link** calls with **automatic call-aware mic switching**.

## Included Voices & Features
1. **Indian Female (Crystal HD)** — Real-time WORLD vocoder (`DIO + CheapTrick + D4C` + SOLA). Shifts pitch & female vocal-tract formants while preserving **100% of your words and natural accent** (~35 ms compute, instant start).
2. **Deep Bass Male** — `<15 ms` TD-WSOLA baritone depth + chest warmth & limiter.
3. **Broadcast Studio** — `<10 ms` studio radio EQ, presence clarity, noise gate, and soft-knee compressor.
4. **Indian Female AI (RVC)** — Neural RVC v2 ONNX conversion accelerated via DirectML.
5. **GenZ Cutie** — Bright bubbly young Indian girl tone (`+12.5 st` RVC DirectML).
6. **Clean Mic** — Natural passthrough with background noise gate.
7. **Zero-Shot Voice Cloner & Hinglish Studio (`Seed-VC` + `F5-Hindi-24KHz`):**
   - Upload **short (`0.5s–3s`) clips** or **long (`10–15 min`) call recordings** in **M4A, MP3, WAV, OGG, OPUS, AAC, FLAC, WEBM**.
   - **Auto 2-Speaker Detection (`Voice A` vs `Voice B`):** Upload a 2-person call recording, listen ▶ to each separated speaker, and choose which speaker to copy (temporarily or saved permanently directly into Voice Studio!).
   - **Hinglish Text → Ditto Voice Messages:** Type Hinglish/Hindi and generate voice messages in that exact cloned voice & accent.

---

## 1-Click Install & Launch (`ddvoicechanger.exe`)
1. Double-click **`ddvoicechanger.exe`** (or download the repo ZIP / release).
   - On first double-click on any Windows 10/11 PC, it installs itself cleanly into `%LOCALAPPDATA%\ddvoicechanger`, sets up Python 3.12 + GPU runtime (`Intel Arc XPU` / `NVIDIA CUDA` / `DirectML`), installs VB-Audio Virtual Cable if needed, creates **Desktop & Start Menu shortcuts**, and launches automatically.
   - Every subsequent double-click launches `ddvoicechanger` directly!
2. To rebuild the standalone `.exe` after editing source files: run `powershell -ExecutionPolicy Bypass -File build_exe.ps1`.
3. To uninstall cleanly anytime: run `"%LOCALAPPDATA%\ddvoicechanger\ddvoicechanger.exe" --uninstall` or use Windows **Installed Apps**.

---

## Smart Call Auto-Switching (How Calls Work)
- Keep Microphone & Speakers set to **`Default`** inside **Discord**, **WhatsApp Desktop**, **Telegram Desktop**, and **Microsoft Phone Link** (do not hardcode `CABLE Output`).
- When `ddvoicechanger` is closed or in standby, Windows Default Microphone stays on your **real Microphone / Earphones**.
- When a call starts while `ddvoicechanger` is running in the background/tray, a floating popup asks if you want to **Switch to CABLE**.
- Clicking **Switch to CABLE** starts your chosen voice and switches your live call mic to `CABLE Output`. Hanging up or closing the app automatically restores your **Normal Microphone / Earphones**.
