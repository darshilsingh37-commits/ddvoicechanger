# ddvoicechanger

Ultra-lightweight real-time voice changer for **Windows 10/11**, built for **WhatsApp, Discord, Telegram, and Phone Link** calls with **automatic call-aware mic switching**.

## Included Voices & Features
1. **Indian Female (RVC v2)** — Expressive 40 kHz neural RVC v2 voice accelerated on Intel Arc XPU + DirectML FCPE.
2. **Deep Bass Male (RVC v2)** — Rich natural 48 kHz baritone male neural voice (zero metallic artifacts).
3. **Broadcast Studio** — `< 1 ms` studio radio EQ, presence clarity, and dynamic leveler.
4. **Indian Female AI (RVC v2)** — Soft expressive 48 kHz Indian girl neural voice on Intel Arc XPU.
5. **GenZ Cutie (16yo AI)** — Airy bright 16yo young Indian girl RVC v2 voice (`+11.5 st`).
6. **Clean Mic (DF3 Neural)** — 48 kHz DeepFilterNet3 neural noise suppressor eliminating background fan/room hum without cutting off soft speech.
7. **Real-Time Zero-Shot Cloner & Hinglish Studio (`MeanVC2` + `IndicF5-Hinglish`):**
   - Upload **short (`0.5s–3s`) clips** or **long (`10–15 min`) call recordings** in **M4A, MP3, WAV, OGG, OPUS, AAC, FLAC, WEBM**.
   - **Auto 2-Speaker Detection (`Voice A` vs `Voice B`):** Uses DF3 denoising + WavLM-Large ECAPA embeddings to cleanly isolate each speaker's natural turns.
   - **Hinglish Text → Ditto Voice Messages:** Generates expressive Hindi & code-switched Hinglish voice messages in the exact cloned voice on Intel Arc XPU.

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
