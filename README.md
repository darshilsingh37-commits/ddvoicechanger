# ddvoicechanger

Ultra-lightweight real-time voice changer for **Windows 10/11**, built for **WhatsApp, Discord, Telegram, and Phone Link** calls with **automatic call-aware mic switching**.

## Included Voices
1. **Indian Female (Crystal HD)** — Real-time WORLD vocoder (`DIO + CheapTrick + D4C` + SOLA). Shifts pitch & female vocal-tract formants while preserving **100% of your words and natural accent** (~45 ms compute, instant start).
2. **Deep Bass Male** — `<15 ms` TD-WSOLA baritone depth + chest warmth & limiter.
3. **Broadcast Studio** — `<10 ms` studio radio EQ, presence clarity, noise gate, and soft-knee compressor.
4. **Female AI (RVC · Optional)** — Neural RVC v2 ONNX conversion accelerated via DirectML (optional; requires RVC `.onnx` models).
5. **Clean Mic** — Natural passthrough with background noise gate.

---

## 1-Click Setup (For Fresh Windows PCs / Friends)
1. Download & extract the ZIP from GitHub (`Code → Download ZIP`, or `git clone https://github.com/darshilsingh37-commits/ddvoicechanger.git`).
2. Double-click **`setup.bat`** — it automatically installs `uv` + Python 3.12 (if missing), sets up dependencies, compiles the audio switcher, downloads VB-Audio Virtual Cable, and prompts to install the driver (reboot Windows once after installing VB-Cable).
   *(You can skip the optional 406 MB RVC AI download during setup — all Crystal HD Female & DSP voices work immediately without it!)*
3. Double-click **`run_voice_changer.bat`** to launch!

---

## Smart Call Auto-Switching (How Calls Work)
- Keep Microphone & Speakers set to **`Default`** inside **Discord**, **WhatsApp Desktop**, **Telegram Desktop**, and **Microsoft Phone Link** (do not hardcode `CABLE Output`).
- When `ddvoicechanger` is closed or in standby, Windows Default Microphone stays on your **real Microphone / Earphones**.
- When a call starts while `ddvoicechanger` is running in the background/tray, a floating popup asks if you want to **Switch to CABLE**.
- Clicking **Switch to CABLE** starts your chosen voice and switches your live call mic to `CABLE Output`. Hanging up or closing the app automatically restores your **Normal Microphone / Earphones**.
