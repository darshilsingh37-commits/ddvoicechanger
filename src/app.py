"""Modern dark desktop UI for the Hybrid DSP + DirectML RVC Voice Changer."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import threading
import tkinter as tk
from tkinter import messagebox

import customtkinter as ctk

from src.audio_router import (
    AudioDeviceInfo,
    AudioRouter,
    find_virtual_cable_output,
    list_audio_devices,
)
from src.dsp_engine import DSP_PRESETS, DSPEngine, DSPPreset
from src.rvc_engine import RVCOnnxEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
VBCABLE_EXE = ROOT_DIR / "drivers" / "vbcable" / "VBCABLE_Setup_x64.exe"


class VoiceChangerApp(ctk.CTk):
    """Main application window."""

    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("VoxForge — Real-Time Voice Changer (DSP + Intel Arc DirectML)")
        self.geometry("880x690")
        self.minsize(800, 640)

        self.router = AudioRouter()
        self.dsp_engine = DSPEngine(sample_rate=48000, n_fft=1024, hop_size=256)
        self.rvc_engine: RVCOnnxEngine | None = None
        self._rvc_loading = False
        self._rvc_error: str | None = None

        self.active_mode = "deep_bass"  # "indian_female" | "deep_bass" | "broadcast" | "bypass"
        self._in_devices: list[AudioDeviceInfo] = []
        self._out_devices: list[AudioDeviceInfo] = []

        self._build_ui()
        self._refresh_devices()
        self._select_mode("deep_bass")
        self._preload_rvc_async()
        self.after(60, self._update_telemetry)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ UI --
    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # Header
        hdr = ctk.CTkFrame(self, corner_radius=12)
        hdr.grid(row=0, column=0, padx=16, pady=(14, 8), sticky="ew")
        hdr.grid_columnconfigure(1, weight=1)

        title_lbl = ctk.CTkLabel(
            hdr,
            text="VoxForge Real-Time Voice Changer",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        title_lbl.grid(row=0, column=0, padx=16, pady=(12, 2), sticky="w")

        self.status_lbl = ctk.CTkLabel(
            hdr,
            text="● STOPPED  |  Ready",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#94a3b8",
        )
        self.status_lbl.grid(row=1, column=0, padx=16, pady=(0, 12), sticky="w")

        self.latency_lbl = ctk.CTkLabel(
            hdr,
            text="Latency: -- ms",
            font=ctk.CTkFont(size=12),
            text_color="#cbd5e1",
        )
        self.latency_lbl.grid(row=0, column=1, rowspan=2, padx=12, sticky="e")

        self.start_btn = ctk.CTkButton(
            hdr,
            text="▶ Start Voice Changer",
            width=190,
            height=42,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#16a34a",
            hover_color="#15803d",
            command=self._toggle_running,
        )
        self.start_btn.grid(row=0, column=2, rowspan=2, padx=(4, 16), pady=10)

        # VB-Cable alert banner (hidden when detected)
        self.vc_banner = ctk.CTkFrame(self, fg_color="#451a03", border_width=1, border_color="#f59e0b", corner_radius=10)
        self.vc_banner.grid(row=1, column=0, padx=16, pady=(0, 8), sticky="ew")
        self.vc_banner.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self.vc_banner,
            text="VB-Audio Virtual Cable not detected yet. Install it once so Discord / WhatsApp / Telegram can pick 'CABLE Output' as your mic.",
            font=ctk.CTkFont(size=12),
            text_color="#fde68a",
            wraplength=580,
            justify="left",
        ).grid(row=0, column=0, padx=12, pady=8, sticky="w")

        ctk.CTkButton(
            self.vc_banner,
            text="Install VB-Cable",
            width=140,
            fg_color="#d97706",
            hover_color="#b45309",
            command=self._install_vbcable,
        ).grid(row=0, column=1, padx=(4, 12), pady=8)

        # Tabview: Voice & Controls | Call Setup Guide
        tabs = ctk.CTkTabview(self, corner_radius=12)
        tabs.grid(row=2, column=0, padx=16, pady=(0, 14), sticky="nsew")
        tab_main = tabs.add("Voices & Audio")
        tab_guide = tabs.add("Call App Setup (Discord / WhatsApp / Telegram / Phone)")

        # ---- Tab 1: Voices & Audio ----
        tab_main.grid_columnconfigure(0, weight=1)

        voices_frame = ctk.CTkFrame(tab_main, fg_color="transparent")
        voices_frame.grid(row=0, column=0, padx=8, pady=(6, 10), sticky="ew")
        for c in range(4):
            voices_frame.grid_columnconfigure(c, weight=1)

        self.voice_btns: dict[str, ctk.CTkButton] = {}
        cards = [
            ("indian_female", "Indian Female\n(AI RVC · DirectML)", "#7c3aed"),
            ("deep_bass", "Deep Bass Male\n(Instant DSP <20ms)", "#2563eb"),
            ("broadcast", "Broadcast Studio\n(Instant DSP <10ms)", "#0891b2"),
            ("bypass", "Clean Mic\n(Bypass + Gate)", "#475569"),
        ]
        for idx, (key, label, _) in enumerate(cards):
            btn = ctk.CTkButton(
                voices_frame,
                text=label,
                height=72,
                corner_radius=10,
                font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda k=key: self._select_mode(k),
            )
            btn.grid(row=0, column=idx, padx=5, sticky="ew")
            self.voice_btns[key] = btn

        # Sliders frame
        tune = ctk.CTkFrame(tab_main, corner_radius=10)
        tune.grid(row=1, column=0, padx=8, pady=(0, 10), sticky="ew")
        tune.grid_columnconfigure(1, weight=1)

        self.pitch_val_lbl = ctk.CTkLabel(tune, text="0.0 st", width=65, anchor="e")
        ctk.CTkLabel(tune, text="Pitch Shift", width=130, anchor="w").grid(row=0, column=0, padx=12, pady=8, sticky="w")
        self.pitch_slider = ctk.CTkSlider(tune, from_=-12.0, to=16.0, number_of_steps=56, command=self._on_slider_change)
        self.pitch_slider.grid(row=0, column=1, padx=8, pady=8, sticky="ew")
        self.pitch_val_lbl.grid(row=0, column=2, padx=12, pady=8)

        self.formant_val_lbl = ctk.CTkLabel(tune, text="0.0 st", width=65, anchor="e")
        ctk.CTkLabel(tune, text="Formant (DSP)", width=130, anchor="w").grid(row=1, column=0, padx=12, pady=6, sticky="w")
        self.formant_slider = ctk.CTkSlider(tune, from_=-6.0, to=6.0, number_of_steps=48, command=self._on_slider_change)
        self.formant_slider.grid(row=1, column=1, padx=8, pady=6, sticky="ew")
        self.formant_val_lbl.grid(row=1, column=2, padx=12, pady=6)

        self.gate_val_lbl = ctk.CTkLabel(tune, text="-46 dB", width=65, anchor="e")
        ctk.CTkLabel(tune, text="Noise Gate", width=130, anchor="w").grid(row=2, column=0, padx=12, pady=6, sticky="w")
        self.gate_slider = ctk.CTkSlider(tune, from_=-60.0, to=-25.0, number_of_steps=35, command=self._on_slider_change)
        self.gate_slider.grid(row=2, column=1, padx=8, pady=6, sticky="ew")
        self.gate_val_lbl.grid(row=2, column=2, padx=12, pady=6)

        # AI Chunk selector
        ctk.CTkLabel(tune, text="AI Latency Chunk", width=130, anchor="w").grid(row=3, column=0, padx=12, pady=(6, 10), sticky="w")
        self.chunk_seg = ctk.CTkSegmentedButton(
            tune,
            values=["120 ms", "160 ms", "200 ms", "240 ms"],
            command=self._on_chunk_change,
        )
        self.chunk_seg.set("160 ms")
        self.chunk_seg.grid(row=3, column=1, padx=8, pady=(6, 10), sticky="w")

        self.rvc_status_lbl = ctk.CTkLabel(tune, text="AI Model: Loading...", font=ctk.CTkFont(size=11), text_color="#a5b4fc")
        self.rvc_status_lbl.grid(row=3, column=2, padx=12, pady=(6, 10), sticky="e")

        # Audio devices & VU meters
        dev_box = ctk.CTkFrame(tab_main, corner_radius=10)
        dev_box.grid(row=2, column=0, padx=8, pady=(0, 8), sticky="ew")
        dev_box.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(dev_box, text="Input Microphone", width=140, anchor="w").grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")
        self.in_menu = ctk.CTkOptionMenu(dev_box, values=["Loading..."])
        self.in_menu.grid(row=0, column=1, padx=8, pady=(10, 6), sticky="ew")

        ctk.CTkLabel(dev_box, text="Call Output (Virtual Mic)", width=140, anchor="w").grid(row=1, column=0, padx=12, pady=6, sticky="w")
        self.out_menu = ctk.CTkOptionMenu(dev_box, values=["Loading..."])
        self.out_menu.grid(row=1, column=1, padx=8, pady=6, sticky="ew")

        ctk.CTkLabel(dev_box, text="Monitor Headphones", width=140, anchor="w").grid(row=2, column=0, padx=12, pady=6, sticky="w")
        self.mon_menu = ctk.CTkOptionMenu(dev_box, values=["Loading..."])
        self.mon_menu.grid(row=2, column=1, padx=8, pady=6, sticky="ew")

        ctrl_row = ctk.CTkFrame(dev_box, fg_color="transparent")
        ctrl_row.grid(row=3, column=0, columnspan=2, padx=12, pady=(4, 8), sticky="ew")
        self.monitor_var = tk.BooleanVar(value=False)
        ctk.CTkSwitch(
            ctrl_row,
            text="Hear Myself (Use Headphones to avoid echo!)",
            variable=self.monitor_var,
            command=self._on_monitor_toggle,
        ).pack(side="left")
        ctk.CTkButton(ctrl_row, text="Refresh Devices", width=130, command=self._refresh_devices).pack(side="right")

        # VU Meters
        vu_row = ctk.CTkFrame(tab_main, fg_color="transparent")
        vu_row.grid(row=3, column=0, padx=8, pady=(2, 6), sticky="ew")
        vu_row.grid_columnconfigure(1, weight=1)
        vu_row.grid_columnconfigure(3, weight=1)

        ctk.CTkLabel(vu_row, text="Mic In:", width=55, anchor="w").grid(row=0, column=0, padx=(4, 4))
        self.in_vu = ctk.CTkProgressBar(vu_row, height=12)
        self.in_vu.set(0.0)
        self.in_vu.grid(row=0, column=1, padx=(0, 14), sticky="ew")

        ctk.CTkLabel(vu_row, text="Voice Out:", width=70, anchor="w").grid(row=0, column=2, padx=(4, 4))
        self.out_vu = ctk.CTkProgressBar(vu_row, height=12, progress_color="#22c55e")
        self.out_vu.set(0.0)
        self.out_vu.grid(row=0, column=3, padx=(0, 4), sticky="ew")

        # ---- Tab 2: Setup Guide ----
        guide_text = ctk.CTkTextbox(tab_guide, font=ctk.CTkFont(size=13), wrap="word")
        guide_text.pack(fill="both", expand=True, padx=10, pady=10)
        guide_text.insert(
            "1.0",
            "HOW TO USE VOXFORGE IN CALLS (DISCORD, WHATSAPP, TELEGRAM, PHONE LINK)\n"
            "=========================================================================\n\n"
            "1) ONE-TIME VIRTUAL MICROPHONE SETUP:\n"
            "   • Click 'Install VB-Cable' if you see the amber banner at the top (or run\n"
            "     drivers\\vbcable\\VBCABLE_Setup_x64.exe as Administrator), then reboot Windows.\n"
            "   • In VoxForge, set 'Call Output' to: CABLE Input (VB-Audio Virtual Cable).\n\n"
            "2) DISCORD:\n"
            "   • User Settings → Voice & Video → Input Device → 'CABLE Output (VB-Audio Virtual Cable)'\n"
            "   • IMPORTANT: Turn OFF Krisp Noise Suppression, Echo Cancellation, and Auto Gain Control\n"
            "     so Discord doesn't clip or mute your transformed voice.\n\n"
            "3) WHATSAPP DESKTOP:\n"
            "   • Settings → Video & Voice → Microphone → 'CABLE Output (VB-Audio Virtual Cable)'.\n\n"
            "4) TELEGRAM DESKTOP:\n"
            "   • Settings → Advanced → Call Settings (or Speakers and Microphone) →\n"
            "     Microphone → 'CABLE Output (VB-Audio Virtual Cable)'.\n\n"
            "5) PHONE CALLS (Microsoft Phone Link on Windows):\n"
            "   • Connect your Android/iPhone to Windows Phone Link via Bluetooth.\n"
            "   • Open Windows Settings → System → Sound → Input and select 'CABLE Output'\n"
            "     as your default Microphone while calling.\n\n"
            "TIPS FOR CRYSTAL-CLEAR RESULTS:\n"
            "   • For zero-lag (<20ms) calls: use 'Deep Bass Male' or 'Broadcast Studio'.\n"
            "   • For 'Indian Female (AI RVC)': adjust Pitch Shift (+10 to +12 if your natural voice\n"
            "     is male; 0 to +2 if female) and speak clearly into your mic.\n",
        )
        guide_text.configure(state="disabled")

    # ------------------------------------------------------------ Devices --
    def _refresh_devices(self) -> None:
        self._in_devices, self._out_devices = list_audio_devices()
        in_names = [f"[{d.index}] {d.name} ({d.hostapi})" for d in self._in_devices] or ["No input found"]
        out_names = [f"[{d.index}] {d.name} ({d.hostapi})" for d in self._out_devices] or ["No output found"]

        self.in_menu.configure(values=in_names)
        self.out_menu.configure(values=out_names)
        self.mon_menu.configure(values=out_names)

        self.in_menu.set(in_names[0])
        vc = find_virtual_cable_output()
        if vc is not None:
            self.vc_banner.grid_remove()
            vc_label = f"[{vc.index}] {vc.name} ({vc.hostapi})"
            self.out_menu.set(vc_label)
            # Pick a non-cable output for headphone monitoring
            non_vc = [f"[{d.index}] {d.name} ({d.hostapi})" for d in self._out_devices if not d.is_virtual_cable]
            self.mon_menu.set(non_vc[0] if non_vc else out_names[0])
        else:
            self.vc_banner.grid()
            self.out_menu.set(out_names[0])
            self.mon_menu.set(out_names[0])

    @staticmethod
    def _parse_dev_idx(label: str) -> int | None:
        if label.startswith("[") and "]" in label:
            try:
                return int(label[1 : label.index("]")])
            except ValueError:
                return None
        return None

    def _install_vbcable(self) -> None:
        if not VBCABLE_EXE.exists():
            messagebox.showerror("Installer Not Found", f"Expected VB-Cable installer at:\n{VBCABLE_EXE}")
            return
        try:
            subprocess.Popen(
                ["powershell", "-Command", f'Start-Process "{VBCABLE_EXE}" -Verb RunAs'],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            messagebox.showinfo(
                "VB-Cable Setup Launched",
                "Click 'Install Driver' in the VB-Cable installer, reboot Windows when prompted, then click 'Refresh Devices'.",
            )
        except Exception as exc:
            messagebox.showerror("Launch Failed", str(exc))

    # ------------------------------------------------------------- Voices --
    def _preload_rvc_async(self) -> None:
        if self._rvc_loading or self.rvc_engine is not None:
            return
        self._rvc_loading = True

        def _load() -> None:
            try:
                eng = RVCOnnxEngine(MODELS_DIR, model_stem="indian_female")
                self.rvc_engine = eng
                prov = "Intel Arc DirectML" if "Dml" in eng.active_provider else eng.active_provider
                self.after(0, lambda: self.rvc_status_lbl.configure(text=f"AI Ready ({prov})", text_color="#86efac"))
                if self.active_mode == "indian_female":
                    self.after(0, lambda: self._select_mode("indian_female"))
            except Exception as exc:
                self._rvc_error = str(exc)
                self.after(0, lambda: self.rvc_status_lbl.configure(text="AI Model Error", text_color="#fca5a5"))
            finally:
                self._rvc_loading = False

        threading.Thread(target=_load, daemon=True).start()

    def _select_mode(self, mode: str) -> None:
        self.active_mode = mode
        for key, btn in self.voice_btns.items():
            if key == mode:
                btn.configure(border_width=2, border_color="#ffffff", fg_color="#2563eb" if key != "indian_female" else "#7c3aed")
            else:
                btn.configure(border_width=0, fg_color="#1e293b")

        if mode == "indian_female":
            self.formant_slider.configure(state="disabled")
            if self.rvc_engine is not None:
                self.pitch_slider.set(self.rvc_engine.cfg.pitch_shift)
                self.gate_slider.set(self.rvc_engine.cfg.gate_db)
                self.rvc_engine.reset()
                self.router.set_processor(self.rvc_engine.process)
            else:
                self.pitch_slider.set(10.0)
                if self._rvc_error:
                    messagebox.showerror("AI Model Error", self._rvc_error)
        else:
            self.formant_slider.configure(state="normal")
            preset = DSP_PRESETS[mode]
            self.dsp_engine.set_preset(DSPPreset(**vars(preset)))
            self.pitch_slider.set(preset.pitch_semitones)
            self.formant_slider.set(preset.formant_semitones)
            self.gate_slider.set(preset.gate_threshold_db)
            self.router.set_processor(self.dsp_engine.process)

        self._refresh_slider_labels()

    def _on_slider_change(self, _value: float) -> None:
        self._refresh_slider_labels()
        pitch = float(self.pitch_slider.get())
        formant = float(self.formant_slider.get())
        gate = float(self.gate_slider.get())
        if self.active_mode == "indian_female":
            if self.rvc_engine is not None:
                self.rvc_engine.update_config(pitch_shift=pitch, gate_db=gate)
        else:
            base = DSP_PRESETS[self.active_mode]
            custom = DSPPreset(**vars(base))
            custom.pitch_semitones = pitch
            custom.formant_semitones = formant
            custom.gate_threshold_db = gate
            self.dsp_engine.set_preset(custom)

    def _on_chunk_change(self, val: str) -> None:
        ms = int(val.split()[0])
        if self.rvc_engine is not None:
            self.rvc_engine.update_config(block_ms=ms)

    def _refresh_slider_labels(self) -> None:
        self.pitch_val_lbl.configure(text=f"{self.pitch_slider.get():+.1f} st")
        self.formant_val_lbl.configure(text=f"{self.formant_slider.get():+.1f} st")
        self.gate_val_lbl.configure(text=f"{int(round(self.gate_slider.get()))} dB")

    def _on_monitor_toggle(self) -> None:
        self.router.monitor_enabled = bool(self.monitor_var.get())

    # ----------------------------------------------------------- Transport --
    def _toggle_running(self) -> None:
        if self.router.running:
            self.router.stop()
            self.start_btn.configure(text="▶ Start Voice Changer", fg_color="#16a34a", hover_color="#15803d")
            self.status_lbl.configure(text="● STOPPED  |  Ready", text_color="#94a3b8")
            return

        if self.active_mode == "indian_female" and self.rvc_engine is None:
            messagebox.showinfo("Loading AI Model", "Indian Female AI model is still warming up on DirectML. Give it a second!")
            return

        in_idx = self._parse_dev_idx(self.in_menu.get())
        out_idx = self._parse_dev_idx(self.out_menu.get())
        mon_idx = self._parse_dev_idx(self.mon_menu.get())
        if in_idx is None or out_idx is None:
            messagebox.showerror("Audio Device Error", "Please select valid Input and Output devices.")
            return

        # Re-bind active processor
        self._select_mode(self.active_mode)
        try:
            self.router.start(
                input_device=in_idx,
                output_device=out_idx,
                monitor_device=mon_idx,
                block_size=480,
                monitor_enabled=bool(self.monitor_var.get()),
            )
            self.start_btn.configure(text="■ Stop Voice Changer", fg_color="#dc2626", hover_color="#b91c1c")
            mode_tag = "AI RVC · DirectML" if self.active_mode == "indian_female" else "Instant DSP <20ms"
            self.status_lbl.configure(text=f"● LIVE  |  {mode_tag}", text_color="#4ade80")
        except Exception as exc:
            messagebox.showerror("Audio Stream Error", str(exc))

    def _update_telemetry(self) -> None:
        if self.router.running:
            in_norm = max(0.0, min(1.0, (self.router.input_level_db + 60.0) / 60.0))
            out_norm = max(0.0, min(1.0, (self.router.output_level_db + 60.0) / 60.0))
            self.in_vu.set(in_norm)
            self.out_vu.set(out_norm)
            if self.active_mode == "indian_female" and self.rvc_engine is not None:
                self.latency_lbl.configure(
                    text=f"AI Infer: {self.rvc_engine.last_infer_ms:.1f} ms / {self.rvc_engine.cfg.block_ms} ms"
                )
            else:
                self.latency_lbl.configure(text=f"DSP Proc: {self.router.avg_proc_ms:.2f} ms / 10 ms")
        else:
            self.in_vu.set(0.0)
            self.out_vu.set(0.0)
        self.after(60, self._update_telemetry)

    def _on_close(self) -> None:
        self.router.stop()
        self.destroy()


def main() -> None:
    app = VoiceChangerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
