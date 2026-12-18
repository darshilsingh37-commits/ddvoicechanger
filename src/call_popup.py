"""Sleek bottom-right Windows floating call-switch prompt + system tray controller."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from typing import Callable

from PIL import Image, ImageDraw
import pystray


class CallOverlayManager:
    """Manages a lightweight always-on-top call prompt card and system tray icon."""

    def __init__(
        self,
        on_switch_to_cable: Callable[[str | None], None],
        on_switch_to_normal: Callable[[], None],
        on_dismiss: Callable[[], None],
        on_open_studio: Callable[[], None],
        on_quit: Callable[[], None],
    ) -> None:
        self._on_switch_cable = on_switch_to_cable
        self._on_switch_normal = on_switch_to_normal
        self._on_dismiss = on_dismiss
        self._on_open_studio = on_open_studio
        self._on_quit = on_quit

        self._cmd_q: queue.Queue[tuple] = queue.Queue()
        self._ui_thread: threading.Thread | None = None
        self._tray: pystray.Icon | None = None
        self._root: tk.Tk | None = None
        self._selected_mode = "deep_bass"

    def start(self) -> None:
        if self._ui_thread is None:
            self._ui_thread = threading.Thread(target=self._run_tk, daemon=True)
            self._ui_thread.start()
        if self._tray is None:
            threading.Thread(target=self._run_tray, daemon=True).start()

    def stop(self) -> None:
        if self._tray is not None:
            try:
                self._tray.stop()
            except Exception:
                pass
            self._tray = None
        if self._root is not None:
            self._cmd_q.put(("quit",))
        if self._ui_thread is not None and self._ui_thread.is_alive() and threading.current_thread() is not self._ui_thread:
            self._ui_thread.join(timeout=1.5)
        self._ui_thread = None

    def show_call_prompt(self, app_name: str, current_mode: str) -> None:
        self._selected_mode = current_mode
        self._cmd_q.put(("ask", app_name, current_mode))

    def show_active_pill(self, app_name: str, mode_label: str) -> None:
        self._cmd_q.put(("active", app_name, mode_label))

    def show_restored_notice(self, mic_name: str) -> None:
        self._cmd_q.put(("ended", mic_name))

    def hide_popup(self) -> None:
        self._cmd_q.put(("hide",))

    # ------------------------------------------------------------ Tray Icon --
    @staticmethod
    def _make_tray_icon() -> Image.Image:
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([4, 4, 60, 60], radius=16, fill=(59, 130, 246, 255))
        d.ellipse([18, 16, 46, 44], fill=(139, 92, 246, 255))
        d.text((19, 21), "DD", fill=(255, 255, 255, 255))
        return img

    def _run_tray(self) -> None:
        menu = pystray.Menu(
            pystray.MenuItem("Open ddvoicechanger Studio", lambda *_: self._on_open_studio(), default=True),
            pystray.MenuItem("Switch to CABLE (Voice Changer)", lambda *_: self._on_switch_cable(None)),
            pystray.MenuItem("Restore Normal Mic", lambda *_: self._on_switch_normal()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit (Restores Normal Mic)", lambda *_: self._on_quit()),
        )
        self._tray = pystray.Icon("ddvoicechanger", self._make_tray_icon(), "ddvoicechanger (Background Ready)", menu)
        try:
            self._tray.run()
        except Exception:
            pass

    # ----------------------------------------------------- Floating Popup UI --
    def _run_tk(self) -> None:
        root = tk.Tk()
        self._root = root
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg="#0f172a")
        root.withdraw()

        # Subtle border frame
        outer = tk.Frame(root, bg="#3b82f6", padx=1, pady=1)
        outer.pack(fill="both", expand=True)
        card = tk.Frame(outer, bg="#0f172a", padx=14, pady=12)
        card.pack(fill="both", expand=True)

        title_lbl = tk.Label(card, text="", fg="#f8fafc", bg="#0f172a", font=("Segoe UI Semibold", 11), anchor="w")
        title_lbl.pack(fill="x")

        sub_lbl = tk.Label(card, text="", fg="#94a3b8", bg="#0f172a", font=("Segoe UI", 9), anchor="w", justify="left", wraplength=320)
        sub_lbl.pack(fill="x", pady=(3, 8))

        pills_frame = tk.Frame(card, bg="#0f172a")
        pills_frame.pack(fill="x", pady=(0, 8))

        mode_btns: dict[str, tk.Button] = {}
        for key, label in [("indian_female", "Indian Female"), ("deep_bass", "Deep Bass"), ("broadcast", "Broadcast")]:
            b = tk.Button(
                pills_frame,
                text=label,
                bd=0,
                padx=8,
                pady=4,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
                command=lambda k=key: _select_pill(k),
            )
            b.pack(side="left", padx=(0, 6))
            mode_btns[key] = b

        btn_row = tk.Frame(card, bg="#0f172a")
        btn_row.pack(fill="x")

        primary_btn = tk.Button(
            btn_row, text="", bd=0, padx=12, pady=6, fg="#ffffff", bg="#16a34a",
            activebackground="#15803d", activeforeground="#ffffff",
            font=("Segoe UI Semibold", 10), cursor="hand2",
        )
        primary_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        sec_btn = tk.Button(
            btn_row, text="", bd=0, padx=10, pady=6, fg="#cbd5e1", bg="#1e293b",
            activebackground="#334155", activeforeground="#ffffff",
            font=("Segoe UI", 9), cursor="hand2",
        )
        sec_btn.pack(side="right")

        hide_timer = [None]

        def _select_pill(key: str) -> None:
            self._selected_mode = key
            for k, btn in mode_btns.items():
                if k == key:
                    btn.configure(bg="#7c3aed" if k == "indian_female" else "#2563eb", fg="#ffffff")
                else:
                    btn.configure(bg="#1e293b", fg="#94a3b8")

        def _place_bottom_right(w: int, h: int) -> None:
            sw = root.winfo_screenwidth()
            sh = root.winfo_screenheight()
            x = sw - w - 18
            y = sh - h - 58
            root.geometry(f"{w}x{h}+{x}+{y}")

        def _cancel_timer() -> None:
            if hide_timer[0] is not None:
                root.after_cancel(hide_timer[0])
                hide_timer[0] = None

        def _poll() -> None:
            try:
                while True:
                    cmd = self._cmd_q.get_nowait()
                    kind = cmd[0]
                    _cancel_timer()
                    if kind == "quit":
                        try:
                            root.quit()
                            root.destroy()
                        except Exception:
                            pass
                        return
                    elif kind == "hide":
                        root.withdraw()
                    elif kind == "ask":
                        _, app_name, cur_mode = cmd
                        outer.configure(bg="#3b82f6")
                        title_lbl.configure(text=f"{app_name} Call Detected")
                        sub_lbl.configure(text="Mic is on Normal Mic. Switch this call to ddvoicechanger (CABLE)?")
                        pills_frame.pack(fill="x", pady=(0, 8))
                        _select_pill(cur_mode if cur_mode in mode_btns else "deep_bass")
                        if cur_mode not in mode_btns:
                            self._selected_mode = cur_mode
                        primary_btn.configure(
                            text="Switch to CABLE", bg="#16a34a", activebackground="#15803d",
                            command=lambda: self._on_switch_cable(self._selected_mode),
                        )
                        sec_btn.configure(
                            text="Keep Normal Mic",
                            command=lambda: (root.withdraw(), self._on_dismiss()),
                        )
                        sec_btn.pack(side="right")
                        _place_bottom_right(355, 148)
                        root.deiconify()
                    elif kind == "active":
                        _, app_name, mode_label = cmd
                        outer.configure(bg="#22c55e")
                        title_lbl.configure(text=f"Voice Changer Active · {app_name}")
                        sub_lbl.configure(text=f"Voice: {mode_label} · Auto-restores Normal Mic on hangup.")
                        pills_frame.pack_forget()
                        primary_btn.configure(
                            text="Switch Back to Normal Mic", bg="#dc2626", activebackground="#b91c1c",
                            command=self._on_switch_normal,
                        )
                        sec_btn.pack_forget()
                        _place_bottom_right(340, 108)
                        root.deiconify()
                    elif kind == "ended":
                        _, mic_name = cmd
                        outer.configure(bg="#64748b")
                        title_lbl.configure(text="Call Ended · Restored Normal Mic")
                        short_mic = (mic_name[:42] + "...") if len(mic_name) > 45 else mic_name
                        sub_lbl.configure(text=f"Default mic is back on: {short_mic}")
                        pills_frame.pack_forget()
                        primary_btn.configure(
                            text="OK", bg="#334155", activebackground="#475569",
                            command=root.withdraw,
                        )
                        sec_btn.pack_forget()
                        _place_bottom_right(340, 108)
                        root.deiconify()
                        hide_timer[0] = root.after(2600, root.withdraw)
            except queue.Empty:
                pass
            root.after(80, _poll)

        root.after(80, _poll)
        try:
            root.mainloop()
        finally:
            self._root = None
            mode_btns.clear()
            for w in (primary_btn, sec_btn):
                try:
                    w.configure(command="")
                except Exception:
                    pass
            try:
                root.destroy()
            except Exception:
                pass
            del root, outer, card, title_lbl, sub_lbl, pills_frame, primary_btn, sec_btn, _select_pill, _poll
            import gc
            gc.collect()
