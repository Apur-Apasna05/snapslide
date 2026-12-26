"""CustomTkinter desktop UI for SnapSlide.

All camera, audio, and gesture processing runs inside ``SnapSlideEngine`` on
background threads. This UI strictly updates widgets on the main thread using
``self.after(33, self._poll_engine)``.
"""

from __future__ import annotations

import cv2
import customtkinter as ctk
from PIL import Image

from snapslide import config
from snapslide.engine import SnapSlideEngine


class SnapSlideApp(ctk.CTk):
    """Main desktop window for SnapSlide."""

    PREVIEW_WIDTH = 560
    PREVIEW_HEIGHT = 420

    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("SnapSlide — Finger-Snap Presentation Controller")
        self.geometry("1040x700")
        self.minsize(920, 640)

        self.engine = SnapSlideEngine()
        self._ctk_image: ctk.CTkImage | None = None
        self._closing = False

        self._build_layout()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Start camera + mic automatically so the app is immediately ready to use.
        self._on_start()
        self.after(33, self._poll_engine)

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(1, weight=1)

        # Top header bar
        header = ctk.CTkFrame(self, corner_radius=12)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=14, pady=(14, 8))
        header.grid_columnconfigure(1, weight=1)

        title_lbl = ctk.CTkLabel(
            header,
            text="SnapSlide",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        title_lbl.grid(row=0, column=0, padx=16, pady=12, sticky="w")

        self.mode_badge = ctk.CTkLabel(
            header,
            text="Audio + Vision",
            fg_color="#1f538d",
            corner_radius=8,
            padx=12,
            pady=4,
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.mode_badge.grid(row=0, column=1, padx=8, pady=12, sticky="w")

        self.estop_btn = ctk.CTkButton(
            header,
            text=f"EMERGENCY STOP  ({config.EMERGENCY_STOP_LABEL})",
            fg_color="#b91c1c",
            hover_color="#991b1b",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=36,
            command=self._on_emergency_stop,
        )
        self.estop_btn.grid(row=0, column=2, padx=14, pady=10, sticky="e")

        # Left column: live preview + status pills + last action
        left = ctk.CTkFrame(self, corner_radius=12)
        left.grid(row=1, column=0, sticky="nsew", padx=(14, 8), pady=(0, 14))
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)

        self.preview_label = ctk.CTkLabel(
            left,
            text="Camera stopped.\nClick 'Start Camera' to begin.",
            width=self.PREVIEW_WIDTH,
            height=self.PREVIEW_HEIGHT,
            fg_color="#111827",
            corner_radius=10,
            font=ctk.CTkFont(size=15),
        )
        self.preview_label.grid(row=0, column=0, padx=12, pady=(12, 8), sticky="nsew")

        # Live mic level bar
        mic_row = ctk.CTkFrame(left, fg_color="transparent")
        mic_row.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 6))
        mic_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(mic_row, text="Mic Level:", width=78, anchor="w").grid(row=0, column=0)
        self.mic_bar = ctk.CTkProgressBar(mic_row, height=12)
        self.mic_bar.set(0.0)
        self.mic_bar.grid(row=0, column=1, sticky="ew", padx=(6, 10))
        self.mic_val_lbl = ctk.CTkLabel(mic_row, text="0.000", width=54, anchor="e")
        self.mic_val_lbl.grid(row=0, column=2)

        # Status row
        status_row = ctk.CTkFrame(left, fg_color="transparent")
        status_row.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 6))
        for col in range(4):
            status_row.grid_columnconfigure(col, weight=1)

        self.hand_pill = self._make_pill(status_row, "Hand: --", 0)
        self.mic_pill = self._make_pill(status_row, "Mic: --", 1)
        self.slide_pill = self._make_pill(status_row, "Slide: --", 2)
        self.fps_pill = self._make_pill(status_row, "FPS: --", 3)

        # Last action readout
        self.last_action_lbl = ctk.CTkLabel(
            left,
            text="Last action: Ready",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
            padx=12,
        )
        self.last_action_lbl.grid(row=3, column=0, sticky="ew", padx=12, pady=(4, 12))

        # Right column: controls + sliders + calibration + debug log
        right = ctk.CTkFrame(self, corner_radius=12)
        right.grid(row=1, column=1, sticky="nsew", padx=(8, 14), pady=(0, 14))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(5, weight=1)

        # Start / Stop buttons
        btn_row = ctk.CTkFrame(right, fg_color="transparent")
        btn_row.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 8))
        btn_row.grid_columnconfigure((0, 1), weight=1)
        self.start_btn = ctk.CTkButton(btn_row, text="Start Camera", height=38, command=self._on_start)
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.stop_btn = ctk.CTkButton(
            btn_row, text="Stop Camera", height=38, fg_color="#374151", hover_color="#4b5563", command=self._on_stop
        )
        self.stop_btn.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        # Toggles
        toggles = ctk.CTkFrame(right, corner_radius=10)
        toggles.grid(row=1, column=0, sticky="ew", padx=12, pady=6)
        toggles.grid_columnconfigure(0, weight=1)

        self.control_switch = ctk.CTkSwitch(
            toggles,
            text="Presentation Control (send arrows)",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._on_toggle_control,
        )
        self.control_switch.grid(row=0, column=0, sticky="w", padx=12, pady=(10, 6))

        self.mic_switch = ctk.CTkSwitch(
            toggles,
            text="Microphone Enabled (off = Pinch fallback)",
            font=ctk.CTkFont(size=13),
            command=self._on_toggle_mic,
        )
        self.mic_switch.select()
        self.mic_switch.grid(row=1, column=0, sticky="w", padx=12, pady=6)

        self.swipe_switch = ctk.CTkSwitch(
            toggles,
            text="Open-Palm Swipe Left (Previous slide)",
            font=ctk.CTkFont(size=13),
            command=self._on_toggle_swipe,
        )
        if self.engine.settings.swipe_enabled:
            self.swipe_switch.select()
        self.swipe_switch.grid(row=2, column=0, sticky="w", padx=12, pady=(6, 10))

        # Sliders
        sliders = ctk.CTkFrame(right, corner_radius=10)
        sliders.grid(row=2, column=0, sticky="ew", padx=12, pady=6)
        sliders.grid_columnconfigure(0, weight=1)

        init_sens = self.engine.settings.sensitivity_percent()
        self.sens_lbl = ctk.CTkLabel(
            sliders,
            text=f"Snap Sensitivity: {init_sens}%  (min hp={self.engine.settings.audio_min_hp_peak:.3f})",
            anchor="w",
        )
        self.sens_lbl.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 0))
        self.sens_slider = ctk.CTkSlider(
            sliders, from_=0, to=100, number_of_steps=100, command=self._on_sensitivity
        )
        self.sens_slider.set(init_sens)
        self.sens_slider.grid(row=1, column=0, sticky="ew", padx=12, pady=(4, 8))

        init_cd = self.engine.settings.cooldown_ms
        self.cd_lbl = ctk.CTkLabel(sliders, text=f"Gesture Cooldown: {init_cd} ms", anchor="w")
        self.cd_lbl.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 0))
        self.cd_slider = ctk.CTkSlider(
            sliders,
            from_=config.MIN_COOLDOWN_MS,
            to=config.MAX_COOLDOWN_MS,
            number_of_steps=34,
            command=self._on_cooldown,
        )
        self.cd_slider.set(init_cd)
        self.cd_slider.grid(row=3, column=0, sticky="ew", padx=12, pady=(4, 10))

        # Calibration button
        self.cal_btn = ctk.CTkButton(
            right,
            text=f"Calibrate ({config.CALIBRATION_TARGET_SNAPS} Snaps)",
            fg_color="#0f766e",
            hover_color="#115e59",
            height=36,
            command=self._on_calibrate,
        )
        self.cal_btn.grid(row=3, column=0, sticky="ew", padx=12, pady=(6, 6))

        # Debug header + clear button
        dbg_hdr = ctk.CTkFrame(right, fg_color="transparent")
        dbg_hdr.grid(row=4, column=0, sticky="ew", padx=12, pady=(4, 2))
        dbg_hdr.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(dbg_hdr, text="Debug Log (accept / reject reasons)", font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=0, column=0, sticky="w"
        )
        ctk.CTkButton(
            dbg_hdr, text="Clear", width=56, height=24, fg_color="#374151", command=self._on_clear_log
        ).grid(row=0, column=1, sticky="e")

        self.debug_box = ctk.CTkTextbox(
            right,
            font=ctk.CTkFont(family="Consolas", size=11),
            wrap="word",
        )
        self.debug_box.grid(row=5, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self.debug_box.configure(state="disabled")

    def _make_pill(self, parent: ctk.CTkFrame, text: str, col: int) -> ctk.CTkLabel:
        lbl = ctk.CTkLabel(
            parent,
            text=text,
            fg_color="#1f2937",
            corner_radius=8,
            pady=4,
            font=ctk.CTkFont(size=12),
        )
        lbl.grid(row=0, column=col, sticky="ew", padx=3)
        return lbl

    # ------------------------------------------------------------------
    # UI Event Handlers
    # ------------------------------------------------------------------

    def _on_start(self) -> None:
        self.engine.start()

    def _on_stop(self) -> None:
        self.engine.stop()

    def _on_toggle_control(self) -> None:
        self.engine.set_control_enabled(bool(self.control_switch.get()))

    def _on_toggle_mic(self) -> None:
        self.engine.set_mic_enabled(bool(self.mic_switch.get()))

    def _on_toggle_swipe(self) -> None:
        self.engine.set_swipe_enabled(bool(self.swipe_switch.get()))
        self.engine.save_settings()

    def _on_sensitivity(self, value: float) -> None:
        self.engine.set_sensitivity_percent(value)
        self.sens_lbl.configure(
            text=f"Snap Sensitivity: {int(round(value))}%  (min hp={self.engine.settings.audio_min_hp_peak:.3f})"
        )
        self.engine.save_settings()

    def _on_cooldown(self, value: float) -> None:
        ms = int(round(value / 50.0) * 50)
        self.engine.set_cooldown_ms(ms)
        self.cd_lbl.configure(text=f"Gesture Cooldown: {ms} ms")
        self.engine.save_settings()

    def _on_emergency_stop(self) -> None:
        self.engine.emergency_stop()
        self.control_switch.deselect()

    def _on_calibrate(self) -> None:
        if self.engine.snapshot().calibrating:
            self.engine.cancel_calibration()
        else:
            self.engine.start_calibration()

    def _on_clear_log(self) -> None:
        self.debug_box.configure(state="normal")
        self.debug_box.delete("1.0", "end")
        self.debug_box.configure(state="disabled")

    def _on_close(self) -> None:
        self._closing = True
        self.engine.save_settings()
        self.engine.stop()
        self.destroy()

    # ------------------------------------------------------------------
    # Main-Thread Polling Loop (~30 Hz)
    # ------------------------------------------------------------------

    def _poll_engine(self) -> None:
        if self._closing:
            return

        snap = self.engine.snapshot()

        # Sync control toggle if Emergency Stop hotkey fired from background.
        if snap.emergency_stopped and self.control_switch.get():
            self.control_switch.deselect()

        # Update mode badge
        if snap.emergency_stopped:
            self.mode_badge.configure(text="EMERGENCY STOP", fg_color="#b91c1c")
        elif snap.fallback_mode:
            self.mode_badge.configure(text="No-Mic Fallback: Pinch & Release Down", fg_color="#b45309")
        else:
            self.mode_badge.configure(text="Audio + Vision Snap", fg_color="#1f538d")

        # Update live camera preview
        if snap.preview_bgr is not None:
            rgb = cv2.cvtColor(snap.preview_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            self._ctk_image = ctk.CTkImage(
                light_image=pil,
                dark_image=pil,
                size=(self.PREVIEW_WIDTH, self.PREVIEW_HEIGHT),
            )
            self.preview_label.configure(image=self._ctk_image, text="")
        elif snap.error_message:
            self.preview_label.configure(image=None, text=snap.error_message)
        elif not snap.camera_running:
            self.preview_label.configure(image=None, text="Camera stopped.\nClick 'Start Camera' to begin.")

        # Mic meter
        self.mic_bar.set(min(1.0, snap.mic_hp_peak / 0.15))
        self.mic_val_lbl.configure(text=f"{snap.mic_hp_peak:.3f}")

        # Status pills
        if snap.hand_visible:
            p = f"{snap.pinch_ratio:.2f}" if snap.pinch_ratio is not None else "--"
            hand_tag = "Open" if snap.is_open_palm else f"Pinch {p}"
            self.hand_pill.configure(text=f"Hand: {hand_tag}", fg_color="#166534")
        else:
            self.hand_pill.configure(text="Hand: None", fg_color="#374151")

        if snap.mic_active:
            self.mic_pill.configure(text="Mic: Active", fg_color="#166534")
        else:
            self.mic_pill.configure(text="Mic: Fallback", fg_color="#92400e")

        if snap.slideshow_focused:
            self.slide_pill.configure(text="Slide: FOCUSED", fg_color="#166534")
        else:
            self.slide_pill.configure(text="Slide: Not focused", fg_color="#374151")

        self.fps_pill.configure(text=f"FPS: {snap.fps:4.1f}")

        # Calibration button label & slider sync
        if snap.calibrating:
            self.cal_btn.configure(
                text=f"Cancel Calibration ({snap.calibration_count}/{snap.calibration_target})",
                fg_color="#b45309",
            )
        else:
            self.cal_btn.configure(
                text=f"Calibrate ({snap.calibration_target} Snaps)",
                fg_color="#0f766e",
            )
            sens = self.engine.settings.sensitivity_percent()
            self.sens_slider.set(sens)
            self.sens_lbl.configure(
                text=f"Snap Sensitivity: {sens}%  (min hp={self.engine.settings.audio_min_hp_peak:.3f})"
            )

        lat = f" ({snap.last_latency_ms} ms)" if snap.last_latency_ms is not None else ""
        self.last_action_lbl.configure(text=f"Last action: {snap.last_action}{lat}")

        # Append debug lines
        new_lines = self.engine.drain_debug_lines()
        if new_lines:
            self.debug_box.configure(state="normal")
            self.debug_box.insert("end", "\n".join(new_lines) + "\n")
            self.debug_box.see("end")
            self.debug_box.configure(state="disabled")

        self.after(33, self._poll_engine)


def run_app() -> int:
    app = SnapSlideApp()
    app.mainloop()
    return 0
