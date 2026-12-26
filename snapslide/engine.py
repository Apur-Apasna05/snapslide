"""Background worker engine combining camera, MediaPipe, mic, gestures, and keys.

All hardware I/O runs off the UI thread. The UI reads immutable ``EngineSnapshot``
objects and drains plain-text debug log lines on the main thread via ``after()``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time

import numpy as np

from snapslide import config
from snapslide.audio_detection import AudioCandidate, AudioSnapDetector, AudioSnapStream
from snapslide.camera import CameraError, CameraStream
from snapslide.gesture_detection import (
    CooldownGate,
    HandSample,
    PinchReleaseDetector,
    SwipeLeftDetector,
    compute_calibrated_thresholds,
    evaluate_snap_vision,
    hand_result_to_sample,
)
from snapslide.hand_detection import HandLandmarkerDetector, draw_hand_landmarks
from snapslide.presentation_control import (
    EmergencyStopListener,
    get_active_window_info,
    is_slideshow_window,
    send_slide_key,
)


@dataclass(frozen=True, slots=True)
class EngineSnapshot:
    camera_running: bool
    mic_enabled: bool
    mic_active: bool
    fallback_mode: bool
    control_enabled: bool
    emergency_stopped: bool
    hand_visible: bool
    is_open_palm: bool
    pinch_ratio: float | None
    slideshow_focused: bool
    slideshow_title: str
    mic_hp_peak: float
    mic_noise: float
    mic_device: str
    fps: float
    last_action: str
    last_latency_ms: int | None
    calibrating: bool
    calibration_count: int
    calibration_target: int
    preview_bgr: np.ndarray | None
    error_message: str | None


class SnapSlideEngine:
    """Thread-safe controller managing camera, audio, detection, and slide keys."""

    def __init__(self, settings: config.RuntimeSettings | None = None) -> None:
        self.settings: config.RuntimeSettings = settings if settings is not None else config.RuntimeSettings.load()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._camera: CameraStream | None = None
        self._detector: HandLandmarkerDetector | None = None
        self._audio_detector = AudioSnapDetector(
            sample_rate=config.AUDIO_SAMPLE_RATE,
            cfg=self.settings.to_audio_config(),
        )
        self._audio_stream = AudioSnapStream(self._audio_detector)
        self._hotkey = EmergencyStopListener(on_trigger=self.emergency_stop)
        self._cooldown = CooldownGate(self.settings.cooldown_ms)
        self._swipe = SwipeLeftDetector(mirror=self.settings.mirror_preview)
        self._fallback = PinchReleaseDetector()

        self._mic_enabled: bool = True
        self._control_enabled: bool = False
        self._emergency_stopped: bool = False
        self._last_action: str = "Ready"
        self._last_latency_ms: int | None = None
        self._error_message: str | None = None
        self._debug_lines: deque[str] = deque(maxlen=250)

        # Calibration state
        self._calibrating: bool = False
        self._cal_hp_peaks: list[float] = []
        self._cal_hf_ratios: list[float] = []
        self._cal_touch_mins: list[float] = []
        self._cal_release_maxs: list[float] = []

        self._latest_snapshot = EngineSnapshot(
            camera_running=False,
            mic_enabled=self._mic_enabled,
            mic_active=False,
            fallback_mode=False,
            control_enabled=self._control_enabled,
            emergency_stopped=False,
            hand_visible=False,
            is_open_palm=False,
            pinch_ratio=None,
            slideshow_focused=False,
            slideshow_title="",
            mic_hp_peak=0.0,
            mic_noise=config.NOISE_INIT_VALUE,
            mic_device="Not started",
            fps=0.0,
            last_action="Ready",
            last_latency_ms=None,
            calibrating=False,
            calibration_count=0,
            calibration_target=config.CALIBRATION_TARGET_SNAPS,
            preview_bgr=None,
            error_message=None,
        )

    # ------------------------------------------------------------------
    # Public Controls (safe to call from the UI main thread)
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        t = self._worker_thread
        return t is not None and t.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        with self._lock:
            self._error_message = None
            self._emergency_stopped = False
            self._last_action = "Starting camera & mic..."
        self._hotkey.start()
        self._worker_thread = threading.Thread(
            target=self._run_loop,
            name="SnapSlideEngineThread",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        t = self._worker_thread
        self._worker_thread = None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=3.0)
        self._hotkey.stop()
        with self._lock:
            self._calibrating = False
            snap = self._latest_snapshot
            self._latest_snapshot = EngineSnapshot(
                camera_running=False,
                mic_enabled=self._mic_enabled,
                mic_active=False,
                fallback_mode=not self._mic_enabled,
                control_enabled=self._control_enabled,
                emergency_stopped=self._emergency_stopped,
                hand_visible=False,
                is_open_palm=False,
                pinch_ratio=None,
                slideshow_focused=snap.slideshow_focused,
                slideshow_title=snap.slideshow_title,
                mic_hp_peak=0.0,
                mic_noise=snap.mic_noise,
                mic_device="Stopped",
                fps=0.0,
                last_action="Stopped",
                last_latency_ms=snap.last_latency_ms,
                calibrating=False,
                calibration_count=0,
                calibration_target=config.CALIBRATION_TARGET_SNAPS,
                preview_bgr=None,
                error_message=self._error_message,
            )

    def set_mic_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._mic_enabled = bool(enabled)
        if not enabled:
            self._audio_stream.stop()
            self._log("MIC", "Microphone turned OFF -> No-Mic Fallback active (pinch, hold, release down)")
        elif self.is_running:
            ok = self._audio_stream.start()
            if ok:
                self._log("MIC", f"Microphone ON: {self._audio_stream.device_name}")
            else:
                self._log("MIC", f"Mic unavailable ({self._audio_stream.last_error}) -> No-Mic Fallback active")

    def set_control_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._control_enabled = bool(enabled)
            if enabled:
                self._emergency_stopped = False
            self._last_action = "Control ON" if enabled else "Control OFF"
        self._log("CONTROL", f"Presentation control {'ON' if enabled else 'OFF'}")

    def emergency_stop(self) -> None:
        with self._lock:
            self._control_enabled = False
            self._emergency_stopped = True
            self._calibrating = False
            self._last_action = "EMERGENCY STOP"
        self._log("SAFETY", f"EMERGENCY STOP triggered ({config.EMERGENCY_STOP_LABEL}) — keys disabled")

    def set_sensitivity_percent(self, percent: float) -> None:
        with self._lock:
            self.settings.set_sensitivity_percent(percent)
            audio_cfg = self.settings.to_audio_config()
        self._audio_detector.update_config(audio_cfg)

    def set_cooldown_ms(self, cooldown_ms: int) -> None:
        clamped = max(config.MIN_COOLDOWN_MS, min(config.MAX_COOLDOWN_MS, int(cooldown_ms)))
        with self._lock:
            self.settings.cooldown_ms = clamped
            self._cooldown.cooldown_ms = clamped

    def set_swipe_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.settings.swipe_enabled = bool(enabled)
        self._swipe.reset()

    def save_settings(self) -> None:
        with self._lock:
            self.settings.save()

    def start_calibration(self) -> None:
        with self._lock:
            self._calibrating = True
            self._cal_hp_peaks.clear()
            self._cal_hf_ratios.clear()
            self._cal_touch_mins.clear()
            self._cal_release_maxs.clear()
            self._last_action = f"Calibrating 0/{config.CALIBRATION_TARGET_SNAPS}"
        self._log(
            "CAL",
            f"Calibration started — hold your hand in view and snap {config.CALIBRATION_TARGET_SNAPS} times.",
        )

    def cancel_calibration(self) -> None:
        with self._lock:
            self._calibrating = False
            self._last_action = "Calibration cancelled"
        self._log("CAL", "Calibration cancelled.")

    def snapshot(self) -> EngineSnapshot:
        with self._lock:
            return self._latest_snapshot

    def drain_debug_lines(self) -> list[str]:
        with self._lock:
            lines = list(self._debug_lines)
            self._debug_lines.clear()
            return lines

    # ------------------------------------------------------------------
    # Internal Worker Loop
    # ------------------------------------------------------------------

    def _log(self, tag: str, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] [{tag}] {message}"
        with self._lock:
            self._debug_lines.append(line)

    def _dispatch_action(self, direction: str, gesture_name: str, now_s: float, latency_ms: int | None) -> None:
        with self._lock:
            enabled = self._control_enabled
            emergency = self._emergency_stopped

        if not self._cooldown.allow(now_s):
            rem = self._cooldown.remaining_ms(now_s)
            self._log("COOLDOWN", f"Blocked {gesture_name} ({rem} ms remaining)")
            return

        if emergency or not enabled:
            self._cooldown.mark(now_s)
            label = f"{gesture_name} (control OFF)"
            with self._lock:
                self._last_action = label
                self._last_latency_ms = latency_ms
            self._log("GESTURE", f"ACCEPTED {gesture_name} — key NOT sent (Control is OFF)")
            return

        sent, action, _ = send_slide_key(direction)
        self._cooldown.mark(now_s)
        with self._lock:
            self._last_action = action
            self._last_latency_ms = latency_ms
        if sent:
            lat = f" ({latency_ms} ms)" if latency_ms is not None else ""
            self._log("KEY", f"SENT {direction.upper()}{lat} | {action}")
        else:
            self._log("WINDOW", action)

    def _record_calibration_sample(self, cand: AudioCandidate, vis_touch: float, vis_rel: float) -> None:
        with self._lock:
            if not self._calibrating:
                return
            self._cal_hp_peaks.append(cand.hp_peak)
            self._cal_hf_ratios.append(cand.hf_ratio)
            self._cal_touch_mins.append(vis_touch)
            self._cal_release_maxs.append(vis_rel)
            count = len(self._cal_hp_peaks)
            target = config.CALIBRATION_TARGET_SNAPS
            self._last_action = f"Calibrating {count}/{target}"
            if count < target:
                self._log(
                    "CAL",
                    f"Snap {count}/{target}: hp={cand.hp_peak:.3f} hf={cand.hf_ratio:.2f} "
                    f"touch={vis_touch:.2f} rel={vis_rel:.2f}",
                )
                return

            # Calibration complete!
            self.settings = compute_calibrated_thresholds(
                self._cal_hp_peaks,
                self._cal_hf_ratios,
                self._cal_touch_mins,
                self._cal_release_maxs,
                self.settings,
            )
            self.settings.save()
            audio_cfg = self.settings.to_audio_config()
            self._calibrating = False
            self._last_action = "Calibration saved!"

        self._audio_detector.update_config(audio_cfg)
        self._log(
            "CAL",
            f"Saved: min_hp={self.settings.audio_min_hp_peak:.3f}, "
            f"min_hf={self.settings.audio_min_hf_ratio:.2f}, "
            f"touch={self.settings.touch_ratio:.2f}, rel={self.settings.release_ratio:.2f}",
        )

    def _run_loop(self) -> None:
        model_path = config.resolve_model_path()
        try:
            self._detector = HandLandmarkerDetector(model_path=model_path)
            self._camera = CameraStream(
                camera_index=self.settings.camera_index,
                mirror=self.settings.mirror_preview,
            )
            self._camera.start()
            if self._camera.wait_for_frame(config.CAMERA_START_TIMEOUT_SEC) is None:
                raise CameraError(self._camera.last_error or "Timed out waiting for camera frame.")
            self._log("CAMERA", f"Opened camera #{self._camera.camera_index} ({self._camera.actual_resolution})")
        except Exception as exc:
            with self._lock:
                self._error_message = str(exc)
                self._last_action = "Camera error"
            self._log("ERROR", str(exc))
            self._cleanup()
            return

        with self._lock:
            want_mic = self._mic_enabled
        if want_mic:
            if self._audio_stream.start():
                self._log("MIC", f"Listening on {self._audio_stream.device_name}")
            else:
                self._log("MIC", f"Mic unavailable ({self._audio_stream.last_error}) -> No-Mic Fallback active")
        else:
            self._log("MIC", "Mic OFF -> No-Mic Fallback active")

        history: deque[HandSample] = deque()
        pending_audio: deque[AudioCandidate] = deque()
        last_frame_idx = -1
        last_ts_s: float | None = None
        smoothed_fps = 0.0

        try:
            while not self._stop_event.is_set():
                if self._camera.last_error is not None:
                    raise CameraError(self._camera.last_error)

                pkt = self._camera.read_latest()
                if pkt is None or pkt.frame_index == last_frame_idx:
                    time.sleep(0.005)
                    continue
                last_frame_idx = pkt.frame_index

                now = pkt.timestamp_s
                if last_ts_s is not None and now > last_ts_s:
                    inst_fps = 1.0 / (now - last_ts_s)
                    a = config.FPS_SMOOTHING_ALPHA
                    smoothed_fps = inst_fps if smoothed_fps == 0.0 else (a * inst_fps + (1 - a) * smoothed_fps)
                last_ts_s = now

                detection = self._detector.detect(pkt.image, now)
                sample: HandSample | None = None
                if detection.hands:
                    sample = hand_result_to_sample(detection.hands[0], now)
                    if sample is not None:
                        history.append(sample)

                cutoff = now - config.HAND_HISTORY_SEC
                while history and history[0].timestamp_s < cutoff:
                    history.popleft()

                with self._lock:
                    mic_enabled = self._mic_enabled
                    calibrating = self._calibrating
                    swipe_enabled = self.settings.swipe_enabled
                    touch_ratio = self.settings.touch_ratio
                    release_ratio = self.settings.release_ratio
                    min_delta = self.settings.min_separation_delta

                mic_active = mic_enabled and self._audio_stream.is_running
                fallback_mode = not mic_active

                # 1. Audio + Vision snap fusion (when mic is active)
                if mic_active:
                    self._fallback.reset()
                    for ev in self._audio_detector.pop_events():
                        if ev.accepted:
                            pending_audio.append(ev)
                        elif calibrating and ev.hp_peak >= 0.015 and ev.rise_ms <= 15.0:
                            # During calibration, accept softer snaps to learn user's real range.
                            pending_audio.append(ev)
                        else:
                            self._log("AUDIO REJECT", f"{ev.reason} | {ev.format_metrics()}")

                    waiting: deque[AudioCandidate] = deque()
                    while pending_audio:
                        ev = pending_audio.popleft()
                        age_s = now - ev.timestamp_s
                        vis = evaluate_snap_vision(
                            history,
                            ev.timestamp_s,
                            touch_ratio=0.58 if calibrating else touch_ratio,
                            release_ratio=0.55 if calibrating else release_ratio,
                            min_separation_delta=0.15 if calibrating else min_delta,
                        )
                        if vis.accepted:
                            latency_ms = int(age_s * 1000.0)
                            if calibrating and vis.min_touch is not None and vis.max_release is not None:
                                self._record_calibration_sample(ev, vis.min_touch, vis.max_release)
                            else:
                                self._log("SNAP PASS", f"{vis.format_metrics()} | {ev.format_metrics()}")
                                self._dispatch_action("right", "Snap -> Next", now, latency_ms)
                        elif age_s >= config.RELEASE_WINDOW_SEC:
                            self._log("VISION REJECT", f"{vis.reason} | {vis.format_metrics()} | {ev.format_metrics()}")
                        else:
                            waiting.append(ev)
                    pending_audio = waiting
                else:
                    # 2. No-Mic Fallback: pinch -> hold briefly -> release downward
                    pending_audio.clear()
                    self._audio_detector.pop_events()
                    triggered, detail = self._fallback.update(sample)
                    if triggered:
                        self._log("FALLBACK PASS", detail)
                        self._dispatch_action("right", "Pinch Release -> Next", now, None)
                    elif detail:
                        self._log("FALLBACK REJECT", detail)

                # 3. Previous Slide: open-palm swipe left
                if swipe_enabled and not calibrating:
                    swiped, swipe_detail = self._swipe.update(sample)
                    if swiped:
                        self._log("SWIPE PASS", swipe_detail)
                        self._dispatch_action("left", "Swipe Left -> Prev", now, None)

                # Active window check for status indicator
                win = get_active_window_info()
                focused_slide = is_slideshow_window(win.title, win.win_class, win.is_fullscreen)

                hp_peak, _, noise_floor, _ = self._audio_detector.snapshot_meter()
                annotated = draw_hand_landmarks(pkt.image, detection.hands)

                with self._lock:
                    self._latest_snapshot = EngineSnapshot(
                        camera_running=True,
                        mic_enabled=self._mic_enabled,
                        mic_active=mic_active,
                        fallback_mode=fallback_mode,
                        control_enabled=self._control_enabled,
                        emergency_stopped=self._emergency_stopped,
                        hand_visible=sample is not None,
                        is_open_palm=sample.is_open_palm if sample is not None else False,
                        pinch_ratio=sample.pinch_ratio if sample is not None else None,
                        slideshow_focused=focused_slide,
                        slideshow_title=win.title,
                        mic_hp_peak=hp_peak if mic_active else 0.0,
                        mic_noise=noise_floor,
                        mic_device=self._audio_stream.device_name if mic_active else "Fallback (no mic)",
                        fps=smoothed_fps,
                        last_action=self._last_action,
                        last_latency_ms=self._last_latency_ms,
                        calibrating=self._calibrating,
                        calibration_count=len(self._cal_hp_peaks),
                        calibration_target=config.CALIBRATION_TARGET_SNAPS,
                        preview_bgr=annotated,
                        error_message=None,
                    )
        except Exception as exc:
            with self._lock:
                self._error_message = str(exc)
                self._last_action = "Error"
            self._log("ERROR", str(exc))
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        self._audio_stream.stop()
        if self._camera is not None:
            self._camera.stop()
            self._camera = None
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        self._log("INFO", "Camera and microphone released cleanly.")
