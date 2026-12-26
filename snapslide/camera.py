"""Threaded webcam capture using OpenCV and a shared monotonic clock.

Frames are captured on a background daemon thread so the UI and detection
loops never block waiting on camera I/O. Every frame is stamped with
``time.monotonic()`` right after ``cap.read()`` so video and audio (Phase 2)
share one clock that never jumps forward or backward.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
import threading
import time

import cv2
import numpy as np

from snapslide import config


@dataclass(frozen=True, slots=True)
class TimestampedFrame:
    """One captured BGR image paired with its monotonic capture timestamp."""

    image: np.ndarray
    timestamp_s: float
    frame_index: int


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or fails repeatedly."""


class CameraStream:
    """Background-thread webcam reader that keeps only the latest frame.

    Keeping only the most recent frame prevents a backlog of stale frames
    from adding latency if hand detection temporarily runs slower than the
    camera frame rate.
    """

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        width: int = config.CAMERA_WIDTH,
        height: int = config.CAMERA_HEIGHT,
        target_fps: int = config.CAMERA_TARGET_FPS,
        mirror: bool = config.MIRROR_PREVIEW,
        retry_delay_s: float = config.CAMERA_RETRY_DELAY_SEC,
        max_consecutive_failures: int = config.CAMERA_MAX_CONSECUTIVE_FAILURES,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.mirror = mirror
        self.retry_delay_s = retry_delay_s
        self.max_consecutive_failures = max_consecutive_failures

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._frame_ready = threading.Event()

        self._latest_frame: TimestampedFrame | None = None
        self._frame_index: int = 0
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        """True while the background capture thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_error(self) -> str | None:
        """Most recent capture error message, or None if healthy."""
        with self._lock:
            return self._last_error

    @property
    def actual_resolution(self) -> tuple[int, int] | None:
        """Actual (width, height) reported by the opened camera, if active."""
        cap = self._cap
        if cap is None or not cap.isOpened():
            return None
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def _open_capture(self) -> cv2.VideoCapture:
        """Try CAP_DSHOW and CAP_MSMF across indexes 0-2 and verify a real frame read."""
        if sys.platform == "win32":
            backends = [
                ("CAP_DSHOW", cv2.CAP_DSHOW),
                ("CAP_MSMF", cv2.CAP_MSMF),
            ]
        else:
            backends = [("CAP_ANY", cv2.CAP_ANY)]

        indexes = [self.camera_index] + [
            i for i in config.CAMERA_FALLBACK_INDEXES if i != self.camera_index
        ]
        attempts: list[str] = []

        for index in indexes:
            for backend_name, backend in backends:
                cap = cv2.VideoCapture(index, backend)
                if not cap.isOpened():
                    attempts.append(f"index={index} {backend_name}: failed to open")
                    cap.release()
                    continue

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.target_fps)
                # Keep the driver buffer tiny so frames stay fresh.
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                ok, frame = cap.read()
                if ok and frame is not None:
                    self.camera_index = index
                    return cap

                attempts.append(
                    f"index={index} {backend_name}: opened, but read() returned no frame"
                )
                cap.release()

        details = "\n  - ".join(attempts)
        raise CameraError(
            "No working camera found after trying:\n"
            f"  - {details}\n"
            "Close apps using the webcam (Zoom, Teams, Camera app, browser tabs) and check "
            "Windows Settings -> Privacy & security -> Camera."
        )

    def start(self) -> None:
        """Open the webcam and launch the background capture thread."""
        if self.is_running:
            return

        self._stop_event.clear()
        self._frame_ready.clear()
        with self._lock:
            self._latest_frame = None
            self._last_error = None
            self._frame_index = 0

        self._cap = self._open_capture()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="SnapSlideCameraThread",
            daemon=True,
        )
        self._thread.start()

    def _capture_loop(self) -> None:
        """Continuously grab frames until stop() is called or failures persist."""
        consecutive_failures = 0

        try:
            while not self._stop_event.is_set():
                cap = self._cap
                if cap is None:
                    break

                ok, frame = cap.read()
                timestamp_s = time.monotonic()

                if not ok or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= self.max_consecutive_failures:
                        with self._lock:
                            self._last_error = (
                                f"Camera failed to deliver {consecutive_failures} "
                                "consecutive frames."
                            )
                        break
                    self._stop_event.wait(self.retry_delay_s)
                    continue

                consecutive_failures = 0

                if self.mirror:
                    frame = cv2.flip(frame, 1)

                with self._lock:
                    self._frame_index += 1
                    self._latest_frame = TimestampedFrame(
                        image=frame,
                        timestamp_s=timestamp_s,
                        frame_index=self._frame_index,
                    )
                self._frame_ready.set()
        except Exception as exc:  # pragma: no cover - hardware-dependent safety net
            with self._lock:
                self._last_error = f"Camera thread error: {exc}"
        finally:
            self._release_capture()

    def read_latest(self) -> TimestampedFrame | None:
        """Return the newest captured frame without blocking, or None."""
        with self._lock:
            return self._latest_frame

    def wait_for_frame(
        self,
        timeout_s: float = config.CAMERA_START_TIMEOUT_SEC,
    ) -> TimestampedFrame | None:
        """Block up to timeout_s for the first frame to arrive."""
        if not self._frame_ready.wait(timeout=timeout_s):
            return None
        return self.read_latest()

    def _release_capture(self) -> None:
        cap = self._cap
        self._cap = None
        if cap is not None:
            cap.release()

    def stop(self) -> None:
        """Signal the capture thread to stop and reliably release the webcam."""
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._release_capture()

    def __enter__(self) -> CameraStream:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
