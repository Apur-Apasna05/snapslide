"""Phase 1 entry point: live webcam preview with MediaPipe HandLandmarker.

Run from the project root:
    python -m snapslide.main
Press Q or Esc (or close the window) to quit cleanly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from snapslide import config
from snapslide.camera import CameraError, CameraStream
from snapslide.hand_detection import (
    HandDetectionFrame,
    HandLandmarkerDetector,
    draw_hand_landmarks,
    middle_tip_to_wrist_distance,
    thumb_middle_tip_distance,
)


def _draw_hud(
    frame_bgr: np.ndarray,
    detection: HandDetectionFrame,
    fps: float,
    session_start_s: float,
    mirror: bool,
) -> np.ndarray:
    """Overlay a readable status box showing live hand metrics."""
    lines = [
        f"FPS: {fps:5.1f}  |  Inference: {detection.inference_ms:5.1f} ms  |  Clock: {detection.timestamp_s - session_start_s:6.1f}s",
        f"Hands: {len(detection.hands)}  |  Mirror: {'ON' if mirror else 'OFF'}",
    ]

    if detection.hands:
        hand = detection.hands[0]
        tm_dist = thumb_middle_tip_distance(hand)
        mw_dist = middle_tip_to_wrist_distance(hand)
        tm_text = f"{tm_dist:.2f}" if tm_dist is not None else "n/a"
        mw_text = f"{mw_dist:.2f}" if mw_dist is not None else "n/a"
        lines.append(
            f"Label: {hand.handedness} ({hand.handedness_score:.2f})  |  Palm size: {hand.hand_size:.3f}"
        )
        lines.append(
            f"Thumb-Mid / palm: {tm_text}  |  Mid-Wrist / palm: {mw_text}"
        )
    else:
        lines.append("Show a hand to the camera (T=thumb tip, M=middle tip, W=wrist)")

    lines.append("Press Q or Esc to quit")

    # Semi-transparent dark backdrop so text stays legible in any lighting.
    pad_x, pad_y = 12, 12
    line_h = 22
    box_w = min(frame_bgr.shape[1] - 20, 560)
    box_h = pad_y * 2 + line_h * len(lines) - 4

    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame_bgr, 0.35, 0, frame_bgr)

    y = 10 + pad_y + 13
    for i, text in enumerate(lines):
        color = (180, 240, 255) if i == 0 else (240, 240, 240)
        if i == len(lines) - 1:
            color = (180, 180, 180)
        cv2.putText(
            frame_bgr,
            text,
            (10 + pad_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        y += line_h

    return frame_bgr


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SnapSlide Phase 1: webcam preview with MediaPipe HandLandmarker"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=config.CAMERA_INDEX,
        help=f"Webcam device index (default: {config.CAMERA_INDEX})",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=config.CAMERA_WIDTH,
        help=f"Requested capture width (default: {config.CAMERA_WIDTH})",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=config.CAMERA_HEIGHT,
        help=f"Requested capture height (default: {config.CAMERA_HEIGHT})",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal mirroring of the webcam preview",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=config.HAND_LANDMARKER_MODEL_PATH,
        help="Path to hand_landmarker.task",
    )
    return parser.parse_args(argv)


def run_phase1_preview(args: argparse.Namespace) -> int:
    mirror = not args.no_mirror
    session_start_s = time.monotonic()

    try:
        detector = HandLandmarkerDetector(model_path=args.model)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    camera = CameraStream(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        mirror=mirror,
    )

    last_frame_index = -1
    last_loop_s: float | None = None
    smoothed_fps = 0.0

    try:
        camera.start()
        print(
            f"Camera {args.camera} opened (actual resolution: {camera.actual_resolution}). "
            "Waiting for first frame..."
        )
        if camera.wait_for_frame(config.CAMERA_START_TIMEOUT_SEC) is None:
            err = camera.last_error or "Timed out waiting for first webcam frame."
            raise CameraError(err)

        cv2.namedWindow(config.PREVIEW_WINDOW_NAME, cv2.WINDOW_NORMAL)
        print("Preview running. Press Q or Esc in the video window to quit.")

        while True:
            if camera.last_error is not None:
                raise CameraError(camera.last_error)

            frame_pkt = camera.read_latest()
            if frame_pkt is None or frame_pkt.frame_index == last_frame_index:
                # Brief wait avoids burning 100% CPU while polling for a new frame.
                key = cv2.waitKey(5) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                continue

            last_frame_index = frame_pkt.frame_index

            # Track actual processed FPS using the same monotonic clock.
            if last_loop_s is not None:
                dt = frame_pkt.timestamp_s - last_loop_s
                if dt > 0:
                    inst_fps = 1.0 / dt
                    alpha = config.FPS_SMOOTHING_ALPHA
                    smoothed_fps = (
                        inst_fps
                        if smoothed_fps == 0.0
                        else (alpha * inst_fps + (1.0 - alpha) * smoothed_fps)
                    )
            last_loop_s = frame_pkt.timestamp_s

            detection = detector.detect(frame_pkt.image, frame_pkt.timestamp_s)
            annotated = draw_hand_landmarks(frame_pkt.image, detection.hands)
            annotated = _draw_hud(annotated, detection, smoothed_fps, session_start_s, mirror)

            cv2.imshow(config.PREVIEW_WINDOW_NAME, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

            # Allow closing via the window's X button.
            if cv2.getWindowProperty(config.PREVIEW_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except CameraError as exc:
        print(f"Camera error: {exc}", file=sys.stderr)
        return 1
    finally:
        camera.stop()
        detector.close()
        cv2.destroyAllWindows()
        print("Camera and HandLandmarker released cleanly.")

    return 0


def main(argv: list[str] | None = None) -> int:
    return run_phase1_preview(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
