"""Entry point for SnapSlide.

Default (desktop UI):
    snapslide
    python -m snapslide.main

Lightweight CLI preview (OpenCV window, no GUI):
    snapslide --cli
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2

from snapslide import config
from snapslide.camera import CameraError, CameraStream
from snapslide.hand_detection import HandLandmarkerDetector, draw_hand_landmarks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SnapSlide: finger-snap presentation controller")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run lightweight OpenCV preview only (no CustomTkinter desktop UI)",
    )
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="Camera index")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored preview")
    parser.add_argument("--model", type=Path, default=None, help="Path to hand_landmarker.task")
    return parser.parse_args(argv)


def _run_cli_preview(args: argparse.Namespace) -> int:
    model_path = config.resolve_model_path(args.model)
    detector = HandLandmarkerDetector(model_path=model_path)
    camera = CameraStream(camera_index=args.camera, mirror=not args.no_mirror)
    last_idx = -1
    try:
        camera.start()
        if camera.wait_for_frame(config.CAMERA_START_TIMEOUT_SEC) is None:
            raise CameraError(camera.last_error or "Timed out waiting for camera frame.")
        cv2.namedWindow(config.PREVIEW_WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            pkt = camera.read_latest()
            if pkt is None or pkt.frame_index == last_idx:
                key = cv2.waitKey(5) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                continue
            last_idx = pkt.frame_index
            det = detector.detect(pkt.image, pkt.timestamp_s)
            frame = draw_hand_landmarks(pkt.image, det.hands)
            cv2.imshow(config.PREVIEW_WINDOW_NAME, frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(config.PREVIEW_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        detector.close()
        cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cli:
        return _run_cli_preview(args)
    from snapslide.ui import run_app
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
