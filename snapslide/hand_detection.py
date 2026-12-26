"""Hand landmark detection using the MediaPipe Tasks HandLandmarker API.

Design notes:
- Uses ``mediapipe.tasks.python.vision.HandLandmarker`` in ``VIDEO`` mode
  (not the deprecated ``mp.solutions`` API).
- Geometry helpers are pure functions operating on ``Landmark`` tuples so
  they can be unit-tested with pytest without a webcam or model file.
- All distances used by gestures are normalized by hand size (wrist landmark 0
  to middle-finger MCP knuckle landmark 9), which stays nearly constant even
  when fingers curl during a snap or pinch.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Sequence

import cv2
import numpy as np

from snapslide import config

# Standard 21-landmark hand skeleton edges (defined locally so we never need
# legacy mp.solutions.hands).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring finger
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky finger
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm knuckles bridge
    (5, 9), (9, 13), (13, 17),
)

KEY_LANDMARK_INDICES: frozenset[int] = frozenset({
    config.LANDMARK_WRIST,
    config.LANDMARK_THUMB_TIP,
    config.LANDMARK_MIDDLE_TIP,
})


@dataclass(frozen=True, slots=True)
class Landmark:
    """One hand landmark in normalized image coordinates (x, y in ~0..1)."""

    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True, slots=True)
class HandResult:
    """Detected hand landmarks, handedness label, and computed palm size."""

    landmarks: tuple[Landmark, ...]
    handedness: str
    handedness_score: float
    hand_size: float


@dataclass(frozen=True, slots=True)
class HandDetectionFrame:
    """Result of running HandLandmarker on one timestamped camera frame."""

    timestamp_s: float
    timestamp_ms: int
    hands: tuple[HandResult, ...]
    inference_ms: float


# ---------------------------------------------------------------------------
# Pure Geometry & Conversion Functions (testable without hardware)
# ---------------------------------------------------------------------------

def landmark_distance_2d(a: Landmark, b: Landmark) -> float:
    """Euclidean distance between two landmarks in normalized 2D (x, y) space."""
    return math.hypot(a.x - b.x, a.y - b.y)


def compute_hand_size(landmarks: Sequence[Landmark]) -> float:
    """Estimate hand scale from wrist (0) to middle-finger MCP knuckle (9).

    This rigid palm span barely changes when fingers curl or snap, making it
    a stable ruler for normalizing fingertip distances across webcam distances.
    """
    if len(landmarks) <= config.LANDMARK_MIDDLE_MCP:
        return 0.0
    wrist = landmarks[config.LANDMARK_WRIST]
    middle_mcp = landmarks[config.LANDMARK_MIDDLE_MCP]
    return landmark_distance_2d(wrist, middle_mcp)


def normalize_distance(
    raw_distance: float,
    hand_size: float,
    min_hand_size: float = config.MIN_HAND_SIZE_NORMALIZED,
) -> float | None:
    """Divide a raw 2D distance by hand_size, returning None if too small."""
    if hand_size < min_hand_size:
        return None
    return raw_distance / hand_size


def thumb_middle_tip_distance(hand: HandResult) -> float | None:
    """Normalized distance between thumb tip (4) and middle fingertip (12)."""
    if len(hand.landmarks) <= config.LANDMARK_MIDDLE_TIP:
        return None
    raw = landmark_distance_2d(
        hand.landmarks[config.LANDMARK_THUMB_TIP],
        hand.landmarks[config.LANDMARK_MIDDLE_TIP],
    )
    return normalize_distance(raw, hand.hand_size)


def middle_tip_to_wrist_distance(hand: HandResult) -> float | None:
    """Normalized distance between middle fingertip (12) and wrist (0)."""
    if len(hand.landmarks) <= config.LANDMARK_MIDDLE_TIP:
        return None
    raw = landmark_distance_2d(
        hand.landmarks[config.LANDMARK_MIDDLE_TIP],
        hand.landmarks[config.LANDMARK_WRIST],
    )
    return normalize_distance(raw, hand.hand_size)


def next_strict_timestamp_ms(
    timestamp_s: float,
    last_timestamp_ms: int | None,
) -> int:
    """Convert monotonic seconds to a strictly increasing integer ms value.

    MediaPipe HandLandmarker in ``VIDEO`` mode raises a ValueError if two
    consecutive calls receive the same or decreasing millisecond timestamp.
    """
    ts_ms = int(round(timestamp_s * 1000.0))
    if last_timestamp_ms is not None and ts_ms <= last_timestamp_ms:
        return last_timestamp_ms + 1
    return ts_ms


def extract_hand_results(raw_result: Any) -> tuple[HandResult, ...]:
    """Convert a MediaPipe HandLandmarkerResult into immutable HandResult objects."""
    raw_hands = getattr(raw_result, "hand_landmarks", None) or []
    raw_handedness = getattr(raw_result, "handedness", None) or []

    hands: list[HandResult] = []
    for idx, raw_lms in enumerate(raw_hands):
        landmarks = tuple(
            Landmark(x=float(lm.x), y=float(lm.y), z=float(lm.z))
            for lm in raw_lms
        )
        label = "Unknown"
        score = 0.0
        if idx < len(raw_handedness) and raw_handedness[idx]:
            category = raw_handedness[idx][0]
            label = str(getattr(category, "category_name", "Unknown"))
            score = float(getattr(category, "score", 0.0))

        hands.append(
            HandResult(
                landmarks=landmarks,
                handedness=label,
                handedness_score=score,
                hand_size=compute_hand_size(landmarks),
            )
        )
    return tuple(hands)


def landmark_to_pixel(
    landmark: Landmark,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int]:
    """Convert a normalized landmark coordinate into clamped (x, y) pixel ints."""
    px = int(round(landmark.x * frame_width))
    py = int(round(landmark.y * frame_height))
    px = max(0, min(frame_width - 1, px))
    py = max(0, min(frame_height - 1, py))
    return (px, py)


def draw_hand_landmarks(
    frame_bgr: np.ndarray,
    hands: Sequence[HandResult],
) -> np.ndarray:
    """Draw skeleton lines, 21 landmarks, and snap-relevant highlights onto a copy."""
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]

    for hand in hands:
        if len(hand.landmarks) < 21:
            continue

        points = [landmark_to_pixel(lm, width, height) for lm in hand.landmarks]

        # 1. Skeleton connections
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                canvas,
                points[start_idx],
                points[end_idx],
                config.COLOR_CONNECTION_BGR,
                config.CONNECTION_THICKNESS_PX,
                cv2.LINE_AA,
            )

        # 2. Highlight line connecting thumb tip (4) and middle fingertip (12)
        thumb_pt = points[config.LANDMARK_THUMB_TIP]
        middle_pt = points[config.LANDMARK_MIDDLE_TIP]
        cv2.line(
            canvas,
            thumb_pt,
            middle_pt,
            config.COLOR_SNAP_LINK_BGR,
            2,
            cv2.LINE_AA,
        )

        # 3. Standard joint dots
        for idx, pt in enumerate(points):
            if idx in KEY_LANDMARK_INDICES:
                continue
            cv2.circle(
                canvas,
                pt,
                config.LANDMARK_RADIUS_PX,
                config.COLOR_LANDMARK_BGR,
                -1,
                cv2.LINE_AA,
            )

        # 4. Highlighted snap landmarks (wrist=0, thumb tip=4, middle tip=12)
        key_specs = (
            (config.LANDMARK_WRIST, config.COLOR_WRIST_BGR, "W"),
            (config.LANDMARK_THUMB_TIP, config.COLOR_THUMB_TIP_BGR, "T"),
            (config.LANDMARK_MIDDLE_TIP, config.COLOR_MIDDLE_TIP_BGR, "M"),
        )
        for idx, color, tag in key_specs:
            pt = points[idx]
            cv2.circle(canvas, pt, config.KEY_LANDMARK_RADIUS_PX, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, config.KEY_LANDMARK_RADIUS_PX, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                tag,
                (pt[0] + 8, pt[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    return canvas


# ---------------------------------------------------------------------------
# MediaPipe Tasks Runtime Wrapper
# ---------------------------------------------------------------------------

class HandLandmarkerDetector:
    """Thin resource-managed wrapper around MediaPipe Tasks HandLandmarker."""

    def __init__(
        self,
        model_path: Path = config.HAND_LANDMARKER_MODEL_PATH,
        num_hands: int = config.MAX_NUM_HANDS,
        min_hand_detection_confidence: float = config.MIN_HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence: float = config.MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe model file not found: {self.model_path}\n"
                "Run `python scripts/download_model.py` to download it."
            )

        # Imported lazily here so pure geometry tests run without loading MediaPipe.
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        self._last_timestamp_ms: int | None = None

        # Loading bytes into model_asset_buffer avoids Windows non-ASCII path issues.
        model_bytes = self.model_path.read_bytes()
        base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float) -> HandDetectionFrame:
        """Run HandLandmarker on a BGR OpenCV frame with its monotonic timestamp."""
        if self._landmarker is None:
            raise RuntimeError("HandLandmarkerDetector has been closed.")

        ts_ms = next_strict_timestamp_ms(timestamp_s, self._last_timestamp_ms)
        self._last_timestamp_ms = ts_ms

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)

        t0 = time.perf_counter()
        raw_result = self._landmarker.detect_for_video(mp_image, ts_ms)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        hands = extract_hand_results(raw_result)
        return HandDetectionFrame(
            timestamp_s=timestamp_s,
            timestamp_ms=ts_ms,
            hands=hands,
            inference_ms=inference_ms,
        )

    def close(self) -> None:
        """Release native MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> HandLandmarkerDetector:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
