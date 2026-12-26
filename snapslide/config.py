"""Central configuration for SnapSlide.

All tunable constants and thresholds live here with plain-English comments
so you can experiment without digging through detection code.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & Model Setup
# ---------------------------------------------------------------------------

# Project root directory (parent of the snapslide/ package folder).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Folder storing downloaded model files.
MODELS_DIR: Path = PROJECT_ROOT / "models"

# Local path to the MediaPipe Tasks HandLandmarker float16 model bundle.
HAND_LANDMARKER_MODEL_PATH: Path = MODELS_DIR / "hand_landmarker.task"

# Official Google Cloud Storage URL used by scripts/download_model.py.
HAND_LANDMARKER_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# ---------------------------------------------------------------------------
# Camera Settings
# ---------------------------------------------------------------------------

# Default webcam device index (0 is usually the built-in laptop camera).
CAMERA_INDEX: int = 0

# Fallback webcam indexes tried in order when opening the camera on Windows.
CAMERA_FALLBACK_INDEXES: tuple[int, ...] = (0, 1, 2)

# Requested capture width and height in pixels.
# 640x480 is fast on laptop CPUs while keeping hand landmarks accurate.
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480

# Requested camera frame rate. Actual FPS depends on webcam hardware & light.
CAMERA_TARGET_FPS: int = 30

# Flip the preview horizontally like a mirror so moving your hand to your left
# moves it left on screen.
MIRROR_PREVIEW: bool = True

# Seconds to wait for the first frame when starting the camera stream.
CAMERA_START_TIMEOUT_SEC: float = 3.0

# Pause duration before retrying after a temporary frame read failure.
CAMERA_RETRY_DELAY_SEC: float = 0.05

# Number of consecutive failed frame reads before the camera thread reports
# an error and stops trying.
CAMERA_MAX_CONSECUTIVE_FAILURES: int = 30

# ---------------------------------------------------------------------------
# MediaPipe Tasks HandLandmarker Settings
# ---------------------------------------------------------------------------

# Maximum number of hands to detect per frame.
# Using 1 keeps latency low and avoids mixing landmarks between two hands.
MAX_NUM_HANDS: int = 1

# Minimum confidence (0-1) for the initial palm detector to accept a hand.
# Lower values help in dim rooms but may increase false hand detections.
MIN_HAND_DETECTION_CONFIDENCE: float = 0.6

# Minimum confidence (0-1) that a tracked hand is still present in the frame.
MIN_HAND_PRESENCE_CONFIDENCE: float = 0.6

# Minimum confidence (0-1) for landmark tracking between consecutive frames
# before falling back to running the full palm detector again.
MIN_TRACKING_CONFIDENCE: float = 0.5

# Minimum normalized palm size (wrist -> middle MCP) required before dividing
# distances by hand size. Prevents division-by-zero if landmarks collapse.
MIN_HAND_SIZE_NORMALIZED: float = 1e-4

# ---------------------------------------------------------------------------
# Hand Landmark Indices (MediaPipe 21-point hand model)
# ---------------------------------------------------------------------------

LANDMARK_WRIST: int = 0
LANDMARK_THUMB_TIP: int = 4
LANDMARK_INDEX_MCP: int = 5
LANDMARK_MIDDLE_MCP: int = 9
LANDMARK_MIDDLE_TIP: int = 12
LANDMARK_PINKY_MCP: int = 17

# ---------------------------------------------------------------------------
# Preview Window & Drawing Settings (BGR colors for OpenCV)
# ---------------------------------------------------------------------------

PREVIEW_WINDOW_NAME: str = "SnapSlide - Phase 1 (Q or Esc to quit)"

# Skeleton connection lines (soft cyan-green).
COLOR_CONNECTION_BGR: tuple[int, int, int] = (200, 220, 120)

# Default landmark dot color (white).
COLOR_LANDMARK_BGR: tuple[int, int, int] = (245, 245, 245)

# Highlight colors for the landmarks used in finger-snap detection.
COLOR_THUMB_TIP_BGR: tuple[int, int, int] = (0, 200, 255)   # Warm amber
COLOR_MIDDLE_TIP_BGR: tuple[int, int, int] = (255, 140, 0)  # Bright blue
COLOR_WRIST_BGR: tuple[int, int, int] = (120, 255, 120)     # Soft green
COLOR_SNAP_LINK_BGR: tuple[int, int, int] = (0, 215, 255)   # Line between thumb & middle tip

# Line and dot sizes (pixels).
LANDMARK_RADIUS_PX: int = 3
KEY_LANDMARK_RADIUS_PX: int = 7
CONNECTION_THICKNESS_PX: int = 2

# Exponential moving average weight for displayed FPS (0-1).
# Higher values react faster to FPS changes; lower values look steadier.
FPS_SMOOTHING_ALPHA: float = 0.15
