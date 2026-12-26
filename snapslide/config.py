"""Central configuration and user settings persistence for SnapSlide.

All tunable constants and thresholds live here with plain-English comments
so you can inspect or adjust them without digging through detection code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & Model Setup
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"
HAND_LANDMARKER_MODEL_PATH: Path = MODELS_DIR / "hand_landmarker.task"
ROOT_FALLBACK_MODEL_PATH: Path = PROJECT_ROOT / "hand_landmarker.task"

HAND_LANDMARKER_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# Per-user settings file (stores calibration results & slider preferences).
USER_SETTINGS_PATH: Path = Path.home() / ".snapslide" / "settings.json"

# ---------------------------------------------------------------------------
# Camera Settings
# ---------------------------------------------------------------------------

CAMERA_INDEX: int = 0
CAMERA_FALLBACK_INDEXES: tuple[int, ...] = (0, 1, 2)
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
CAMERA_TARGET_FPS: int = 30

# Flip the preview horizontally like a mirror so moving your hand to your left
# moves it left on screen.
MIRROR_PREVIEW: bool = True

CAMERA_START_TIMEOUT_SEC: float = 3.0
CAMERA_RETRY_DELAY_SEC: float = 0.05
CAMERA_MAX_CONSECUTIVE_FAILURES: int = 30

# ---------------------------------------------------------------------------
# MediaPipe Tasks HandLandmarker Settings
# ---------------------------------------------------------------------------

MAX_NUM_HANDS: int = 1
MIN_HAND_DETECTION_CONFIDENCE: float = 0.6
MIN_HAND_PRESENCE_CONFIDENCE: float = 0.6
MIN_TRACKING_CONFIDENCE: float = 0.5
MIN_HAND_SIZE_NORMALIZED: float = 1e-4

# MediaPipe 21-point hand landmark indices.
LANDMARK_WRIST: int = 0
LANDMARK_THUMB_TIP: int = 4
LANDMARK_INDEX_MCP: int = 5
LANDMARK_INDEX_PIP: int = 6
LANDMARK_INDEX_TIP: int = 8
LANDMARK_MIDDLE_MCP: int = 9
LANDMARK_MIDDLE_PIP: int = 10
LANDMARK_MIDDLE_TIP: int = 12
LANDMARK_RING_PIP: int = 14
LANDMARK_RING_TIP: int = 16
LANDMARK_PINKY_MCP: int = 17
LANDMARK_PINKY_PIP: int = 18
LANDMARK_PINKY_TIP: int = 20

# ---------------------------------------------------------------------------
# Audio Transient Detection Settings (tuned from real Realtek mic measurements)
# ---------------------------------------------------------------------------

AUDIO_SAMPLE_RATE: int = 44100
AUDIO_BLOCK_SIZE: int = 512           # ~11.6 ms per block
AUDIO_RING_SEC: float = 0.6           # Rolling RAM buffer (never saved to disk)

# 2nd-order Butterworth high-pass cutoff strips AC hum, bumps, and most speech.
AUDIO_HP_CUTOFF_HZ: float = 1800.0

# Minimum high-passed peak amplitude (0..1). Lowered to 0.020 so effortless soft
# snaps register easily without hurting your hand (idle noise floor ~0.001).
AUDIO_MIN_HP_PEAK: float = 0.020

# Peak must exceed adaptive background noise floor by this multiple.
AUDIO_NOISE_RATIO: float = 3.5

# Log rejected sounds down to this fraction of AUDIO_MIN_HP_PEAK.
AUDIO_LOG_FLOOR_MULT: float = 0.7

# Envelope smoothing window used to compute rise/decay timings without zero-cross noise.
AUDIO_ENV_SMOOTH_MS: float = 2.0
# Short pre/post windows keep snap-to-slide latency fast (real snaps decay in 1.4-7 ms).
AUDIO_PRE_PEAK_MS: float = 25.0
AUDIO_POST_PEAK_MS: float = 45.0

# Real snaps measured rise=1.8-4.8 ms (talking: 28-40 ms) and decay=1.4-7.1 ms.
AUDIO_MAX_RISE_MS: float = 12.0
AUDIO_MAX_DECAY_MS: float = 25.0

# Minimum high-frequency RMS / full-band RMS ratio near the peak.
AUDIO_MIN_HF_RATIO: float = 0.22

# Minimum gap between accepted audio candidates (sub-threshold rustles won't block snaps).
AUDIO_DEBOUNCE_SEC: float = 0.15

# Adaptive noise floor tracking parameters.
NOISE_INIT_VALUE: float = 0.008
NOISE_MIN_VALUE: float = 0.001
NOISE_QUIET_MULT: float = 2.5
NOISE_ALPHA_UP: float = 0.02          # Adapt slowly up so talking doesn't mask snaps
NOISE_ALPHA_DOWN: float = 0.08        # Adapt faster down when room quiets

# ---------------------------------------------------------------------------
# Snap Vision Confirmation Settings (distances divided by palm size 0 -> 9)
# ---------------------------------------------------------------------------

TOUCH_RATIO: float = 0.52             # Thumb-middle tip distance <= this = touching
RELEASE_RATIO: float = 0.62           # Thumb-middle tip distance >= this = released
MIN_SEPARATION_DELTA: float = 0.22    # Minimum opening from touch to release
TOUCH_LOOKBACK_SEC: float = 0.55      # Look for touch starting this far before sound
TOUCH_GRACE_SEC: float = 0.08         # Allow slight A/V offset just after sound
RELEASE_WINDOW_SEC: float = 0.24      # Max wait after sound for release frame
HAND_HISTORY_SEC: float = 2.0         # Rolling landmark history length in RAM

# ---------------------------------------------------------------------------
# Previous Slide: Open-Palm Swipe Left Settings
# ---------------------------------------------------------------------------

# Number of non-thumb fingers that must be extended (3 tolerates 1 angled/blurred finger).
SWIPE_MIN_EXTENDED_FINGERS: int = 3

# A finger counts as extended when dist(tip, wrist) > dist(pip, wrist) * this.
SWIPE_EXTENDED_RATIO: float = 1.08

# Minimum horizontal palm movement (in palm-size units) to count as a swipe.
SWIPE_MIN_DISTANCE_PALMS: float = 0.65

# Maximum duration (seconds) for the swipe movement.
SWIPE_MAX_DURATION_SEC: float = 0.75

# Maximum allowed vertical drift relative to horizontal distance (allows natural arcs).
SWIPE_MAX_VERTICAL_RATIO: float = 0.85

# Ignore brief 1-2 frame motion-blur gaps instead of wiping the swipe buffer.
SWIPE_MAX_GAP_SEC: float = 0.16

# Rolling window kept for swipe detection.
SWIPE_HISTORY_SEC: float = 0.85

# ---------------------------------------------------------------------------
# No-Mic Fallback: Pinch -> Hold Briefly -> Release Downward
# ---------------------------------------------------------------------------

FALLBACK_TOUCH_RATIO: float = 0.42    # Tighter pinch threshold when no mic confirms it
FALLBACK_RELEASE_RATIO: float = 0.68  # Finger separation threshold to complete release
FALLBACK_MIN_HOLD_SEC: float = 0.18   # Minimum pinch hold time before downward release
FALLBACK_MAX_HOLD_SEC: float = 1.50   # Abandon hold if held longer than this
FALLBACK_MIN_MID_DROP: float = 0.20   # Min downward middle-tip drop (palm units)

# ---------------------------------------------------------------------------
# Shared Gesture Cooldown & Calibration
# ---------------------------------------------------------------------------

DEFAULT_COOLDOWN_MS: int = 800        # Minimum ms between any two slide actions
MIN_COOLDOWN_MS: int = 300
MAX_COOLDOWN_MS: int = 2000
CALIBRATION_TARGET_SNAPS: int = 10

# ---------------------------------------------------------------------------
# Slide Control & Safety Hotkey Settings
# ---------------------------------------------------------------------------

POWERPOINT_SLIDESHOW_CLASSES: tuple[str, ...] = ("screenClass",)
LIBREOFFICE_FRAME_CLASSES: tuple[str, ...] = ("SALFRAME", "SALTMPSUBFRAME")
SLIDESHOW_TITLE_KEYWORDS: tuple[str, ...] = (
    "Slide Show",
    "Presenter View",
    "Presenting:",
    "Google Slides",
    "LibreOffice Impress",
)

# Global Emergency Stop hotkey (pynput format) — works even during fullscreen F5.
EMERGENCY_STOP_HOTKEY: str = "<ctrl>+<shift>+x"
EMERGENCY_STOP_LABEL: str = "Ctrl+Shift+X"

# ---------------------------------------------------------------------------
# Preview Window & Drawing Settings (BGR colors for OpenCV)
# ---------------------------------------------------------------------------

PREVIEW_WINDOW_NAME: str = "SnapSlide (Q or Esc to quit)"
COLOR_CONNECTION_BGR: tuple[int, int, int] = (200, 220, 120)
COLOR_LANDMARK_BGR: tuple[int, int, int] = (245, 245, 245)
COLOR_THUMB_TIP_BGR: tuple[int, int, int] = (0, 200, 255)
COLOR_MIDDLE_TIP_BGR: tuple[int, int, int] = (255, 140, 0)
COLOR_WRIST_BGR: tuple[int, int, int] = (120, 255, 120)
COLOR_SNAP_LINK_BGR: tuple[int, int, int] = (0, 215, 255)
LANDMARK_RADIUS_PX: int = 3
KEY_LANDMARK_RADIUS_PX: int = 7
CONNECTION_THICKNESS_PX: int = 2
FPS_SMOOTHING_ALPHA: float = 0.15


def resolve_model_path(preferred: Path | None = None) -> Path:
    """Return the first existing hand_landmarker.task path (preferred, models/, root)."""
    candidates: list[Path] = []
    if preferred is not None:
        candidates.append(Path(preferred))
    candidates.extend([HAND_LANDMARKER_MODEL_PATH, ROOT_FALLBACK_MODEL_PATH])
    for path in candidates:
        if path.is_file():
            return path
    return preferred if preferred is not None else HAND_LANDMARKER_MODEL_PATH


@dataclass(slots=True)
class RuntimeSettings:
    """Mutable user-tunable thresholds persisted to ~/.snapslide/settings.json."""

    audio_min_hp_peak: float = AUDIO_MIN_HP_PEAK
    audio_noise_ratio: float = AUDIO_NOISE_RATIO
    audio_max_rise_ms: float = AUDIO_MAX_RISE_MS
    audio_max_decay_ms: float = AUDIO_MAX_DECAY_MS
    audio_min_hf_ratio: float = AUDIO_MIN_HF_RATIO
    touch_ratio: float = TOUCH_RATIO
    release_ratio: float = RELEASE_RATIO
    min_separation_delta: float = MIN_SEPARATION_DELTA
    cooldown_ms: int = DEFAULT_COOLDOWN_MS
    camera_index: int = CAMERA_INDEX
    mirror_preview: bool = MIRROR_PREVIEW
    swipe_enabled: bool = True

    def sensitivity_percent(self) -> int:
        """Map audio_min_hp_peak (0.060 low -> 0.012 high) to a 0..100 slider."""
        clamped = max(0.012, min(0.060, self.audio_min_hp_peak))
        return int(round((0.060 - clamped) / (0.060 - 0.012) * 100.0))

    def set_sensitivity_percent(self, percent: float) -> None:
        """Update audio_min_hp_peak from a 0..100 sensitivity slider value."""
        p = max(0.0, min(100.0, float(percent)))
        self.audio_min_hp_peak = round(0.060 - (p / 100.0) * (0.060 - 0.012), 4)

    def to_audio_config(self) -> dict[str, float]:
        return {
            "AUDIO_HP_CUTOFF_HZ": AUDIO_HP_CUTOFF_HZ,
            "AUDIO_MIN_HP_PEAK": self.audio_min_hp_peak,
            "AUDIO_NOISE_RATIO": self.audio_noise_ratio,
            "AUDIO_LOG_FLOOR_MULT": AUDIO_LOG_FLOOR_MULT,
            "AUDIO_ENV_SMOOTH_MS": AUDIO_ENV_SMOOTH_MS,
            "AUDIO_PRE_PEAK_MS": AUDIO_PRE_PEAK_MS,
            "AUDIO_POST_PEAK_MS": AUDIO_POST_PEAK_MS,
            "AUDIO_MAX_RISE_MS": self.audio_max_rise_ms,
            "AUDIO_MAX_DECAY_MS": self.audio_max_decay_ms,
            "AUDIO_MIN_HF_RATIO": self.audio_min_hf_ratio,
            "AUDIO_DEBOUNCE_SEC": AUDIO_DEBOUNCE_SEC,
            "AUDIO_RING_SEC": AUDIO_RING_SEC,
            "NOISE_INIT_VALUE": NOISE_INIT_VALUE,
            "NOISE_MIN_VALUE": NOISE_MIN_VALUE,
            "NOISE_QUIET_MULT": NOISE_QUIET_MULT,
            "NOISE_ALPHA_UP": NOISE_ALPHA_UP,
            "NOISE_ALPHA_DOWN": NOISE_ALPHA_DOWN,
        }

    def save(self, path: Path = USER_SETTINGS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = USER_SETTINGS_PATH) -> RuntimeSettings:
        if not path.is_file():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        valid_fields = cls.__dataclass_fields__
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        try:
            return cls(**filtered)
        except TypeError:
            return cls()
