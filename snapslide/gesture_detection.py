"""Pure gesture detection & fusion logic (zero hardware dependencies).

Includes:
- Snap vision confirmation (thumb & middle tips touching before sound, released after)
- Previous slide: open-palm swipe left (mirror-aware)
- No-mic fallback: pinch thumb & middle, hold briefly, release downward
- Shared cooldown manager
- 10-snap calibration math
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

from snapslide import config
from snapslide.hand_detection import HandResult, landmark_distance_2d


@dataclass(frozen=True, slots=True)
class HandSample:
    """Compact timestamped hand summary stored in the gesture history buffer."""

    timestamp_s: float
    pinch_ratio: float
    mid_wrist_ratio: float
    palm_center_x: float
    palm_center_y: float
    hand_size: float
    is_open_palm: bool


@dataclass(frozen=True, slots=True)
class SnapVisionResult:
    """Result of checking hand history around an audio snap candidate."""

    accepted: bool
    reason: str
    min_touch: float | None
    max_release: float | None
    delta: float | None
    mid_drop: float | None
    frames_before: int
    frames_after: int

    def format_metrics(self) -> str:
        mt = f"{self.min_touch:.2f}" if self.min_touch is not None else "none"
        mr = f"{self.max_release:.2f}" if self.max_release is not None else "none"
        dl = f"{self.delta:.2f}" if self.delta is not None else "none"
        md = f"{self.mid_drop:+.2f}" if self.mid_drop is not None else "none"
        return (
            f"touch={mt} release={mr} delta={dl} mid_drop={md} "
            f"frames=({self.frames_before}/{self.frames_after})"
        )


def count_extended_fingers(
    hand: HandResult,
    extended_ratio: float = config.SWIPE_EXTENDED_RATIO,
) -> int:
    """Count extended non-thumb fingers (index, middle, ring, pinky)."""
    if len(hand.landmarks) < 21:
        return 0
    wrist = hand.landmarks[config.LANDMARK_WRIST]
    pairs = (
        (config.LANDMARK_INDEX_TIP, config.LANDMARK_INDEX_PIP),
        (config.LANDMARK_MIDDLE_TIP, config.LANDMARK_MIDDLE_PIP),
        (config.LANDMARK_RING_TIP, config.LANDMARK_RING_PIP),
        (config.LANDMARK_PINKY_TIP, config.LANDMARK_PINKY_PIP),
    )
    count = 0
    for tip_idx, pip_idx in pairs:
        tip_dist = landmark_distance_2d(hand.landmarks[tip_idx], wrist)
        pip_dist = landmark_distance_2d(hand.landmarks[pip_idx], wrist)
        if tip_dist > pip_dist * extended_ratio:
            count += 1
    return count


def hand_result_to_sample(hand: HandResult, timestamp_s: float) -> HandSample | None:
    """Convert a HandResult into a scale-normalized HandSample for gesture buffers."""
    if len(hand.landmarks) < 21 or hand.hand_size < config.MIN_HAND_SIZE_NORMALIZED:
        return None
    lms = hand.landmarks
    wrist = lms[config.LANDMARK_WRIST]
    middle_mcp = lms[config.LANDMARK_MIDDLE_MCP]
    pinch = landmark_distance_2d(
        lms[config.LANDMARK_THUMB_TIP],
        lms[config.LANDMARK_MIDDLE_TIP],
    ) / hand.hand_size
    mid_wrist = landmark_distance_2d(
        lms[config.LANDMARK_MIDDLE_TIP],
        wrist,
    ) / hand.hand_size
    open_palm = count_extended_fingers(hand) >= config.SWIPE_MIN_EXTENDED_FINGERS
    return HandSample(
        timestamp_s=timestamp_s,
        pinch_ratio=pinch,
        mid_wrist_ratio=mid_wrist,
        palm_center_x=(wrist.x + middle_mcp.x) * 0.5,
        palm_center_y=(wrist.y + middle_mcp.y) * 0.5,
        hand_size=hand.hand_size,
        is_open_palm=open_palm,
    )


def evaluate_snap_vision(
    history: Sequence[HandSample],
    sound_time_s: float,
    touch_ratio: float = config.TOUCH_RATIO,
    release_ratio: float = config.RELEASE_RATIO,
    min_separation_delta: float = config.MIN_SEPARATION_DELTA,
    lookback_sec: float = config.TOUCH_LOOKBACK_SEC,
    touch_grace_sec: float = config.TOUCH_GRACE_SEC,
    release_window_sec: float = config.RELEASE_WINDOW_SEC,
) -> SnapVisionResult:
    """Confirm thumb-middle touch before sound_time_s and separation after."""
    before = [
        s for s in history
        if (sound_time_s - lookback_sec) <= s.timestamp_s <= (sound_time_s + touch_grace_sec)
    ]
    after = [
        s for s in history
        if sound_time_s < s.timestamp_s <= (sound_time_s + release_window_sec + 0.05)
    ]

    if not before and not after:
        return SnapVisionResult(False, "no_hand_visible", None, None, None, None, 0, 0)

    min_touch = min((s.pinch_ratio for s in before), default=None)
    max_release = max((s.pinch_ratio for s in after), default=None)
    max_mw_before = max((s.mid_wrist_ratio for s in before), default=None)
    min_mw_after = min((s.mid_wrist_ratio for s in after), default=None)
    mid_drop = (
        (max_mw_before - min_mw_after)
        if (max_mw_before is not None and min_mw_after is not None)
        else None
    )

    if min_touch is None:
        return SnapVisionResult(
            False, "no_hand_before_sound", None, max_release, None, mid_drop, len(before), len(after)
        )
    if max_release is None:
        return SnapVisionResult(
            False, "no_hand_after_sound", min_touch, None, None, mid_drop, len(before), len(after)
        )

    delta = max_release - min_touch
    if min_touch > touch_ratio:
        return SnapVisionResult(
            False,
            f"not_touching_before ({min_touch:.2f} > {touch_ratio:.2f})",
            min_touch, max_release, delta, mid_drop, len(before), len(after),
        )
    if max_release < release_ratio:
        return SnapVisionResult(
            False,
            f"no_release_after ({max_release:.2f} < {release_ratio:.2f})",
            min_touch, max_release, delta, mid_drop, len(before), len(after),
        )
    if delta < min_separation_delta:
        return SnapVisionResult(
            False,
            f"separation_too_small ({delta:.2f} < {min_separation_delta:.2f})",
            min_touch, max_release, delta, mid_drop, len(before), len(after),
        )

    return SnapVisionResult(
        True, "ok", min_touch, max_release, delta, mid_drop, len(before), len(after)
    )


class SwipeLeftDetector:
    """Detect an open-palm swipe to the user's left (mirror-aware).

    Tolerates brief 1-2 frame motion blur gaps (up to ``max_gap_sec``) so fast
    waves across a 30 fps webcam don't wipe the buffer mid-swipe.
    """

    def __init__(
        self,
        mirror: bool = config.MIRROR_PREVIEW,
        min_distance_palms: float = config.SWIPE_MIN_DISTANCE_PALMS,
        max_duration_sec: float = config.SWIPE_MAX_DURATION_SEC,
        max_vertical_ratio: float = config.SWIPE_MAX_VERTICAL_RATIO,
        max_gap_sec: float = config.SWIPE_MAX_GAP_SEC,
        history_sec: float = config.SWIPE_HISTORY_SEC,
    ) -> None:
        self.mirror = mirror
        self.min_distance_palms = min_distance_palms
        self.max_duration_sec = max_duration_sec
        self.max_vertical_ratio = max_vertical_ratio
        self.max_gap_sec = max_gap_sec
        self.history_sec = history_sec
        self._buffer: deque[HandSample] = deque()
        self._last_open_s: float = -1e9

    def reset(self) -> None:
        self._buffer.clear()
        self._last_open_s = -1e9

    def update(self, sample: HandSample | None) -> tuple[bool, str]:
        """Feed the latest HandSample (or None if hand vanished).

        Returns (triggered, detail_message).
        """
        if sample is None or not sample.is_open_palm:
            # Keep buffer across tiny motion-blur gaps; only clear if absent too long.
            if sample is not None and (sample.timestamp_s - self._last_open_s) > self.max_gap_sec:
                self._buffer.clear()
            return False, ""

        # Also clear if returning after a long gap where no frames arrived.
        if self._buffer and (sample.timestamp_s - self._last_open_s) > self.max_gap_sec:
            self._buffer.clear()

        self._last_open_s = sample.timestamp_s
        self._buffer.append(sample)
        cutoff = sample.timestamp_s - self.history_sec
        while self._buffer and self._buffer[0].timestamp_s < cutoff:
            self._buffer.popleft()

        if len(self._buffer) < 3:
            return False, ""

        # Mirror=True: user's left moves X left on screen (dx < 0).
        # Mirror=False: user's left moves X right on screen (dx > 0).
        direction_sign = -1.0 if self.mirror else 1.0
        best_dist = 0.0
        for start in self._buffer:
            dt = sample.timestamp_s - start.timestamp_s
            if dt <= 0.04 or dt > self.max_duration_sec:
                continue
            dx = sample.palm_center_x - start.palm_center_x
            dy = abs(sample.palm_center_y - start.palm_center_y)
            palm_scale = max((sample.hand_size + start.hand_size) * 0.5, config.MIN_HAND_SIZE_NORMALIZED)
            signed_dist = (dx * direction_sign) / palm_scale
            if abs(signed_dist) > abs(best_dist):
                best_dist = signed_dist
            if signed_dist >= self.min_distance_palms and dy <= abs(dx) * self.max_vertical_ratio:
                self._buffer.clear()
                return True, f"swipe_left dist={signed_dist:.2f} palms in {int(dt * 1000)}ms"

        return False, ""


class PinchReleaseDetector:
    """No-mic fallback: pinch thumb & middle, hold briefly, release downward."""

    def __init__(
        self,
        touch_ratio: float = config.FALLBACK_TOUCH_RATIO,
        release_ratio: float = config.FALLBACK_RELEASE_RATIO,
        min_hold_sec: float = config.FALLBACK_MIN_HOLD_SEC,
        max_hold_sec: float = config.FALLBACK_MAX_HOLD_SEC,
        min_mid_drop: float = config.FALLBACK_MIN_MID_DROP,
    ) -> None:
        self.touch_ratio = touch_ratio
        self.release_ratio = release_ratio
        self.min_hold_sec = min_hold_sec
        self.max_hold_sec = max_hold_sec
        self.min_mid_drop = min_mid_drop
        self._hold_start_s: float | None = None
        self._max_mw_during_hold: float = 0.0

    def reset(self) -> None:
        self._hold_start_s = None
        self._max_mw_during_hold = 0.0

    def update(self, sample: HandSample | None) -> tuple[bool, str]:
        if sample is None:
            self.reset()
            return False, ""

        if self._hold_start_s is None:
            if sample.pinch_ratio <= self.touch_ratio:
                self._hold_start_s = sample.timestamp_s
                self._max_mw_during_hold = sample.mid_wrist_ratio
            return False, ""

        hold_s = sample.timestamp_s - self._hold_start_s
        if hold_s > self.max_hold_sec:
            self.reset()
            return False, "pinch_hold_expired"

        if sample.mid_wrist_ratio > self._max_mw_during_hold:
            self._max_mw_during_hold = sample.mid_wrist_ratio

        if sample.pinch_ratio >= self.release_ratio:
            mid_drop = self._max_mw_during_hold - sample.mid_wrist_ratio
            self.reset()
            if hold_s >= self.min_hold_sec and mid_drop >= self.min_mid_drop:
                return True, f"pinch_release hold={int(hold_s * 1000)}ms mid_drop={mid_drop:+.2f}"
            return False, f"pinch_release_rejected hold={int(hold_s * 1000)}ms mid_drop={mid_drop:+.2f}"

        return False, ""


class CooldownGate:
    """Shared cooldown across all gestures so rapid motions never double-skip."""

    def __init__(self, cooldown_ms: int = config.DEFAULT_COOLDOWN_MS) -> None:
        self.cooldown_ms = cooldown_ms
        self._last_action_s: float = -1e9

    def remaining_ms(self, now_s: float) -> int:
        elapsed_ms = (now_s - self._last_action_s) * 1000.0
        rem = self.cooldown_ms - elapsed_ms
        return int(rem) if rem > 0 else 0

    def allow(self, now_s: float) -> bool:
        return self.remaining_ms(now_s) == 0

    def mark(self, now_s: float) -> None:
        self._last_action_s = now_s


def compute_calibrated_thresholds(
    hp_peaks: Sequence[float],
    hf_ratios: Sequence[float],
    touch_mins: Sequence[float],
    release_maxs: Sequence[float],
    current: config.RuntimeSettings,
) -> config.RuntimeSettings:
    """Compute safely clamped thresholds from a 10-snap calibration run."""
    updated = config.RuntimeSettings(
        audio_min_hp_peak=current.audio_min_hp_peak,
        audio_noise_ratio=current.audio_noise_ratio,
        audio_max_rise_ms=current.audio_max_rise_ms,
        audio_max_decay_ms=current.audio_max_decay_ms,
        audio_min_hf_ratio=current.audio_min_hf_ratio,
        touch_ratio=current.touch_ratio,
        release_ratio=current.release_ratio,
        min_separation_delta=current.min_separation_delta,
        cooldown_ms=current.cooldown_ms,
        camera_index=current.camera_index,
        mirror_preview=current.mirror_preview,
        swipe_enabled=current.swipe_enabled,
    )
    if hp_peaks:
        # Leave comfortable headroom below the quietest calibration snap.
        updated.audio_min_hp_peak = round(max(0.015, min(0.060, min(hp_peaks) * 0.72)), 4)
    if hf_ratios:
        updated.audio_min_hf_ratio = round(max(0.20, min(0.55, min(hf_ratios) * 0.80)), 2)
    if touch_mins:
        updated.touch_ratio = round(max(0.25, min(0.58, max(touch_mins) + 0.14)), 2)
    if release_maxs:
        updated.release_ratio = round(max(0.55, min(0.95, min(release_maxs) - 0.12)), 2)
    return updated
