"""Unit tests for snapslide.gesture_detection (no hardware needed)."""

from __future__ import annotations

import pytest

from snapslide import config
from snapslide.gesture_detection import (
    CooldownGate,
    HandSample,
    PinchReleaseDetector,
    SwipeLeftDetector,
    compute_calibrated_thresholds,
    count_extended_fingers,
    evaluate_snap_vision,
)
from snapslide.hand_detection import HandResult, Landmark


def _sample(t: float, pinch: float = 0.9, mw: float = 1.8, x: float = 0.5, y: float = 0.5,
            size: float = 0.15, open_palm: bool = True) -> HandSample:
    return HandSample(
        timestamp_s=t,
        pinch_ratio=pinch,
        mid_wrist_ratio=mw,
        palm_center_x=x,
        palm_center_y=y,
        hand_size=size,
        is_open_palm=open_palm,
    )


def test_evaluate_snap_vision_accepts_valid_snap() -> None:
    t = 10.0
    hist = [
        _sample(t - 0.15, pinch=0.18, mw=1.80, open_palm=False),
        _sample(t - 0.04, pinch=0.12, mw=1.78, open_palm=False),
        _sample(t + 0.08, pinch=0.92, mw=1.10, open_palm=False),
    ]
    res = evaluate_snap_vision(hist, t)
    assert res.accepted is True
    assert res.mid_drop == pytest.approx(0.70)


def test_evaluate_snap_vision_rejects_unpinched_hand() -> None:
    t = 10.0
    hist = [
        _sample(t - 0.10, pinch=0.95),
        _sample(t + 0.08, pinch=1.05),
    ]
    res = evaluate_snap_vision(hist, t)
    assert res.accepted is False
    assert res.reason.startswith("not_touching_before")


def test_swipe_left_mirrored_vs_unmirrored() -> None:
    # Mirrored: user's left decreases X on screen.
    det_m = SwipeLeftDetector(mirror=True)
    triggered = False
    for i, x in enumerate([0.70, 0.62, 0.54, 0.45]):
        ok, _ = det_m.update(_sample(1.0 + i * 0.06, x=x, size=0.15, open_palm=True))
        triggered = triggered or ok
    assert triggered is True

    # Moving right in mirrored view should NOT trigger swipe left.
    det_m.reset()
    triggered_right = False
    for i, x in enumerate([0.30, 0.38, 0.46, 0.55]):
        ok, _ = det_m.update(_sample(2.0 + i * 0.06, x=x, size=0.15, open_palm=True))
        triggered_right = triggered_right or ok
    assert triggered_right is False

    # Unmirrored: user's left increases X on screen.
    det_u = SwipeLeftDetector(mirror=False)
    triggered_u = False
    for i, x in enumerate([0.30, 0.38, 0.46, 0.55]):
        ok, _ = det_u.update(_sample(3.0 + i * 0.06, x=x, size=0.15, open_palm=True))
        triggered_u = triggered_u or ok
    assert triggered_u is True


def test_swipe_left_requires_open_palm_and_speed() -> None:
    det = SwipeLeftDetector(mirror=True, max_duration_sec=0.40)
    # Closed fist should never trigger
    for i, x in enumerate([0.70, 0.55, 0.40]):
        ok, _ = det.update(_sample(1.0 + i * 0.05, x=x, open_palm=False))
        assert ok is False

    # Too slow should never trigger
    det.reset()
    for i, x in enumerate([0.70, 0.60, 0.50, 0.40]):
        ok, _ = det.update(_sample(2.0 + i * 0.25, x=x, open_palm=True))
        assert ok is False


def test_no_mic_pinch_release_fallback() -> None:
    det = PinchReleaseDetector(touch_ratio=0.42, release_ratio=0.68, min_hold_sec=0.18, min_mid_drop=0.20)
    assert det.update(_sample(1.00, pinch=0.25, mw=1.80))[0] is False
    assert det.update(_sample(1.12, pinch=0.22, mw=1.82))[0] is False
    assert det.update(_sample(1.24, pinch=0.20, mw=1.80))[0] is False
    ok, detail = det.update(_sample(1.30, pinch=0.90, mw=1.30))
    assert ok is True
    assert "pinch_release" in detail

    # Too brief hold should reject
    assert det.update(_sample(2.00, pinch=0.25, mw=1.80))[0] is False
    ok2, _ = det.update(_sample(2.05, pinch=0.90, mw=1.30))
    assert ok2 is False


def test_cooldown_gate_enforces_800ms() -> None:
    gate = CooldownGate(800)
    assert gate.allow(10.0) is True
    gate.mark(10.0)
    assert gate.allow(10.5) is False
    assert gate.remaining_ms(10.5) == 300
    assert gate.allow(10.8) is True


def test_compute_calibrated_thresholds_clamps_safely() -> None:
    base = config.RuntimeSettings()
    cal = compute_calibrated_thresholds(
        hp_peaks=[0.04, 0.05, 0.045],
        hf_ratios=[0.40, 0.50, 0.45],
        touch_mins=[0.10, 0.15, 0.20],
        release_maxs=[0.85, 0.90, 0.95],
        current=base,
    )
    assert 0.015 <= cal.audio_min_hp_peak <= 0.060
    assert cal.touch_ratio == pytest.approx(0.34)
    assert cal.release_ratio == pytest.approx(0.73)


def test_count_extended_fingers() -> None:
    lms = [Landmark(0.5, 0.8) for _ in range(21)]
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        lms[pip] = Landmark(0.5, 0.55)
        lms[tip] = Landmark(0.5, 0.30)
    hand = HandResult(tuple(lms), "Right", 0.99, 0.25)
    assert count_extended_fingers(hand) == 4


def test_swipe_left_survives_brief_blur_gap_and_natural_arc() -> None:
    det = SwipeLeftDetector(mirror=True)
    # Start open palm, drop 1 frame to None (motion blur), then finish slight arc left.
    assert det.update(_sample(1.00, x=0.65, y=0.50, size=0.16, open_palm=True))[0] is False
    assert det.update(None)[0] is False
    assert det.update(_sample(1.08, x=0.58, y=0.53, size=0.16, open_palm=True))[0] is False
    ok, detail = det.update(_sample(1.16, x=0.51, y=0.55, size=0.16, open_palm=True))
    assert ok is True
    assert "swipe_left" in detail
