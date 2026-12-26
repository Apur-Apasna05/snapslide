"""Unit tests for pure hand detection helpers (no webcam or model needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from snapslide import config
from snapslide.hand_detection import (
    HandResult,
    Landmark,
    compute_hand_size,
    draw_hand_landmarks,
    extract_hand_results,
    landmark_distance_2d,
    landmark_to_pixel,
    middle_tip_to_wrist_distance,
    next_strict_timestamp_ms,
    normalize_distance,
    thumb_middle_tip_distance,
)


def _make_blank_hand_landmarks() -> list[Landmark]:
    """Create 21 deterministic landmarks in normalized coordinates."""
    return [Landmark(x=0.5, y=0.5, z=0.0) for _ in range(21)]


def test_compute_hand_size_uses_wrist_to_middle_mcp() -> None:
    lms = _make_blank_hand_landmarks()
    lms[config.LANDMARK_WRIST] = Landmark(0.2, 0.8)
    lms[config.LANDMARK_MIDDLE_MCP] = Landmark(0.2, 0.6)
    assert compute_hand_size(lms) == pytest.approx(0.2)


def test_compute_hand_size_short_list_returns_zero() -> None:
    assert compute_hand_size([Landmark(0.0, 0.0)]) == 0.0


def test_normalize_distance_scales_and_guards_tiny_hand() -> None:
    assert normalize_distance(0.05, 0.2) == pytest.approx(0.25)
    assert normalize_distance(0.05, 0.0) is None
    assert normalize_distance(0.05, 1e-6) is None


def test_thumb_middle_and_middle_wrist_distances_are_scale_invariant() -> None:
    # Build two hands: second is 2x larger; normalized distances should match.
    def build_hand(scale: float) -> HandResult:
        lms = _make_blank_hand_landmarks()
        lms[config.LANDMARK_WRIST] = Landmark(0.5, 0.5)
        lms[config.LANDMARK_MIDDLE_MCP] = Landmark(0.5, 0.5 - 0.1 * scale)
        lms[config.LANDMARK_THUMB_TIP] = Landmark(0.5 + 0.03 * scale, 0.5 - 0.16 * scale)
        lms[config.LANDMARK_MIDDLE_TIP] = Landmark(0.5, 0.5 - 0.2 * scale)
        return HandResult(
            landmarks=tuple(lms),
            handedness="Right",
            handedness_score=0.99,
            hand_size=compute_hand_size(lms),
        )

    small_hand = build_hand(1.0)
    big_hand = build_hand(2.0)

    assert thumb_middle_tip_distance(small_hand) == pytest.approx(0.5)
    assert thumb_middle_tip_distance(big_hand) == pytest.approx(0.5)
    assert middle_tip_to_wrist_distance(small_hand) == pytest.approx(2.0)
    assert middle_tip_to_wrist_distance(big_hand) == pytest.approx(2.0)


def test_next_strict_timestamp_ms_never_repeats_or_goes_backward() -> None:
    assert next_strict_timestamp_ms(1.000, None) == 1000
    assert next_strict_timestamp_ms(1.000, 1000) == 1001
    assert next_strict_timestamp_ms(0.999, 1001) == 1002
    assert next_strict_timestamp_ms(1.033, 1002) == 1033


def test_extract_hand_results_parses_mediapipe_like_object() -> None:
    raw_lms = [SimpleNamespace(x=0.1, y=0.2 + i * 0.01, z=-0.01) for i in range(21)]
    raw_result = SimpleNamespace(
        hand_landmarks=[raw_lms],
        handedness=[[SimpleNamespace(category_name="Left", score=0.94)]],
    )

    hands = extract_hand_results(raw_result)
    assert len(hands) == 1
    assert hands[0].handedness == "Left"
    assert hands[0].handedness_score == pytest.approx(0.94)
    assert len(hands[0].landmarks) == 21
    assert hands[0].hand_size == pytest.approx(0.09)


def test_landmark_to_pixel_clamps_out_of_bounds_values() -> None:
    assert landmark_to_pixel(Landmark(-0.2, 1.5), 640, 480) == (0, 479)
    assert landmark_to_pixel(Landmark(0.5, 0.5), 640, 480) == (320, 240)


def test_draw_hand_landmarks_does_not_mutate_input_image() -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    lms = _make_blank_hand_landmarks()
    lms[config.LANDMARK_WRIST] = Landmark(0.5, 0.8)
    lms[config.LANDMARK_MIDDLE_MCP] = Landmark(0.5, 0.6)
    lms[config.LANDMARK_THUMB_TIP] = Landmark(0.45, 0.5)
    lms[config.LANDMARK_MIDDLE_TIP] = Landmark(0.52, 0.45)

    hand = HandResult(
        landmarks=tuple(lms),
        handedness="Right",
        handedness_score=0.9,
        hand_size=compute_hand_size(lms),
    )

    annotated = draw_hand_landmarks(image, [hand])
    assert annotated.shape == image.shape
    assert np.count_nonzero(image) == 0
    assert np.count_nonzero(annotated) > 0


def test_landmark_distance_2d() -> None:
    assert landmark_distance_2d(Landmark(0.0, 0.0), Landmark(0.3, 0.4)) == pytest.approx(0.5)
