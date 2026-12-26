"""Unit tests for pure snap detection functions in snap_next.py (no hardware)."""

from __future__ import annotations

import numpy as np
import pytest

from snap_next import (
    CONFIG,
    AudioSnapDetector,
    analyze_transient,
    evaluate_snap_vision,
    is_slideshow_window,
    make_highpass_sos,
)


def _synthetic_snap(sample_rate: int = 44100, peak_amp: float = 0.25, decay_ms: float = 10.0):
    """Build a short high-frequency burst (3.2 kHz damped sine) like a snap."""
    n_pre = int(0.04 * sample_rate)
    n_post = int(0.12 * sample_rate)
    t_post = np.arange(n_post) / sample_rate
    burst = peak_amp * np.exp(-t_post / (decay_ms / 1000.0)) * np.sin(2 * np.pi * 3200.0 * t_post)
    sig = np.concatenate([np.zeros(n_pre), burst]).astype(np.float32)
    return sig


def test_analyze_transient_accepts_short_sharp_high_freq_snap() -> None:
    sr = 44100
    snap = _synthetic_snap(sr, peak_amp=0.22, decay_ms=8.0)
    res = analyze_transient(snap, snap, sr, noise_floor=0.005, cfg=CONFIG)
    assert res["accepted"] is True
    assert res["reason"] == "ok"
    assert res["rise_ms"] <= CONFIG["AUDIO_MAX_RISE_MS"]
    assert res["decay_ms"] <= CONFIG["AUDIO_MAX_DECAY_MS"]
    assert res["hf_ratio"] >= CONFIG["AUDIO_MIN_HF_RATIO"]


def test_analyze_transient_rejects_slow_decay_sound() -> None:
    sr = 44100
    long_tone = _synthetic_snap(sr, peak_amp=0.22, decay_ms=90.0)
    res = analyze_transient(long_tone, long_tone, sr, noise_floor=0.005, cfg=CONFIG)
    assert res["accepted"] is False
    assert res["reason"].startswith("decay_too_slow")


def test_analyze_transient_rejects_low_frequency_thud() -> None:
    sr = 44100
    n_pre = int(0.04 * sr)
    n_post = int(0.12 * sr)
    t_post = np.arange(n_post) / sr
    low_thud = 0.3 * np.exp(-t_post / 0.015) * np.sin(2 * np.pi * 200.0 * t_post)
    full = np.concatenate([np.zeros(n_pre), low_thud]).astype(np.float32)
    from scipy.signal import sosfilt
    hp = sosfilt(make_highpass_sos(CONFIG["AUDIO_HP_CUTOFF_HZ"], sr), full)
    res = analyze_transient(hp, full, sr, noise_floor=0.005, cfg=CONFIG)
    assert res["accepted"] is False


def test_analyze_transient_rejects_quiet_sound() -> None:
    sr = 44100
    quiet = _synthetic_snap(sr, peak_amp=0.01, decay_ms=8.0)
    res = analyze_transient(quiet, quiet, sr, noise_floor=0.005, cfg=CONFIG)
    assert res["accepted"] is False
    assert res["reason"].startswith("too_quiet")


def test_audio_snap_detector_streams_blocks_and_emits_event() -> None:
    sr = 44100
    block = 512
    det = AudioSnapDetector(sr, CONFIG)

    # Feed 0.3s of quiet noise, then a snap burst, then 0.2s of silence
    rng = np.random.default_rng(0)
    silence = (rng.normal(0, 0.002, int(0.3 * sr))).astype(np.float32)
    snap = _synthetic_snap(sr, peak_amp=0.25, decay_ms=8.0)
    tail = np.zeros(int(0.2 * sr), dtype=np.float32)
    stream = np.concatenate([silence, snap, tail])

    t = 10.0
    for i in range(0, len(stream) - block, block):
        t += block / sr
        det.process_block(stream[i : i + block], t)

    events = det.pop_events()
    assert len(events) >= 1
    assert events[0]["accepted"] is True
    assert 10.25 < events[0]["timestamp_s"] < 10.50


def test_evaluate_snap_vision_accepts_touch_then_release() -> None:
    t = 5.0
    history = [
        (t - 0.30, 0.90, 1.90),
        (t - 0.12, 0.30, 1.85),  # Touching just before snap
        (t - 0.04, 0.26, 1.80),
        (t + 0.08, 0.85, 1.35),  # Released after snap
        (t + 0.16, 1.02, 1.30),
    ]
    vis = evaluate_snap_vision(history, t, CONFIG)
    assert vis["accepted"] is True
    assert vis["min_touch"] == pytest.approx(0.26)
    assert vis["max_release"] == pytest.approx(1.02)
    assert vis["delta"] == pytest.approx(0.76)
    assert vis["mid_drop"] == pytest.approx(0.60)


def test_evaluate_snap_vision_rejects_clap_without_touch() -> None:
    t = 5.0
    history = [
        (t - 0.20, 0.95, 1.80),
        (t - 0.05, 0.88, 1.80),
        (t + 0.08, 0.92, 1.80),
    ]
    vis = evaluate_snap_vision(history, t, CONFIG)
    assert vis["accepted"] is False
    assert vis["reason"].startswith("not_touching_before")


def test_evaluate_snap_vision_rejects_missing_hand() -> None:
    vis = evaluate_snap_vision([], 5.0, CONFIG)
    assert vis["accepted"] is False
    assert vis["reason"] == "no_hand_visible"


def test_is_slideshow_window_matches_powerpoint_and_google_slides() -> None:
    assert is_slideshow_window("PowerPoint Slide Show - [Demo.pptx]", "screenClass", True, CONFIG) is True
    assert is_slideshow_window("PowerPoint Presenter View - [Demo.pptx]", "PPTFrameClass", False, CONFIG) is True
    assert is_slideshow_window("Präsentation", "screenClass", True, CONFIG) is True
    assert is_slideshow_window("My Deck - Google Slides - Google Chrome", "Chrome_WidgetWin_1", False, CONFIG) is True
    assert is_slideshow_window("AETHER.pptx — LibreOffice Impress", "SALFRAME", True, CONFIG) is True
    assert is_slideshow_window("Presenting: AETHER_Seminar_Presentation_7_Slides", "SALTMPSUBFRAME", True, CONFIG) is True
    assert is_slideshow_window("", "SALTMPSUBFRAME", True, CONFIG) is True
    assert is_slideshow_window("", "SALFRAME", True, CONFIG) is True
    assert is_slideshow_window("Notes.odt — LibreOffice Writer", "SALFRAME", False, CONFIG) is False
    assert is_slideshow_window("Notes.odt — LibreOffice Writer", "SALFRAME", True, CONFIG) is False
    assert is_slideshow_window("Demo.pptx - PowerPoint", "PPTFrameClass", False, CONFIG) is False
    assert is_slideshow_window("SnapSlide", "Main HighGUI class", False, CONFIG) is False
    assert is_slideshow_window("Untitled - Notepad", "Notepad", False, CONFIG) is False
    assert is_slideshow_window("", "", False, CONFIG) is False
