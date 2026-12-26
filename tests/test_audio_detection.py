"""Unit tests for snapslide.audio_detection (no microphone needed)."""

from __future__ import annotations

import numpy as np

from snapslide import config
from snapslide.audio_detection import (
    AudioSnapDetector,
    analyze_transient,
    make_highpass_sos,
)
from scipy.signal import sosfilt


def _make_snap_waveform(sr: int = 44100, peak: float = 0.2, decay_ms: float = 6.0) -> np.ndarray:
    pre = np.zeros(int(0.04 * sr), dtype=np.float32)
    t = np.arange(int(0.12 * sr)) / sr
    burst = (peak * np.exp(-t / (decay_ms / 1000.0)) * np.sin(2 * np.pi * 3200.0 * t)).astype(np.float32)
    return np.concatenate([pre, burst])


def test_analyze_transient_accepts_sharp_snap() -> None:
    cfg = config.RuntimeSettings().to_audio_config()
    wav = _make_snap_waveform(peak=0.18, decay_ms=6.0)
    cand = analyze_transient(wav, wav, 44100, 0.001, cfg, timestamp_s=12.5)
    assert cand.accepted is True
    assert cand.reason == "ok"
    assert cand.timestamp_s == 12.5


def test_analyze_transient_rejects_slow_speech_like_sound() -> None:
    cfg = config.RuntimeSettings().to_audio_config()
    sr = 44100
    t = np.arange(int(0.16 * sr)) / sr
    # Slow attack and low 250 Hz fundamental
    env = np.sin(np.pi * t / t[-1]) ** 2
    full = (0.25 * env * np.sin(2 * np.pi * 250.0 * t)).astype(np.float32)
    hp = sosfilt(make_highpass_sos(cfg["AUDIO_HP_CUTOFF_HZ"], sr), full)
    cand = analyze_transient(hp, full, sr, 0.002, cfg)
    assert cand.accepted is False


def test_detector_streaming_and_hot_config_update() -> None:
    settings = config.RuntimeSettings(audio_min_hp_peak=0.05)
    det = AudioSnapDetector(44100, settings.to_audio_config())
    # Raise sensitivity via hot update so a 0.04 snap passes
    settings.audio_min_hp_peak = 0.02
    det.update_config(settings.to_audio_config())

    rng = np.random.default_rng(7)
    stream = np.concatenate([
        rng.normal(0, 0.001, int(0.25 * 44100)).astype(np.float32),
        _make_snap_waveform(peak=0.06, decay_ms=5.0),
        np.zeros(int(0.2 * 44100), dtype=np.float32),
    ])
    t = 5.0
    for i in range(0, len(stream) - 512, 512):
        t += 512 / 44100
        det.process_block(stream[i : i + 512], t)

    events = det.pop_events()
    assert len(events) >= 1
    assert events[0].accepted is True


def test_detector_rustle_does_not_block_real_snap_100ms_later() -> None:
    settings = config.RuntimeSettings(audio_min_hp_peak=0.025)
    det = AudioSnapDetector(44100, settings.to_audio_config())
    sr = 44100

    # Small soft tick below threshold followed 100 ms later by a real snap.
    tick = _make_snap_waveform(sr, peak=0.018, decay_ms=4.0)
    gap = np.zeros(int(0.03 * sr), dtype=np.float32)
    real_snap = _make_snap_waveform(sr, peak=0.08, decay_ms=5.0)
    tail = np.zeros(int(0.10 * sr), dtype=np.float32)
    stream = np.concatenate([tick, gap, real_snap, tail])

    t = 1.0
    for i in range(0, len(stream) - 512, 512):
        t += 512 / sr
        det.process_block(stream[i : i + 512], t)

    events = det.pop_events()
    assert any(ev.accepted for ev in events), f"Expected real snap to pass, got: {events}"
