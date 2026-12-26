"""Audio transient detection for finger snaps using SciPy + sounddevice.

Detection math lives in pure functions (``make_highpass_sos``,
``analyze_transient``) so it can be unit-tested with synthetic waveforms and
no microphone. ``AudioSnapStream`` wraps the live ``sounddevice.InputStream``
on its own audio thread and stamps events with ``time.monotonic()``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading
import time
from typing import Mapping

import numpy as np
from scipy.signal import butter, sosfilt

from snapslide import config


@dataclass(frozen=True, slots=True)
class AudioCandidate:
    """One analyzed sound event from the high-pass transient detector."""

    timestamp_s: float
    accepted: bool
    reason: str
    hp_peak: float
    full_peak: float
    noise_floor: float
    ratio: float
    rise_ms: float
    decay_ms: float
    hf_ratio: float

    def format_metrics(self) -> str:
        return (
            f"hp={self.hp_peak:.3f} full={self.full_peak:.3f} "
            f"noise={self.noise_floor:.3f} ratio={self.ratio:.1f}x "
            f"rise={self.rise_ms:.1f}ms decay={self.decay_ms:.1f}ms "
            f"hf={self.hf_ratio:.2f}"
        )


def make_highpass_sos(
    cutoff_hz: float = config.AUDIO_HP_CUTOFF_HZ,
    sample_rate: int = config.AUDIO_SAMPLE_RATE,
) -> np.ndarray:
    """Create a 2nd-order Butterworth high-pass filter in stable SOS form."""
    return butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")


def analyze_transient(
    hp_window: np.ndarray,
    full_window: np.ndarray,
    sample_rate: int,
    noise_floor: float,
    cfg: Mapping[str, float],
    timestamp_s: float = 0.0,
) -> AudioCandidate:
    """Measure a candidate sound window and decide if it looks like a finger snap."""
    hp = np.asarray(hp_window, dtype=np.float64)
    full = np.asarray(full_window, dtype=np.float64)
    safe_noise = max(float(noise_floor), float(cfg["NOISE_MIN_VALUE"]))

    if hp.size == 0 or full.size == 0:
        return AudioCandidate(
            timestamp_s=timestamp_s,
            accepted=False,
            reason="empty_window",
            hp_peak=0.0,
            full_peak=0.0,
            noise_floor=safe_noise,
            ratio=0.0,
            rise_ms=0.0,
            decay_ms=0.0,
            hf_ratio=0.0,
        )

    hp_abs = np.abs(hp)
    hp_peak = float(np.max(hp_abs))
    full_peak = float(np.max(np.abs(full)))
    ratio = hp_peak / safe_noise

    # Smooth rectified signal so single-sample zero crossings don't distort timing.
    smooth_n = max(1, int(round(cfg["AUDIO_ENV_SMOOTH_MS"] * sample_rate / 1000.0)))
    kernel = np.ones(smooth_n, dtype=np.float64) / smooth_n
    env = np.convolve(hp_abs, kernel, mode="same")
    peak_idx = int(np.argmax(env))
    env_peak = float(env[peak_idx])

    # Rise time: 15% -> 100% of smoothed peak.
    pre_env = env[: peak_idx + 1]
    low_before = np.where(pre_env <= env_peak * 0.15)[0]
    rise_samples = peak_idx - int(low_before[-1]) if low_before.size > 0 else peak_idx
    rise_ms = rise_samples * 1000.0 / sample_rate

    # Decay time: 100% -> 25% of smoothed peak.
    post_env = env[peak_idx:]
    low_after = np.where(post_env <= env_peak * 0.25)[0]
    decay_samples = int(low_after[0]) if low_after.size > 0 else len(post_env)
    decay_ms = decay_samples * 1000.0 / sample_rate

    # High-frequency energy ratio around peak (-5 ms .. +25 ms).
    s_pre = max(0, peak_idx - int(0.005 * sample_rate))
    s_post = min(len(hp), peak_idx + int(0.025 * sample_rate))
    hp_rms = math.sqrt(float(np.mean(hp[s_pre:s_post] ** 2)))
    full_rms = math.sqrt(float(np.mean(full[s_pre:s_post] ** 2)))
    hf_ratio = hp_rms / max(full_rms, 1e-8)

    min_peak = float(cfg["AUDIO_MIN_HP_PEAK"])
    min_ratio = float(cfg["AUDIO_NOISE_RATIO"])
    max_rise = float(cfg["AUDIO_MAX_RISE_MS"])
    max_decay = float(cfg["AUDIO_MAX_DECAY_MS"])
    min_hf = float(cfg["AUDIO_MIN_HF_RATIO"])

    if hp_peak < min_peak:
        accepted, reason = False, f"too_quiet ({hp_peak:.3f} < {min_peak:.3f})"
    elif ratio < min_ratio:
        accepted, reason = False, f"low_ratio ({ratio:.1f}x < {min_ratio:.1f}x)"
    elif rise_ms > max_rise:
        accepted, reason = False, f"rise_too_slow ({rise_ms:.1f}ms > {max_rise:.1f}ms)"
    elif decay_ms > max_decay:
        accepted, reason = False, f"decay_too_slow ({decay_ms:.1f}ms > {max_decay:.1f}ms)"
    elif hf_ratio < min_hf:
        accepted, reason = False, f"low_hf ({hf_ratio:.2f} < {min_hf:.2f})"
    else:
        accepted, reason = True, "ok"

    return AudioCandidate(
        timestamp_s=timestamp_s,
        accepted=accepted,
        reason=reason,
        hp_peak=hp_peak,
        full_peak=full_peak,
        noise_floor=safe_noise,
        ratio=ratio,
        rise_ms=rise_ms,
        decay_ms=decay_ms,
        hf_ratio=hf_ratio,
    )


class AudioSnapDetector:
    """Thread-safe streaming detector fed with mono float32 audio blocks."""

    def __init__(
        self,
        sample_rate: int = config.AUDIO_SAMPLE_RATE,
        cfg: Mapping[str, float] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self._cfg: dict[str, float] = dict(
            cfg if cfg is not None else config.RuntimeSettings().to_audio_config()
        )
        self._sos = make_highpass_sos(self._cfg["AUDIO_HP_CUTOFF_HZ"], sample_rate)
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

        ring_len = int(self._cfg["AUDIO_RING_SEC"] * sample_rate)
        self._hp_ring = np.zeros(ring_len, dtype=np.float32)
        self._full_ring = np.zeros(ring_len, dtype=np.float32)
        self._write_pos = 0
        self._total_samples = 0

        self._pre_samples = int(self._cfg["AUDIO_PRE_PEAK_MS"] * sample_rate / 1000.0)
        self._post_samples = int(self._cfg["AUDIO_POST_PEAK_MS"] * sample_rate / 1000.0)

        self._noise_floor = float(self._cfg["NOISE_INIT_VALUE"])
        self._last_candidate_s = -1e9
        self._pending: dict[str, float | int] | None = None

        self._lock = threading.Lock()
        self._latest_hp_peak = 0.0
        self._latest_full_peak = 0.0
        self._blocks = 0
        self._events: deque[AudioCandidate] = deque(maxlen=64)

    def update_config(self, cfg: Mapping[str, float]) -> None:
        """Hot-update thresholds (e.g. from UI sensitivity slider or calibration)."""
        with self._lock:
            self._cfg.update(cfg)

    def _write_ring(self, ring: np.ndarray, samples: np.ndarray) -> None:
        n = len(samples)
        size = len(ring)
        end = self._write_pos + n
        if end <= size:
            ring[self._write_pos:end] = samples
        else:
            first = size - self._write_pos
            ring[self._write_pos:] = samples[:first]
            ring[: n - first] = samples[first:]

    def _read_slice(self, ring: np.ndarray, end_offset: int, length: int) -> np.ndarray:
        size = len(ring)
        end_idx = (self._write_pos - end_offset) % size
        start_idx = (end_idx - length) % size
        if start_idx < end_idx:
            return ring[start_idx:end_idx].copy()
        return np.concatenate((ring[start_idx:], ring[:end_idx]))

    def process_block(self, mono_samples: np.ndarray, block_end_time_s: float) -> None:
        full = np.asarray(mono_samples, dtype=np.float32)
        if full.ndim > 1:
            full = full[:, 0]
        if full.size == 0:
            return

        hp64, self._zi = sosfilt(self._sos, full.astype(np.float64), zi=self._zi)
        hp = hp64.astype(np.float32)
        block_hp_peak = float(np.max(np.abs(hp)))
        block_full_peak = float(np.max(np.abs(full)))

        with self._lock:
            cfg = self._cfg
            self._write_ring(self._full_ring, full)
            self._write_ring(self._hp_ring, hp)
            self._write_pos = (self._write_pos + len(full)) % len(self._hp_ring)
            self._total_samples += len(full)
            self._blocks += 1
            self._latest_hp_peak = block_hp_peak
            self._latest_full_peak = block_full_peak

            log_floor = cfg["AUDIO_MIN_HP_PEAK"] * cfg["AUDIO_LOG_FLOOR_MULT"]
            if self._pending is None:
                is_loud = block_hp_peak >= max(log_floor, self._noise_floor * 2.5)
                if is_loud and (block_end_time_s - self._last_candidate_s) >= cfg["AUDIO_DEBOUNCE_SEC"]:
                    local_idx = int(np.argmax(np.abs(hp)))
                    from_end = len(full) - 1 - local_idx
                    peak_time_s = block_end_time_s - (from_end / self.sample_rate)
                    self._pending = {
                        "peak_sample": self._total_samples - 1 - from_end,
                        "peak_time_s": peak_time_s,
                        "noise_floor": self._noise_floor,
                        "hp_peak": block_hp_peak,
                    }
                    # Note: debounce is set only after analyzing so tiny rustles
                    # don't accidentally swallow a real snap 100 ms later.
                elif block_hp_peak <= max(self._noise_floor * cfg["NOISE_QUIET_MULT"], log_floor * 0.8):
                    alpha = (
                        cfg["NOISE_ALPHA_UP"]
                        if block_hp_peak > self._noise_floor
                        else cfg["NOISE_ALPHA_DOWN"]
                    )
                    self._noise_floor = max(
                        cfg["NOISE_MIN_VALUE"],
                        (1.0 - alpha) * self._noise_floor + alpha * block_hp_peak,
                    )
            else:
                peak_sample = int(self._pending["peak_sample"])
                if (
                    block_hp_peak > float(self._pending["hp_peak"])
                    and (self._total_samples - peak_sample) < (self._pre_samples + self._post_samples)
                ):
                    local_idx = int(np.argmax(np.abs(hp)))
                    from_end = len(full) - 1 - local_idx
                    self._pending["peak_sample"] = self._total_samples - 1 - from_end
                    self._pending["peak_time_s"] = block_end_time_s - (from_end / self.sample_rate)
                    self._pending["hp_peak"] = block_hp_peak

                samples_since_peak = self._total_samples - int(self._pending["peak_sample"])
                if samples_since_peak >= self._post_samples:
                    window_len = self._pre_samples + self._post_samples
                    end_offset = max(0, samples_since_peak - self._post_samples)
                    hp_win = self._read_slice(self._hp_ring, end_offset, window_len)
                    full_win = self._read_slice(self._full_ring, end_offset, window_len)
                    cand = analyze_transient(
                        hp_window=hp_win,
                        full_window=full_win,
                        sample_rate=self.sample_rate,
                        noise_floor=float(self._pending["noise_floor"]),
                        cfg=cfg,
                        timestamp_s=float(self._pending["peak_time_s"]),
                    )
                    if cand.accepted:
                        self._last_candidate_s = cand.timestamp_s
                    self._events.append(cand)
                    self._pending = None

    def pop_events(self) -> list[AudioCandidate]:
        with self._lock:
            out = list(self._events)
            self._events.clear()
            return out

    def snapshot_meter(self) -> tuple[float, float, float, int]:
        """Return (latest_hp_peak, latest_full_peak, noise_floor, total_blocks)."""
        with self._lock:
            return (
                self._latest_hp_peak,
                self._latest_full_peak,
                max(self._noise_floor, float(self._cfg["NOISE_MIN_VALUE"])),
                self._blocks,
            )


class AudioSnapStream:
    """Resource-managed wrapper around sounddevice.InputStream."""

    def __init__(
        self,
        detector: AudioSnapDetector,
        sample_rate: int = config.AUDIO_SAMPLE_RATE,
        block_size: int = config.AUDIO_BLOCK_SIZE,
    ) -> None:
        self.detector = detector
        self.sample_rate = sample_rate
        self.block_size = block_size
        self._stream = None
        self.device_name: str = "Unavailable"
        self.last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._stream is not None

    def start(self) -> bool:
        """Open default microphone. Returns False (without crashing) if unavailable."""
        if self._stream is not None:
            return True
        self.last_error = None
        try:
            import sounddevice as sd

            default_in = sd.default.device[0]
            if default_in is None or default_in < 0:
                self.device_name = "No microphone found"
                self.last_error = "No default input microphone detected."
                return False

            info = sd.query_devices(default_in)
            self.device_name = str(info.get("name", f"Input #{default_in}"))

            def _cb(indata, frames, time_info, status) -> None:
                self.detector.process_block(indata[:, 0], time.monotonic())

            stream = sd.InputStream(
                channels=1,
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                callback=_cb,
            )
            stream.start()
            self._stream = stream
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.device_name = "Unavailable"
            self._stream = None
            return False

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

    def __enter__(self) -> AudioSnapStream:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
