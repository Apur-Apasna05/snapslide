"""Snap your fingers to advance slides (Windows) — Step 3: Slide Control.

How it works:
1. Microphone listens continuously on a background audio thread using
   sounddevice and a 2nd-order high-pass filter (removes hum and most speech).
2. When a loud sound occurs, we capture a short window around its peak and
   measure peak loudness, ratio above background noise, rise time, decay time,
   and high-frequency energy ratio.
3. If the sound looks like a sharp snap, we confirm with the webcam (MediaPipe
   HandLandmarker) that thumb tip (4) and middle fingertip (12) were touching
   just before the sound and separated just after (early exit as soon as both
   are seen for low latency).
4. Both audio and video share time.monotonic() so timestamps line up directly.
5. Presses Right Arrow ONLY when PowerPoint Slide Show (screenClass / title) or
   Google Slides is the active window, without stealing focus from it.

Run with the Python 3.11 virtual environment:
    .\\.venv\\Scripts\\python.exe snap_next.py

Press F5 in PowerPoint, snap your fingers near the camera, and press Q in the
preview window (or Ctrl+C in the terminal) to quit.
"""

from collections import deque
import ctypes
import math
import os
import sys
import threading
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import pygetwindow as gw
from scipy.signal import butter, sosfilt
import sounddevice as sd

# ---------------------------------------------------------------------------
# CONFIG: all tunable settings and thresholds live in this single section.
# ---------------------------------------------------------------------------
CONFIG = {
    # --- Slide control (Step 3: ON by default, strictly presentation-only) ---
    "ENABLE_SLIDE_KEYS": True,   # Sends Right Arrow only to active presentations
    "SHOW_PREVIEW_WINDOW": True, # Preview window never grabs focus after startup
    "POWERPOINT_SLIDESHOW_CLASSES": ("screenClass",),  # Native PPT Slide Show class
    "LIBREOFFICE_FRAME_CLASSES": ("SALFRAME", "SALTMPSUBFRAME"),  # LibreOffice Impress F5 classes
    "SLIDESHOW_TITLE_KEYWORDS": (
        "Slide Show",
        "Presenter View",
        "Presenting:",
        "Google Slides",
        "LibreOffice Impress",
    ),
    "DEBUG_LOG_FILE": "snapslide_debug.log",  # Plain-text stage log (no audio/video)

    # --- Audio stream ---
    "AUDIO_SAMPLE_RATE": 44100,
    "AUDIO_BLOCK_SIZE": 512,     # ~11.6 ms per audio block
    "AUDIO_RING_SEC": 0.6,       # Rolling audio buffer kept in RAM (never saved)

    # --- Audio transient filter & thresholds (tuned from snapslide_debug.log) ---
    "AUDIO_HP_CUTOFF_HZ": 1800.0,    # High-pass cutoff: cuts rumble & most vowels
    "AUDIO_MIN_HP_PEAK": 0.028,      # Real snaps measured 0.032-0.068 (noise=0.001)
    "AUDIO_NOISE_RATIO": 3.5,        # Peak must be this many x above background noise
    "AUDIO_LOG_FLOOR_MULT": 0.6,     # Log rejected sounds down to 0.6x MIN_HP_PEAK
    "AUDIO_ENV_SMOOTH_MS": 2.0,      # Envelope smoothing window for rise/decay timing
    "AUDIO_PRE_PEAK_MS": 40.0,       # Audio kept before the peak
    "AUDIO_POST_PEAK_MS": 120.0,     # Audio kept after the peak to measure decay
    "AUDIO_MAX_RISE_MS": 10.0,       # Real snaps: 1.8-2.7 ms; talking: 28-40 ms
    "AUDIO_MAX_DECAY_MS": 25.0,      # Real snaps: 1.7-2.0 ms; speech/echo lasts longer
    "AUDIO_MIN_HF_RATIO": 0.30,      # Real snaps: 0.34-0.54; talking: 0.09-0.29
    "AUDIO_DEBOUNCE_SEC": 0.25,      # Min gap between separate audio candidates
    "AUDIO_METER_PRINT_SEC": 1.5,    # Periodic mic heartbeat interval (0 = off)

    # --- Adaptive background noise floor ---
    "NOISE_INIT_VALUE": 0.008,       # Starting high-passed block peak estimate
    "NOISE_MIN_VALUE": 0.001,        # Floor prevents division by near-zero in silence
    "NOISE_QUIET_MULT": 2.5,         # Blocks below 2.5x noise update the baseline
    "NOISE_ALPHA_UP": 0.02,          # Adapt slowly upward so speech doesn't hide snaps
    "NOISE_ALPHA_DOWN": 0.08,        # Adapt faster downward when room gets quiet

    # --- Vision confirmation (all distances divided by palm size 0 -> 9) ---
    "TOUCH_RATIO": 0.48,             # Thumb-middle tip distance <= this means touching
    "RELEASE_RATIO": 0.68,           # Thumb-middle tip distance >= this means separated
    "MIN_SEPARATION_DELTA": 0.20,    # Release must open by at least this much vs touch
    "TOUCH_LOOKBACK_SEC": 0.55,      # Look for touch starting this far before sound
    "TOUCH_GRACE_SEC": 0.05,         # Allow small A/V offset just after sound
    "RELEASE_WINDOW_SEC": 0.28,      # Wait this long after sound to observe release
    "HAND_HISTORY_SEC": 2.0,         # Seconds of landmark metrics kept in memory
    "COOLDOWN_SEC": 0.8,             # 800 ms cooldown after an accepted snap

    # --- Camera ---
    "CAMERA_INDEXES": (0, 1, 2),
    "CAMERA_WIDTH": 640,
    "CAMERA_HEIGHT": 480,
    "CAMERA_MAX_READ_FAILS": 10,
    "CAMERA_RETRY_DELAY_SEC": 0.05,

    # --- MediaPipe model ---
    "MODEL_PATHS": ("hand_landmarker.task", os.path.join("models", "hand_landmarker.task")),
    "MODEL_URL": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task"
    ),
}


# ---------------------------------------------------------------------------
# Pure Audio Analysis Functions (testable without a microphone)
# ---------------------------------------------------------------------------

def make_highpass_sos(cutoff_hz=CONFIG["AUDIO_HP_CUTOFF_HZ"], sample_rate=CONFIG["AUDIO_SAMPLE_RATE"]):
    """Create a 2nd-order Butterworth high-pass filter in stable SOS form."""
    return butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")


def analyze_transient(hp_window, full_window, sample_rate, noise_floor, cfg=CONFIG):
    """Measure a candidate sound window and decide if it looks like a finger snap.

    Returns a dict with:
        accepted (bool), reason (str), hp_peak, full_peak, noise_floor,
        ratio, rise_ms, decay_ms, hf_ratio
    """
    hp = np.asarray(hp_window, dtype=np.float64)
    full = np.asarray(full_window, dtype=np.float64)
    if hp.size == 0 or full.size == 0:
        return {
            "accepted": False,
            "reason": "empty_window",
            "hp_peak": 0.0,
            "full_peak": 0.0,
            "noise_floor": float(noise_floor),
            "ratio": 0.0,
            "rise_ms": 0.0,
            "decay_ms": 0.0,
            "hf_ratio": 0.0,
        }

    hp_abs = np.abs(hp)
    hp_peak = float(np.max(hp_abs))
    full_peak = float(np.max(np.abs(full)))
    safe_noise = max(float(noise_floor), cfg["NOISE_MIN_VALUE"])
    ratio = hp_peak / safe_noise

    # Smooth the rectified high-passed signal so zero-crossings don't fake decay.
    smooth_n = max(1, int(round(cfg["AUDIO_ENV_SMOOTH_MS"] * sample_rate / 1000.0)))
    kernel = np.ones(smooth_n, dtype=np.float64) / smooth_n
    env = np.convolve(hp_abs, kernel, mode="same")
    peak_idx = int(np.argmax(env))
    env_peak = float(env[peak_idx])

    # Rise time: from last sample before peak <= 15% of peak up to the peak.
    rise_thresh = env_peak * 0.15
    pre_env = env[: peak_idx + 1]
    low_before = np.where(pre_env <= rise_thresh)[0]
    if low_before.size > 0:
        rise_samples = peak_idx - int(low_before[-1])
    else:
        rise_samples = peak_idx
    rise_ms = rise_samples * 1000.0 / sample_rate

    # Decay time: from peak until first sample <= 25% of peak.
    decay_thresh = env_peak * 0.25
    post_env = env[peak_idx:]
    low_after = np.where(post_env <= decay_thresh)[0]
    if low_after.size > 0:
        decay_samples = int(low_after[0])
    else:
        decay_samples = len(post_env)  # Did not decay inside capture window
    decay_ms = decay_samples * 1000.0 / sample_rate

    # High-frequency energy ratio around the peak (-5 ms .. +25 ms).
    s_pre = max(0, peak_idx - int(0.005 * sample_rate))
    s_post = min(len(hp), peak_idx + int(0.025 * sample_rate))
    hp_rms = math.sqrt(float(np.mean(hp[s_pre:s_post] ** 2)))
    full_rms = math.sqrt(float(np.mean(full[s_pre:s_post] ** 2)))
    hf_ratio = hp_rms / max(full_rms, 1e-8)

    # Check thresholds in order and report the first failure clearly.
    if hp_peak < cfg["AUDIO_MIN_HP_PEAK"]:
        reason = f"too_quiet ({hp_peak:.3f} < {cfg['AUDIO_MIN_HP_PEAK']:.3f})"
        accepted = False
    elif ratio < cfg["AUDIO_NOISE_RATIO"]:
        reason = f"low_ratio ({ratio:.1f}x < {cfg['AUDIO_NOISE_RATIO']:.1f}x)"
        accepted = False
    elif rise_ms > cfg["AUDIO_MAX_RISE_MS"]:
        reason = f"rise_too_slow ({rise_ms:.1f}ms > {cfg['AUDIO_MAX_RISE_MS']:.1f}ms)"
        accepted = False
    elif decay_ms > cfg["AUDIO_MAX_DECAY_MS"]:
        reason = f"decay_too_slow ({decay_ms:.1f}ms > {cfg['AUDIO_MAX_DECAY_MS']:.1f}ms)"
        accepted = False
    elif hf_ratio < cfg["AUDIO_MIN_HF_RATIO"]:
        reason = f"low_hf ({hf_ratio:.2f} < {cfg['AUDIO_MIN_HF_RATIO']:.2f})"
        accepted = False
    else:
        reason = "ok"
        accepted = True

    return {
        "accepted": accepted,
        "reason": reason,
        "hp_peak": hp_peak,
        "full_peak": full_peak,
        "noise_floor": safe_noise,
        "ratio": ratio,
        "rise_ms": rise_ms,
        "decay_ms": decay_ms,
        "hf_ratio": hf_ratio,
    }


def format_audio_metrics(result):
    """Compact one-line summary of measured audio values."""
    return (
        f"hp={result['hp_peak']:.3f} full={result['full_peak']:.3f} "
        f"noise={result['noise_floor']:.3f} ratio={result['ratio']:.1f}x "
        f"rise={result['rise_ms']:.1f}ms decay={result['decay_ms']:.1f}ms "
        f"hf={result['hf_ratio']:.2f}"
    )


class AudioSnapDetector:
    """Thread-safe streaming audio detector fed by a sounddevice InputStream."""

    def __init__(self, sample_rate=CONFIG["AUDIO_SAMPLE_RATE"], cfg=CONFIG):
        self.sample_rate = sample_rate
        self.cfg = cfg
        self.sos = make_highpass_sos(cfg["AUDIO_HP_CUTOFF_HZ"], sample_rate)
        # Keep filter state across blocks so there are no clicks at block edges.
        self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)

        ring_len = int(cfg["AUDIO_RING_SEC"] * sample_rate)
        self.hp_ring = np.zeros(ring_len, dtype=np.float32)
        self.full_ring = np.zeros(ring_len, dtype=np.float32)
        self.write_pos = 0
        self.total_samples = 0

        self.pre_samples = int(cfg["AUDIO_PRE_PEAK_MS"] * sample_rate / 1000.0)
        self.post_samples = int(cfg["AUDIO_POST_PEAK_MS"] * sample_rate / 1000.0)

        self.noise_floor = cfg["NOISE_INIT_VALUE"]
        self.last_candidate_s = -1e9
        self.pending = None  # Dict while waiting to collect post-peak decay samples

        # Live meter values read by the UI/preview loop
        self.lock = threading.Lock()
        self.latest_hp_peak = 0.0
        self.latest_full_peak = 0.0
        self.interval_max_hp = 0.0
        self.interval_max_full = 0.0
        self.latest_noise = self.noise_floor
        self.audio_blocks = 0
        self.events = deque(maxlen=50)

    def _write_ring(self, ring, samples):
        n = len(samples)
        size = len(ring)
        end = self.write_pos + n
        if end <= size:
            ring[self.write_pos:end] = samples
        else:
            first = size - self.write_pos
            ring[self.write_pos:] = samples[:first]
            ring[: n - first] = samples[first:]

    def _read_slice(self, ring, end_offset_from_now, length):
        """Read `length` samples ending `end_offset_from_now` samples ago."""
        size = len(ring)
        end_idx = (self.write_pos - end_offset_from_now) % size
        start_idx = (end_idx - length) % size
        if start_idx < end_idx:
            return ring[start_idx:end_idx].copy()
        return np.concatenate((ring[start_idx:], ring[:end_idx]))

    def process_block(self, mono_samples, block_end_time_s):
        """Process one mono float32 block (called from the audio thread or tests)."""
        full = np.asarray(mono_samples, dtype=np.float32)
        if full.ndim > 1:
            full = full[:, 0]
        if full.size == 0:
            return

        hp, self.zi = sosfilt(self.sos, full.astype(np.float64), zi=self.zi)
        hp = hp.astype(np.float32)

        block_hp_peak = float(np.max(np.abs(hp)))
        block_full_peak = float(np.max(np.abs(full)))

        with self.lock:
            self._write_ring(self.full_ring, full)
            self._write_ring(self.hp_ring, hp)
            self.write_pos = (self.write_pos + len(full)) % len(self.hp_ring)
            self.total_samples += len(full)
            self.audio_blocks += 1
            self.latest_hp_peak = block_hp_peak
            self.latest_full_peak = block_full_peak
            if block_hp_peak > self.interval_max_hp:
                self.interval_max_hp = block_hp_peak
            if block_full_peak > self.interval_max_full:
                self.interval_max_full = block_full_peak

            # If no event is currently waiting for its post-peak tail, check trigger.
            log_floor = self.cfg["AUDIO_MIN_HP_PEAK"] * self.cfg["AUDIO_LOG_FLOOR_MULT"]
            if self.pending is None:
                is_loud = block_hp_peak >= max(log_floor, self.noise_floor * 2.5)
                if is_loud and (block_end_time_s - self.last_candidate_s) >= self.cfg["AUDIO_DEBOUNCE_SEC"]:
                    local_peak_offset = int(np.argmax(np.abs(hp)))
                    samples_from_end = len(full) - 1 - local_peak_offset
                    peak_time_s = block_end_time_s - (samples_from_end / self.sample_rate)
                    self.pending = {
                        "peak_sample": self.total_samples - 1 - samples_from_end,
                        "peak_time_s": peak_time_s,
                        "noise_floor": self.noise_floor,
                        "hp_peak": block_hp_peak,
                    }
                    self.last_candidate_s = peak_time_s
                elif block_hp_peak <= max(self.noise_floor * self.cfg["NOISE_QUIET_MULT"], log_floor * 0.8):
                    # Quiet block: update background noise floor asymmetrically.
                    alpha = (
                        self.cfg["NOISE_ALPHA_UP"]
                        if block_hp_peak > self.noise_floor
                        else self.cfg["NOISE_ALPHA_DOWN"]
                    )
                    self.noise_floor = max(
                        self.cfg["NOISE_MIN_VALUE"],
                        (1.0 - alpha) * self.noise_floor + alpha * block_hp_peak,
                    )
            else:
                # If a slightly louder peak happens within 40 ms of trigger, track it.
                if (
                    block_hp_peak > self.pending["hp_peak"]
                    and (self.total_samples - self.pending["peak_sample"]) < self.pre_samples
                ):
                    local_peak_offset = int(np.argmax(np.abs(hp)))
                    samples_from_end = len(full) - 1 - local_peak_offset
                    self.pending["peak_sample"] = self.total_samples - 1 - samples_from_end
                    self.pending["peak_time_s"] = block_end_time_s - (samples_from_end / self.sample_rate)
                    self.pending["hp_peak"] = block_hp_peak

                # Once enough post-peak audio arrived, evaluate the full transient shape.
                samples_since_peak = self.total_samples - self.pending["peak_sample"]
                if samples_since_peak >= self.post_samples:
                    window_len = self.pre_samples + self.post_samples
                    end_offset = max(0, samples_since_peak - self.post_samples)
                    hp_win = self._read_slice(self.hp_ring, end_offset, window_len)
                    full_win = self._read_slice(self.full_ring, end_offset, window_len)
                    result = analyze_transient(
                        hp_win,
                        full_win,
                        self.sample_rate,
                        self.pending["noise_floor"],
                        self.cfg,
                    )
                    result["timestamp_s"] = self.pending["peak_time_s"]
                    self.events.append(result)
                    self.pending = None

            self.latest_noise = self.noise_floor

    def callback(self, indata, frames, time_info, status):
        """sounddevice InputStream callback (runs on the audio thread)."""
        self.process_block(indata[:, 0], time.monotonic())

    def pop_events(self):
        """Return and clear all finished audio transient events."""
        with self.lock:
            items = list(self.events)
            self.events.clear()
            return items

    def snapshot_meter(self, reset_interval=False):
        """Return latest live mic metrics (and peak since last reset if requested)."""
        with self.lock:
            noise = max(self.latest_noise, self.cfg["NOISE_MIN_VALUE"])
            max_hp = self.interval_max_hp
            max_full = self.interval_max_full
            if reset_interval:
                self.interval_max_hp = 0.0
                self.interval_max_full = 0.0
            return {
                "hp_peak": self.latest_hp_peak,
                "full_peak": self.latest_full_peak,
                "interval_max_hp": max_hp,
                "interval_max_full": max_full,
                "noise": noise,
                "ratio": self.latest_hp_peak / noise,
                "interval_ratio": max_hp / noise,
                "blocks": self.audio_blocks,
            }


# ---------------------------------------------------------------------------
# Pure Vision Confirmation Functions (testable without a webcam)
# ---------------------------------------------------------------------------

def _dist_2d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def hand_metrics(hand, width, height):
    """Compute scale-invariant finger metrics normalized by palm size (0 -> 9).

    Returns (pinch_ratio, mid_wrist_ratio, palm_size_px).
    """
    pts = [(lm.x * width, lm.y * height) for lm in hand]
    palm = math.hypot(pts[0][0] - pts[9][0], pts[0][1] - pts[9][1]) + 1e-6
    pinch = math.hypot(pts[4][0] - pts[12][0], pts[4][1] - pts[12][1]) / palm
    mid_wrist = math.hypot(pts[12][0] - pts[0][0], pts[12][1] - pts[0][1]) / palm
    return float(pinch), float(mid_wrist), float(palm)


def evaluate_snap_vision(history, sound_time_s, cfg=CONFIG):
    """Check if thumb & middle fingertips touched just before sound_time_s
    and separated just after.

    history: sequence of (timestamp_s, pinch_ratio, mid_wrist_ratio).
    Returns a dict with accepted (bool), reason (str), and measured values.
    """
    before = [
        (ft, pinch, mw)
        for ft, pinch, mw in history
        if (sound_time_s - cfg["TOUCH_LOOKBACK_SEC"]) <= ft <= (sound_time_s + cfg["TOUCH_GRACE_SEC"])
    ]
    after = [
        (ft, pinch, mw)
        for ft, pinch, mw in history
        if sound_time_s < ft <= (sound_time_s + cfg["RELEASE_WINDOW_SEC"] + 0.05)
    ]

    if not before and not after:
        return {
            "accepted": False,
            "reason": "no_hand_visible",
            "min_touch": None,
            "max_release": None,
            "delta": None,
            "mid_drop": None,
            "frames_before": 0,
            "frames_after": 0,
        }

    min_touch = min((p for _, p, _ in before), default=None)
    max_release = max((p for _, p, _ in after), default=None)

    # Diagnostic only: positive means middle tip moved closer to wrist after snap.
    max_mw_before = max((mw for _, _, mw in before), default=None)
    min_mw_after = min((mw for _, _, mw in after), default=None)
    mid_drop = (
        (max_mw_before - min_mw_after)
        if (max_mw_before is not None and min_mw_after is not None)
        else None
    )

    if min_touch is None:
        return {
            "accepted": False,
            "reason": "no_hand_before_sound",
            "min_touch": None,
            "max_release": max_release,
            "delta": None,
            "mid_drop": mid_drop,
            "frames_before": len(before),
            "frames_after": len(after),
        }
    if max_release is None:
        return {
            "accepted": False,
            "reason": "no_hand_after_sound",
            "min_touch": min_touch,
            "max_release": None,
            "delta": None,
            "mid_drop": mid_drop,
            "frames_before": len(before),
            "frames_after": len(after),
        }

    delta = max_release - min_touch
    if min_touch > cfg["TOUCH_RATIO"]:
        reason = f"not_touching_before (min={min_touch:.2f} > {cfg['TOUCH_RATIO']:.2f})"
        accepted = False
    elif max_release < cfg["RELEASE_RATIO"]:
        reason = f"no_release_after (max={max_release:.2f} < {cfg['RELEASE_RATIO']:.2f})"
        accepted = False
    elif delta < cfg["MIN_SEPARATION_DELTA"]:
        reason = f"separation_too_small (delta={delta:.2f} < {cfg['MIN_SEPARATION_DELTA']:.2f})"
        accepted = False
    else:
        reason = "ok"
        accepted = True

    return {
        "accepted": accepted,
        "reason": reason,
        "min_touch": min_touch,
        "max_release": max_release,
        "delta": delta,
        "mid_drop": mid_drop,
        "frames_before": len(before),
        "frames_after": len(after),
    }


def format_vision_metrics(v):
    mt = f"{v['min_touch']:.2f}" if v["min_touch"] is not None else "none"
    mr = f"{v['max_release']:.2f}" if v["max_release"] is not None else "none"
    dl = f"{v['delta']:.2f}" if v["delta"] is not None else "none"
    md = f"{v['mid_drop']:+.2f}" if v["mid_drop"] is not None else "none"
    fb = v.get("frames_before", 0)
    fa = v.get("frames_after", 0)
    return f"touch_min={mt} rel_max={mr} delta={dl} mid_drop={md} frames=({fb} before, {fa} after)"


_log_fp = None


def init_stage_log(path=CONFIG["DEBUG_LOG_FILE"]):
    """Open a fresh plain-text log file for stage diagnostics (no audio/video)."""
    global _log_fp
    try:
        _log_fp = open(path, "w", encoding="utf-8", buffering=1)
        log_stage("SESSION", f"Started SnapSlide log at {path} (Python {sys.version.split()[0]})")
    except OSError as exc:
        _log_fp = None
        print(f"[LOG] Could not open {path}: {exc}")


def close_stage_log():
    global _log_fp
    if _log_fp is not None:
        _log_fp.close()
        _log_fp = None


def log_stage(stage, message):
    """Print and record a timestamped diagnostic line for one pipeline stage."""
    ts = time.strftime("%H:%M:%S")
    ms = int((time.time() % 1) * 1000)
    line = f"[{ts}.{ms:03d}] [{stage}] {message}"
    print(line, flush=True)
    if _log_fp is not None:
        _log_fp.write(line + "\n")


# ---------------------------------------------------------------------------
# Camera, Model & Slide Control Helpers
# ---------------------------------------------------------------------------

def find_or_download_model():
    """Return path to hand_landmarker.task, downloading it if missing."""
    for path in CONFIG["MODEL_PATHS"]:
        if os.path.isfile(path):
            return path

    target = CONFIG["MODEL_PATHS"][0]
    print(f"Downloading hand model to {target}...")
    urllib.request.urlretrieve(CONFIG["MODEL_URL"], target)
    return target


def open_camera():
    """Try CAP_DSHOW and CAP_MSMF across indexes 0-2 and verify a real frame read."""
    backends = (
        ("CAP_DSHOW", cv2.CAP_DSHOW),
        ("CAP_MSMF", cv2.CAP_MSMF),
    )
    attempts = []

    for index in CONFIG["CAMERA_INDEXES"]:
        for backend_name, backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                attempts.append(f"index={index} {backend_name}: failed to open")
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["CAMERA_WIDTH"])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["CAMERA_HEIGHT"])
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                print(f"[Camera] Opened index={index} using {backend_name} ({w}x{h}).")
                return cap, index, backend_name

            attempts.append(f"index={index} {backend_name}: opened, but read() returned no frame")
            cap.release()

    details = "\n  - ".join(attempts)
    raise RuntimeError(
        "No working camera found after trying:\n"
        f"  - {details}\n\n"
        "How to fix:\n"
        "  1. Close apps that may be using the webcam (Zoom, Teams, Camera app, browser tabs).\n"
        "  2. Check Windows Settings -> Privacy & security -> Camera -> "
        "'Let desktop apps access your camera'.\n"
        "  3. If using a USB webcam, unplug and replug it, then try again."
    )


def _is_window_fullscreen(hwnd):
    """Return True if Win32 hwnd covers its entire monitor (handles multi-monitor)."""
    try:
        user32 = ctypes.windll.user32

        class RECT(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                        ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_ulong), ("rcMonitor", RECT),
                        ("rcWork", RECT), ("dwFlags", ctypes.c_ulong)]

        win_rect = RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(win_rect)):
            return False
        monitor = user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)
        if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            return False
        m = info.rcMonitor
        return (
            win_rect.left <= m.left + 8
            and win_rect.top <= m.top + 8
            and win_rect.right >= m.right - 8
            and win_rect.bottom >= m.bottom - 8
        )
    except Exception:
        return False


def get_active_window_info():
    """Return (title, win32_class_name, is_fullscreen) of the focused window."""
    title = ""
    win_class = ""
    is_fullscreen = False
    try:
        title = gw.getActiveWindowTitle() or ""
    except Exception:
        title = ""

    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if hwnd:
                buf = ctypes.create_unicode_buffer(256)
                user32.GetClassNameW(hwnd, buf, 256)
                win_class = buf.value
                is_fullscreen = _is_window_fullscreen(hwnd)
        except Exception:
            win_class = ""
            is_fullscreen = False

    return title, win_class, is_fullscreen


def is_slideshow_window(title, win_class="", is_fullscreen=False, cfg=CONFIG):
    """True for PowerPoint Slide Show, Google Slides, or LibreOffice Impress."""
    if win_class in cfg["POWERPOINT_SLIDESHOW_CLASSES"]:
        return True
    lower_title = (title or "").lower()
    if any(keyword.lower() in lower_title for keyword in cfg["SLIDESHOW_TITLE_KEYWORDS"]):
        return True
    # LibreOffice Impress F5 fullscreen slideshow uses SALTMPSUBFRAME (or blank SALFRAME).
    if win_class == "SALTMPSUBFRAME" and is_fullscreen:
        return True
    if win_class in cfg["LIBREOFFICE_FRAME_CLASSES"] and is_fullscreen and not lower_title:
        return True
    return False


def next_slide():
    """Press Right Arrow only when a supported presentation window is focused."""
    title, win_class, is_fullscreen = get_active_window_info()
    if is_slideshow_window(title, win_class, is_fullscreen, CONFIG):
        # Zero pause keeps latency minimal; avoids corner failsafe crash during F5.
        pyautogui.PAUSE = 0.0
        pyautogui.FAILSAFE = False
        pyautogui.press("right")
        return True, f"Next Slide -> {title or win_class}"
    return False, (
        f"Ignored (active window is not a slideshow: title={title!r}, "
        f"class={win_class!r}, fullscreen={is_fullscreen})"
    )


def draw_hud(frame, status, meter, latest_pinch, latest_mid_wrist, active_is_slideshow):
    """Draw compact live mic meter and hand metrics onto the preview frame."""
    h, w = frame.shape[:2]
    # Dark header band for readable text in any room lighting
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (min(w - 8, 590), 96), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(frame, status[:62], (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"Mic hp={meter['hp_peak']:.3f}  noise={meter['noise']:.3f}  "
        f"ratio={meter['ratio']:4.1f}x  (min={CONFIG['AUDIO_MIN_HP_PEAK']:.3f})",
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    # Small horizontal mic bar (scales 0 -> 0.20)
    bar_x, bar_y, bar_w, bar_h = 16, 62, 220, 10
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)
    fill_w = int(min(1.0, meter["hp_peak"] / 0.20) * bar_w)
    bar_color = (0, 220, 120) if meter["hp_peak"] >= CONFIG["AUDIO_MIN_HP_PEAK"] else (180, 180, 180)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
    thresh_x = bar_x + int(min(1.0, CONFIG["AUDIO_MIN_HP_PEAK"] / 0.20) * bar_w)
    cv2.line(frame, (thresh_x, bar_y - 2), (thresh_x, bar_y + bar_h + 2), (0, 180, 255), 2)

    hand_text = (
        f"Pinch={latest_pinch:.2f} (touch<={CONFIG['TOUCH_RATIO']:.2f})  Mid-Wrist={latest_mid_wrist:.2f}"
        if latest_pinch is not None
        else "No hand detected"
    )
    cv2.putText(frame, hand_text, (250, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 200), 1, cv2.LINE_AA)
    if CONFIG["ENABLE_SLIDE_KEYS"]:
        target_text = "Slideshow: FOCUSED" if active_is_slideshow else "Slideshow: click PPT & press F5"
        target_color = (120, 255, 120) if active_is_slideshow else (180, 200, 255)
    else:
        target_text = "Keys: OFF"
        target_color = (180, 180, 180)
    cv2.putText(
        frame,
        f"{target_text}   |   Press Q to quit",
        (16, 89),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        target_color,
        1,
        cv2.LINE_AA,
    )


def main():
    init_stage_log(CONFIG["DEBUG_LOG_FILE"])
    log_stage("INFO", f"Python: {sys.version.split()[0]} ({sys.executable})")
    model_path = find_or_download_model()
    log_stage("INFO", f"Model: {model_path}")

    try:
        camera, cam_index, backend_name = open_camera()
    except RuntimeError as exc:
        log_stage("ERROR", str(exc))
        close_stage_log()
        return 1

    # Show which microphone sounddevice is using by default.
    try:
        default_in = sd.default.device[0]
        dev_info = sd.query_devices(default_in)
        log_stage(
            "STAGE 1 MIC",
            f"Device #{default_in}: {dev_info['name']} ({CONFIG['AUDIO_SAMPLE_RATE']} Hz)",
        )
    except Exception as exc:
        log_stage("STAGE 1 MIC", f"Could not query default device: {exc}")

    with open(model_path, "rb") as f:
        model_bytes = f.read()

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )

    audio_detector = AudioSnapDetector(CONFIG["AUDIO_SAMPLE_RATE"], CONFIG)
    pending_vision = deque()  # Audio-accepted snap events waiting for camera release window
    history = deque()         # (monotonic_time_s, pinch_ratio, mid_wrist_ratio)

    status = f"Ready (cam {cam_index} / {backend_name})"
    last_slide_s = -1e9
    last_ts_ms = -1
    last_meter_print_s = time.monotonic()
    last_slideshow_state = None
    read_failures = 0
    start_s = time.monotonic()
    latest_pinch = None
    latest_mid_wrist = None

    try:
        if CONFIG["SHOW_PREVIEW_WINDOW"]:
            # Create the window once so updating frames never steals focus from PowerPoint.
            cv2.namedWindow("SnapSlide", cv2.WINDOW_NORMAL)

        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector, \
                sd.InputStream(
                    channels=1,
                    samplerate=CONFIG["AUDIO_SAMPLE_RATE"],
                    blocksize=CONFIG["AUDIO_BLOCK_SIZE"],
                    callback=audio_detector.callback,
                ):
            print("[Mic] Audio stream started.")
            print(
                "[Mode] Slide keys are "
                f"{'ON (PowerPoint Slide Show / Google Slides only)' if CONFIG['ENABLE_SLIDE_KEYS'] else 'OFF'}."
            )
            print("Open PowerPoint, press F5, keep your hand visible to the webcam, and snap!\n")

            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    read_failures += 1
                    if read_failures >= CONFIG["CAMERA_MAX_READ_FAILS"]:
                        print(
                            f"\nERROR: Camera {cam_index} ({backend_name}) failed to read "
                            f"{read_failures} frames in a row.",
                            file=sys.stderr,
                        )
                        return 1
                    time.sleep(CONFIG["CAMERA_RETRY_DELAY_SEC"])
                    continue

                read_failures = 0
                now = time.monotonic()
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]

                ts_ms = int((now - start_s) * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                result = detector.detect_for_video(image, ts_ms)

                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]
                    latest_pinch, latest_mid_wrist, _ = hand_metrics(hand, width, height)
                    history.append((now, latest_pinch, latest_mid_wrist))
                    for i, color in ((0, (0, 255, 0)), (4, (0, 200, 255)), (12, (255, 140, 0))):
                        cv2.circle(
                            frame,
                            (int(hand[i].x * width), int(hand[i].y * height)),
                            8,
                            color,
                            -1,
                        )
                else:
                    latest_pinch = None
                    latest_mid_wrist = None

                # Trim old hand history beyond HAND_HISTORY_SEC
                cutoff_s = now - CONFIG["HAND_HISTORY_SEC"]
                while history and history[0][0] < cutoff_s:
                    history.popleft()

                # Check whether PowerPoint, Presenter View, Google Slides, or LibreOffice Impress is focused
                active_title, active_class, active_fs = get_active_window_info()
                active_is_slideshow = is_slideshow_window(
                    active_title, active_class, active_fs, CONFIG
                )
                if active_is_slideshow != last_slideshow_state:
                    last_slideshow_state = active_is_slideshow
                    log_stage(
                        "STAGE 3 WINDOW",
                        f"matched={active_is_slideshow} title={active_title!r} "
                        f"class={active_class!r} fullscreen={active_fs}",
                    )

                # 1. Inspect finished audio events
                for ev in audio_detector.pop_events():
                    if ev["accepted"]:
                        log_stage(
                            "STAGE 1 SOUND",
                            f"PASS | {format_audio_metrics(ev)}",
                        )
                        pending_vision.append(ev)
                    else:
                        log_stage(
                            "STAGE 1 SOUND",
                            f"FAIL reason={ev['reason']} | {format_audio_metrics(ev)}",
                        )
                        status = f"Ignored: {ev['reason']}"

                # 2. Confirm audio-accepted events as soon as release is visible
                #    (early exit keeps latency low; reject only after RELEASE_WINDOW_SEC).
                still_waiting = deque()
                while pending_vision:
                    ev = pending_vision.popleft()
                    age_s = now - ev["timestamp_s"]
                    vis = evaluate_snap_vision(history, ev["timestamp_s"], CONFIG)

                    if vis["accepted"]:
                        log_stage(
                            "STAGE 2 FINGER",
                            f"PASS | {format_vision_metrics(vis)} | "
                            f"now_pinch={f'{latest_pinch:.2f}' if latest_pinch is not None else 'none'}",
                        )
                        if (now - last_slide_s) < CONFIG["COOLDOWN_SEC"]:
                            wait_ms = int((CONFIG["COOLDOWN_SEC"] - (now - last_slide_s)) * 1000)
                            log_stage("STAGE 4 KEY", f"NOT SENT (cooldown {wait_ms}ms remaining)")
                            status = f"Cooldown ({wait_ms}ms)"
                        else:
                            last_slide_s = now
                            log_stage(
                                "STAGE 3 WINDOW",
                                f"check_before_key matched={active_is_slideshow} "
                                f"title={active_title!r} class={active_class!r} fullscreen={active_fs}",
                            )
                            if CONFIG["ENABLE_SLIDE_KEYS"]:
                                sent, action = next_slide()
                                latency_ms = int(age_s * 1000)
                                log_stage(
                                    "STAGE 4 KEY",
                                    f"Right Arrow {'SENT' if sent else 'NOT SENT'} | "
                                    f"latency={latency_ms}ms | {action}",
                                )
                            else:
                                action = "Snap detected (keys OFF)"
                                log_stage("STAGE 4 KEY", "NOT SENT (ENABLE_SLIDE_KEYS=False)")
                            status = action
                    elif age_s >= CONFIG["RELEASE_WINDOW_SEC"]:
                        log_stage(
                            "STAGE 2 FINGER",
                            f"FAIL reason={vis['reason']} | {format_vision_metrics(vis)} | "
                            f"now_pinch={f'{latest_pinch:.2f}' if latest_pinch is not None else 'none'}",
                        )
                        status = f"Ignored: {vis['reason']}"
                    else:
                        still_waiting.append(ev)
                pending_vision = still_waiting

                # 3. Periodic mic heartbeat reporting PEAK SINCE LAST HEARTBEAT
                live_meter = audio_detector.snapshot_meter(reset_interval=False)
                if (
                    CONFIG["AUDIO_METER_PRINT_SEC"] > 0
                    and (now - last_meter_print_s) >= CONFIG["AUDIO_METER_PRINT_SEC"]
                ):
                    last_meter_print_s = now
                    interval = audio_detector.snapshot_meter(reset_interval=True)
                    log_stage(
                        "STAGE 1 MIC",
                        f"blocks={interval['blocks']} max_hp={interval['interval_max_hp']:.3f} "
                        f"max_full={interval['interval_max_full']:.3f} noise={interval['noise']:.3f} "
                        f"ratio={interval['interval_ratio']:.1f}x "
                        f"(min_hp={CONFIG['AUDIO_MIN_HP_PEAK']:.3f}, "
                        f"log_from={CONFIG['AUDIO_MIN_HP_PEAK'] * CONFIG['AUDIO_LOG_FLOOR_MULT']:.3f})",
                    )

                if CONFIG["SHOW_PREVIEW_WINDOW"]:
                    draw_hud(frame, status, live_meter, latest_pinch, latest_mid_wrist, active_is_slideshow)
                    cv2.imshow("SnapSlide", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                else:
                    time.sleep(0.005)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        log_stage("INFO", "Camera released cleanly.")
        close_stage_log()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
