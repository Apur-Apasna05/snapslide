# SnapSlide

A local Windows desktop app that lets you control presentations by snapping your fingers (next slide) or swiping an open palm left (previous slide) — using only your laptop webcam and microphone, processed 100% locally.

> **Fast, low-latency, and privacy-first.** Combines a high-pass audio transient detector with MediaPipe Tasks `HandLandmarker` confirmation so talking, clapping, and random gestures don't accidentally skip your slides.

---

## Features

- **Next slide — Finger Snap (Audio + Vision Fusion):** High-pass audio transient detector (1800 Hz, rise/decay, HF ratio vs noise floor) confirmed by thumb (4) + middle fingertip (12) touch-then-release, normalized by palm size (`0 → 9`) on one shared `time.monotonic()` clock.
- **Previous slide — Open-Palm Swipe Left:** Mirror-aware horizontal palm motion requiring all 4 fingers extended, minimum distance, and maximum duration.
- **No-Mic Fallback Mode:** Toggle the mic off (or run without a mic) to automatically switch to *pinch thumb & middle, hold briefly, release downward*, clearly indicated in the UI.
- **Modern Desktop UI (`CustomTkinter`):** Start/Stop camera, Mic toggle, Presentation Control toggle, **Emergency Stop** button, live mirrored preview with landmarks, Hand/Mic/Slide/FPS pills, sensitivity & cooldown sliders, **10-snap calibration** wizard (saved to `~/.snapslide/settings.json`), and a live debug panel showing why each sound was accepted or rejected.
- **Global Emergency Stop Hotkey:** Press **`Ctrl+Shift+X`** anytime — even while slides are fullscreen — to immediately disable arrow keys.
- **Strict Window Safety:** Sends arrow keys *only* when **PowerPoint Slide Show**, **PowerPoint Presenter View**, **Google Slides**, or **LibreOffice Impress** (including F5 `Presenting:` / `SALTMPSUBFRAME`) is focused — without ever stealing focus.
- **Run Globally:** Install once with `scripts/install_global.ps1` to launch **`snapslide`** from any terminal folder or double-click the **SnapSlide** Desktop shortcut.

---

## Measured Performance

Recorded during a real LibreOffice Impress fullscreen (`F5`) presentation session (`snapslide_debug.log`):

| Metric | Measured Result |
| --- | --- |
| Slides advanced by finger snap | **30** (`Right Arrow SENT`) |
| Snap-to-key latency | **176 ms average** (`83 ms` min, `315 ms` max) |
| Rapid double-snap blocked | **1** (`800 ms` cooldown) |
| Sharp sounds rejected by vision | **35** (no hand visible / no touch-then-release) |
| Camera & mic release on exit | Cleanly released |

*Performance depends on room noise, webcam framing, and lighting.*

---

## Architecture

```mermaid
flowchart LR
    A["Microphone (44.1 kHz)"] --> B["Stage 1: Audio Filter<br/>1800 Hz high-pass, rise/decay,<br/>HF ratio vs noise floor"]
    C["Webcam (MediaPipe Tasks)"] --> D["Stage 2: Vision Check<br/>Thumb (4) &amp; middle (12)<br/>touch before, release after"]
    B -->|"Sharp snap"| E{"Both Agree?"}
    D -->|"Normalized by palm size"| E
    E -->|"Yes + 800 ms cooldown"| F["Stage 3: Window Guard<br/>Presentation focused?"]
    F -->|"Yes"| G["Stage 4: Send Right/Left Arrow<br/>(no focus stolen)"]
    F -->|"No"| H["Ignored safely"]
```

Camera capture, MediaPipe inference, and audio processing run off the UI thread inside `SnapSlideEngine`. The `CustomTkinter` main thread polls immutable snapshots at ~30 Hz. All detection math lives in pure functions testable without hardware.

---

## Quick Start

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/Apur-Apasna05/snapslide.git
   cd snapslide
   ```

2. **Create a Python 3.11 virtual environment and install dependencies:**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. **Download the MediaPipe Tasks HandLandmarker model (~7.5 MB):**
   ```powershell
   .\.venv\Scripts\python.exe scripts/download_model.py
   ```

4. **Install globally (recommended — adds `snapslide` command + Desktop shortcut, no Admin required):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/install_global.ps1
   ```
   After restarting your terminal, you can run:
   - **`snapslide`** — launch the desktop app from **any** folder (or double-click **SnapSlide** on your Desktop)
   - **`snapslide-cli`** — launch the lightweight terminal-logged version (`snap_next.py`)

   Or run locally without installing globally:
   ```powershell
   .\.venv\Scripts\python.exe -m snapslide.main
   ```

5. **Present:**
   - Click **Start Camera** (starts automatically on launch) and turn **Presentation Control** ON.
   - Open your deck in PowerPoint, LibreOffice Impress, or Google Slides and press **F5**.
   - Keep the slideshow window focused and your snapping hand visible to the webcam.
   - Snap to advance (**Next**); swipe an open palm to your left (**Previous**).
   - Press **`Ctrl+Shift+X`** anytime for instant **Emergency Stop**.

---

## Configuration & Calibration

All default thresholds live in [`snapslide/config.py`](snapslide/config.py) with comments explaining each parameter. Any changes made via the UI sliders or **Calibrate (10 Snaps)** button are persisted automatically to `~/.snapslide/settings.json`.

| Setting | Default | Purpose |
| --- | --- | --- |
| `AUDIO_HP_CUTOFF_HZ` | `1800.0` | High-pass cutoff (removes hum & most vowels) |
| `AUDIO_MIN_HP_PEAK` | `0.028` | Minimum high-passed peak (adjusted by Sensitivity slider) |
| `AUDIO_NOISE_RATIO` | `3.5` | Peak multiple above adaptive background noise |
| `AUDIO_MAX_RISE_MS` | `10.0` | Max 15%→100% rise time (snaps ~1.8–4.8 ms; speech ~28–40 ms) |
| `AUDIO_MAX_DECAY_MS` | `25.0` | Max 100%→25% decay time (snaps ~1.4–7.1 ms) |
| `AUDIO_MIN_HF_RATIO` | `0.30` | Minimum high-pass RMS / full-band RMS near peak |
| `TOUCH_RATIO` / `RELEASE_RATIO` | `0.48` / `0.68` | Thumb–middle normalized distance thresholds |
| `SWIPE_MIN_DISTANCE_PALMS` | `1.10` | Open-palm horizontal travel in palm-width units |
| `SWIPE_MAX_DURATION_SEC` | `0.55` | Maximum open-palm swipe duration |
| `DEFAULT_COOLDOWN_MS` | `800` | Shared cooldown across all gestures |
| `EMERGENCY_STOP_HOTKEY` | `Ctrl+Shift+X` | Global hotkey to disable arrow keys immediately |

---

## Testing & Diagnostics

```powershell
# Run full pure unit test suite (no camera or mic needed)
.\.venv\Scripts\python.exe -m pytest -v

# Test Right Arrow delivery independently of snap detection
.\.venv\Scripts\python.exe test_right_arrow.py

# Lightweight terminal snap logger (writes snapslide_debug.log)
.\.venv\Scripts\python.exe snap_next.py
```

---

## Project Structure

```text
.
├── pyproject.toml                  # Installable package & `snapslide` entry point
├── requirements.txt                # Pinned Python 3.11 dependencies
├── snap_next.py                    # Standalone terminal snap controller with stage logs
├── test_right_arrow.py             # Standalone Right Arrow delivery test
├── scripts/
│   ├── download_model.py           # Downloads MediaPipe hand_landmarker.task
│   └── install_global.ps1          # Installs global command + Desktop shortcut
├── snapslide/
│   ├── __init__.py
│   ├── config.py                   # All thresholds & ~/.snapslide/settings.json
│   ├── camera.py                   # Threaded OpenCV capture (CAP_DSHOW/MSMF, 0-2)
│   ├── hand_detection.py           # MediaPipe Tasks HandLandmarker + pure geometry
│   ├── audio_detection.py          # Stateful high-pass transient detector + mic stream
│   ├── gesture_detection.py        # Snap fusion, swipe left, no-mic fallback, calibration
│   ├── presentation_control.py     # Safe window guard, arrow keys, global hotkey
│   ├── engine.py                   # Background worker coordinating all subsystems
│   ├── ui.py                       # CustomTkinter desktop application
│   └── main.py                     # CLI/GUI entry point (`snapslide`, `--cli`)
└── tests/
    ├── test_hand_detection.py
    ├── test_audio_detection.py
    ├── test_gesture_detection.py
    ├── test_presentation_control.py
    └── test_snap_next.py
```

---

## Privacy

- All audio and video stay strictly in RAM on your machine.
- Nothing is uploaded, recorded, or saved to disk.
- Only plain-text settings (`~/.snapslide/settings.json`) and optional local diagnostic logs (`snapslide_debug.log`, git-ignored) are written.

---

## License

Personal project by **Apur-Apasna05**. Feel free to learn from, adapt, and extend it.
