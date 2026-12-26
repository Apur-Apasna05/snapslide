# SnapSlide

Control presentations by snapping your fingers — using only your laptop webcam and microphone, processed 100% locally on Windows.

> **Fast, low-latency, and privacy-first.** Combines a high-pass audio transient detector with MediaPipe hand-landmark confirmation so talking, clapping, and random gestures don't accidentally skip your slides.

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

## How It Works

```mermaid
flowchart LR
    A["Microphone (44.1 kHz)"] --> B["Stage 1: Audio Filter<br/>1800 Hz high-pass, rise/decay,<br/>HF ratio vs noise floor"]
    C["Webcam (MediaPipe Tasks)"] --> D["Stage 2: Vision Check<br/>Thumb (4) &amp; middle (12)<br/>touch before, release after"]
    B -->|"Sharp snap"| E{"Both Agree?"}
    D -->|"Normalized by palm size"| E
    E -->|"Yes + 800 ms cooldown"| F["Stage 3: Window Guard<br/>Presentation focused?"]
    F -->|"Yes"| G["Stage 4: Send Right Arrow<br/>(no focus stolen)"]
    F -->|"No"| H["Ignored safely"]
```

Both audio and video share one monotonic clock (`time.monotonic()`) so timestamps line up reliably without clock drift. Every candidate snap exits as soon as both touch-before and release-after are observed, keeping latency under ~200 ms on average.

### Supported Presentation Apps
- **Microsoft PowerPoint** — Slide Show (`screenClass` / `"Slide Show"`) and **Presenter View**
- **Google Slides** — Browser tab containing `"Google Slides"`
- **LibreOffice Impress** — Edit view (`"LibreOffice Impress"`) and fullscreen `F5` (`"Presenting:"` / `SALTMPSUBFRAME`)

### Privacy & Safety
- **100% local processing** — no audio or video is uploaded or saved to disk.
- **Window safety** — `Right Arrow` is sent *only* while a supported presentation window has focus.
- **No focus stealing** — the preview window is created once and updated in place so your slideshow stays on top.
- **Global cooldown** — `800 ms` minimum wait between slide changes prevents accidental double-skips.
- **Plain-text diagnostics only** — `snapslide_debug.log` (git-ignored) logs numeric measurements for each stage so tuning is easy.

---

## Requirements

- **Windows 10 / 11**
- **Python 3.11** (64-bit)
- Built-in or USB webcam and microphone

Pinned packages in [`requirements.txt`](requirements.txt) include `opencv-python`, `mediapipe` (Tasks API — not legacy `mp.solutions`), `numpy`, `scipy`, `sounddevice`, `PyAutoGUI`, `PyGetWindow`, `pynput`, `customtkinter`, `pillow`, and `pytest`.

---

## Quick Start

1. **Clone the repository and open it in PowerShell:**
   ```powershell
   git clone https://github.com/Apur-Apasna05/<repo-name>.git
   cd <repo-name>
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
   *(The model is saved to `models/hand_landmarker.task` and excluded from Git.)*

4. **Run SnapSlide:**
   ```powershell
   .\.venv\Scripts\python.exe snap_next.py
   ```

5. **Present:**
   - Open your deck in PowerPoint, LibreOffice Impress, or Google Slides and press **F5**.
   - Keep the slideshow window focused (**do not click back onto the `SnapSlide` preview window**).
   - Keep your snapping hand visible to the webcam.
   - Snap your fingers to advance to the next slide.
   - Press **Q** in the preview window (or `Ctrl+C` in the terminal) to quit cleanly.

---

## Configuration & Tuning

All thresholds live in the single `CONFIG` dictionary at the top of [`snap_next.py`](snap_next.py):

| Key | Default | Purpose |
| --- | --- | --- |
| `ENABLE_SLIDE_KEYS` | `True` | Set to `False` to test snap detection without sending keys |
| `AUDIO_HP_CUTOFF_HZ` | `1800.0` | High-pass filter cutoff (strips hum and most speech vowels) |
| `AUDIO_MIN_HP_PEAK` | `0.028` | Minimum high-passed peak amplitude (lower = more sensitive) |
| `AUDIO_NOISE_RATIO` | `3.5` | Peak must exceed adaptive background noise by this multiple |
| `AUDIO_MAX_RISE_MS` | `10.0` | Maximum 15%→100% rise time (snaps ~1.8–2.7 ms; talking ~28–40 ms) |
| `AUDIO_MAX_DECAY_MS` | `25.0` | Maximum 100%→25% decay time (snaps ~1.7–2.0 ms) |
| `AUDIO_MIN_HF_RATIO` | `0.30` | Minimum high-pass RMS / full-band RMS near peak |
| `TOUCH_RATIO` | `0.48` | Max thumb–middle distance (÷ palm size) to count as touching |
| `RELEASE_RATIO` | `0.68` | Min thumb–middle distance (÷ palm size) to count as released |
| `MIN_SEPARATION_DELTA` | `0.20` | Minimum change from touch to release |
| `RELEASE_WINDOW_SEC` | `0.28` | Max time after the sound to wait for the release frame |
| `COOLDOWN_SEC` | `0.8` | Minimum seconds between slide advances (`800 ms`) |

> **Tip:** All hand distances are normalized by palm size (wrist landmark `0` → middle knuckle landmark `9`), so thresholds stay consistent whether your hand is close to or farther from the webcam.

---

## Diagnostic Tools & Testing

### Test `Right Arrow` independently of snap detection
```powershell
.\.venv\Scripts\python.exe test_right_arrow.py
```
Gives you 5 seconds to switch to your presentation and press **F5**, logs the active window title/class/fullscreen status, and sends `Right Arrow` once. Use `--check-only` to inspect the active window without pressing any key.

### Run the unit test suite (no hardware required)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
All 18 tests run on pure functions and synthetic waveforms/landmarks.

### Run the modular webcam + landmark preview
```powershell
.\.venv\Scripts\python.exe -m snapslide.main
```

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| **No working camera found** | Close apps using the webcam (Zoom, Teams, Camera app, browser tabs) and enable *Windows Settings → Privacy & security → Camera → Let desktop apps access your camera*. SnapSlide automatically tries `CAP_DSHOW` and `CAP_MSMF` across indexes `0–2`. |
| **Sound detected, but slide doesn't move** | Check `[STAGE 3 WINDOW]` in `snapslide_debug.log`. Make sure your slideshow window — not the `SnapSlide` preview window — is focused. |
| **Claps or talking print `FAIL` or `no_hand_visible`** | Working as intended! Check `[STAGE 1 SOUND]` and `[STAGE 2 FINGER]` lines in `snapslide_debug.log` to verify. |
| **Real snaps show `too_quiet` or `low_hf`** | Slightly lower `AUDIO_MIN_HP_PEAK` (e.g., `0.022`) or `AUDIO_MIN_HF_RATIO` (e.g., `0.25`) in `CONFIG`. |
| **Real snaps show `no_hand_visible`** | Move your hand higher or closer to center so the webcam can see it while presenting. |

---

## Project Structure

```text
.
├── snap_next.py              # Working snap-to-next-slide app (single CONFIG section)
├── test_right_arrow.py       # Standalone Right Arrow delivery test
├── requirements.txt          # Pinned Python 3.11 dependencies
├── scripts/
│   └── download_model.py     # Downloads MediaPipe hand_landmarker.task
├── snapslide/                # Modular package
│   ├── __init__.py
│   ├── config.py             # Centralized settings & thresholds
│   ├── camera.py             # Threaded OpenCV webcam capture (time.monotonic)
│   ├── hand_detection.py     # MediaPipe Tasks HandLandmarker + pure geometry helpers
│   └── main.py               # Modular live preview entry point
└── tests/
    ├── test_hand_detection.py  # Pure geometry & drawing unit tests
    └── test_snap_next.py       # Pure audio transient, vision & window-guard tests
```

---

## Roadmap
- Simple desktop UI (Start/Stop, Mic toggle, Control toggle, sensitivity slider, live preview, last action)
- Open-palm swipe left for previous slide
- 10-snap quick calibration wizard
- No-mic pinch-and-release fallback mode

---

## License
Personal project by **Apur-Apasna05**. Feel free to learn from, adapt, and extend it.
