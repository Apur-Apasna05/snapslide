# SnapSlide

A local Windows desktop tool that advances slides when you snap your fingers, using your laptop webcam and microphone.

Supports **PowerPoint Slide Show**, **PowerPoint Presenter View**, **Google Slides**, and **LibreOffice Impress** (including F5 `Presenting:` fullscreen mode).

## How It Works
1. **Microphone (Stage 1):** Runs a stateful 2nd-order Butterworth high-pass filter (`1800 Hz`) on a rolling RAM buffer and measures peak loudness, ratio above background noise, rise time, decay time, and high-frequency energy ratio.
2. **Webcam (Stage 2):** Uses **MediaPipe Tasks `HandLandmarker`** (`VIDEO` mode) on a shared `time.monotonic()` clock to confirm your thumb tip (4) and middle fingertip (12) touched shortly before the sound and separated shortly after (normalized by palm size `0 → 9`).
3. **Window Guard (Stage 3):** Sends `Right Arrow` **only** when a supported presentation window is focused, without stealing focus from the slideshow.
4. **Cooldown & Privacy:** Applies an `800 ms` cooldown between slide changes. Everything runs locally — no audio or video is ever saved.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_model.py
```

## Run SnapSlide

```powershell
.\.venv\Scripts\python.exe snap_next.py
```

Open your presentation, press **F5** (keep the slideshow window focused — don't click back onto the `SnapSlide` preview window), keep your hand visible to the webcam, and snap to advance. Press **Q** in the preview window (or `Ctrl+C` in the terminal) to quit.

All tunable thresholds live in the `CONFIG` dictionary at the top of `snap_next.py`. Each run writes a plain-text stage diagnostic log to `snapslide_debug.log` (git-ignored).

## Separate Tools & Tests

- Test `Right Arrow` independently of snap detection:
  ```powershell
  .\.venv\Scripts\python.exe test_right_arrow.py
  ```
- Run the modular Phase 1 preview package:
  ```powershell
  .\.venv\Scripts\python.exe -m snapslide.main
  ```
- Run unit tests (no camera or mic required):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```

## Project Layout

```text
snap_next.py                # Working snap-to-next-slide app (single CONFIG section)
test_right_arrow.py         # Standalone Right Arrow delivery test
requirements.txt            # Pinned Python 3.11 dependencies
scripts/download_model.py   # Downloads MediaPipe hand_landmarker.task
snapslide/                  # Modular package (config, camera, hand_detection, main)
tests/                      # Pure pytest unit tests (hand detection + snap logic)
```
