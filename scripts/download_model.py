"""Download the official MediaPipe HandLandmarker model file.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --force
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request

# Ensure project root is importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapslide import config

MIN_EXPECTED_BYTES = 1_000_000  # Real float16 model is ~7.5 MB.


def download_model(destination: Path, url: str, force: bool = False) -> Path:
    """Download hand_landmarker.task to destination if missing (or force=True)."""
    if destination.exists() and not force:
        size = destination.stat().st_size
        if size >= MIN_EXPECTED_BYTES:
            print(f"Model already present at {destination} ({size / 1_048_576:.2f} MB).")
            return destination
        print(f"Existing file is unexpectedly small ({size} bytes); re-downloading.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")

    print(f"Downloading HandLandmarker model from:\n  {url}\nto:\n  {destination}")
    urllib.request.urlretrieve(url, tmp_path)

    size = tmp_path.stat().st_size
    if size < MIN_EXPECTED_BYTES:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded file is unexpectedly small ({size} bytes). "
            "Check your network connection or model URL."
        )

    tmp_path.replace(destination)
    print(f"Download complete ({size / 1_048_576:.2f} MB).")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MediaPipe hand_landmarker.task")
    parser.add_argument(
        "--output",
        type=Path,
        default=config.HAND_LANDMARKER_MODEL_PATH,
        help="Destination path for hand_landmarker.task",
    )
    parser.add_argument(
        "--url",
        default=config.HAND_LANDMARKER_MODEL_URL,
        help="Source URL for the MediaPipe model bundle",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the model file already exists",
    )
    args = parser.parse_args()
    download_model(args.output, args.url, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
