"""Standalone test: confirm Right Arrow reaches your slideshow without snap detection.

Usage:
    .\\.venv\\Scripts\\python.exe test_right_arrow.py
    .\\.venv\\Scripts\\python.exe test_right_arrow.py --check-only

Gives you 5 seconds to click your PowerPoint / LibreOffice Impress / Google Slides
window and press F5, then checks the active window and sends Right Arrow ONCE.
"""

import argparse
import time

from snap_next import get_active_window_info, is_slideshow_window, next_slide


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Right Arrow independently of snap detection.")
    parser.add_argument("--delay", type=float, default=5.0, help="Seconds to wait before sending key")
    parser.add_argument("--check-only", action="store_true", help="Only print active window info; do not press key")
    args = parser.parse_args()

    if args.check_only:
        title, win_class, fs = get_active_window_info()
        print(f"Active window: title={title!r} class={win_class!r} fullscreen={fs}")
        print(f"Matches slideshow: {is_slideshow_window(title, win_class, fs)}")
        return 0

    print(f"Switch to your slideshow (press F5) now. Checking in {args.delay:.0f} seconds...")
    for remaining in range(int(args.delay), 0, -1):
        print(f"  {remaining}...")
        time.sleep(1.0)

    title, win_class, fs = get_active_window_info()
    matched = is_slideshow_window(title, win_class, fs)
    print(f"[STAGE 3 WINDOW] matched={matched} title={title!r} class={win_class!r} fullscreen={fs}")

    sent, action = next_slide()
    print(f"[STAGE 4 KEY] Right Arrow {'SENT' if sent else 'NOT SENT'} | {action}")
    return 0 if sent else 1


if __name__ == "__main__":
    raise SystemExit(main())
