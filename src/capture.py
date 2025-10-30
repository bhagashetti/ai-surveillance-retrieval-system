import cv2
import os
import time
from datetime import datetime
from pathlib import Path

# --- Config ---
# 0 = default webcam. Or set to a file path like "data/raw_videos/lobby.mp4"
VIDEO_SOURCE = 0
SAVE_DIR = Path("data/extracted_frames")
FRAME_SAVE_EVERY_SEC = 2.0           # save a frame every N seconds
DISPLAY_WINDOW_NAME = "Live Capture (press Q to quit)"

def ensure_dirs():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

def timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")

def main():
    ensure_dirs()

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

    last_save_t = 0.0
    print("[INFO] Starting capture… Press Q in the window to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] End of stream or camera read failure.")
            break

        # show
        cv2.imshow(DISPLAY_WINDOW_NAME, frame)

        # save frames at interval
        now = time.time()
        if now - last_save_t >= FRAME_SAVE_EVERY_SEC:
            fname = f"{timestamp()}.jpg"
            path = SAVE_DIR / fname
            cv2.imwrite(str(path), frame)
            print(f"[SAVE] {path}")
            last_save_t = now

        # quit on Q
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("[INFO] Quitting…")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
