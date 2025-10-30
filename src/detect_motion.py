import cv2
from pathlib import Path
from datetime import datetime

VIDEO_SOURCE = 0
SAVE_DIR = Path("data/extracted_frames")
LOG_PATH = Path("data/data_logs/motion_events.log")
MIN_CONTOUR_AREA = 8000         # tune sensitivity (higher = less sensitive)
DISPLAY = True

def timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")

def ensure_dirs():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def log_event(msg: str):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
    print(msg)

def main():
    ensure_dirs()
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

    # Background subtractor: models the scene, highlights moving foreground
    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
    print("[INFO] Motion detector running… Press Q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] End of stream or camera read failure.")
            break

        fg_mask = back_sub.apply(frame)

        # Clean noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

        # Find moving blobs
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_detected = False
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_CONTOUR_AREA:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            motion_detected = True
            if DISPLAY:
                cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

        if motion_detected:
            name = f"{timestamp()}.jpg"
            out_path = SAVE_DIR / name
            cv2.imwrite(str(out_path), frame)
            log_event(f"{name}\tMOTION_DETECTED\tarea>= {MIN_CONTOUR_AREA}")

        if DISPLAY:
            cv2.imshow("Motion (Q quits)", frame)
            cv2.imshow("Foreground Mask", fg_mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("[INFO] Quitting…")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
