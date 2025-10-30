import cv2
import json
from pathlib import Path
from datetime import datetime
import numpy as np

FRAMES_DIR = Path("data/extracted_frames")
OUT_JSONL  = Path("data/data_logs/frame_metadata.jsonl")
OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)

# OpenCV’s builtin people detector (HOG + SVM)
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

def estimate_brightness(img):
    # Y channel of YCrCb approximates luminance
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    Y = ycrcb[:,:,0]
    return float(np.mean(Y))

def dominant_color_simple(img, k=3):
    # Quick-and-dirty dominant color via kmeans on a downsample
    small = cv2.resize(img, (64, 64))
    data = small.reshape((-1,3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten())
    dom = centers[np.argmax(counts)]
    return [int(c) for c in dom]  # [B,G,R]

def detect_people(img):
    rects, _ = hog.detectMultiScale(img, winStride=(8,8), padding=(8,8), scale=1.05)
    return rects  # list of (x,y,w,h)

def caption_from_signals(n_people, brightness):
    buckets = ["dark", "dim", "normal", "bright", "very bright"]
    idx = min(int(brightness // 50), 4)
    base = f"scene with {n_people} person" + ("" if n_people==1 else "s")
    return f"{base}, lighting {buckets[idx]}"

def ts_from_filename(name: str):
    # expects like 2025-10-30_11-58-04-123456.jpg from previous steps
    stem = Path(name).stem
    try:
        dt = datetime.strptime(stem.split('.')[0], "%Y-%m-%d_%H-%M-%S-%f")
        return dt.isoformat()
    except Exception:
        return None

def main():
    if OUT_JSONL.exists():
        OUT_JSONL.unlink()
    count = 0

    for img_path in sorted(FRAMES_DIR.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        people = detect_people(img)
        n_people = len(people)
        bright = estimate_brightness(img)
        dom_bgr = dominant_color_simple(img)

        caption = caption_from_signals(n_people, bright)
        tags = []
        if n_people > 0: tags.append("person")
        if bright < 70: tags.append("low-light")
        if bright > 180: tags.append("overexposed")

        rec = {
            "id": img_path.stem,
            "path": str(img_path.as_posix()),
            "timestamp": ts_from_filename(img_path.name),
            "n_people": n_people,
            "brightness": round(bright, 1),
            "dominant_bgr": dom_bgr,   # for fun/inspection
            "caption": caption,
            "tags": tags,
        }
        with open(OUT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        count += 1

    print(f"[OK] Wrote metadata for {count} frames to {OUT_JSONL}")

if __name__ == "__main__":
    main()
