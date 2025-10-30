import json, math
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO

FRAMES_DIR   = Path("data/extracted_frames")
OUT_JSONL    = Path("data/data_logs/frame_metadata_yolo.jsonl")
ANNOT_DIR    = Path("data/annotated")
ZONE_CFG     = Path("config/zone_config.json")

MODEL_NAME   = "yolov8n.pt"  # small & fast; upgrade to yolov8s.pt if you want
SAVE_ANN     = True

ANNOT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
if OUT_JSONL.exists(): OUT_JSONL.unlink()

def ts_from_filename(name: str):
    stem = Path(name).stem
    try:
        return datetime.strptime(stem, "%Y-%m-%d_%H-%M-%S-%f").isoformat()
    except Exception:
        return None

def estimate_brightness(img):
    y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:,:,0]
    return float(np.mean(y))

def load_zones():
    if not ZONE_CFG.exists(): return []
    with open(ZONE_CFG, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg.get("zones", [])

def point_in_poly(x, y, poly):
    # ray casting; poly: list of [x,y] normalized
    n = len(poly); inside = False
    for i in range(n):
        x1,y1 = poly[i]; x2,y2 = poly[(i+1)%n]
        if ((y1>y) != (y2>y)) and (x < (x2-x1)*(y-y1)/(y2-y1+1e-9)+x1):
            inside = not inside
    return inside

def center_in_any_zone(cx, cy, zones):
    for z in zones:
        if point_in_poly(cx, cy, z["polygon"]):
            return True, z["name"]
    return False, None

def main():
    model = YOLO(MODEL_NAME)
    zones = load_zones()
    count = 0

    for img_path in sorted(FRAMES_DIR.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        if img is None: continue
        H, W = img.shape[:2]

        res = model.predict(source=img, imgsz=640, conf=0.30, verbose=False)[0]
        names = res.names  # class id -> name
        dets  = []
        n_person = 0
        in_restricted = False
        which_zone = None

        for b in res.boxes:
            cls = int(b.cls.item())
            conf = float(b.conf.item())
            x1,y1,x2,y2 = map(float, b.xyxy[0].tolist())
            w = x2 - x1; h = y2 - y1
            cx = (x1 + x2) / 2.0 / W
            cy = (y1 + y2) / 2.0 / H
            label = names.get(cls, str(cls))
            in_zone, zname = center_in_any_zone(cx, cy, zones)
            in_restricted = in_restricted or in_zone
            which_zone = which_zone or zname

            dets.append({
                "label": label,
                "conf": round(conf,3),
                "bbox_xyxy": [round(x1,1), round(y1,1), round(x2,1), round(y2,1)],
                "center_norm": [round(cx,3), round(cy,3)],
                "in_zone": in_zone,
                "zone_name": zname
            })
            if label == "person":
                n_person += 1

        bright = estimate_brightness(img)
        obj_tags = sorted(list({d["label"] for d in dets}))
        tags = obj_tags.copy()
        if in_restricted: tags.append("restricted_zone")
        if bright < 70:   tags.append("low-light")
        if bright > 180:  tags.append("overexposed")

        caption = f"objects: {', '.join(obj_tags) if obj_tags else 'none'}; persons={n_person}; brightness≈{int(bright)}"
        record = {
            "id": img_path.stem,
            "path": img_path.as_posix(),
            "timestamp": ts_from_filename(img_path.name),
            "n_people": n_person,
            "brightness": round(bright,1),
            "objects": dets,
            "caption": caption,
            "tags": tags,
            "zone_flag": bool(in_restricted),
            "zone_name": which_zone
        }

        with open(OUT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        if SAVE_ANN:
            ann = img.copy()
            # draw zones
            for z in zones:
                pts = np.array([[int(px*W), int(py*H)] for px,py in z["polygon"]], np.int32)
                cv2.polylines(ann, [pts], isClosed=True, color=(0,255,255), thickness=2)
            # draw boxes
            for d in dets:
                x1,y1,x2,y2 = map(int, d["bbox_xyxy"])
                color = (0,255,0) if d["label"]=="person" else (255,0,0)
                cv2.rectangle(ann, (x1,y1), (x2,y2), color, 2)
                txt = f"{d['label']} {d['conf']:.2f}"
                cv2.putText(ann, txt, (x1, max(20,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            outp = Path(ANNOT_DIR / f"{img_path.stem}_ann.jpg")
            cv2.imwrite(str(outp))

        count += 1

    print(f"[OK] YOLO metadata written for {count} frames → {OUT_JSONL}")
    if SAVE_ANN: print(f"[OK] Annotated images → {ANNOT_DIR}")

if __name__ == "__main__":
    main()
