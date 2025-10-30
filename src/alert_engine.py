import os, time, json
from datetime import datetime
from pathlib import Path
import cv2, numpy as np, requests
from ultralytics import YOLO

LOG = Path("data/data_logs/alerts.log")
ZONE_CFG = Path("config/zone_config.json")
VIDEO_SOURCE = 0              # or path to a stream/file
CONF_THRES = 0.35
AFTER_HOURS = ("22:00","06:00")   # between 10pm and 6am (wraps midnight)
CHECK_EVERY = 0.5             # seconds between frames
SLACK_WEBHOOK = os.getenv("SLACK_WEBHOOK_URL")  # optional

def hhmm_now():
    return datetime.now().strftime("%H:%M")

def in_after_hours(now=""):
    if not now: now = hhmm_now()
    start, end = AFTER_HOURS
    # handles wrap (22:00 -> 06:00)
    return (now >= start) or (now < end)

def load_zones():
    if not ZONE_CFG.exists(): return []
    return json.loads(ZONE_CFG.read_text(encoding="utf-8")).get("zones", [])

def point_in_poly(x, y, poly):
    inside = False; n = len(poly)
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

def alert(msg: str):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()}  {msg}\n")
    print("[ALERT]", msg)
    if SLACK_WEBHOOK:
        try:
            requests.post(SLACK_WEBHOOK, json={"text": f":rotating_light: {msg}"}, timeout=5)
        except Exception as e:
            print("[WARN] Slack POST failed:", e)

def main():
    zones = load_zones()
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source {VIDEO_SOURCE}")

    print("[INFO] Alert engine running. Q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok: break
        H,W = frame.shape[:2]

        res = model.predict(source=frame, conf=CONF_THRES, imgsz=640, verbose=False)[0]
        names = res.names

        person_in_zone = False
        person_any = False
        for b in res.boxes:
            cls = int(b.cls.item()); lbl = names.get(cls, str(cls))
            if lbl != "person": continue
            person_any = True
            x1,y1,x2,y2 = map(float, b.xyxy[0].tolist())
            cx = (x1+x2)/2.0/W; cy=(y1+y2)/2.0/H
            in_zone, zname = center_in_any_zone(cx, cy, zones)
            if in_zone:
                person_in_zone = True

        if person_any and in_after_hours():
            alert("Person detected AFTER HOURS")
        if person_in_zone:
            alert("Person detected in RESTRICTED ZONE")

        # draw zones for live preview
        for z in zones:
            pts = np.array([[int(px*W), int(py*H)] for px,py in z["polygon"]], np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0,255,255), thickness=2)

        cv2.imshow("Alert Monitor (Q quits)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        time.sleep(CHECK_EVERY)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
