import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

META_JSONL = Path("data/data_logs/frame_metadata_yolo.jsonl")
VEC_NPY    = Path("data/data_logs/embeddings_yolo.npy")
IDS_JSON   = Path("data/data_logs/ids_yolo.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_items():
    items = []
    with open(META_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items

def main():
    its = load_items()
    if not its:
        raise SystemExit("No YOLO metadata found. Run describe_frames_yolo.py first.")

    model = SentenceTransformer(MODEL_NAME)
    texts, ids = [], []

    for m in its:
        obj_names = sorted(list({d["label"] for d in m.get("objects", [])}))
        zone_txt  = f" in zone:{m['zone_name']}" if m.get("zone_flag") else ""
        t = (
            f"{m['caption']}{zone_txt} | tags: {', '.join(m.get('tags', []))} | "
            f"objects: {', '.join(obj_names)} | people:{m['n_people']} | brightness:{m['brightness']}"
        )
        texts.append(t)
        ids.append(m["id"])

    mat = model.encode(texts, normalize_embeddings=True)
    np.save(VEC_NPY, mat)
    IDS_JSON.write_text(json.dumps(ids), encoding="utf-8")
    print(f"[OK] Saved {len(ids)} YOLO embeddings → {VEC_NPY}")

if __name__ == "__main__":
    main()
