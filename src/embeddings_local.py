import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

META_JSONL = Path("data/data_logs/frame_metadata.jsonl")
VEC_NPY    = Path("data/data_logs/embeddings.npy")
IDS_JSON   = Path("data/data_logs/ids.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim, fast

def load_metadata():
    items = []
    with open(META_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items

def main():
    items = load_metadata()
    if not items:
        raise SystemExit("No metadata found. Run describe_frames.py first.")

    model = SentenceTransformer(MODEL_NAME)

    texts = []
    ids = []
    for it in items:
        # You can enrich the text that gets embedded:
        # caption + tags + (optional) numeric signals as text
        t = it["caption"]
        if it.get("tags"): t += " | tags: " + ", ".join(it["tags"])
        t += f" | brightness:{it['brightness']}"
        texts.append(t)
        ids.append(it["id"])

    mat = model.encode(texts, normalize_embeddings=True)  # shape (N, D)
    np.save(VEC_NPY, mat)
    with open(IDS_JSON, "w", encoding="utf-8") as f:
        json.dump(ids, f)

    print(f"[OK] Saved embeddings: {VEC_NPY} with {len(ids)} items.")
    print(f"[OK] Saved ids: {IDS_JSON}")

if __name__ == "__main__":
    main()
