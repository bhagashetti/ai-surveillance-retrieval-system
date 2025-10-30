import os, json, math
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "asrs-frames")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "frames")

if not API_KEY:
    raise SystemExit("Missing PINECONE_API_KEY in .env")

META_JSONL = Path("data/data_logs/frame_metadata.jsonl")
VEC_NPY    = Path("data/data_logs/embeddings.npy")
IDS_JSON   = Path("data/data_logs/ids.json")

if not (META_JSONL.exists() and VEC_NPY.exists() and IDS_JSON.exists()):
    raise SystemExit("Run Milestone 3 scripts first (describe_frames.py, embeddings_local.py).")

def load_meta():
    by_id = {}
    with open(META_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            by_id[rec["id"]] = rec
    return by_id

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def main():
    pc = Pinecone(api_key=API_KEY)
    index = pc.Index(INDEX_NAME)

    vecs = np.load(VEC_NPY)
    with open(IDS_JSON, "r", encoding="utf-8") as f:
        ids = json.load(f)
    meta = load_meta()

    if vecs.shape[0] != len(ids):
        raise SystemExit("Mismatch: embeddings count != ids count")

    # Build Pinecone vector dicts
    vectors = []
    for i, _id in enumerate(ids):
        m = meta.get(_id, {})
        md = {
            "caption": m.get("caption"),
            "tags": m.get("tags", []),
            "path": m.get("path"),
            "timestamp": m.get("timestamp"),
            "n_people": int(m.get("n_people", 0)),
            "brightness": float(m.get("brightness", 0.0)),
        }
        vectors.append({"id": _id, "values": vecs[i].tolist(), "metadata": md})

    # Upsert in batches
    BATCH = 100
    total = len(vectors)
    done = 0
    for batch in chunks(vectors, BATCH):
        index.upsert(vectors=batch, namespace=NAMESPACE)
        done += len(batch)
        print(f"[UPSERT] {done}/{total}")

    print(f"[OK] Upserted {total} vectors into '{INDEX_NAME}' (ns='{NAMESPACE}').")

if __name__ == "__main__":
    main()
