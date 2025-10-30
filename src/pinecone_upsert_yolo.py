import os, json
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()
API_KEY   = os.getenv("PINECONE_API_KEY")
INDEX     = os.getenv("PINECONE_INDEX_NAME", "asrs-frames")
NAMESPACE = os.getenv("PINECONE_NAMESPACE_YOLO", "frames-yolo")

META_JSONL = Path("data/data_logs/frame_metadata_yolo.jsonl")
VEC_NPY    = Path("data/data_logs/embeddings_yolo.npy")
IDS_JSON   = Path("data/data_logs/ids_yolo.json")

def load_meta():
    by_id = {}
    with open(META_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_id[r["id"]] = r
    return by_id

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def main():
    pc = Pinecone(api_key=API_KEY)
    idx = pc.Index(INDEX)

    vecs = np.load(VEC_NPY)
    ids  = json.loads(IDS_JSON.read_text(encoding="utf-8"))
    meta = load_meta()
    vectors = []
    for i,_id in enumerate(ids):
        m = meta[_id]
        md = {
            "caption": m["caption"],
            "tags": m.get("tags", []),
            "path": m["path"],
            "timestamp": m.get("timestamp"),
            "n_people": int(m.get("n_people",0)),
            "brightness": float(m.get("brightness",0.0)),
            "zone_flag": bool(m.get("zone_flag", False)),
            "zone_name": m.get("zone_name")
        }
        vectors.append({"id": _id, "values": vecs[i].tolist(), "metadata": md})

    done = 0
    for batch in chunks(vectors, 100):
        idx.upsert(vectors=batch, namespace=NAMESPACE)
        done += len(batch)
        print(f"[UPSERT] {done}/{len(vectors)}")
    print(f"[OK] Upserted {len(vectors)} vectors to ns='{NAMESPACE}'")

if __name__ == "__main__":
    main()
