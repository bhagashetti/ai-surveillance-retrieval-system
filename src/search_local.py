import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

META_JSONL = Path("data/data_logs/frame_metadata.jsonl")
VEC_NPY    = Path("data/data_logs/embeddings.npy")
IDS_JSON   = Path("data/data_logs/ids.json")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_meta_by_id():
    by_id = {}
    with open(META_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            by_id[rec["id"]] = rec
    return by_id

def main():
    # Load stored vectors + ids
    vecs = np.load(VEC_NPY)  # (N, D) already normalized
    with open(IDS_JSON, "r", encoding="utf-8") as f:
        ids = json.load(f)

    by_id = load_meta_by_id()
    model = SentenceTransformer(MODEL_NAME)

    print("Type a query (e.g., 'person in low light', 'bright empty scene', 'multiple people'). Ctrl+C to exit.")
    while True:
        q = input("\nquery> ").strip()
        if not q:
            continue
        qv = model.encode([q], normalize_embeddings=True)[0]   # (D,)
        # cosine since everything is normalized
        sims = vecs @ qv
        topk = np.argsort(-sims)[:5]

        print("\nTop matches:")
        for rank, idx in enumerate(topk, 1):
            rec = by_id[ids[idx]]
            print(f"{rank}. score={sims[idx]:.3f}  id={rec['id']}  people={rec['n_people']}  brightness={rec['brightness']}  tags={rec['tags']}")
            print(f"   caption: {rec['caption']}")
            print(f"   path: {rec['path']}")

if __name__ == "__main__":
    main()
