import os, json
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "asrs-frames")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "frames")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

if not API_KEY:
    raise SystemExit("Missing PINECONE_API_KEY in .env")

def main():
    pc = Pinecone(api_key=API_KEY)
    index = pc.Index(INDEX_NAME)
    model = SentenceTransformer(MODEL_NAME)

    print("Type a query (e.g., 'person in low light', 'bright empty scene'). Ctrl+C to exit.")
    while True:
        q = input("\nquery> ").strip()
        if not q:
            continue
        qv = model.encode([q], normalize_embeddings=True)[0].tolist()
        res = index.query(
            namespace=NAMESPACE,
            vector=qv,
            top_k=5,
            include_values=False,
            include_metadata=True
        )
        matches = res.get("matches", []) if isinstance(res, dict) else res.matches

        if not matches:
            print("No results.")
            continue

        print("\nTop matches:")
        for i, m in enumerate(matches, 1):
            md = m["metadata"] if isinstance(m, dict) else m.metadata
            _id = m["id"] if isinstance(m, dict) else m.id
            score = m["score"] if isinstance(m, dict) else m.score
            print(f"{i}. score={score:.3f} id={_id} people={md.get('n_people')} bright={md.get('brightness')}")
            print(f"   caption: {md.get('caption')}")
            print(f"   tags: {md.get('tags')}")
            print(f"   path: {md.get('path')}")

if __name__ == "__main__":
    main()
