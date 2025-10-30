import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

class PineconeFrameRetriever:
    def __init__(self,
                 index_name: str | None = None,
                 namespace: str | None = None,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("Missing PINECONE_API_KEY in env")

        self.index_name = index_name or os.getenv("PINECONE_INDEX_NAME", "asrs-frames")
        self.namespace = namespace or os.getenv("PINECONE_NAMESPACE", "frames")
        self.pc = Pinecone(api_key=api_key)
        self.index = self.pc.Index(self.index_name)
        self.model = SentenceTransformer(model_name)

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        vec = self.model.encode([query], normalize_embeddings=True)[0].tolist()
        res = self.index.query(
            namespace=self.namespace,
            vector=vec,
            top_k=k,
            include_metadata=True
        )
        matches = res.get("matches", []) if isinstance(res, dict) else res.matches
        out = []
        for m in matches:
            md = m["metadata"] if isinstance(m, dict) else m.metadata
            out.append({
                "id": m["id"] if isinstance(m, dict) else m.id,
                "score": m["score"] if isinstance(m, dict) else m.score,
                "metadata": md
            })
        return out

# quick manual test
if __name__ == "__main__":
    r = PineconeFrameRetriever()
    for hit in r.search("person in low light", k=3):
        print(hit)
