import os, time
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "asrs-frames")
CLOUD = os.getenv("PINECONE_CLOUD", "aws")
REGION = os.getenv("PINECONE_REGION", "us-east-1")
DIM = 384  # all-MiniLM-L6-v2

if not API_KEY:
    raise SystemExit("Missing PINECONE_API_KEY in .env")

pc = Pinecone(api_key=API_KEY)

existing = {idx.name for idx in pc.list_indexes()}
if INDEX_NAME not in existing:
    print(f"[INFO] Creating index '{INDEX_NAME}' (dim={DIM}, cosine) in {CLOUD}/{REGION} …")
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud=CLOUD, region=REGION),
    )

# wait for ready
while True:
    desc = pc.describe_index(INDEX_NAME)
    status = getattr(desc, "status", {}) or desc.get("status", {})
    if status.get("ready"):
        print(f"[OK] Index '{INDEX_NAME}' is ready.")
        break
    print("[INFO] Waiting for index to be ready…")
    time.sleep(2)
