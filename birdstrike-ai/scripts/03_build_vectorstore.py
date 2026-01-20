"""
Build a local Chroma vector store from chunked bird strike incidents.

Input:
- data/ai_ready/ai_strike_chunks.jsonl

Output:
- chroma_db/  (persistent local vector DB)

Notes:
- Caps ingestion at MAX_CHUNKS for fast, reliable demos
- Sanitises metadata (Chroma does NOT accept None/NaN)
"""

import json
import math
from pathlib import Path

import chromadb
import requests

IN_PATH = Path("data/ai_ready/ai_strike_chunks.jsonl")
CHROMA_DIR = Path("chroma_db")

EMBED_MODEL = "nomic-embed-text"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"

MAX_CHUNKS = 1000
PROGRESS_EVERY = 25
BATCH_SIZE = 100

def ollama_embed(text: str) -> list[float]:
    r = requests.post(
        OLLAMA_EMBED_URL,
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["embedding"]

def is_nan(x) -> bool:
    try:
        return isinstance(x, float) and math.isnan(x)
    except Exception:
        return False

def sanitise_metadata(meta: dict) -> dict:
    clean = {}
    for k, v in (meta or {}).items():
        if v is None or v == "" or is_nan(v):
            continue
        if isinstance(v, (bool, int, float, str)):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean

def main():
    if not IN_PATH.exists():
        raise FileNotFoundError(f"Missing input file: {IN_PATH}")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name="birdstrike_chunks")

    ids, docs, metas, embs = [], [], [], []
    processed = 0
    inserted = 0
    lines_read = 0

    with IN_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if processed >= MAX_CHUNKS:
                break

            line = line.strip()
            if not line:
                continue

            lines_read += 1
            obj = json.loads(line)

            chunk_id = obj.get("chunk_id")
            text = (obj.get("text") or "").strip()
            meta = sanitise_metadata(obj.get("metadata", {}))

            if not chunk_id or len(text) < 10:
                continue

            processed += 1
            if processed % PROGRESS_EVERY == 0:
                print(f"Embedding chunk {processed} / {MAX_CHUNKS}...")

            emb = ollama_embed(text)

            ids.append(chunk_id)
            docs.append(text)
            metas.append(meta)
            embs.append(emb)

            if len(ids) >= BATCH_SIZE:
                collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
                inserted += len(ids)
                print(f"Inserted {inserted} chunks.")
                ids, docs, metas, embs = [], [], [], []

    if ids:
        collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        inserted += len(ids)

    print("\nVector store build complete.")
    print("Lines read:", lines_read)
    print("Chunks processed:", processed)
    print("Chunks inserted:", inserted)
    print("Chroma path:", CHROMA_DIR.resolve())
    print("Collection name: birdstrike_chunks")

if __name__ == "__main__":
    main()
