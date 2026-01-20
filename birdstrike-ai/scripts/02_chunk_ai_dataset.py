"""
Chunk AI-ready bird strike documents into smaller pieces for retrieval.

Input:
- data/ai_ready/ai_strike_documents.jsonl

Output:
- data/ai_ready/ai_strike_chunks.jsonl
"""

import json
import math
from pathlib import Path

IN_PATH = Path("data/ai_ready/ai_strike_documents.jsonl")
OUT_PATH = Path("data/ai_ready/ai_strike_chunks.jsonl")

# Chunk settings (practical defaults)
MAX_WORDS = 450          # ~500–700 tokens depending on text
OVERLAP_WORDS = 60       # small overlap to preserve continuity

def chunk_words(text: str, max_words: int, overlap_words: int):
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    n = len(words)

    while start < n:
        end = min(start + max_words, n)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)

        if end == n:
            break

        # move start forward with overlap
        start = max(0, end - overlap_words)

    return chunks

def main():
    if not IN_PATH.exists():
        raise FileNotFoundError(f"Missing input file: {IN_PATH}")

    out_count = 0
    doc_count = 0

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with IN_PATH.open("r", encoding="utf-8") as f_in, OUT_PATH.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue

            doc = json.loads(line)
            doc_count += 1

            # Required fields
            strike_id = doc.get("strike_id")
            incident_text = (doc.get("incident_text") or "").strip()
            if not incident_text:
                continue

            # Everything except incident_text becomes metadata
            metadata = {k: v for k, v in doc.items() if k != "incident_text"}

            chunks = chunk_words(incident_text, MAX_WORDS, OVERLAP_WORDS)

            for i, ch in enumerate(chunks, start=1):
                chunk_obj = {
                    "chunk_id": f"{strike_id}_{i:02d}",
                    "strike_id": strike_id,
                    "text": ch,
                    "metadata": metadata,
                }
                f_out.write(json.dumps(chunk_obj, ensure_ascii=False) + "\n")
                out_count += 1

    print("Chunking complete")
    print("Docs read:", doc_count)
    print("Chunks written:", out_count)
    print("Saved to:", OUT_PATH)

if __name__ == "__main__":
    main()
