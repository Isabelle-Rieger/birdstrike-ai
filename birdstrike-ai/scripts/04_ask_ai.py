"""
Live query: retrieve relevant bird strike incidents and ask Ollama for an answer.

Usage:
    python scripts/04_ask_ai.py "your question here"
"""

import sys
from pathlib import Path
import requests
import chromadb

# ----------------------------
# Configuration
# ----------------------------

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "birdstrike_chunks"

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3:8b"

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_GEN_URL = "http://localhost:11434/api/generate"

TOP_K = 6

SYSTEM_RULES = (
    "You are analysing aircraft bird strike incidents.\n"
    "Answer ONLY using the provided incident excerpts.\n"
    "If there is insufficient evidence, say so explicitly.\n"
    "Be concise, factual, and operationally focused.\n"
)

# ----------------------------
# Ollama helpers
# ----------------------------

def ollama_embed(text):
    response = requests.post(
        OLLAMA_EMBED_URL,
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["embedding"]

def ollama_generate(prompt):
    response = requests.post(
        OLLAMA_GEN_URL,
        json={"model": CHAT_MODEL, "prompt": prompt, "stream": False},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["response"]

# ----------------------------
# Main
# ----------------------------

def main():
    if len(sys.argv) < 2:
        print('Usage: python scripts/04_ask_ai.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:]).strip()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    query_embedding = ollama_embed(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    ids = results["ids"][0]

    evidence_blocks = []

    for idx in range(len(documents)):
        cid = ids[idx]
        doc = documents[idx]
        meta = metadatas[idx]

        meta_parts = []
        for key in (
            "incident_date",
            "state",
            "airport",
            "aircraft_class",
            "flight_phase",
            "damage_level",
            "cost_repairs",
            "cost_other",
        ):
            value = meta.get(key)
            if value not in (None, "", "nan"):
                meta_parts.append(f"{key}={value}")

        meta_str = ", ".join(meta_parts)

        evidence_blocks.append(
            f"[{idx + 1}] chunk_id={cid} | {meta_str}\n{doc}"
        )

    evidence_text = "\n\n".join(evidence_blocks)

    prompt = (
        SYSTEM_RULES
        + "\nQuestion:\n"
        + question
        + "\n\nIncident excerpts:\n"
        + evidence_text
        + "\n\nAnswer:\n"
    )

    answer = ollama_generate(prompt)

    print("\n=== ANSWER ===\n")
    print(answer.strip())

    print("\n=== SOURCES USED ===\n")
    for i, cid in enumerate(ids, start=1):
        print(f"{i}. {cid}")

if __name__ == "__main__":
    main()
