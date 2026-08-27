import json
import os
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from dataset_loader import load_rows
from chunking import make_chunks

load_dotenv()

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
INDEX_DIR = Path("index")
DATA_DIR = Path("data")
INDEX_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

def main():
    rows = load_rows()

    chunks = []
    for row in tqdm(rows, desc="Chunking"):
        for c in make_chunks(row["text"]):
            chunks.append({
                "text": c["text"],
                "strategy": c["strategy"],
                "chunk_id": c["chunk_id"],
                "source_id": row["id"],
                "language": row["language"],
                "original_query": row.get("query", ""),
            })

    if not chunks:
        raise RuntimeError("No chunks were created.")

    print(f"Created {len(chunks)} unique chunks.")
    print("Loading embedding model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    texts = ["passage: " + c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_DIR / "rag.faiss"))

    with open(INDEX_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    with open(DATA_DIR / "build_info.json", "w", encoding="utf-8") as f:
        json.dump({
            "dataset": os.getenv("DATASET_NAME", "ai4bharat/MSMARCO-XI"),
            "language": os.getenv("LANGUAGE", "te"),
            "rows": len(rows),
            "chunks": len(chunks),
            "embedding_model": MODEL_NAME,
            "dimension": int(embeddings.shape[1]),
            "strategies": sorted(set(c["strategy"] for c in chunks)),
        }, f, indent=2)

    print("\nINDEX READY")
    print("Rows:", len(rows))
    print("Chunks:", len(chunks))
    print("Dimension:", embeddings.shape[1])
    print("Files:", INDEX_DIR / "rag.faiss", INDEX_DIR / "metadata.json")

if __name__ == "__main__":
    main()
