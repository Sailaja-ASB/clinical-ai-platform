"""Embed every note chunk once and save the vectors for dense retrieval.

Writes:
  data/chunk_embeddings.npy   float32 matrix, one normalized row per chunk
  data/chunk_ids.txt          chunk_id for each row (same order)
  data/embedding_meta.json    which model produced the vectors
"""
import json
import sys

import duckdb
import numpy as np
from sentence_transformers import SentenceTransformer

DB_PATH = "data/clinical.duckdb"
MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "sentence-transformers/all-MiniLM-L6-v2"

con = duckdb.connect(DB_PATH, read_only=True)
rows = con.execute("SELECT chunk_id, chunk_text FROM note_chunks ORDER BY chunk_id").fetchall()
con.close()
chunk_ids = [r[0] for r in rows]
texts = [r[1] for r in rows]

model = SentenceTransformer(MODEL_NAME)  # picks Apple GPU (mps) automatically when available
print(f"Embedding {len(texts):,} chunks with {MODEL_NAME} on {model.device} ...")
vectors = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,  # unit length, so a dot product = cosine similarity
    convert_to_numpy=True,
).astype(np.float32)

np.save("data/chunk_embeddings.npy", vectors)
with open("data/chunk_ids.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(chunk_ids))
with open("data/embedding_meta.json", "w", encoding="utf-8") as fh:
    json.dump({"model": MODEL_NAME, "dim": int(vectors.shape[1]), "n_chunks": len(chunk_ids)}, fh, indent=2)

print(f"Saved {vectors.shape[0]:,} x {vectors.shape[1]} embeddings to data/chunk_embeddings.npy")
