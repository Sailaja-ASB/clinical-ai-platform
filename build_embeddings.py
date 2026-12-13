"""Embed every chunk of a corpus once and save the vectors for dense retrieval.

Usage:
    python build_embeddings.py            # corpus "notes" (note_chunks)
    python build_embeddings.py all        # corpus "all"   (notes + structured facts)

Writes the embeddings, chunk ids and model name to the files listed in
retrieval.CORPORA for that corpus.
"""
import json
import sys

import duckdb
import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval import CORPORA, DB_PATH

CORPUS = sys.argv[1] if len(sys.argv) > 1 else "notes"
MODEL_NAME = sys.argv[2] if len(sys.argv) > 2 else "sentence-transformers/all-MiniLM-L6-v2"
TABLE, VEC_PATH, IDS_PATH, META_PATH = CORPORA[CORPUS]

con = duckdb.connect(DB_PATH, read_only=True)
rows = con.execute(f"SELECT chunk_id, chunk_text FROM {TABLE} ORDER BY chunk_id").fetchall()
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

np.save(VEC_PATH, vectors)
with open(IDS_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(chunk_ids))
with open(META_PATH, "w", encoding="utf-8") as fh:
    json.dump({"model": MODEL_NAME, "dim": int(vectors.shape[1]), "n_chunks": len(chunk_ids)}, fh, indent=2)

print(f"Saved {vectors.shape[0]:,} x {vectors.shape[1]} embeddings to {VEC_PATH}")
