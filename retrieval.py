"""Patient-scoped hybrid retrieval over de-identified note chunks.

Hybrid = BM25 (exact words, e.g. "lisinopril") + dense embeddings (meaning,
e.g. "breathing problems" -> asthma), merged with Reciprocal Rank Fusion (RRF).

Patient scoping: every search is restricted to ONE patient's chunks *before*
ranking, and results are checked again afterwards, so another patient's data
can never appear in the context given to the LLM.

Corpora:
    "notes"  de-identified clinical note chunks only (table note_chunks)
    "all"    notes + structured records written as text (table all_chunks,
             built by build_fact_chunks.py)

Demo:
    python retrieval.py                                  # picks a patient with diabetes
    python retrieval.py <patient_id> "your question"
"""
import json
import re
import sys
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

DB_PATH = "data/clinical.duckdb"
RRF_K = 60  # standard constant from the RRF paper (Cormack et al., 2009)
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # small, widely used reranker
MODES = ("hybrid", "bm25", "dense", "hybrid_rerank")
TOKEN = re.compile(r"[a-z0-9]+")
# corpus -> (table, embeddings file, ids file, meta file)
CORPORA = {
    "notes": ("note_chunks", "data/chunk_embeddings.npy", "data/chunk_ids.txt", "data/embedding_meta.json"),
    "all": ("all_chunks", "data/all_embeddings.npy", "data/all_chunk_ids.txt", "data/all_embedding_meta.json"),
}


def tokenize(text):
    return TOKEN.findall(text.lower())


def to_epoch(value):
    """Date/datetime/ISO string -> UTC epoch seconds (naive values are treated as UTC)."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.timestamp()


class PatientRetriever:
    def __init__(self, corpus="notes", db_path=DB_PATH):
        table, vec_path, ids_path, meta_path = CORPORA[corpus]
        self.corpus = corpus
        con = duckdb.connect(db_path, read_only=True)
        rows = con.execute(
            f"SELECT chunk_id, patient_id, note_date, section, chunk_text FROM {table} ORDER BY chunk_id"
        ).fetchall()
        con.close()
        self.chunks = [
            {"chunk_id": r[0], "patient_id": r[1], "note_date": r[2], "section": r[3], "text": r[4]}
            for r in rows
        ]

        with open(ids_path, encoding="utf-8") as fh:
            ids = fh.read().split("\n")
        if ids != [c["chunk_id"] for c in self.chunks]:
            raise RuntimeError(f"Embeddings are out of date; run: python build_embeddings.py {corpus}")
        self.vectors = np.load(vec_path)
        with open(meta_path, encoding="utf-8") as fh:
            self.model_name = json.load(fh)["model"]
        self.model = SentenceTransformer(self.model_name)

        self.epochs = np.array([to_epoch(c["note_date"]) for c in self.chunks])  # for date filters
        self._reranker = None  # loaded on first use
        self.rows_by_patient = {}
        for i, c in enumerate(self.chunks):
            self.rows_by_patient.setdefault(c["patient_id"], []).append(i)

    @lru_cache(maxsize=32)
    def _bm25(self, patient_id):
        rows = self.rows_by_patient[patient_id]
        return BM25Okapi([tokenize(self.chunks[i]["text"]) for i in rows])

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = CrossEncoder(RERANKER_NAME)
        return self._reranker

    def search(self, patient_id, query, k=5, candidates=50, mode="hybrid", rerank_top=20,
               date_from=None, date_to=None, recent_first=False):
        """mode: "hybrid" (default), "hybrid_rerank", or "bm25" / "dense" for evaluation.

        hybrid_rerank: take the top `rerank_top` hybrid results, then let a
        cross-encoder read each (question, chunk) pair together and reorder them.

        Time-aware options (metadata filtering):
          date_from / date_to  only search chunks dated inside [date_from, date_to)
          recent_first         keep the most relevant chunks, then order them newest first
        """
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        if patient_id not in self.rows_by_patient:
            raise KeyError(f"Unknown patient_id: {patient_id}")
        rows = np.array(self.rows_by_patient[patient_id])  # this patient's chunks only
        bm25_scores = self._bm25(patient_id).get_scores(tokenize(query))

        # 0) Optional date window: drop chunks outside it before any ranking
        keep = np.ones(len(rows), dtype=bool)
        if date_from is not None:
            keep &= self.epochs[rows] >= to_epoch(date_from)
        if date_to is not None:
            keep &= self.epochs[rows] < to_epoch(date_to)
        rows, bm25_scores = rows[keep], bm25_scores[keep]
        if len(rows) == 0:
            return []

        # 1) BM25 ranking (keyword match)
        order = np.argsort(-bm25_scores)
        # Only chunks that share at least one query word may vote; zero-score
        # chunks are in arbitrary order and would only add noise to the fusion.
        order = order[bm25_scores[order] > 0][:candidates]
        bm25_rank = rows[order]

        # 2) Dense ranking (meaning match): cosine similarity of normalized vectors
        q = self.model.encode([query], normalize_embeddings=True)[0]
        dense_scores = self.vectors[rows] @ q
        dense_rank = rows[np.argsort(-dense_scores)[:candidates]]

        # 3) Reciprocal Rank Fusion: reward chunks ranked high by either method
        rankings = {"bm25": (bm25_rank,), "dense": (dense_rank,)}.get(mode, (bm25_rank, dense_rank))
        fused = {}
        for ranking in rankings:
            for position, row in enumerate(ranking):
                fused[row] = fused.get(row, 0.0) + 1.0 / (RRF_K + position + 1)
        ranked = sorted(fused, key=fused.get, reverse=True)

        # How many relevant chunks to keep before re-ordering by date
        keep_n = max(2 * k, 10) if recent_first else k
        if mode == "hybrid_rerank":
            pool = ranked[:rerank_top]
            if recent_first:
                # Relevance alone ignores dates, so also give the reranker the newest candidates
                newest = sorted(ranked[:candidates], key=lambda row: self.epochs[row], reverse=True)[:10]
                pool += [row for row in newest if row not in pool]
            ce_scores = self.reranker.predict([(query, self.chunks[row]["text"]) for row in pool])
            order = np.argsort(-np.asarray(ce_scores))[:keep_n]
            results = [{**self.chunks[pool[i]], "score": round(float(ce_scores[i]), 4), "_row": pool[i]} for i in order]
        else:
            results = [{**self.chunks[row], "score": round(fused[row], 4), "_row": row} for row in ranked[:keep_n]]
        if recent_first:
            results.sort(key=lambda r: self.epochs[r["_row"]], reverse=True)
        results = [{key: v for key, v in r.items() if key != "_row"} for r in results[:k]]
        # Defense in depth: never return another patient's chunk
        assert all(r["patient_id"] == patient_id for r in results), "Cross-patient leak!"
        return results


if __name__ == "__main__":
    retriever = PatientRetriever()
    if len(sys.argv) >= 3:
        patient_id, query = sys.argv[1], sys.argv[2]
    else:
        con = duckdb.connect(DB_PATH, read_only=True)
        patient_id = con.execute(
            "SELECT patient_id FROM conditions WHERE display ILIKE '%diabetes mellitus type 2%' LIMIT 1"
        ).fetchone()[0]
        con.close()
        query = "What medications is the patient taking for diabetes?"

    print(f"Patient: {patient_id}\nQuestion: {query}\n")
    for i, r in enumerate(retriever.search(patient_id, query), 1):
        preview = r["text"].replace("\n", " ")[:220]
        print(f"[{i}] score={r['score']}  {r['note_date']:%Y-%m-%d}  {r['section']}")
        print(f"    {preview}...\n")
