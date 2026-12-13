"""Patient-scoped hybrid retrieval over de-identified note chunks.

Hybrid = BM25 (exact words, e.g. "lisinopril") + dense embeddings (meaning,
e.g. "breathing problems" -> asthma), merged with Reciprocal Rank Fusion (RRF).

Patient scoping: every search is restricted to ONE patient's chunks *before*
ranking, and results are checked again afterwards, so another patient's data
can never appear in the context given to the LLM.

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
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

DB_PATH = "data/clinical.duckdb"
RRF_K = 60  # standard constant from the RRF paper (Cormack et al., 2009)
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # small, widely used reranker
MODES = ("hybrid", "bm25", "dense", "hybrid_rerank")
TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN.findall(text.lower())


class PatientRetriever:
    def __init__(self, db_path=DB_PATH):
        con = duckdb.connect(db_path, read_only=True)
        rows = con.execute(
            "SELECT chunk_id, patient_id, note_date, section, chunk_text FROM note_chunks ORDER BY chunk_id"
        ).fetchall()
        con.close()
        self.chunks = [
            {"chunk_id": r[0], "patient_id": r[1], "note_date": r[2], "section": r[3], "text": r[4]}
            for r in rows
        ]

        with open("data/chunk_ids.txt", encoding="utf-8") as fh:
            ids = fh.read().split("\n")
        if ids != [c["chunk_id"] for c in self.chunks]:
            raise RuntimeError("Embeddings are out of date; run build_embeddings.py again.")
        self.vectors = np.load("data/chunk_embeddings.npy")
        with open("data/embedding_meta.json", encoding="utf-8") as fh:
            self.model_name = json.load(fh)["model"]
        self.model = SentenceTransformer(self.model_name)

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

    def search(self, patient_id, query, k=5, candidates=50, mode="hybrid", rerank_top=20):
        """mode: "hybrid" (default), "hybrid_rerank", or "bm25" / "dense" for evaluation.

        hybrid_rerank: take the top `rerank_top` hybrid results, then let a
        cross-encoder read each (question, chunk) pair together and reorder them.
        """
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        if patient_id not in self.rows_by_patient:
            raise KeyError(f"Unknown patient_id: {patient_id}")
        rows = np.array(self.rows_by_patient[patient_id])  # this patient's chunks only

        # 1) BM25 ranking (keyword match)
        bm25_scores = self._bm25(patient_id).get_scores(tokenize(query))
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

        if mode == "hybrid_rerank":
            pool = ranked[:rerank_top]
            ce_scores = self.reranker.predict([(query, self.chunks[row]["text"]) for row in pool])
            order = np.argsort(-np.asarray(ce_scores))[:k]
            results = [{**self.chunks[pool[i]], "score": round(float(ce_scores[i]), 4)} for i in order]
        else:
            results = [{**self.chunks[row], "score": round(fused[row], 4)} for row in ranked[:k]]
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
