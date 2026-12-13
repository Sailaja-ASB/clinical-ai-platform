"""Measure retrieval quality on the evaluation set: BM25 vs dense vs hybrid vs hybrid + cross-encoder reranking.

Metrics (per question type):
  Hit@1 / Hit@5  share of questions where a gold chunk is in the top 1 / top 5
  MRR@5          mean reciprocal rank of the first gold chunk (1.0 = always first)

Usage:
    python eval_retrieval.py            # writes data/eval/retrieval_results.json too
"""
import json
from collections import defaultdict

from retrieval import RERANKER_NAME, PatientRetriever

EVAL_PATH = "data/eval/retrieval_eval.jsonl"
K = 5
MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]

with open(EVAL_PATH, encoding="utf-8") as fh:
    questions = [json.loads(line) for line in fh]

retriever = PatientRetriever()
stats = defaultdict(lambda: {"n": 0, "hit1": 0, "hit5": 0, "rr": 0.0})

for q in questions:
    gold = set(q["gold_chunk_ids"])
    for mode in MODES:
        results = retriever.search(q["patient_id"], q["question"], k=K, mode=mode)
        ranks = [i for i, r in enumerate(results, 1) if r["chunk_id"] in gold]
        for key in (q["type"], "ALL"):
            s = stats[(mode, key)]
            s["n"] += 1
            s["hit1"] += bool(ranks and ranks[0] == 1)
            s["hit5"] += bool(ranks)
            s["rr"] += 1.0 / ranks[0] if ranks else 0.0

types = sorted({q["type"] for q in questions}) + ["ALL"]
summary = {}
print(f"{len(questions)} questions, top-{K} retrieval\n")
print(f"{'type':16s} {'mode':13s} {'n':>4s} {'Hit@1':>7s} {'Hit@5':>7s} {'MRR@5':>7s}")
for t in types:
    for mode in MODES:
        s = stats[(mode, t)]
        row = {"n": s["n"], "hit@1": s["hit1"] / s["n"], "hit@5": s["hit5"] / s["n"], "mrr@5": s["rr"] / s["n"]}
        summary[f"{t}/{mode}"] = row
        print(f"{t:16s} {mode:13s} {row['n']:4d} {row['hit@1']:7.1%} {row['hit@5']:7.1%} {row['mrr@5']:7.3f}")
    print()

with open("data/eval/retrieval_results.json", "w", encoding="utf-8") as fh:
    json.dump({"model": retriever.model_name, "reranker": RERANKER_NAME, "k": K, "results": summary}, fh, indent=2)
print("Saved data/eval/retrieval_results.json")
