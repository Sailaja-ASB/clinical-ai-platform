"""Experiment on questions with exact answers, comparing:
  rag_notes     RAG over notes only
  rag_all       RAG over notes + structured facts as text
  rag_all_time  rag_all + time-aware retrieval and prompt (date windows, newest first)
  router        SQL for exact-fact questions, RAG for the rest

Ground truth comes from the structured tables, so scoring is automatic:
  latest_lab   "What was the patient's most recent HbA1c value?"      correct if the exact value appears
  count_er     "How many ER visits ... in the last 12 months (as of X)?"  correct if the first number = truth
  active_meds  "What active medications ... for <condition>?"          none -> must say none; else must name a drug

Usage:
    python eval_router.py            # N questions per type (default 15)
    python eval_router.py 25
Writes data/eval/router_results.json
"""
import json
import random
import re
import sys
import time
from datetime import timedelta

import duckdb

from answer import answer as rag_answer
from retrieval import PatientRetriever
from router import SqlAnswerer, ask

N = int(sys.argv[1]) if len(sys.argv) > 1 else 15
SEED = 42
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split())}

rng = random.Random(SEED)
sql = SqlAnswerer()
con = sql.con
as_of = sql.as_of
as_of_txt = f"{as_of:%Y-%m-%d}"

cases = []

# 1) Latest HbA1c
rows = con.execute("""
    SELECT patient_id, value_num FROM observations WHERE loinc_code = '4548-4'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY patient_id ORDER BY effective_time DESC) = 1
    ORDER BY patient_id""").fetchall()
for pid, value in rng.sample(rows, min(N, len(rows))):
    cases.append({"type": "latest_lab", "patient_id": pid,
                  "question": "What was the patient's most recent HbA1c value?", "truth": value})

# 2) ER visits in the last 12 months (mix of patients with and without ER visits)
start = as_of - timedelta(days=365)
rows = con.execute("""
    SELECT p.patient_id, COUNT(e.encounter_id)
    FROM patients p LEFT JOIN encounters e
      ON e.patient_id = p.patient_id AND e.encounter_class = 'EMER'
     AND e.start_time >= ? AND e.start_time < ?
    GROUP BY 1 ORDER BY 1""", [start, as_of]).fetchall()
with_er = [r for r in rows if r[1] > 0]
without_er = [r for r in rows if r[1] == 0]
picked = rng.sample(with_er, min(N // 2 + N % 2, len(with_er))) + rng.sample(without_er, min(N // 2, len(without_er)))
for pid, count in picked:
    cases.append({"type": "count_er", "patient_id": pid,
                  "question": f"How many emergency room visits did the patient have in the last 12 months (as of {as_of_txt})?",
                  "truth": count})

# 3) Active medications for a chronic condition (includes "documented none" cases)
rows = con.execute("""
    SELECT c.patient_id, cond,
           LIST(DISTINCT m.display) FILTER (WHERE m.display IS NOT NULL) AS meds
    FROM (SELECT DISTINCT patient_id,
                 CASE WHEN display ILIKE '%diabetes mellitus type 2%' THEN 'diabetes'
                      WHEN display ILIKE '%hypertension%' THEN 'hypertension' END AS cond
          FROM conditions WHERE clinical_status = 'active') c
    LEFT JOIN medications m
      ON m.patient_id = c.patient_id AND m.status = 'active' AND m.reason ILIKE '%' || c.cond || '%'
    WHERE cond IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 2""").fetchall()
for pid, cond, meds in rng.sample(rows, min(N, len(rows))):
    cases.append({"type": "active_meds", "patient_id": pid,
                  "question": f"What active medications is the patient taking for {cond}?",
                  "truth": sorted(meds or [])})


def first_number(text):
    text = re.sub(r"\d{4}-\d{2}-\d{2}", " ", text.lower())  # ignore dates
    m = re.search(r"\b(\d+)\b|\b(" + "|".join(NUMBER_WORDS) + r")\b", text)
    if not m:
        return None
    return int(m.group(1)) if m.group(1) else NUMBER_WORDS[m.group(2)]


def is_correct(case, text):
    t = text.lower()
    if case["type"] == "latest_lab":
        v = case["truth"]
        return f"{v:g}" in t or f"{v:.1f}" in t
    if case["type"] == "count_er":
        return first_number(t) == case["truth"]
    if not case["truth"]:  # documented none
        return bool(re.search(r"\bnone\b|\bno active\b|\bnot taking\b|\bno medications?\b", t))
    return any(drug.split()[0].lower() in t for drug in case["truth"])


rag_v1 = PatientRetriever(corpus="notes")   # notes only
rag_v2 = PatientRetriever(corpus="all")     # notes + labs/visits/prescriptions as text
results = []
SYSTEMS = ["rag_notes", "rag_all", "rag_all_time", "router"]
for i, case in enumerate(cases, 1):
    rec = dict(case)
    for name in SYSTEMS:
        t0 = time.time()
        if name == "router":
            # regex classifier: these template questions are what it was built for
            out = ask(case["patient_id"], case["question"], sql=sql, retriever=rag_v2, classifier="regex")
            rec["router_route"] = out["route"]
        elif name == "rag_all_time":  # v3: notes + facts + time-aware retrieval and prompt
            out = rag_answer(rag_v2, case["patient_id"], case["question"], as_of=as_of)
        else:
            out = rag_answer(rag_v1 if name == "rag_notes" else rag_v2, case["patient_id"], case["question"])
        rec[f"{name}_answer"] = out["answer"]
        rec[f"{name}_status"] = out["status"]
        rec[f"{name}_correct"] = is_correct(case, out["answer"])
        rec[f"{name}_seconds"] = round(time.time() - t0, 2)
    results.append(rec)
    marks = "  ".join(f"{n} {'OK ' if rec[n + '_correct'] else 'BAD'}" for n in SYSTEMS)
    print(f"[{i}/{len(cases)}] {case['type']:12s} {marks}")

LABELS = {"rag_notes": "RAG notes", "rag_all": "RAG +facts", "rag_all_time": "RAG +time", "router": "router"}
summary = {}
for metric, title in [("accuracy", "Accuracy"), ("hallucination", "Confident wrong answers"), ("sec_per_q", "Seconds per question")]:
    print(f"\n{title}")
    print(f"{'type':12s} {'n':>3s} " + " ".join(f"{LABELS[n]:>11s}" for n in SYSTEMS))
    for t in ["latest_lab", "count_er", "active_meds", "ALL"]:
        rs = [r for r in results if t == "ALL" or r["type"] == t]
        row = summary.setdefault(t, {"n": len(rs)})
        for name in SYSTEMS:
            row[f"{name}_accuracy"] = sum(r[f"{name}_correct"] for r in rs) / len(rs)
            # hallucination = confident ("answered") but wrong
            row[f"{name}_hallucination"] = sum(
                r[f"{name}_status"] == "answered" and not r[f"{name}_correct"] for r in rs) / len(rs)
            row[f"{name}_sec_per_q"] = sum(r[f"{name}_seconds"] for r in rs) / len(rs)
        fmt = (lambda v: f"{v:11.2f}") if metric == "sec_per_q" else (lambda v: f"{v:11.1%}")
        print(f"{t:12s} {len(rs):3d} " + " ".join(fmt(row[f"{n}_{metric}"]) for n in SYSTEMS))

with open("data/eval/router_results.json", "w", encoding="utf-8") as fh:
    json.dump({"as_of": as_of_txt, "summary": summary, "cases": results}, fh, indent=2, default=str)
print("\nSaved data/eval/router_results.json (every question, answer and verdict)")
