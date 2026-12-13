"""Generate a retrieval evaluation set with known answers from the structured data.

Each question is about ONE patient. The "gold" chunks are that patient's note
chunks that actually mention the answer, so we can measure whether retrieval
finds them (Hit@k, MRR) without any manual labeling.

Question types:
  condition_exact     uses the clinical name     "Has the patient been diagnosed with acute bronchitis?"
  condition_lay       uses everyday words        "Has the patient had a chest cold or lung infection?"
  medication          uses the drug name         "Has the patient been prescribed lisinopril?"

Writes data/eval/retrieval_eval.jsonl
"""
import json
import os
import random

import duckdb

DB_PATH = "data/clinical.duckdb"
OUT_PATH = "data/eval/retrieval_eval.jsonl"
SEED = 42
MAX_PER_TYPE = 60

# Everyday phrasing for common Synthea conditions (no shared keywords on purpose,
# so these questions test meaning-based retrieval, not word matching).
LAY_TERMS = {
    "acute bronchitis": "a chest cold or lung infection",
    "viral sinusitis": "a sinus infection",
    "chronic sinusitis": "long-lasting sinus trouble",
    "acute viral pharyngitis": "a sore throat from a virus",
    "streptococcal sore throat": "strep throat",
    "gingivitis": "inflamed or bleeding gums",
    "primary dental caries": "cavities in the teeth",
    "anemia": "a low red blood cell count",
    "essential hypertension": "high blood pressure",
    "diabetes mellitus type 2": "high blood sugar that needs long-term management",
    "ischemic heart disease": "reduced blood flow to the heart",
    "hypertriglyceridemia": "high fat levels in the blood",
    "metabolic syndrome x": "a cluster of risk factors for heart disease and diabetes",
    "otitis media": "an ear infection",
    "acute infective cystitis": "a bladder infection",
    "recurrent urinary tract infection": "repeated urine infections",
    "fracture of bone": "a broken bone",
    "sprain of ankle": "a twisted ankle",
    "sprain of wrist": "a twisted wrist",
    "concussion injury of brain": "a head injury",
    "asthma": "wheezing and trouble breathing",
    "chronic intractable migraine without aura": "severe recurring headaches",
    "chronic kidney disease stage 1": "early kidney damage",
    "chronic kidney disease stage 2": "mild long-term kidney damage",
    "chronic kidney disease stage 3": "moderate long-term kidney damage",
    "disease caused by severe acute respiratory syndrome coronavirus 2": "COVID",
    "malignant neoplasm of breast": "breast cancer",
    "polyp of colon": "a growth found in the bowel",
}

MEDICATIONS = [
    "lisinopril", "simvastatin", "amlodipine", "hydrochlorothiazide", "clopidogrel",
    "nitroglycerin", "albuterol", "insulin", "amoxicillin", "penicillin", "ibuprofen",
    "naproxen", "ciprofloxacin", "fexofenadine", "levonorgestrel",
]

rng = random.Random(SEED)
con = duckdb.connect(DB_PATH, read_only=True)
chunks = con.execute("SELECT chunk_id, patient_id, section, LOWER(chunk_text) FROM note_chunks").fetchall()
con.close()

by_patient = {}
for chunk_id, patient_id, section, text in chunks:
    by_patient.setdefault(patient_id, []).append((chunk_id, section, text))


def gold_chunks(patient_id, phrase):
    return [c for c, _, t in by_patient[patient_id] if phrase in t]


questions = {"condition_exact": [], "condition_lay": [], "medication": []}
for patient_id in sorted(by_patient):
    for condition, lay in LAY_TERMS.items():
        gold = gold_chunks(patient_id, condition)
        if gold:
            questions["condition_exact"].append({
                "patient_id": patient_id, "type": "condition_exact",
                "question": f"Has the patient been diagnosed with {condition}?",
                "answer_phrase": condition, "gold_chunk_ids": gold,
            })
            questions["condition_lay"].append({
                "patient_id": patient_id, "type": "condition_lay",
                "question": f"Has the patient had {lay}?",
                "answer_phrase": condition, "gold_chunk_ids": gold,
            })
    for drug in MEDICATIONS:
        # Any section counts: "Assessment and Plan" often says "prescribed ... naproxen"
        gold = gold_chunks(patient_id, drug)
        if gold:
            questions["medication"].append({
                "patient_id": patient_id, "type": "medication",
                "question": f"Has the patient been prescribed {drug}?",
                "answer_phrase": drug, "gold_chunk_ids": gold,
            })

# Sample the same (patient, condition) pairs for exact and lay, so the two
# types differ ONLY in wording - a fair comparison.
pairs = sorted({(q["patient_id"], q["answer_phrase"]) for q in questions["condition_exact"]})
chosen = set(rng.sample(pairs, min(MAX_PER_TYPE, len(pairs))))
final = [q for q in questions["condition_exact"] + questions["condition_lay"]
         if (q["patient_id"], q["answer_phrase"]) in chosen]
final += rng.sample(questions["medication"], min(MAX_PER_TYPE, len(questions["medication"])))

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, "w", encoding="utf-8") as fh:
    for i, q in enumerate(final):
        fh.write(json.dumps({"qid": i, **q}) + "\n")

counts = {}
for q in final:
    counts[q["type"]] = counts.get(q["type"], 0) + 1
print(f"Wrote {len(final)} questions to {OUT_PATH}: {counts}")
print(f"Patients covered: {len({q['patient_id'] for q in final})}")
print("Examples:")
for t in counts:
    ex = next(q for q in final if q["type"] == t)
    print(f"  [{t}] {ex['question']}  (gold chunks: {len(ex['gold_chunk_ids'])})")
