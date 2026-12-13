# Clinical AI Platform: FHIR Patient Copilot + Cost-Risk Model

Two parts on the same synthetic health data:

1. **Patient copilot**: a patient-level clinical question-answering system over **HL7 FHIR R4** records
   that routes each question to the right tool: **SQL over structured data** for exact facts (labs,
   visit counts, medications) and **time-aware hybrid RAG** over de-identified clinical notes for
   everything else.
2. **Cost-risk model**: predicts which adults will be in the **top 10% of healthcare cost over the next
   12 months**, with a leakage-safe design, an honest baseline, confidence intervals, calibration and
   a subgroup check, on a 10,000-patient cohort generated on Google Cloud.

Every design decision below is backed by a measured experiment, including the ones that failed.

> All data is **synthetic** (generated with [Synthea](https://github.com/synthetichealth/synthea)).
> No real patient data is used anywhere in this project.

## Key results

| What was measured | Result |
|---|---|
| Retrieval, 180 auto-generated questions | Cross-encoder reranking raised **Hit@1 from 73.3% to 90.0%** (MRR 0.813 → 0.917) |
| Lay-language questions ("high blood pressure" vs. "hypertension") | Dense retrieval nearly doubled recall: **Hit@5 45.0% → 85.0%** vs. BM25 |
| Exact-fact questions (labs, counts, active meds), 45 questions | RAG over notes: **15.6%** → + structured facts: **51.1%** → + time-aware retrieval: **82.2%** → SQL router: **100%** |
| Confident wrong answers on the same 45 questions | RAG over notes **0%** → + structured facts **35.6%** → + time-aware **11.1%** → SQL router **0%** |
| Latency per question (MacBook Air, 8 GB) | RAG ~4–5 s vs. SQL router **0.07 s** |
| Question routing on 3 independent held-out sets | 87.5% → 55.0% → 75.0% route accuracy, with unsafe answers reduced from 9 to 3 per 20 questions (details below) |
| 12-month high-cost prediction, 1,535 unseen patients one year later | Gradient boosting **AUROC 0.902** [0.87–0.93], **AUPRC 0.650** [0.58–0.72] vs. prior-cost baseline 0.849 / 0.527; improvement significant (paired bootstrap), **calibration error 0.014** |
| Privacy | **0** patient names left in 38,004 note chunks (automated check); **0** cross-patient leaks across all isolation tests |

## Architecture

```mermaid
flowchart LR
    S[Synthea<br/>FHIR R4 bundles] --> E[ETL<br/>build_db.py]
    E --> DB[(DuckDB<br/>12 tables)]
    E --> ID[(patient_identity<br/>names + addresses only)]
    DB --> N[De-identify notes<br/>prepare_notes.py]
    N --> C[Chunks: notes +<br/>labs/visits/Rx as text]
    C --> IDX[BM25 + embeddings]

    Q[Clinician question] --> R{Router<br/>LLM intent + code checks}
    R -->|exact facts| SQL[SQL answers<br/>labs · visit counts · meds]
    R -->|everything else,<br/>or anything SQL can't fully cover| RAG[Time-aware hybrid RAG<br/>BM25 + dense + rerank]
    SQL --> DB
    RAG --> IDX
    RAG --> LLM[Local LLM<br/>qwen2.5:3b via Ollama]
    SQL --> A[Answer + evidence rows<br/>+ 'Understood as' echo]
    LLM --> V[Citation validation] --> A
```

## How it works

### 1. Data and privacy (`build_db.py`, `prepare_notes.py`)
- 109 synthetic patients → 12 DuckDB tables: 6,334 encounters, 61,892 observation rows,
  4,819 prescriptions, 11,153 claims with explanations of benefit, 6,334 clinical notes.
- **Identifiers are isolated**: names and addresses live only in `patient_identity`; every other
  table is keyed by an opaque `patient_id`.
- **Note de-identification**: patient names masked to `[PATIENT]`, ages over 89 grouped as `90+`
  (HIPAA Safe Harbor style). Dates are kept because clinical questions need them, which in a real
  deployment makes this a *limited data set* (needs a data use agreement or date shifting).
- **Automated PHI leak check**: the pipeline fails if any patient name survives masking.
- Data-quality checks: every row must link to a known patient; timestamps with mixed UTC offsets
  (daylight saving) are normalized to UTC.

### 2. Retrieval (`retrieval.py`)
- **Patient-scoped by construction**: each search is restricted to one patient's chunks *before*
  ranking, and results are re-checked afterwards (defense in depth).
- **Hybrid**: BM25 (exact terms like drug names) + dense embeddings (`all-MiniLM-L6-v2`, meaning),
  fused with Reciprocal Rank Fusion, then reranked by a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
- **Time-aware**: date-window filtering ("last 12 months") and recency ordering ("most recent").

### 3. Grounded answers (`answer.py`)
- Local LLM (qwen2.5:3b, temperature 0) with **structured JSON output**: status, answer, citations.
- **Citations are validated in code**: invented source IDs are dropped, and an "answered" response
  with no valid citation is downgraded to `unsupported`.
- Says **"not documented"** instead of guessing.

### 4. Router (`router.py`)
The LLM decides the **intent**; deterministic code checks every **detail**:
- **Dates come only from code** (the LLM misread "last year" as 2023 when it was allowed to output dates).
- **Grounding**: a lab, condition or drug is used only if the question actually names it.
- **Coverage check**: SQL answers only if *every* part of the question is supported. Unsupported
  labs (TSH, SpO2), visit types (PCP, specialty, PT sessions), drug classes, comparisons, "why"
  questions and unreadable time windows go to RAG, with the reason recorded.
- **Documented negatives vs. missing data**: "None. No active medications for diabetes (checked all
  2 prescriptions on file)" is a definite answer. A named drug that is no longer active returns its
  last prescription date and status instead of a bare "None".
- **Interpretation echo**: every answer states what was actually looked up, e.g. *"Counted emergency
  encounters in the last 12 months (2025-12-10 to 2026-12-10)"*, so a misunderstood question is visible.

## Evaluation

### Retrieval: 180 auto-generated questions with known answers (`eval_retrieval.py`)
Questions are generated from structured data so the correct note chunks are known. The same
(patient, condition) pairs are asked in **clinical** and **everyday** wording.

| Method | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| BM25 | 65.6% | 80.0% | 0.705 |
| Dense | 78.9% | 83.3% | 0.805 |
| Hybrid (RRF) | 73.3% | 92.2% | 0.813 |
| **Hybrid + cross-encoder rerank** | **90.0%** | **93.3%** | **0.917** |

By question type (Hit@1 / Hit@5): clinical wording, reranked: 98.3% / 98.3%; everyday wording: BM25
18.3% / 45.0%, dense 80.0% / 85.0%, reranked 76.7% / 83.3%; medication names, reranked: 95.0% / 98.3%.

### RAG vs. SQL on exact-fact questions: 45 questions (`eval_router.py`)

| System | Labs | ER counts | Active meds | **All** | Confident wrong |
|---|---|---|---|---|---|
| RAG over notes | 0.0% | 13.3% | 33.3% | **15.6%** | 0.0% |
| RAG + structured facts as text | 33.3% | 26.7% | 93.3% | **51.1%** | 35.6% |
| RAG + facts + time-aware retrieval | 66.7% | 86.7% | 93.3% | **82.2%** | 11.1% |
| **SQL router** | 100% | 100% | 100% | **100%** | 0.0% |

**Error analysis** (RAG + structured facts): of 10 confident lab errors, **9 reported a real but
outdated value** and 1 was invented; all 6 count errors **included visits outside the requested time
window**. These are recency and time-window failures, which motivated time-aware retrieval, and
explain why exact facts are routed to SQL. RAG over notes scored 0% on labs because Synthea notes
never contain lab values (0 of 38,004 chunks mention HbA1c): the facts were simply not in its corpus.

*The SQL router is expected to score 100% here because ground truth comes from the same tables; the
finding is how RAG fails on these questions, not that SQL is correct.*

### Routing on realistic and held-out questions (`eval_routing.py`)
Template questions overstate a rule-based router, so routing was tested on questions it was not
built from:

| Question set | Router version | Route | Route + details |
|---|---|---|---|
| 50 hand-written paraphrases, test split | regex rules | 64.0% | 56.0% |
| same | LLM intent classifier | 100% | 84.0% |
| **Held-out v1** (24; 4 hand-written + 20 from a separate LLM that never saw the router) | LLM + code checks | **87.5%** | **75.0%** |
| **Held-out v2** (20; many out-of-scope questions) | + scope guard | **55.0%** (in-scope 100%, out-of-scope 40%) | 55.0% |
| **Held-out v3** (20, new) | + coverage check | **75.0%** | **70.0%** |

Each held-out set was labeled **before** running, and each router version was built from the
previous set's failures, so every held-out number comes from questions the evaluated version had
never seen. Unsafe outcomes (a confident wrong answer) fell from 9 of 20 (v2) to 3 of 20 (v3); the
remaining failures led to the visit whitelist, comparison guard and current-vs-history rule in the
latest version, which has **not yet been measured on a fresh held-out set**.

### Cost-risk model: 12-month high-cost prediction (`build_risk_dataset.py`, `train_risk.py`)

**Question:** using only what is known about an adult today, will they be in the top 10% of
healthcare cost over the next 12 months? (A common task for care-management outreach.)

**Data:** 10,000 living + 1,525 deceased synthetic patients (Synthea CSV export, 2.9 GB), generated
on a Google Cloud Compute Engine VM and then deleted.

**Leakage-safe design**
- **Index date (T0):** features use only events **before** T0; the label uses only events in the
  12 months **after** T0. A unit test checks that adding future events changes the label but never
  the features.
- **Different patients and a later time:** train = 80% of patients indexed at 2024-12-13; test =
  the **other 20%** indexed one year later (2025-12-13). Split by a deterministic hash; overlap = 0.
- **Threshold from train only:** high cost = above the train 90th percentile ($48,643).
- **Cost** = encounter costs + medication costs prorated over each prescription's active days.
- **Eligible:** alive, 18+, at least one encounter in the 2 years before T0.
- **46 features:** prior encounter and medication cost, visits by type, active condition and
  medication counts, latest HbA1c / systolic BP / BMI (3 years), age, sex, 30 chronic-condition flags.
  Race and ethnicity are **never** features; they are used only for the subgroup check.

**Results on 1,535 test patients (10.0% high-cost), 95% bootstrap CIs (1,000 draws)**

| Model | AUROC | AUPRC | Precision@top 10% | Brier | Calibration error (ECE) |
|---|---|---|---|---|---|
| Prior-year cost only (baseline) | 0.849 [0.81–0.88] | 0.527 [0.45–0.61] | 0.578 [0.49–0.66] | – | – |
| Logistic regression | 0.870 [0.84–0.90] | 0.567 [0.49–0.64] | 0.513 [0.44–0.60] | 0.063 | 0.016 |
| **Gradient boosting** | **0.902** [0.87–0.93] | **0.650** [0.58–0.72] | 0.571 [0.46–0.66] | **0.055** | **0.014** |

**Is it better than the baseline?** Paired bootstrap of model minus baseline on the same patients:

| Model | AUROC difference | AUPRC difference | Verdict |
|---|---|---|---|
| Logistic regression | +0.021 [−0.001, +0.043] | +0.040 [−0.015, +0.097] | no clear difference |
| **Gradient boosting** | **+0.053** [+0.020, +0.086] | **+0.123** [+0.066, +0.180] | **better** |

**Honest reading**
- Prior-year cost is a strong baseline, as in real claims data. Gradient boosting ranks patients
  clearly better **overall**, but **at the top-10% cutoff its precision equals the baseline**
  (0.571 vs. 0.578). The gain is in the ranking below the very top, which matters if outreach
  capacity is larger than 10%.
- **Scale mattered:** on a first 2,284-patient cohort (305 test patients) no model was
  distinguishable from the baseline; the CIs were too wide. 5× more test patients made the
  difference measurable.
- Top features (permutation importance, drop in AUPRC): prior cost (+0.395), prior medication cost
  (+0.097), sex (+0.059), age (+0.057); everything else ≤ 0.012.

![Calibration plot](docs/risk_calibration.png)

**Subgroup check** (gradient boosting; *flagged* = in the top 10% of scores overall)

| Group | n | Actually high-cost | Flagged | AUROC |
|---|---|---|---|---|
| Female | 816 | 13.7% | 14.0% | 0.848 |
| Male | 719 | 5.8% | 5.6% | 0.939 |
| Age 18–44 | 672 | 11.5% | 12.8% | 0.861 |
| Age 45–64 | 563 | 7.1% | 5.2% | 0.871 |
| Age 65+ | 300 | 12.3% | 13.0% | 0.977 |
| Asian | 95 | 4.2% | 7.4% | 0.937 |
| Black | 149 | 9.4% | 7.4% | 0.902 |
| White | 1,251 | 10.6% | 10.6% | 0.901 |

Flag rates track actual high-cost rates for sex and the 65+ group. Black patients are **slightly
under-flagged** (7.4% flagged vs. 9.4% high-cost) and ranking is weaker for women (AUROC 0.848);
groups under ~150 patients are too small for firm conclusions. **Cost is not the same as health
need**: a cost label can under-prioritize groups who receive less care for the same illness
(Obermeyer et al., *Science* 2019), so a real deployment would also test a need-based label.

### Tests
`python -m pytest -q test_router.py test_risk_dataset.py`: **70 unit tests**: 66 for the router
(including every failure found in the held-out sets) and 4 for the risk dataset (no future
information in features, feature values, medication cost proration, deterministic patient split).

## Limitations
- **Synthetic data**: Synthea is rule-generated; some values are clinically unrealistic (e.g. HbA1c
  around 3%), notes never contain lab values, and pharmacy claims carry no payment amounts.
  Results show the *method* works, not clinical validity.
- **Small copilot evaluation sets** (45–180 questions, one random seed, 109 patients); no confidence
  intervals for the copilot yet (the risk model has them).
- **Risk model**: Synthea costs follow its own price tables and disease rules, so real claims would
  be noisier (coding errors, gaps in coverage, billing quirks); one Synthea seed and one
  state (Massachusetts); no hyperparameter search; cost label, not need.
- **Rule-based coverage checks will always have gaps**: each new held-out set found new phrasings.
  The interpretation echo is the safety net for what the rules miss.
- **Scope**: SQL covers 11 labs/vitals, visit counts (all / emergency / inpatient) and medication
  lists; lab trends return the 5 most recent values regardless of the requested window.
- **Small local models** (3B LLM, MiniLM embeddings) chosen to run on an 8 GB laptop.

## Demo app

```bash
streamlit run app.py
```

Pick a synthetic patient (shown only by age, sex and conditions; never by name), ask a question or
click an example, and see how it was understood, which route answered it (SQL or RAG), the answer,
and its evidence: database rows for SQL answers, cited note chunks for RAG answers. Streamlit usage
statistics are disabled in `.streamlit/config.toml`.

## Run it

Requirements: Python 3.10+, Java 17+ (for Synthea), [Ollama](https://ollama.com) with `qwen2.5:3b`.

```bash
pip install -r requirements.txt
curl -L -O https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar
java -jar synthea-with-dependencies.jar -p 100 -s 42 Massachusetts   # synthetic patients -> output/fhir

python build_db.py              # FHIR -> DuckDB + data-quality checks
python prepare_notes.py         # de-identify + chunk notes + PHI leak check
python build_fact_chunks.py     # labs / visits / prescriptions as text chunks
python build_embeddings.py      # notes corpus
python build_embeddings.py all  # notes + facts corpus

python router.py <patient_id> "How many ER visits in the last 12 months?"
python router.py <patient_id> "Has the patient had a chest cold or lung infection?"
```

Evaluations: `build_eval_set.py` + `eval_retrieval.py`, `eval_router.py`, `eval_routing.py --llm --file eval/<set>.jsonl`.

**Cost-risk model** (10,000 patients took about 20 minutes on a 4-vCPU Google Cloud VM; 2.9 GB CSV):

```bash
mkdir -p cohort && cd cohort
java -Xmx12g -jar ../synthea-with-dependencies.jar -p 10000 -s 2026 \
  --exporter.fhir.export=false --exporter.hospital.fhir.export=false \
  --exporter.practitioner.fhir.export=false --exporter.csv.export=true \
  --exporter.csv.excluded_files=claims_transactions.csv,imaging_studies.csv,supplies.csv,devices.csv \
  Massachusetts
cd ..
python -m pytest -q test_risk_dataset.py
python build_risk_dataset.py cohort/output/csv data/risk   # leakage-safe train/test parquet files
python train_risk.py                                       # metrics, CIs, calibration, subgroups
```

## Project files

| File | Purpose |
|---|---|
| `explore_fhir.py`, `explore_db.py` | First look at the FHIR bundles and the database |
| `build_db.py` | FHIR R4 → DuckDB ETL with identity separation and data-quality checks |
| `prepare_notes.py` | Note de-identification, section chunking, PHI leak check |
| `build_fact_chunks.py` | Structured records written as text for RAG |
| `build_embeddings.py`, `retrieval.py` | Embeddings; patient-scoped hybrid, reranked, time-aware retrieval |
| `answer.py` | Grounded LLM answers with citation validation |
| `router.py` | LLM intent classifier, coverage checks, SQL answers, interpretation echo |
| `build_eval_set.py`, `eval_retrieval.py` | Retrieval evaluation |
| `eval_router.py` | RAG vs. SQL experiment |
| `eval_routing.py`, `eval/` | Routing evaluation on paraphrase and held-out question sets |
| `app.py` | Streamlit demo UI |
| `build_risk_dataset.py` | Leakage-safe cohort: index dates, patient split, prorated costs, features |
| `train_risk.py` | Baseline vs. logistic regression vs. gradient boosting; CIs, calibration, subgroups |
| `test_router.py`, `test_risk_dataset.py` | Unit tests |

## Next steps
- Fresh held-out set for the latest router version
- Risk model: need-based label alongside cost (fairness), SHAP explanations per patient
- Care-gap detection (e.g. diabetes with HbA1c above target and no medication on record)
- Prior-authorization assistant over public coverage policies, with a human reviewer in the loop
- Validate on real de-identified data (MIMIC-IV)
- 100,000+ patients with PySpark; serve records through a FHIR server
