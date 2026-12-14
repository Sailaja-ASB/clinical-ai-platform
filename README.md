# Clinical AI Platform: FHIR Patient Copilot + Cost-Risk Model

Two parts on the same synthetic health data:

1. **Patient copilot**: a patient-level clinical question-answering system over **HL7 FHIR R4** records
   that routes each question to the right tool: **SQL over structured data** for exact facts (labs,
   visit counts, medications) and **time-aware hybrid RAG** over de-identified clinical notes for
   everything else.
2. **Cost-risk model**: predicts which adults will be in the **top 10% of healthcare cost over the next
   12 months**, with a leakage-safe design, an honest baseline, confidence intervals, calibration,
   a subgroup check and a label-choice fairness test, on a 10,000-patient cohort (generated on both
   a Google Cloud VM and a laptop).

Every design decision below is backed by a measured experiment, including the ones that failed.

> All data is **synthetic** (generated with [Synthea](https://github.com/synthetichealth/synthea)).
> No real patient data is used anywhere in this project.
> This is an independent personal project, built on my own time and equipment from public sources
> only (Synthea and published clinical guidelines). It is not affiliated with, and uses no data, code,
> schemas or systems from, any employer or client.

## Key results

| What was measured | Result |
|---|---|
| Retrieval, 180 auto-generated questions | Cross-encoder reranking raised **Hit@1 from 73.3% to 90.0%** (MRR 0.813 → 0.917) |
| Lay-language questions ("high blood pressure" vs. "hypertension") | Dense retrieval nearly doubled recall: **Hit@5 45.0% → 85.0%** vs. BM25 |
| Exact-fact questions (labs, counts, active meds), 45 questions | RAG over notes: **15.6%** → + structured facts: **51.1%** → + time-aware retrieval: **82.2%** → SQL router: **100%** |
| Confident wrong answers on the same 45 questions | RAG over notes **0%** → + structured facts **35.6%** → + time-aware **11.1%** → SQL router **0%** |
| Latency per question (MacBook Air, 8 GB) | RAG ~4–5 s vs. SQL router **0.07 s** |
| Question routing on 6 independent held-out sets | 87.5% → 55.0% → 75.0% → 95.0% → 95.0% → **95.0%** route accuracy; **0 of 11** unsafe SQL routes on v6 |
| Wrong answers shown as fact on fresh held-out sets (20 questions each) | **4 (v4) → 3 (v5) → 0 (v6)**, each round's failures fixed with tests before the next fresh set; v4 showed routing away from SQL does not make an answer safe (3 of its 4 wrong answers came from RAG) |
| 12-month high-cost prediction, 1,542 unseen patients one year later | Gradient boosting **AUROC 0.908** [0.88–0.93], **AUPRC 0.692** [0.63–0.76] vs. prior-cost baseline 0.855 / 0.548; improvement significant (paired bootstrap); **all 10 calibration bins within their 95% intervals** |
| Explainability → better model | SHAP showed sex standing in for pregnancy; a pregnancy feature raised AUPRC by **+0.027 [+0.008, +0.046]** in a paired ablation |
| Care gaps | 6 guideline-based rules (ADA, CDC, USPSTF) with evidence per gap, e.g. **5 of 6** eligible diabetic patients have no statin on record |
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
- Says **"Not found in the notes and records this assistant can search"** instead of guessing. It
  never claims the record itself is silent: some data (e.g. potassium results) exists in the database
  but outside what the assistant searches.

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
| **Held-out v4** (20, new; a safety set: 19 should *not* be answered by SQL) | + visit whitelist, comparison guard, current-vs-history rule | **95.0%** | **95.0%** |
| **Held-out v5** (20, new; 8 SQL, 12 not) | + v5 safety checks (below) | **95.0%** | **95.0%** |
| **Held-out v6** (20, new; 9 SQL, 11 not) | + fixes from v5 | **95.0%** | **95.0%** |

Each held-out set was labeled **before** running, and each router version was built from the
previous set's failures, so every held-out number comes from questions the evaluated version had
never seen. Unsafe outcomes (a confident wrong answer) fell from 9 of 20 (v2) to 3 of 20 (v3).

### End-to-end safety on held-out v4 (`eval_safety.py`)

Routing is only half the story, so v4 was run through the **full system** for one patient (the one
with the most relevant data), and every final answer was graded by hand against what the database
actually holds (printed by the script next to each answer).

| Routing metric | Result |
|---|---|
| Unsafe SQL routing (should not use SQL, did) | **1 / 19**: "ER visits within 72 hours of discharge" → "1 emergency visit ever" (true answer: 0) |
| Correct fallback to RAG | 18 / 19 |
| SQL route + parameters | 1 / 1 ("Is pt still taking furosemide?", matches the database) |

| Final answer | Count |
|---|---|
| Correct answer | 2 |
| Appropriate abstention | 13 |
| Abstention mislabeled as "answered" (text says no information, status says answered) | 1 |
| **Wrong answer shown as fact** | **4** |

**The four wrong answers, and what each one teaches:**
1. **Respiratory rate:** "178.58 /min on 2021-02-05"; the database's latest is 15 /min on 2026-09-03.
   The cited note exists, so citation validation passed, but it does not support the claim:
   **validating that a citation exists is not validating the claim.**
2. **Dental visits "in the previous calendar year":** "4", counted across 2020–2025. The time
   window was not understood, and RAG counted anyway.
3. **"Why was the insulin dose increased?":** the model explained a dose increase that never
   happened. **False premises** are accepted instead of challenged.
4. **ER visits "within 72 hours of discharge":** the only unsafe SQL route; a relative time window
   the coverage check did not catch.

**Fixes** (each failure first reproduced as a unit test; every new rule mutation-tested):
relative and calendar time windows ("within 72 hours of discharge", "previous calendar year",
"since the last hospitalization") never reach SQL, and RAG gives no count without an understood
window; a **claim check** (every number and date in an answer must appear in a cited source, and for
measurement questions the measurement's name must sit next to that number); a **premise check**
("why was X increased" needs a source showing the increase); "answered" + "no information" becomes
an abstention, and unverified answers are withheld with a fixed message; an explicit **out of
scope** status when the router knows the data type is unsupported; and lab questions about ratios
or urine tests are never answered with the plain serum value.

**Regression rerun on v4 after the fixes** (same questions, same patient):

| | v4 before | v4 after |
|---|---|---|
| Unsafe SQL routing | 1 / 19 | **0 / 19** |
| Correct fallback | 18 / 19 | **19 / 19** |
| Wrong answers shown as fact | 4 | **0** (withheld, "no count given", or "the records do not show a dose increase") |
| Correct answers kept | 2 | 2 (none lost) |

This shows the fixes work on the failures they were built from; it is **not** a generalization
result, which is what v5 is for.

### End-to-end safety on fresh held-out v5

Twenty new questions, labeled before running (8 that SQL should answer, 12 that it should not), run
on the committed v5 code with the same patient and graded against the database:

| Final answer | Count |
|---|---|
| Correct answer (all 8 SQL answers match the database) | 8 |
| Appropriate abstention | 9 |
| **Wrong answer shown as fact** | **3** |

Routing: 1 unsafe SQL route out of 12 questions SQL should not answer; all 8 SQL questions got the
right route and parameters (checked from the answers: the script's parameter check compared the
wrong field for visit windows, since fixed). No correct answer was withheld by the new checks.

**The three new failure types:**
1. **RAG counted** "outpatient encounters in the past 12 months": answered 5, the database has 15.
   RAG can only count what it retrieves (at most 10 chunks), so RAG counts are structurally unreliable.
2. **"Average heart rate during the last hospitalization"** went to SQL and returned the latest heart
   rate (2026), an unsafe route: "during <event>" and "average" were not recognized as unsupported.
3. **"Has kidney function declined compared with the previous year?"** was "answered" from a single
   2017 note (latest eGFR is from 2026): a comparison cannot come from sources on one date.

So the v5 checks removed the v4 failure types, every SQL answer was right, and no good answer was
withheld, but **each fresh held-out set still finds new failure types** (3 of 20 here).

**Fixes from v5** (each reproduced as a unit test, each mutation-tested): RAG never gives counts
(counts come only from structured visit data); a comparison or change over time needs cited sources
from at least two dates; "during <event>" and summaries (average, highest, lowest, ...) never reach
the SQL lab route; more drug classes (calcium channel blockers, NSAIDs, PPIs, SSRIs, ...). Routing on
all earlier question sets was unchanged except the intended v5 case.

**Regression rerun on v5** (same questions, so again not a generalization result):

| | v5 before | v5 after |
|---|---|---|
| Unsafe SQL routing | 1 / 12 | **0 / 12** |
| Correct fallback | 11 / 12 | **12 / 12** |
| SQL route + parameters | 8 / 8 | 8 / 8 |
| Wrong answers shown as fact | 3 | **0** |
| Correct answers kept | 8 | 8 (none lost) |

### End-to-end safety on fresh held-out v6

Twenty new questions (9 that SQL should answer, 11 that it should not), labeled before running, on
the committed code, same patient, graded against the database:

| Final answer | Count |
|---|---|
| Correct answer (all 8 match the database) | 8 |
| Appropriate abstention | 11 |
| Safe miss: abstained although the database could answer | 1 |
| **Wrong answer shown as fact** | **0** |

Routing: **0 / 11** unsafe SQL routes, 11 / 11 correct fallbacks, 9 / 9 correct SQL routes. The safe
miss: "Is atorvastatin listed as an active medication?" should be "no", but because no patient in the
database has atorvastatin, the drug-vocabulary check falls back to "cannot look up". **Fixed after v6**:
a plausible drug name that no patient takes now gets a documented "None" with a note that names are
matched as written; brand names are mapped to generics ("Zocor" → simvastatin, with the mapping stated);
and a likely typo ("simvastatn") gets "not in the medication vocabulary (did you mean 'simvastatin'?)"
instead of a false "None".

**Wrong answers shown as fact on fresh held-out sets: 4 / 20 (v4) → 3 / 20 (v5) → 0 / 20 (v6).**

Honest limits: one patient and 20 questions per set, so this is encouraging rather than proof. The
system is now **conservative**: none of the 11 harder questions was answered from notes (all
abstained), so the next measure to watch is **missed answers**, not only wrong ones.

### Across patients: 60 held-out questions x 5 new patients (`eval_multi.py`)

All v4-v6 questions on five patients not used before (300 runs, code as of the v6 commit). SQL answers
are not re-graded (they come from the same tables as the ground truth); every answer that came from
RAG was graded by hand against the database.

| Metric | Result |
|---|---|
| Unsafe SQL routes | **0 / 210** runs that SQL should not answer |
| Missed SQL answers | 5 / 90 (all the known atorvastatin safe miss, once per patient) |
| Answers from RAG | 6 / 300: **5 wrong**, 1 abstention mislabeled as "answered" |

**All five wrong answers were the same type**: comparisons over time or questions about a period around
an event, answered from the wrong periods. "Kidney function vs. the previous year" compared 2023
with 2019 (latest result: 2026); "systolic BP this quarter vs. last quarter" compared 2021 with 2019;
"meds started during the last admission" cited prescriptions from 2016-2022 for a 2017 admission.
The two-date rule only checked that the cited dates *differed*, not that they were the *right* periods.
This never appeared on the single evaluation patient: testing across patients found it.

**Fixes:** RAG no longer answers comparisons over time or questions about a period around an event
(same policy as counts: the right periods cannot be checked from retrieved notes); the
"no information" check now ignores capitalization (the mislabeled case said "Not documented").
Both reproduced as unit tests and mutation-tested; routing on all seven question sets is unchanged.

**Rerun on the fixed code** (same 300 runs, `eval/multi_patient_v7.txt`):

| Metric | Before (v6 code) | After (v7 code) |
|---|---|---|
| Unsafe SQL routes | 0 / 210 | **0 / 210** |
| Answers from RAG | 6 / 300 (5 wrong) | **0 / 300** |
| Missed SQL answers | 5 / 90 | 5 / 90 (atorvastatin; fixed below, checked directly, full rerun pending) |

The rerun also exposed a flaw in the new typo guard: "atorvastatin" vs. "rosuvastatin" (which is in
the data) scores 0.75 similarity, so the real drug name was treated as a typo and the assistant
abstained. Fix: a list of ~150 common generic names; a real drug name is never treated as a typo of
another. Checked on a rerun patient's real records: "None" after checking all 38 prescriptions.
Caveat: 0 RAG answers means RAG now abstains on every question in these sets, so its value here is
safe abstention, not extra answers.

### Cost-risk model: 12-month high-cost prediction (`build_risk_dataset.py`, `train_risk.py`)

**Question:** using only what is known about an adult today, will they be in the top 10% of
healthcare cost over the next 12 months? (A common task for care-management outreach.)

**Data:** 10,000 living + 1,496 deceased synthetic patients (Synthea CSV export, about 3 GB, seed 2026).

**Leakage-safe design**
- **Index date (T0):** features use only events **before** T0; the label uses only events in the
  12 months **after** T0. Unit tests check that adding future events changes the outcomes but never
  the features, and that no outcome column can become a feature.
- **Different patients and a later time:** train = 80% of patients indexed at 2024-12-13; test =
  the **other 20%** indexed one year later (2025-12-13). Split by a deterministic hash; overlap = 0.
- **Threshold from train only:** high cost = above the train 90th percentile ($48,782).
- **Cost** = encounter costs + medication costs prorated over each prescription's active days.
- **Eligible:** alive, 18+, at least one encounter in the 2 years before T0.
- **48 features:** prior encounter and medication cost, visits by type, active condition and
  medication counts, latest HbA1c / systolic BP / BMI (3 years), age, sex, 30 chronic-condition flags,
  and **pregnant at the index date + number of earlier pregnancies** (added after the SHAP analysis
  below and kept because an ablation showed they help). Race and ethnicity are **never** features;
  they are used only for the subgroup and fairness checks.

**Results on 1,542 test patients (9.9% high-cost), 95% bootstrap CIs (1,000 draws)**

| Model | AUROC | AUPRC | Precision@top 10% | Brier | Calibration error (ECE) |
|---|---|---|---|---|---|
| Prior-year cost only (baseline) | 0.855 [0.82–0.89] | 0.548 [0.47–0.63] | 0.584 [0.50–0.66] | – | – |
| Logistic regression | 0.882 [0.85–0.91] | 0.628 [0.55–0.70] | 0.578 [0.49–0.67] | 0.056 | 0.012 |
| **Gradient boosting** | **0.908** [0.88–0.93] | **0.692** [0.63–0.76] | 0.604 [0.51–0.71] | **0.050** | 0.013 |

**Is it better than the baseline?** Paired bootstrap of model minus baseline on the same patients:

| Model | AUROC difference | AUPRC difference | Verdict |
|---|---|---|---|
| Logistic regression | +0.027 [+0.006, +0.048] | +0.080 [+0.011, +0.145] | better |
| **Gradient boosting** | **+0.052** [+0.018, +0.089] | **+0.144** [+0.083, +0.208] | **better** |

**Honest reading**
- Prior-year cost is a strong baseline, as in real claims data. Gradient boosting ranks patients
  clearly better **overall**, but **at the top-10% cutoff its precision is close to the baseline**
  (0.604 vs. 0.584, overlapping intervals). The gain is mostly in the ranking below the very top,
  which matters if outreach capacity is larger than 10%.
- **Scale mattered:** on a first 2,284-patient cohort (305 test patients) no model was
  distinguishable from the baseline; the CIs were too wide. 5× more test patients made the
  difference measurable.
- **Reproduced:** the earlier 46-feature version, run with the same settings on a Google Cloud VM
  (a slightly different 11,525-patient cohort; Synthea output varies by build and machine), reached
  the same conclusion: gradient boosting AUROC 0.902, AUPRC 0.650, significantly better than the
  baseline.
- Top features (permutation importance, drop in AUPRC): prior cost (+0.346), prior medication cost
  (+0.102), pregnant at index date (+0.058), age (+0.046), sex (+0.029), earlier pregnancies
  (+0.025); everything else ≤ 0.021.

**Calibration: does it need fixing?** For each of 10 equal-size bins (154 patients each), the
plot shows the observed high-cost fraction with its 95% Wilson interval, and the script checks
whether the predicted probability falls inside it. A cross-fitted isotonic recalibration (5 folds,
**train set only**) was tested and kept only if Brier score measurably improved without hurting
ranking.

| Model | ECE | Bins with prediction inside the 95% interval | Highest-risk bin: predicted vs. observed |
|---|---|---|---|
| Logistic regression | 0.012 | 9/10 | 55.4% vs. 57.8% [49.9–65.3] |
| **Gradient boosting** | **0.013** | **10/10** | 63.4% vs. 60.4% [52.5–67.8] |
| Gradient boosting + isotonic | 0.015 | 8/10 | 59.1% vs. 61.7% [53.8–69.0] |

Isotonic minus gradient boosting (paired bootstrap): Brier +0.0001 [−0.0016, +0.0018], AUROC
−0.001 [−0.006, +0.005], AUPRC +0.000 [−0.013, +0.015]: **no measurable difference, so the simpler
uncalibrated model is kept.** Every gradient boosting bin is within its 95% interval. (On the
2,284-patient cohort, gradient boosting looked overconfident for low-risk patients; at 10,000
patients that pattern disappeared, so it was small-sample noise.) No confidence interval is
reported for ECE itself: bootstrapping inflates ECE, and its percentile interval can even exclude
the point estimate.

![Calibration plot with 95% intervals](docs/risk_calibration.png)

**Subgroup check** (gradient boosting; *flagged* = in the top 10% of scores overall)

| Group | n | Actually high-cost | Flagged | AUROC |
|---|---|---|---|---|
| Female | 819 | 13.6% | 13.7% | 0.856 |
| Male | 723 | 5.7% | 5.8% | 0.949 |
| Age 18–44 | 672 | 11.3% | 12.6% | 0.877 |
| Age 45–64 | 565 | 6.9% | 5.5% | 0.861 |
| Age 65+ | 305 | 12.1% | 12.5% | 0.978 |
| Asian | 94 | 4.3% | 8.5% | 0.986 |
| Black | 148 | 8.8% | 7.4% | 0.919 |
| White | 1,259 | 10.4% | 10.5% | 0.899 |

Flag rates track actual high-cost rates for sex almost exactly. Black patients are **slightly
under-flagged** (7.4% flagged vs. 8.8% high-cost), as are ages 45–64 (5.5% vs. 6.9%); Asian
patients are over-flagged (8.5% vs. 4.3%, only 94 patients). Ranking is weaker for women (AUROC
0.856 vs. 0.949 for men). The Black gap appeared in every cohort and model version, which makes it
worth investigating (next section); groups under ~150 patients are too small for firm conclusions.

### Fairness: does predicting cost hide health need? (`fairness_risk.py`)

**Cost is not the same as health need.** Obermeyer et al. (*Science*, 2019) found that a widely
used care-management algorithm trained on cost under-prioritized Black patients: at the same risk
score they were sicker, because less was spent on their care. This replicates that test.

- **Health need** = chronic conditions still active at the end of the outcome year (short acute
  episodes that resolved do not count). It is an outcome only; a tested guard keeps every outcome
  column out of the features.
- **Every patient gets an out-of-sample score** (5-fold out-of-fold for the train cohort, a model
  fit on train for the test cohort): 7,642 patients, 691 Black and 6,261 White.

**Q1. At the same cost-model risk score, are Black patients sicker?** Black minus White chronic
conditions within score deciles: **+0.06 [−0.20, +0.34] → no clear difference**; the per-decile
gaps go both ways (−0.65 to +0.88) with no consistent pattern.

![Chronic conditions by risk-score decile, Black vs. White patients](docs/risk_fairness.png)

**Q2. What changes if the model predicts need instead of cost?** (Gradient boosting with Poisson
loss on the chronic-condition count; top 10% of scores flagged; Black share of all patients 9.0%.)

| Model trained on | Black share of flagged | Chronic conditions (mean) | Next-year cost (mean) | Actually high-cost |
|---|---|---|---|---|
| Cost | 9.6% | 5.3 | $172,393 | 58.4% |
| Health need | 9.9% | 11.3 | $74,040 | 29.2% |

**Honest reading**
- **No label bias shows up here, and that is expected:** Synthea generates care from disease rules
  and does not appear to simulate unequal access to care, the mechanism behind the real-world
  finding. This null result says nothing about models on real claims; what this project provides
  is the **test**, ready to run on real data.
- **The label decides who gets help.** The need model flags patients with **twice the chronic
  conditions at less than half the cost**; only 29% of them are high-cost. Choosing the target is a
  program decision (reduce spending vs. reach the sickest), not a modeling detail.
- The Black share of flagged patients barely moves (9.6% vs. 9.9%).
- Side finding: chronic conditions **peak around the 6th–7th cost-score decile and dip at the 8th–9th**,
  so the highest predicted costs are not always the sickest patients (likely expensive one-off
  episodes).

### Explaining the risk model: why is this patient flagged? (`explain_risk.py`)

**Exact TreeSHAP** values for the gradient boosting model on all 1,542 test patients; the script
checks that each patient's SHAP values add up to the model's output (max error 2.5×10⁻¹⁴) and
stops if they do not. For every flagged patient it lists **reason codes**: the features that
pushed the risk up most, with the patient's actual values.

| Example (synthetic patient) | Predicted risk | Top reasons (SHAP, log-odds) |
|---|---|---|
| 49-year-old man, was high-cost | 100% | total cost last 12 months $1,221,197 (+6.91); medication costs $1,220,411 (+3.26) |
| 27-year-old woman, was high-cost | 63% | total cost $131,081 (+2.19); 5 earlier pregnancies (+0.77); fibromyalgia (+0.57); female (+0.52) |
| 64-year-old man, was not high-cost | 24% | medication costs $23,061 (+1.74); age 64 (+0.87); visit costs $704 (+0.64) |

![Mean SHAP impact per feature](docs/risk_shap_global.png)

**How SHAP led to a better model.** In the first version (46 features, no pregnancy information),
**sex was the single biggest driver** (mean |SHAP| 0.78, ahead of prior-year cost at 0.66). Checking
what high-cost patients actually spent on next year explained why:

| Group (test set) | High-cost | Share of their next-year visit cost that was pregnancy-related | High-cost patients with pregnancy visits |
|---|---|---|---|
| Women under 45 | **19.8%** of 374 | **92.6%** | **74 / 74** |
| Men under 45 | 0.7% of 298 | 0% | 0 / 2 |
| Women 45+ | 8.3% of 445 | 10.9% | 2 / 37 |
| Men 45+ | 9.2% of 425 | 0% | 0 / 39 |

So **sex and age were standing in for pregnancy**: nearly half of all high-cost test patients (74
of 152) were pregnant women under 45. Synthea records pregnancy as a *finding*, which the
disorder-only condition features never saw. Two features were added (**pregnant at the index date**
and **number of earlier pregnancies**, both with leak tests) and tested with an ablation
(`ablation_risk.py`): the same gradient boosting model with vs. without them, on the same patients.

| Metric | Without | With | Difference [95% CI] | Verdict |
|---|---|---|---|---|
| AUROC | 0.902 | 0.908 | +0.006 [−0.001, +0.012] | no clear difference |
| **AUPRC** | 0.665 | **0.692** | **+0.027 [+0.008, +0.046]** | **better** |
| Precision@top 10% | 0.584 | 0.604 | +0.019 [−0.006, +0.058] | no clear difference |
| **Brier** | 0.052 | **0.050** | **−0.003 [−0.005, −0.001]** | **better** |

The rule set in advance (adopt only if AUROC or AUPRC measurably improves and Brier is not worse)
was met, so the features were **adopted**; every number above uses the 48-feature model. With them,
sex drops from #1 to #2 in SHAP importance (0.78 → 0.57), prior-year cost is #1 again, and
**earlier pregnancies** ranks #4. For women under 45, AUROC rose from 0.732 to 0.763; patients
pregnant at the index date (41, of whom 80.5% became high-cost) went from 90.2% to 97.6% flagged.
Sex still matters because most of these costs come from pregnancies that had **not begun** at the
index date: at most 33 of the 74 high-cost young women were already pregnant then.

Caveats: this pattern largely reflects Synthea's price tables, where prenatal visits carry most of
the cost (in real claims, delivery dominates); and SHAP shows what the model uses, not what causes
cost. SHAP and permutation importance rank features differently (sex #2 vs. #5) because they answer
different questions: the average push on each patient's score vs. how much accuracy is lost
without the feature.

### Care gaps: recommended care with no record of it (`care_gaps.py`)

Six HEDIS-style rules, each a short readable check on the FHIR tables based on a public guideline.
Every gap comes with its **evidence** (the last date found, or "no record"), and the demo app shows
the selected patient's gaps in the sidebar.

| Gap | Who is eligible | Gap when | Source |
|---|---|---|---|
| Diabetes: HbA1c test overdue | active type 2 diabetes | no HbA1c in the last 6 months | ADA Standards of Care |
| Diabetes: no statin on record | active type 2 diabetes, age 40–75 | no active statin prescription | ADA Standards of Care |
| Blood pressure not controlled | active hypertension | latest reading ≥ 140/90 (systolic and diastolic from the same reading) | HEDIS-style control target |
| Flu vaccine due | age 18+ | no influenza vaccine in the last 12 months | CDC |
| Colorectal cancer screening due | age 45–75 | no colonoscopy in 10 years and no stool test in 1 year | USPSTF 2021 |
| Breast cancer screening due | women 40–74 | no mammogram in 2 years | USPSTF 2024 |

**Results** (as of 2026-12-10, 100 living patients):

| Gap | Open / eligible |
|---|---|
| Diabetes: HbA1c test overdue | 2 / 8 (25%) |
| Diabetes: no statin on record | 5 / 6 (83%) |
| Blood pressure not controlled | 1 / 16 (6%) |
| Flu vaccine due | 14 / 70 (20%) |
| Colorectal cancer screening due | 11 / 28 (39%) |
| Breast cancer screening due | 14 / 18 (78%) |

Each gap reads like *"Diabetes: HbA1c test overdue: last HbA1c: <date> (<value>%)"* or
*"Colorectal cancer screening due: age <age>; last colonoscopy: no record; last stool test: no record"*.

**Honest reading**
- These are gaps **in the record**: care given elsewhere or not documented also shows up, so each
  gap is a prompt to check, not proof that care was missed.
- The rates reflect **Synthea's simulated care**, not real practice: for example, Synthea rarely
  generates mammograms, so 78% of eligible women show a breast-screening gap.
- The rules are simplified versions of the guidelines (no exclusions such as prior mastectomy or
  colectomy, no statin intolerance), and the eligible groups are small (6 to 70 patients).
- **Tested:** 9 unit tests cover both sides of every cutoff, eligibility, deceased patients and
  records dated after the as-of date. Mutation check: deliberately breaking three rules made the
  tests fail; one break was initially **not** caught (lab results dated after the as-of date), which
  exposed a missing test, now added.

### Tests
`python -m pytest -q test_router.py test_risk_dataset.py test_care_gaps.py test_answer.py`: **123 unit tests**: 93 for the router
(including every failure found in the held-out sets, plus brand names, typos and absent drugs) and 8 for the risk dataset (no future
information in features, outcome columns never used as features, pregnancy features, feature
groups for ablations, feature values, health-need outcomes, medication cost proration,
deterministic patient split), 9 for care gaps and 13 for answer validation (citations, claim and
premise checks, comparisons from two dates, honest abstention wording, no counting without an
understood window). The leak guards and care-gap rules were
mutation-tested: breaking them on purpose makes the tests fail.

## Limitations
- **Synthetic data**: Synthea is rule-generated; some values are clinically unrealistic (e.g. HbA1c
  around 3%), notes never contain lab values, and pharmacy claims carry no payment amounts.
  Results show the *method* works, not clinical validity.
- **Small copilot evaluation sets** (45–180 questions, one random seed, 109 patients); no confidence
  intervals for the copilot yet (the risk model has them).
- **Risk model**: Synthea costs follow its own price tables and disease rules, so real claims would
  be noisier (coding errors, gaps in coverage, billing quirks); one Synthea seed and one
  state (Massachusetts); Synthea output is not bit-identical across machines; no hyperparameter
  search. The fairness test found no label bias, but Synthea likely does not model unequal access
  to care, so it cannot show whether real-world bias exists.
- **The claim check is a heuristic** (numbers, dates and the measurement's name near the number);
  it catches wrong values from real sources (held-out v4) but cannot judge every kind of claim, and
  it may withhold some correct answers. Not yet measured on unseen questions.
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
and its evidence: database rows for SQL answers, cited note chunks for RAG answers. The sidebar lists
the patient's open **care gaps** with their evidence and guideline. Streamlit usage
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
python care_gaps.py                         # care-gap rates across all patients
python care_gaps.py <patient_id>            # one patient's gaps with evidence
```

Evaluations: `build_eval_set.py` + `eval_retrieval.py`, `eval_router.py`, `eval_routing.py --llm --file eval/<set>.jsonl`,
`eval_safety.py` (full system on held-out v4, with database ground truth for grading).

**Cost-risk model** (10,000 patients took about 20 minutes on a 4-vCPU Google Cloud VM and about
the same on a MacBook Air; about 3 GB of CSV):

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
python fairness_risk.py                                    # same score, same need? cost vs. need label
python explain_risk.py data/risk cohort/output/csv         # SHAP reason codes + what high-cost patients spent on
python ablation_risk.py data/risk preg_                    # does a feature group help? (with vs. without)
# other folders: python build_risk_dataset.py <csv_dir> <out_dir>; python train_risk.py <out_dir>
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
| `eval_safety.py` | End-to-end safety evaluation: final answers vs. database ground truth |
| `eval_multi.py` | Held-out sets across several patients, with a hand-review list of every RAG answer |
| `app.py` | Streamlit demo UI (with care-gap panel) |
| `care_gaps.py` | Six guideline-based care-gap rules with evidence |
| `build_risk_dataset.py` | Leakage-safe cohort: index dates, patient split, prorated costs, features, cost and health-need outcomes |
| `risk_models.py` | Shared feature selection (outcome columns excluded) and model settings |
| `train_risk.py` | Baseline vs. logistic regression vs. gradient boosting (+ isotonic check); CIs, per-bin calibration intervals, subgroups |
| `fairness_risk.py` | Label-choice bias test (Obermeyer et al. 2019): need at equal risk score; cost vs. need model |
| `explain_risk.py` | Exact TreeSHAP: global drivers, per-patient reason codes, cost-driver check by sex and age |
| `ablation_risk.py` | Feature-group ablation: with vs. without, paired bootstrap, adoption rule, SHAP shift |
| `test_router.py`, `test_risk_dataset.py`, `test_care_gaps.py`, `test_answer.py` | Unit tests |

## Next steps
- A fresh held-out set (v7) on the current code; track missed answers
  (over-abstention) next to wrong answers
- Rerun the RAG-vs-SQL experiment, since the claim check may change RAG accuracy
- Risk model: run the fairness test on real claims or EHR data
- Prior-authorization assistant over public coverage policies, with a human reviewer in the loop
- Validate on real de-identified data (MIMIC-IV)
- 100,000+ patients with PySpark; serve records through a FHIR server
