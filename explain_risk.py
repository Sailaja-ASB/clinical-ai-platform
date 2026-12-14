"""Explain the gradient boosting cost-risk model with SHAP: why is THIS patient flagged?

- Exact TreeSHAP values on the test set (not an approximation). Checked: base value + sum of SHAP
  values must equal the model's raw output (log-odds) for every patient.
- Global view: mean |SHAP| per feature, compared with the permutation importance ranking.
- Patient view: "reason codes" for the flagged (top 10%) patients: the features that pushed each
  patient's risk up the most, with the patient's actual values.

SHAP explains what the MODEL does, not what causes high cost. Correlated features (e.g. prior cost
and its encounter / medication parts) share credit between them.

Optional: with the Synthea CSV folder as a second argument, also shows which kinds of encounters made
up the next-year cost of high-cost patients in each sex/age group (checks what the model's sex and
age signals stand for).

Usage:
    python explain_risk.py                               # reads data/risk/*.parquet
    python explain_risk.py <data_dir> [<synthea_csv_dir>]  # e.g. data/risk10k cohort/10k/output/csv
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from risk_models import feature_columns, gradient_boosting

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/risk"
CSV_DIR = sys.argv[2] if len(sys.argv) > 2 else None
TOP_FRACTION = 0.10
N_REASONS = 4
N_EXAMPLES = 3

train = pd.read_parquet(f"{DATA}/train.parquet")
test = pd.read_parquet(f"{DATA}/test.parquet")
FEATURES = feature_columns(train)
model = gradient_boosting().fit(train[FEATURES], train.high_cost)  # same model as train_risk.py
X = test[FEATURES]
risk = model.predict_proba(X)[:, 1]

explanation = shap.TreeExplainer(model)(X)
values, base = explanation.values, float(np.ravel(explanation.base_values)[0])
error = float(np.abs(base + values.sum(axis=1) - model.decision_function(X)).max())
assert error < 1e-6, f"SHAP values do not add up to the model output (max error {error})"

vocab = pd.read_csv(f"{DATA}/condition_vocab.csv")["condition"].tolist()
CONDITION = {f"cond_{i:02d}": c.replace(" (disorder)", "") for i, c in enumerate(vocab)}
NAMES = {"prior_cost": "total cost, last 12 months", "prior_enc_cost": "visit costs, last 12 months",
         "prior_med_cost": "medication costs, last 12 months", "n_active_conditions": "active conditions",
         "n_active_meds": "active medications", "age": "age", "female": "sex",
         "lab_hba1c": "latest HbA1c", "lab_systolic_bp": "latest systolic BP", "lab_bmi": "latest BMI",
         "preg_at_index": "pregnant at index date", "preg_prior_count": "earlier pregnancies"}


def readable(feature, value):
    """Feature name and the patient's value, in words."""
    if feature in CONDITION:
        return f"has {CONDITION[feature]}" if value == 1 else f"no {CONDITION[feature]}"
    if feature.startswith("visits_"):
        return f"{feature[7:]} visits, last 12 months: {value:.0f}"
    name = NAMES.get(feature, feature)
    if pd.isna(value):
        return f"{name}: not measured"
    if feature.endswith("_cost"):
        return f"{name}: ${value:,.0f}"
    if feature == "female":
        return "sex: female" if value == 1 else "sex: male"
    if feature == "preg_at_index":
        return "pregnant at the index date" if value == 1 else "not pregnant at the index date"
    if feature == "lab_hba1c":
        return f"{name}: {value:.1f}%"
    if feature == "lab_systolic_bp":
        return f"{name}: {value:.0f} mmHg"
    return f"{name}: {value:.1f}" if feature == "lab_bmi" else f"{name}: {value:.0f}"


def short_value(feature, value):
    """Just the value, formatted for the waterfall plot."""
    if pd.isna(value):
        return "not measured"
    if feature in CONDITION:
        return "yes" if value == 1 else "no"
    if feature == "female":
        return "female" if value == 1 else "male"
    if feature == "preg_at_index":
        return "yes" if value == 1 else "no"
    if feature.endswith("_cost"):
        return f"${value:,.0f}"
    return f"{value:.1f}" if feature in ("lab_hba1c", "lab_bmi") else f"{value:.0f}"


def label(feature):
    if feature in CONDITION:
        return f"condition: {CONDITION[feature]}"
    if feature.startswith("visits_"):
        return f"{feature[7:]} visits, last 12 months"
    return NAMES.get(feature, feature)


# ------------------------------------------------------------------ global: mean |SHAP|
mean_abs = pd.Series(np.abs(values).mean(axis=0), index=FEATURES).sort_values(ascending=False)
results = {"n_test": len(test), "shap_additivity_max_error": error,
           "base_value_log_odds": base, "global_mean_abs_shap": {label(f): float(v) for f, v in mean_abs.head(15).items()}}
print(f"Exact TreeSHAP on {len(test)} test patients; additivity check passed (max error {error:.1e}).")
print("\nGlobal importance (mean |SHAP|, log-odds):")
for f, v in mean_abs.head(10).items():
    print(f"  {label(f):45s} {v:.3f}")

fig, ax = plt.subplots(figsize=(7, 5))
top = mean_abs.head(12)[::-1]
ax.barh([label(f) for f in top.index], top.values, color="tab:orange")
ax.set_xlabel("Mean |SHAP value| (impact on log-odds of high cost)")
ax.set_title("What drives the gradient boosting risk score (test set)")
fig.tight_layout()
fig.savefig(f"{DATA}/shap_global.png", dpi=150)

# ------------------------------------------------------------------ per patient: reason codes for flagged patients
k = max(1, int(round(TOP_FRACTION * len(test))))
flagged = np.argsort(-risk, kind="stable")[:k]
reason_counts, cards = {}, []
for i in flagged:
    contrib = pd.Series(values[i], index=FEATURES)
    ups = contrib[contrib > 0].sort_values(ascending=False).head(N_REASONS)
    for f in ups.index:
        reason_counts[label(f)] = reason_counts.get(label(f), 0) + 1
    cards.append({"row": int(i), "risk": float(risk[i]), "high_cost_actual": int(test.high_cost.iloc[i]),
                  "age": int(test.age.iloc[i]), "sex": "female" if test.female.iloc[i] == 1 else "male",
                  "reasons": [{"feature": f, "text": readable(f, X.iloc[i][f]), "shap": float(v)} for f, v in ups.items()]})
results["flagged_reason_frequency"] = {r: n / len(flagged) for r, n in
                                       sorted(reason_counts.items(), key=lambda t: -t[1])}
results["flagged_patients"] = cards

print(f"\nMost common reasons among the {len(flagged)} flagged patients (share of flagged patients):")
for r, share in list(results["flagged_reason_frequency"].items())[:8]:
    print(f"  {r:45s} {share:6.1%}")

# Example cards: highest-risk patient, a median flagged patient, and the lowest-risk flagged patient
examples = [cards[0], cards[len(cards) // 2], cards[-1]][:N_EXAMPLES]
print("\nExample explanations (synthetic patients, shown by age and sex only):")
for c in examples:
    outcome = "was high-cost" if c["high_cost_actual"] else "was not high-cost"
    print(f"\n  {c['age']}-year-old {c['sex']}: predicted risk {c['risk']:.0%} (actually {outcome})")
    for r in c["reasons"]:
        print(f"    + {r['text']:55s} (+{r['shap']:.2f})")

# Waterfall plot for the highest-risk patient
plt.figure()
row = X.iloc[flagged[0]]
named = shap.Explanation(values=values[flagged[0]], base_values=base, data=row.to_numpy(),
                         display_data=np.array([short_value(f, row[f]) for f in FEATURES], dtype=object),
                         feature_names=[label(f) for f in FEATURES])
shap.plots.waterfall(named, max_display=10, show=False)
plt.title(f"Why the highest-risk test patient was flagged (risk {risk[flagged[0]]:.0%})")
plt.tight_layout()
plt.savefig(f"{DATA}/shap_patient.png", dpi=150, bbox_inches="tight")

# ------------------------------------------------------------------ what do the sex / age signals stand for?
if CSV_DIR:
    t0 = pd.Timestamp(test.index_date.iloc[0]).tz_localize("UTC")
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    enc = con.execute(f"""
        SELECT PATIENT AS patient_id, DESCRIPTION AS kind, CAST(TOTAL_CLAIM_COST AS DOUBLE) AS cost
        FROM read_csv('{CSV_DIR}/encounters.csv', header=true, all_varchar=true)
        WHERE CAST(START AS TIMESTAMPTZ) >= ? AND CAST(START AS TIMESTAMPTZ) < ?::TIMESTAMPTZ + INTERVAL 365 DAY
    """, [t0, t0]).df()
    groups = {"women under 45": (test.female == 1) & (test.age < 45), "men under 45": (test.female == 0) & (test.age < 45),
              "women 45+": (test.female == 1) & (test.age >= 45), "men 45+": (test.female == 0) & (test.age >= 45)}
    pregnancy = enc.kind.str.contains("prenatal|obstetric|childbirth|delivery|pregnan", case=False)
    results["cost_drivers"] = {}
    print("\nWhat made high-cost patients expensive next year (encounter costs; medications not included):")
    for name, mask in groups.items():
        ids = set(test.loc[mask & (test.high_cost == 1), "patient_id"])
        e = enc[enc.patient_id.isin(ids)]
        share = (e.groupby("kind").cost.sum() / e.cost.sum()).sort_values(ascending=False) if len(e) else pd.Series(dtype=float)
        preg_share = float(e.loc[pregnancy.loc[e.index], "cost"].sum() / e.cost.sum()) if len(e) else 0.0
        preg_patients = int(e.loc[pregnancy.loc[e.index], "patient_id"].nunique())
        rate = float(test.loc[mask, "high_cost"].mean())
        results["cost_drivers"][name] = {"n": int(mask.sum()), "high_cost_rate": rate, "n_high_cost": len(ids),
                                         "pregnancy_cost_share": preg_share, "patients_with_pregnancy_visits": preg_patients,
                                         "top_encounter_types": {k: float(v) for k, v in share.head(3).items()}}
        print(f"  {name:15s} high-cost {rate:5.1%} of {int(mask.sum()):4d} | pregnancy-related: {preg_share:5.1%} of their "
              f"encounter cost, {preg_patients}/{len(ids)} patients | top: "
              + "; ".join(f"{k} {v:.0%}" for k, v in share.head(2).items()))

with open(f"{DATA}/explanations.json", "w") as fh:
    json.dump(results, fh, indent=2)
print(f"\nSaved {DATA}/explanations.json, {DATA}/shap_global.png and {DATA}/shap_patient.png")
