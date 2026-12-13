"""Label-choice bias check for the cost-risk model (after Obermeyer et al., Science 2019).

Question 1: at the SAME risk score from the cost model, are Black patients sicker than White patients?
            If yes, predicting cost under-states their health need.
Question 2: what changes if the model predicts health need (chronic conditions) instead of cost?

Every patient gets an out-of-sample score: 5-fold out-of-fold scores for the train cohort, and scores
from a model fit on all of train for the test cohort. Health need = chronic conditions still active at
the end of the outcome year (a label only, never a feature).

Usage:
    python fairness_risk.py                # reads data/risk/*.parquet
    python fairness_risk.py <data_dir>     # e.g. data/risk10k
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

from risk_models import SEED, feature_columns, gradient_boosting, gradient_boosting_counts

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/risk"
N_BOOT = 1000
TOP_FRACTION = 0.10
GROUPS = ["black", "white"]  # the two groups large enough to compare

train = pd.read_parquet(f"{DATA}/train.parquet")
test = pd.read_parquet(f"{DATA}/test.parquet")
FEATURES = feature_columns(train)
X_train, X_test = train[FEATURES], test[FEATURES]


def out_of_sample_scores(make_model, target, classifier):
    """Out-of-fold predictions on train + predictions on test from a model fit on all of train."""
    y = train[target].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED) if classifier else KFold(5, shuffle=True, random_state=SEED)
    method = "predict_proba" if classifier else "predict"
    oof = cross_val_predict(make_model(), X_train, y, cv=cv, method=method)
    model = make_model().fit(X_train, y)
    pred = model.predict_proba(X_test)[:, 1] if classifier else model.predict(X_test)
    return np.concatenate([oof[:, 1] if classifier else oof, pred])


everyone = pd.concat([train, test], ignore_index=True)
everyone["cost_score"] = out_of_sample_scores(gradient_boosting, "high_cost", classifier=True)
everyone["need_score"] = out_of_sample_scores(gradient_boosting_counts, "future_chronic_conditions", classifier=False)
everyone["race"] = everyone.race.str.lower()
pair = everyone[everyone.race.isin(GROUPS)].copy()
results = {"n_patients": len(everyone), "n_by_race": everyone.race.value_counts().to_dict(),
           "need_measure": "chronic conditions active at the end of the outcome year"}

print(f"{len(everyone)} patients with out-of-sample scores (train out-of-fold + test); "
      + ", ".join(f"{r}: {n}" for r, n in everyone.race.value_counts().items()))


# ------------------------------------------------------------------ Q1: same score, same health?
def decile_gap(df):
    """Black minus White mean chronic conditions within each cost-score decile, averaged with the
    number of Black patients in each decile as weights. 0 = equally sick at the same score."""
    gaps, weights = [], []
    for _, g in df.groupby("decile", observed=True):
        b, w = g[g.race == "black"], g[g.race == "white"]
        if len(b) and len(w):
            gaps.append(b.future_chronic_conditions.mean() - w.future_chronic_conditions.mean())
            weights.append(len(b))
    return float(np.average(gaps, weights=weights))


everyone["decile"] = pd.qcut(everyone.cost_score.rank(method="first"), 10, labels=range(1, 11))
pair["decile"] = everyone.loc[pair.index, "decile"]
rng = np.random.default_rng(SEED)
point = decile_gap(pair)
boot = [decile_gap(pair.iloc[rng.integers(0, len(pair), len(pair))]) for _ in range(N_BOOT)]
lo, hi = np.percentile(boot, [2.5, 97.5])
verdict = ("Black patients are sicker at the same score" if lo > 0 else
           "White patients are sicker at the same score" if hi < 0 else "no clear difference")
results["same_score_gap"] = {"black_minus_white_chronic_conditions": point, "ci95": [float(lo), float(hi)],
                             "verdict": verdict}
print(f"\nQ1. At the same cost-model risk score (within deciles), Black minus White chronic conditions: "
      f"{point:+.2f} [{lo:+.2f}, {hi:+.2f}] -> {verdict}")

table = (pair.groupby(["decile", "race"], observed=True).future_chronic_conditions
         .agg(["mean", "count"]).unstack("race"))
print(f"\n{'cost-score decile':>17s} {'Black: mean (n)':>18s} {'White: mean (n)':>18s}")
results["by_decile"] = []
for d, row in table.iterrows():
    print(f"{d:>17} {row[('mean', 'black')]:10.2f} ({int(row[('count', 'black')]):4d}) "
          f"{row[('mean', 'white')]:10.2f} ({int(row[('count', 'white')]):4d})")
    results["by_decile"].append({"decile": int(d), **{f"{r}_mean": float(row[("mean", r)]) for r in GROUPS},
                                 **{f"{r}_n": int(row[("count", r)]) for r in GROUPS}})


# ------------------------------------------------------------------ Q2: cost label vs need label
def flagged_summary(score_col):
    k = int(round(TOP_FRACTION * len(everyone)))
    flagged = everyone.loc[everyone[score_col].rank(method="first", ascending=False) <= k]
    return {"share_black": float((flagged.race == "black").mean()),
            "mean_chronic_conditions": float(flagged.future_chronic_conditions.mean()),
            "mean_future_cost": float(flagged.future_cost.mean()),
            "share_high_cost": float(flagged.high_cost.mean())}


overall_black = float((everyone.race == "black").mean())
results["flagged_top10"] = {"cost model": flagged_summary("cost_score"), "need model": flagged_summary("need_score")}
print(f"\nQ2. Who is flagged (top {TOP_FRACTION:.0%} of scores)? Black share of all patients: {overall_black:.1%}")
print(f"{'model trained on':18s} {'Black share':>12s} {'chronic conditions':>19s} {'next-year cost':>15s} {'high-cost':>10s}")
for name, s in results["flagged_top10"].items():
    print(f"{name:18s} {s['share_black']:12.1%} {s['mean_chronic_conditions']:19.2f} "
          f"{'$' + format(s['mean_future_cost'], ',.0f'):>15s} {s['share_high_cost']:10.1%}")

# ------------------------------------------------------------------ plot
fig, ax = plt.subplots(figsize=(6, 4.5))
for race, color in [("black", "tab:purple"), ("white", "tab:gray")]:
    g = pair[pair.race == race].groupby("decile", observed=True).future_chronic_conditions
    m, se, n = g.mean(), g.std(), g.count()
    ax.errorbar(m.index.astype(int), m, yerr=1.96 * se / np.sqrt(n), fmt="o-", capsize=3, color=color,
                label=f"{race.capitalize()} patients")
ax.set_xlabel("Cost-model risk score decile (1 = lowest risk)")
ax.set_ylabel("Chronic conditions at end of next year (mean, 95% CI)")
ax.set_title("Same risk score, same health need?")
ax.legend()
fig.tight_layout()
fig.savefig(f"{DATA}/fairness.png", dpi=150)

with open(f"{DATA}/fairness.json", "w") as fh:
    json.dump(results, fh, indent=2)
print(f"\nSaved {DATA}/fairness.json and {DATA}/fairness.png")
