"""Does a candidate feature group help? Gradient boosting WITH vs. WITHOUT it, on the same test patients.

Adopt the group only if ranking measurably improves (paired bootstrap CI above 0 for AUROC or
AUPRC) and the Brier score does not get worse. Also reports how SHAP importance of sex and age
changes (the pregnancy features were motivated by sex and age standing in for pregnancy).

Usage:
    python ablation_risk.py <data_dir> [<prefix>]    # e.g. data/risk10k preg_
"""
import json
import sys

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from risk_models import SEED, feature_columns, gradient_boosting

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/risk"
GROUP = sys.argv[2] if len(sys.argv) > 2 else "preg_"
N_BOOT = 1000
TOP_FRACTION = 0.10

train = pd.read_parquet(f"{DATA}/train.parquet")
test = pd.read_parquet(f"{DATA}/test.parquet")
y_train, y_test = train.high_cost.to_numpy(), test.high_cost.to_numpy()
variants = {"without": feature_columns(train, exclude=(GROUP,)), "with": feature_columns(train, include=(GROUP,))}
added = [c for c in variants["with"] if c not in variants["without"]]
assert added, f"no candidate columns start with {GROUP!r}"
print(f"Candidate group {GROUP!r}: {', '.join(added)}")
for c in added:
    print(f"  {c}: train mean {train[c].mean():.3f}, test mean {test[c].mean():.3f}")

models, scores, shap_rank = {}, {}, {}
for name, cols in variants.items():
    models[name] = gradient_boosting().fit(train[cols], y_train)
    scores[name] = models[name].predict_proba(test[cols])[:, 1]
    sv = shap.TreeExplainer(models[name])(test[cols]).values
    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
    shap_rank[name] = {f: {"rank": int(list(mean_abs.index).index(f)) + 1, "mean_abs_shap": float(mean_abs[f])}
                       for f in ["female", "age", "prior_cost", *[c for c in added if c in cols]]}


def precision_at_top(y, s):
    k = max(1, int(round(TOP_FRACTION * len(y))))
    return y[np.argsort(-s, kind="stable")[:k]].mean()


METRICS = [("AUROC", roc_auc_score, False), ("AUPRC", average_precision_score, False),
           ("precision@top10%", precision_at_top, False), ("Brier", brier_score_loss, True)]
rng = np.random.default_rng(SEED)
draws = [rng.integers(0, len(y_test), len(y_test)) for _ in range(N_BOOT)]
draws = [i for i in draws if y_test[i].min() != y_test[i].max()]

results = {"group": GROUP, "added_features": added, "metrics": {}, "shap": shap_rank}
print(f"\nGradient boosting on {len(test)} test patients: with minus without (paired bootstrap, 95% CI)")
print(f"{'metric':18s} {'without':>8s} {'with':>8s} {'difference':>30s}")
for label, fn, lower_is_better in METRICS:
    a, b = fn(y_test, scores["without"]), fn(y_test, scores["with"])
    diffs = [fn(y_test[i], scores["with"][i]) - fn(y_test[i], scores["without"][i]) for i in draws]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    better = hi < 0 if lower_is_better else lo > 0
    worse = lo > 0 if lower_is_better else hi < 0
    verdict = "better" if better else "worse" if worse else "no clear difference"
    results["metrics"][label] = {"without": float(a), "with": float(b), "difference": float(b - a),
                                 "ci95": [float(lo), float(hi)], "verdict": verdict}
    print(f"{label:18s} {a:8.3f} {b:8.3f} {b - a:+9.3f} [{lo:+.3f}, {hi:+.3f}] -> {verdict}")

m = results["metrics"]
adopt = (m["AUROC"]["verdict"] == "better" or m["AUPRC"]["verdict"] == "better") and m["Brier"]["verdict"] != "worse"
results["decision"] = f"adopt {GROUP}" if adopt else f"do not adopt {GROUP}"
print(f"Decision: {results['decision']} (adopt only if AUROC or AUPRC measurably improves and Brier is not worse)")

print("\nSHAP importance (rank among features, mean |SHAP|):")
for f in shap_rank["with"]:
    w = shap_rank["without"].get(f)
    before = f"#{w['rank']:<3d} {w['mean_abs_shap']:.3f}" if w else "  not in model"
    after = shap_rank["with"][f]
    print(f"  {f:18s} without: {before:>14s}   with: #{after['rank']:<3d} {after['mean_abs_shap']:.3f}")

# Where should the change show up? Women under 45, and patients pregnant at the index date.
groups = {"women under 45": ((test.female == 1) & (test.age < 45)).to_numpy()}
if "preg_at_index" in test:
    groups["pregnant at index date"] = (test.preg_at_index == 1).to_numpy()
k = max(1, int(round(TOP_FRACTION * len(test))))
results["groups"] = {}
print(f"\n{'group':24s} {'n':>5s} {'high-cost':>10s} {'flagged without':>16s} {'flagged with':>13s} "
      f"{'AUROC without':>14s} {'AUROC with':>11s}")
for name, mask in groups.items():
    row = {"n": int(mask.sum()), "high_cost_rate": float(y_test[mask].mean())}
    for v in variants:
        threshold = np.sort(scores[v])[::-1][k - 1]
        row[f"flag_rate_{v}"] = float((scores[v][mask] >= threshold).mean())
        row[f"auroc_{v}"] = float(roc_auc_score(y_test[mask], scores[v][mask])) if len(set(y_test[mask])) == 2 else float("nan")
    results["groups"][name] = row
    print(f"{name:24s} {row['n']:5d} {row['high_cost_rate']:10.1%} {row['flag_rate_without']:16.1%} "
          f"{row['flag_rate_with']:13.1%} {row['auroc_without']:14.3f} {row['auroc_with']:11.3f}")

with open(f"{DATA}/ablation_{GROUP.rstrip('_')}.json", "w") as fh:
    json.dump(results, fh, indent=2)
print(f"\nSaved {DATA}/ablation_{GROUP.rstrip('_')}.json")
