"""Train and evaluate 12-month high-cost prediction: prior-cost baseline vs. logistic regression
vs. gradient boosting, on an out-of-time, different-patient test set.

Metrics (test set, with bootstrap 95% confidence intervals):
  AUROC, AUPRC, precision/recall when flagging the top 10% of members (care-management framing),
  Brier score and expected calibration error for the probability models.
Also: calibration plot, permutation feature importance, subgroup performance (sex, age, race).

Usage:
    python train_risk.py               # reads data/risk/*.parquet, writes data/risk/results.json + plots
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

DATA = "data/risk"
SEED = 42
TOP_FRACTION = 0.10
N_BOOT = 1000
NOT_FEATURES = {"patient_id", "race", "ethnicity", "future_cost", "high_cost", "index_date", "split"}

train = pd.read_parquet(f"{DATA}/train.parquet")
test = pd.read_parquet(f"{DATA}/test.parquet")
FEATURES = [c for c in train.columns if c not in NOT_FEATURES]
LAB_COLS = [c for c in FEATURES if c.startswith("lab_")]
SKEWED = [c for c in FEATURES if c.endswith("_cost") or c.startswith("visits_") or c.startswith("n_active")]
OTHER = [c for c in FEATURES if c not in LAB_COLS + SKEWED]
X_train, y_train = train[FEATURES], train.high_cost.to_numpy()
X_test, y_test = test[FEATURES], test.high_cost.to_numpy()


# ------------------------------------------------------------------ models
def logistic_regression():
    pre = ColumnTransformer([
        ("skewed", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), SKEWED),
        ("labs", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), LAB_COLS),
        ("other", StandardScaler(), OTHER),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000, C=0.5))])


def gradient_boosting():  # handles missing lab values natively
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=SEED)


scores = {"prior-cost baseline": test.prior_cost.to_numpy()}  # "last year's cost predicts next year's"
models = {"logistic regression": logistic_regression(), "gradient boosting": gradient_boosting()}
for name, model in models.items():
    model.fit(X_train, y_train)
    scores[name] = model.predict_proba(X_test)[:, 1]


# ------------------------------------------------------------------ metrics
def top_k_metrics(y, s, fraction=TOP_FRACTION):
    k = max(1, int(round(fraction * len(y))))
    flagged = np.argsort(-s, kind="stable")[:k]
    hits = y[flagged].sum()
    return hits / k, hits / max(1, y.sum())  # precision@k, recall@k


def calibration(y, p, bins=10):
    """Expected calibration error over equal-count bins, plus the bins for plotting."""
    order = np.argsort(p)
    groups = np.array_split(order, bins)
    rows = [(p[g].mean(), y[g].mean(), len(g)) for g in groups if len(g)]
    ece = sum(n * abs(pred - obs) for pred, obs, n in rows) / len(y)
    return ece, rows


def metrics(y, s, probabilistic):
    prec, rec = top_k_metrics(y, s)
    out = {"auroc": roc_auc_score(y, s), "auprc": average_precision_score(y, s),
           f"precision@top{int(TOP_FRACTION * 100)}%": prec, f"recall@top{int(TOP_FRACTION * 100)}%": rec}
    if probabilistic:
        out["brier"] = brier_score_loss(y, s)
        out["ece"] = calibration(y, s)[0]
    return out


def bootstrap_ci(y, s, probabilistic):
    rng = np.random.default_rng(SEED)
    draws = {}
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for k, v in metrics(y[idx], s[idx], probabilistic).items():
            draws.setdefault(k, []).append(v)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items()}


results = {"n_train": len(train), "n_test": len(test), "test_positive_rate": float(y_test.mean()),
           "threshold_note": "high cost = top 10% of next-12-month cost, threshold set on train", "models": {}}
print(f"Train {len(train)} patients ({y_train.mean():.1%} high-cost) | "
      f"Test {len(test)} different patients, one year later ({y_test.mean():.1%} high-cost)\n")
header = f"{'model':22s} {'AUROC':>20s} {'AUPRC':>20s} {'precision@top10%':>20s} {'recall@top10%':>8s} {'Brier':>7s} {'ECE':>6s}"
print(header)
for name, s in scores.items():
    prob = name != "prior-cost baseline"
    m, ci = metrics(y_test, s, prob), bootstrap_ci(y_test, s, prob)
    results["models"][name] = {k: {"value": float(v), "ci95": ci[k]} for k, v in m.items()}
    fmt = lambda key: f"{m[key]:.3f} [{ci[key][0]:.2f}-{ci[key][1]:.2f}]"
    print(f"{name:22s} {fmt('auroc'):>20s} {fmt('auprc'):>20s} {fmt('precision@top10%'):>20s} "
          f"{m['recall@top10%']:8.1%} {m.get('brier', float('nan')):7.3f} {m.get('ece', float('nan')):6.3f}")

# ------------------------------------------------------------------ is a model REALLY better than the baseline?
def paired_difference(y, s_model, s_base, metric):
    """Bootstrap the difference on the SAME resampled patients; a CI that excludes 0 means a real difference."""
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(metric(y[idx], s_model[idx]) - metric(y[idx], s_base[idx]))
    point = metric(y, s_model) - metric(y, s_base)
    return point, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


print("\nModel minus prior-cost baseline (paired bootstrap, 95% CI):")
results["vs_baseline"] = {}
for name in models:
    results["vs_baseline"][name] = {}
    for label, metric in [("AUROC", roc_auc_score), ("AUPRC", average_precision_score)]:
        d, lo, hi = paired_difference(y_test, scores[name], scores["prior-cost baseline"], metric)
        verdict = "better" if lo > 0 else "worse" if hi < 0 else "no clear difference"
        results["vs_baseline"][name][label] = {"difference": d, "ci95": [lo, hi], "verdict": verdict}
        print(f"  {name:22s} {label}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {verdict}")

# ------------------------------------------------------------------ calibration plot
os.makedirs(DATA, exist_ok=True)
plt.figure(figsize=(5, 5))
plt.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
for name in models:
    _, rows = calibration(y_test, scores[name])
    plt.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label=name)
plt.xlabel("Predicted probability of high cost")
plt.ylabel("Observed fraction high cost")
plt.title("Calibration on the test set (10 equal-size bins)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{DATA}/calibration.png", dpi=150)

# ------------------------------------------------------------------ what drives the best model
best = max(models, key=lambda n: results["models"][n]["auprc"]["value"])
imp = permutation_importance(models[best], X_test, y_test, scoring="average_precision",
                             n_repeats=10, random_state=SEED)
vocab = pd.read_csv(f"{DATA}/condition_vocab.csv")["condition"].tolist()
readable = {f"cond_{i:02d}": f"condition: {c.replace(' (disorder)', '')}" for i, c in enumerate(vocab)}
top = sorted(zip(FEATURES, imp.importances_mean), key=lambda t: -t[1])[:10]
results["top_features"] = {"model": best, "features": [(readable.get(f, f), float(v)) for f, v in top]}
print(f"\nTop features for {best} (permutation importance, drop in AUPRC):")
for f, v in top:
    print(f"  {readable.get(f, f):55s} {v:+.3f}")

# ------------------------------------------------------------------ subgroups (fairness check)
s_best = scores[best]
test_view = test.assign(score=s_best, age_group=pd.cut(test.age, [17, 44, 64, 200], labels=["18-44", "45-64", "65+"]),
                        sex=np.where(test.female == 1, "female", "male"))
threshold = np.sort(s_best)[::-1][max(1, int(round(TOP_FRACTION * len(test)))) - 1]
print(f"\nSubgroups ({best}; flagged = top 10% of scores overall)")
print(f"{'group':22s} {'n':>5s} {'high-cost':>10s} {'flagged':>8s} {'AUROC':>6s}")
results["subgroups"] = []
for col in ["sex", "age_group", "race"]:
    for value, g in test_view.groupby(col, observed=True):
        if len(g) < 30:
            continue  # too few patients for a stable estimate
        auroc = roc_auc_score(g.high_cost, g.score) if g.high_cost.nunique() == 2 else float("nan")
        row = {"attribute": col, "group": str(value), "n": len(g), "high_cost_rate": float(g.high_cost.mean()),
               "flag_rate": float((g.score >= threshold).mean()), "auroc": float(auroc)}
        results["subgroups"].append(row)
        print(f"{col + ': ' + str(value):22s} {len(g):5d} {row['high_cost_rate']:10.1%} {row['flag_rate']:8.1%} {auroc:6.3f}")

with open(f"{DATA}/results.json", "w") as fh:
    json.dump(results, fh, indent=2)
print(f"\nSaved {DATA}/results.json and {DATA}/calibration.png")
