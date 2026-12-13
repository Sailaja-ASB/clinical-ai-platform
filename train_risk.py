"""Train and evaluate 12-month high-cost prediction: prior-cost baseline vs. logistic regression
vs. gradient boosting, on an out-of-time, different-patient test set.

Metrics (test set, with bootstrap 95% confidence intervals):
  AUROC, AUPRC, precision/recall when flagging the top 10% of members (care-management framing),
  Brier score and expected calibration error (ECE) for the probability models.
Calibration check: per-bin 95% intervals (is every bin's gap within sampling noise?) and an
isotonic-recalibrated gradient boosting variant, kept only if it measurably helps.
Also: calibration plot, permutation feature importance, subgroup performance (sex, age, race).

Usage:
    python train_risk.py               # reads data/risk/*.parquet, writes data/risk/results.json + plots
    python train_risk.py <data_dir>    # same, for another folder (e.g. data/risk10k)
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/risk"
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


def gradient_boosting_isotonic():
    # Cross-fitted on TRAIN only: 5 folds, each fits the model on 4/5 and the isotonic map on the other 1/5.
    # The test set is never used for calibration.
    return CalibratedClassifierCV(gradient_boosting(), method="isotonic", cv=5)


CALIBRATED = "GB + isotonic"
scores = {"prior-cost baseline": test.prior_cost.to_numpy()}  # "last year's cost predicts next year's"
models = {"logistic regression": logistic_regression(), "gradient boosting": gradient_boosting()}
for name, model in models.items():
    model.fit(X_train, y_train)
    scores[name] = model.predict_proba(X_test)[:, 1]
calibrated_model = gradient_boosting_isotonic().fit(X_train, y_train)
scores[CALIBRATED] = calibrated_model.predict_proba(X_test)[:, 1]


# ------------------------------------------------------------------ metrics
def top_k_metrics(y, s, fraction=TOP_FRACTION):
    k = max(1, int(round(fraction * len(y))))
    flagged = np.argsort(-s, kind="stable")[:k]
    hits = y[flagged].sum()
    return hits / k, hits / max(1, y.sum())  # precision@k, recall@k


def calibration(y, p, bins=10):
    """Expected calibration error over equal-count bins, plus the bins for plotting."""
    order = np.argsort(p, kind="stable")
    groups = np.array_split(order, bins)
    rows = [(p[g].mean(), y[g].mean(), len(g)) for g in groups if len(g)]
    ece = sum(n * abs(pred - obs) for pred, obs, n in rows) / len(y)
    return ece, rows


def wilson(k, n, z=1.96):
    """95% Wilson interval for an observed fraction k/n (stays inside [0, 1], works near 0)."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)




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
    # No CI for ECE: resampling adds noise to every bin, so bootstrapped ECE is biased upward and its
    # percentile CI can exclude the point estimate. Calibration uncertainty is shown per bin instead.
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if k != "ece" else None
            for k, v in draws.items()}


results = {"n_train": len(train), "n_test": len(test), "test_positive_rate": float(y_test.mean()),
           "threshold_note": "high cost = top 10% of next-12-month cost, threshold set on train", "models": {}}
print(f"Train {len(train)} patients ({y_train.mean():.1%} high-cost) | "
      f"Test {len(test)} different patients, one year later ({y_test.mean():.1%} high-cost)\n")
header = f"{'model':22s} {'AUROC':>20s} {'AUPRC':>20s} {'precision@top10%':>20s} {'recall@top10%':>8s} {'Brier':>7s} {'ECE':>6s}"
print(header)
for name, s in scores.items():
    prob = name != "prior-cost baseline"
    m, ci = metrics(y_test, s, prob), bootstrap_ci(y_test, s, prob)
    results["models"][name] = {k: {"value": float(v), "ci95": ci.get(k)} for k, v in m.items()}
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

# ------------------------------------------------------------------ calibration: is any gap bigger than noise?
print("\nCalibration by bin (10 equal-size bins; 95% Wilson interval of the observed fraction):")
results["calibration_bins"] = {}
for name in ["logistic regression", "gradient boosting", CALIBRATED]:
    _, rows = calibration(y_test, scores[name])
    table, inside = [], 0
    for pred, obs, n in rows:
        lo, hi = wilson(round(obs * n), n)
        ok = lo <= pred <= hi
        inside += ok
        table.append({"predicted": float(pred), "observed": float(obs), "n": int(n),
                      "ci95": [float(lo), float(hi)], "predicted_inside_ci": bool(ok)})
    results["calibration_bins"][name] = table
    top = table[-1]
    print(f"  {name:22s} {inside}/{len(table)} bins: prediction inside the observed 95% interval | "
          f"highest-risk bin: predicted {top['predicted']:.1%}, observed {top['observed']:.1%} "
          f"[{top['ci95'][0]:.1%}-{top['ci95'][1]:.1%}], n={top['n']}")

# Does isotonic recalibration help? Same patients, paired bootstrap. Brier (lower is better) is a proper
# score with no binning, so it is the calibration test here; ECE is shown above as a point value only.
print(f"\n{CALIBRATED} minus gradient boosting (paired bootstrap, 95% CI):")
results["isotonic_vs_gb"] = {}
for label, metric, lower_is_better in [("Brier", brier_score_loss, True),
                                       ("AUROC", roc_auc_score, False), ("AUPRC", average_precision_score, False)]:
    d, lo, hi = paired_difference(y_test, scores[CALIBRATED], scores["gradient boosting"], metric)
    better = hi < 0 if lower_is_better else lo > 0
    worse = lo > 0 if lower_is_better else hi < 0
    verdict = "better" if better else "worse" if worse else "no clear difference"
    results["isotonic_vs_gb"][label] = {"difference": d, "ci95": [lo, hi], "verdict": verdict}
    print(f"  {label:6s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  -> {verdict}")
iso = results["isotonic_vs_gb"]
keep = iso["Brier"]["verdict"] == "better" and iso["AUROC"]["verdict"] != "worse" and \
       iso["AUPRC"]["verdict"] != "worse"
results["isotonic_decision"] = "keep isotonic" if keep else "keep uncalibrated gradient boosting"
print(f"  Decision: {results['isotonic_decision']} (keep only if Brier measurably improves "
      f"and ranking does not get worse)")

# ------------------------------------------------------------------ calibration plot with error bars
os.makedirs(DATA, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
panels = [("Logistic regression vs. gradient boosting", ["logistic regression", "gradient boosting"]),
          ("Gradient boosting: before vs. after isotonic", ["gradient boosting", CALIBRATED])]
colors = {"logistic regression": "tab:blue", "gradient boosting": "tab:orange", CALIBRATED: "tab:green"}
for ax, (title, names) in zip(axes, panels):
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    for name in names:
        t = results["calibration_bins"][name]
        x = np.array([r["predicted"] for r in t])
        y = np.array([r["observed"] for r in t])
        err = np.array([[r["observed"] - r["ci95"][0] for r in t], [r["ci95"][1] - r["observed"] for r in t]])
        ece = results["models"][name]["ece"]["value"]
        ax.errorbar(x, y, yerr=err, fmt="o-", capsize=3, color=colors[name], label=f"{name} (ECE {ece:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predicted probability of high cost")
    ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylabel("Observed fraction high cost (95% interval)")
fig.suptitle("Calibration on the test set (10 equal-size bins)")
fig.tight_layout()
fig.savefig(f"{DATA}/calibration.png", dpi=150)

# ------------------------------------------------------------------ what drives the best model
best = max(models, key=lambda n: results["models"][n]["auprc"]["value"])  # ranking model; isotonic reported above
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
