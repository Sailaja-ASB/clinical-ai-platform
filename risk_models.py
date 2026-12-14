"""Shared pieces for the risk scripts: which columns are model features, and the gradient boosting setup."""
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

SEED = 42
# Identifiers, fairness-only attributes and bookkeeping columns are never features.
NOT_FEATURES = {"patient_id", "race", "ethnicity", "index_date", "split"}
# Anything describing the outcome year is a label, never a feature.
OUTCOME_PREFIXES = ("future_", "high_")
# Candidate feature groups: built, but used only once an ablation (ablation_risk.py) shows they help.
# History: "preg_" (pregnancy at the index date) was a candidate and was adopted after the ablation.
CANDIDATE_PREFIXES = ()


def feature_columns(df, include=(), exclude=()):
    """Model features: no ids, no race/ethnicity, no outcomes. Candidate groups only if listed in
    `include`; any group listed in `exclude` is left out (used by the ablation)."""
    skip = tuple(p for p in CANDIDATE_PREFIXES if p not in include) + tuple(exclude)
    return [c for c in df.columns if c not in NOT_FEATURES and not c.startswith(OUTCOME_PREFIXES)
            and not (skip and c.startswith(skip))]


GB_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED)


def gradient_boosting():  # handles missing lab values natively
    return HistGradientBoostingClassifier(**GB_PARAMS)


def gradient_boosting_counts():  # same settings, Poisson loss for a count outcome (number of conditions)
    return HistGradientBoostingRegressor(loss="poisson", **GB_PARAMS)
