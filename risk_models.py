"""Shared pieces for the risk scripts: which columns are model features, and the gradient boosting setup."""
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

SEED = 42
# Identifiers, fairness-only attributes and bookkeeping columns are never features.
NOT_FEATURES = {"patient_id", "race", "ethnicity", "index_date", "split"}
# Anything describing the outcome year is a label, never a feature.
OUTCOME_PREFIXES = ("future_", "high_")


def feature_columns(df):
    return [c for c in df.columns if c not in NOT_FEATURES and not c.startswith(OUTCOME_PREFIXES)]


GB_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED)


def gradient_boosting():  # handles missing lab values natively
    return HistGradientBoostingClassifier(**GB_PARAMS)


def gradient_boosting_counts():  # same settings, Poisson loss for a count outcome (number of conditions)
    return HistGradientBoostingRegressor(loss="poisson", **GB_PARAMS)
