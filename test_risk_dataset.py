"""Leakage tests for build_risk_dataset.py on a tiny hand-made CSV cohort (no Synthea needed).

The key property: events AFTER the index date must never change the features,
only the label (future cost).
"""
from datetime import datetime, timezone

import pandas as pd
import pytest

import risk_models
from build_risk_dataset import build, connect, cost_between, in_split
from risk_models import feature_columns

T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 1, 1, tzinfo=timezone.utc)
PID = "patient-a"
SPLIT = "train" if in_split(PID, "train") else "test"


def write_cohort(folder, extra_future_events=False, pregnant_at_t0=False):
    pd.DataFrame([{"Id": PID, "BIRTHDATE": "1970-05-01", "DEATHDATE": "", "GENDER": "F",
                   "RACE": "white", "ETHNICITY": "nonhispanic"}]).to_csv(folder / "patients.csv", index=False)
    enc = [("2024-03-01T10:00:00Z", "emergency", 1000.0), ("2024-06-01T10:00:00Z", "ambulatory", 200.0),
           ("2025-02-01T10:00:00Z", "inpatient", 5000.0)]
    cond = [("2020-01-01", "", "Essential hypertension (disorder)"),
            ("2021-03-01", "2021-11-20", "Normal pregnancy (finding)")]   # an earlier, finished pregnancy
    if pregnant_at_t0:
        cond += [("2024-10-01", "2025-06-15", "Normal pregnancy (finding)")]
    med = [("2024-07-01T00:00:00Z", "2024-12-31T00:00:00Z", 1830.0)]  # ~183 days at $10/day, all before T0
    obs = [("2024-05-01T00:00:00Z", "4548-4", "6.1")]
    if extra_future_events:  # everything here happens on/after T0
        enc += [("2025-01-01T00:00:00Z", "emergency", 999.0), ("2025-08-01T10:00:00Z", "inpatient", 7000.0)]
        cond += [("2025-03-01", "", "Diabetes mellitus type 2 (disorder)"),
                 ("2025-04-01", "", "Normal pregnancy (finding)")]   # begins after T0: must not be a feature
        med += [("2025-01-02T00:00:00Z", "", 100.0)]
        obs += [("2025-01-05T00:00:00Z", "4548-4", "9.9")]
    pd.DataFrame([{"PATIENT": PID, "START": s, "ENCOUNTERCLASS": c, "TOTAL_CLAIM_COST": cost}
                  for s, c, cost in enc]).to_csv(folder / "encounters.csv", index=False)
    pd.DataFrame([{"PATIENT": PID, "START": s, "STOP": e, "DESCRIPTION": d}
                  for s, e, d in cond]).to_csv(folder / "conditions.csv", index=False)
    pd.DataFrame([{"PATIENT": PID, "START": s, "STOP": e, "TOTALCOST": c}
                  for s, e, c in med]).to_csv(folder / "medications.csv", index=False)
    pd.DataFrame([{"PATIENT": PID, "DATE": d, "CODE": code, "VALUE": v, "TYPE": "numeric"}
                  for d, code, v in obs]).to_csv(folder / "observations.csv", index=False)


def build_row(folder):
    df, _ = build(connect(str(folder)), T0, SPLIT, END)
    assert len(df) == 1
    return df.iloc[0]


def test_future_events_change_label_but_never_features(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    write_cohort(tmp_path / "a")
    write_cohort(tmp_path / "b", extra_future_events=True)
    before, after = build_row(tmp_path / "a"), build_row(tmp_path / "b")

    features = feature_columns(before.to_frame().T)
    assert len(features) > 10 and "preg_at_index" in features
    for col in features:
        assert before[col] == after[col] or (pd.isna(before[col]) and pd.isna(after[col])), col
    assert after.future_cost > before.future_cost  # the outcomes DO see the future
    assert after.future_chronic_conditions > before.future_chronic_conditions
    assert after.future_acute_visits > before.future_acute_visits


def test_outcome_columns_are_never_features(tmp_path):
    write_cohort(tmp_path, extra_future_events=True)
    df, _ = build(connect(str(tmp_path)), T0, SPLIT, END)
    df["high_cost"] = 1
    features = feature_columns(df)
    assert not [c for c in features if c.startswith(("future_", "high_"))]
    assert not {"patient_id", "race", "ethnicity"} & set(features)
    assert "prior_cost" in features and "age" in features


def test_pregnancy_features(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    write_cohort(tmp_path / "a")                       # one finished pregnancy in 2021
    write_cohort(tmp_path / "b", pregnant_at_t0=True)  # plus one that spans T0
    not_pregnant, pregnant = build_row(tmp_path / "a"), build_row(tmp_path / "b")
    assert not_pregnant.preg_at_index == 0 and not_pregnant.preg_prior_count == 1
    assert pregnant.preg_at_index == 1 and pregnant.preg_prior_count == 2
    # pregnancy is a "(finding)": it must not leak into the disorder-based counts
    assert pregnant.n_active_conditions == not_pregnant.n_active_conditions == 1


def test_feature_groups_include_exclude_and_candidates(tmp_path, monkeypatch):
    write_cohort(tmp_path, pregnant_at_t0=True)
    df, _ = build(connect(str(tmp_path)), T0, SPLIT, END)
    pregnancy = {"preg_at_index", "preg_prior_count"}
    assert pregnancy <= set(feature_columns(df))                              # adopted: used by default
    assert not pregnancy & set(feature_columns(df, exclude=("preg_",)))       # ablation can drop it
    monkeypatch.setattr(risk_models, "CANDIDATE_PREFIXES", ("preg_",))         # a candidate group is opt-in
    assert not pregnancy & set(risk_models.feature_columns(df))
    assert pregnancy <= set(risk_models.feature_columns(df, include=("preg_",)))


def test_health_need_outcomes(tmp_path):
    write_cohort(tmp_path, extra_future_events=True)
    row = build_row(tmp_path)
    # hypertension (since 2020) + diabetes (from 2025-03), both still active at the end of the outcome year
    assert row.future_chronic_conditions == 2
    # emergency exactly at T0 (counts: window is [T0, T0+365d)) + 2 inpatient stays in the outcome year
    assert row.future_acute_visits == 3


def test_feature_values(tmp_path):
    write_cohort(tmp_path)
    row = build_row(tmp_path)
    assert row.age == 54 and row.female == 1
    assert row.visits_emergency == 1 and row.visits_ambulatory == 1 and row.visits_inpatient == 0
    assert row.prior_enc_cost == pytest.approx(1200.0)
    assert row.prior_med_cost == pytest.approx(1830.0)      # whole prescription falls inside the lookback year
    assert row.lab_hba1c == pytest.approx(6.1)
    assert row.n_active_conditions == 1
    assert row.future_cost == pytest.approx(5000.0)          # the inpatient stay after T0
    assert row.future_chronic_conditions == 1                # hypertension, never stopped
    assert row.future_acute_visits == 1                      # that inpatient stay


def test_medication_cost_is_prorated_across_windows(tmp_path):
    write_cohort(tmp_path)
    con = connect(str(tmp_path))
    mid = datetime(2024, 10, 1, tzinfo=timezone.utc)  # splits the Jul-Dec prescription
    first = cost_between(con, datetime(2024, 1, 1, tzinfo=timezone.utc), mid, END).med_cost.sum()
    second = cost_between(con, mid, T0, END).med_cost.sum()
    assert first + second == pytest.approx(1830.0)
    assert first == pytest.approx(1830.0 * 92 / 183, rel=0.01)


def test_patient_split_is_deterministic_and_disjoint():
    ids = [f"p{i}" for i in range(1000)]
    train = {p for p in ids if in_split(p, "train")}
    test = {p for p in ids if in_split(p, "test")}
    assert not train & test and train | test == set(ids)
    assert 0.75 < len(train) / len(ids) < 0.85
    assert train == {p for p in ids if in_split(p, "train")}
