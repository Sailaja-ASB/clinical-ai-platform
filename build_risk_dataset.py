"""Build a leakage-safe dataset for 12-month high-cost prediction from Synthea CSV claims data.

Design
- Index date T0. Features use ONLY events before T0; the label uses ONLY events in [T0, T0 + 365 days).
- Train cohort: 80% of patients (deterministic hash split), indexed one year before the test cohort.
- Test cohort: the OTHER 20% of patients, indexed at the latest year. Different people AND a later time.
- Eligible at T0: alive, age >= 18, at least one encounter in the 2 years before T0.
- Pregnancy features (preg_*): pregnant at T0, number of earlier pregnancies (adopted after an ablation,
  see ablation_risk.py). Synthea records pregnancy as a "(finding)", not a "(disorder)", so it is read
  separately from the condition table.
- Health-need outcomes (for the fairness analysis, never features): chronic conditions still active
  at the end of the outcome year, and emergency + inpatient visits during it.
- Cost = encounter claim costs + medication costs spread evenly over each prescription's active days.
- Identity columns in patients.csv (names, SSN, address, ...) are never read.
- Race and ethnicity are kept only for fairness evaluation, never as model features.

Usage:
    python build_risk_dataset.py                 # reads cohort/output/csv, writes data/risk/*.parquet
    python build_risk_dataset.py <csv_dir> <out_dir>
"""
import hashlib
import os
import sys
from datetime import timedelta

import duckdb
import pandas as pd

from risk_models import feature_columns

CSV_DIR = sys.argv[1] if len(sys.argv) > 1 else "cohort/output/csv"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "data/risk"
TOP_CONDITIONS = 30  # condition flags: the most common chronic disorders in the TRAIN cohort
LABS = {"hba1c": "4548-4", "systolic_bp": "8480-6", "bmi": "39156-5"}
VISIT_CLASSES = ["ambulatory", "outpatient", "wellness", "urgentcare", "emergency", "inpatient"]


def connect(csv_dir):
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    for name in ["patients", "encounters", "medications", "conditions", "observations"]:
        # all_varchar: never let type auto-detection guess (a column of only "F" would become boolean False)
        con.execute(f"CREATE VIEW {name}_raw AS SELECT * FROM read_csv('{csv_dir}/{name}.csv', header=true, all_varchar=true)")
    # Only non-identifying patient columns are ever exposed
    con.execute("""CREATE VIEW patients AS
                   SELECT Id AS patient_id, CAST(BIRTHDATE AS DATE) AS birth_date,
                          TRY_CAST(NULLIF(DEATHDATE, '') AS DATE) AS death_date, GENDER AS gender,
                          RACE AS race, ETHNICITY AS ethnicity
                   FROM patients_raw""")
    con.execute("""CREATE VIEW encounters AS
                   SELECT PATIENT AS patient_id, CAST(START AS TIMESTAMPTZ) AS start_time,
                          ENCOUNTERCLASS AS encounter_class, CAST(TOTAL_CLAIM_COST AS DOUBLE) AS cost
                   FROM encounters_raw""")
    con.execute("""CREATE VIEW medications AS
                   SELECT PATIENT AS patient_id, CAST(START AS TIMESTAMPTZ) AS start_time,
                          TRY_CAST(NULLIF(STOP, '') AS TIMESTAMPTZ) AS stop_time, CAST(TOTALCOST AS DOUBLE) AS total_cost
                   FROM medications_raw""")
    con.execute("""CREATE VIEW conditions AS
                   SELECT PATIENT AS patient_id, CAST(START AS DATE) AS start_date,
                          TRY_CAST(NULLIF(STOP, '') AS DATE) AS stop_date, DESCRIPTION AS description
                   FROM conditions_raw WHERE DESCRIPTION LIKE '%(disorder)%'""")
    con.execute("""CREATE VIEW pregnancies AS
                   SELECT PATIENT AS patient_id, CAST(START AS DATE) AS start_date,
                          TRY_CAST(NULLIF(STOP, '') AS DATE) AS stop_date
                   FROM conditions_raw WHERE DESCRIPTION = 'Normal pregnancy (finding)'""")
    con.execute("""CREATE VIEW observations AS
                   SELECT PATIENT AS patient_id, CAST(DATE AS TIMESTAMPTZ) AS obs_time, CODE AS code,
                          TRY_CAST(VALUE AS DOUBLE) AS value
                   FROM observations_raw WHERE TYPE = 'numeric'""")
    return con


def data_end(con):
    return con.execute("SELECT MAX(start_time) FROM encounters").fetchone()[0]


def in_split(patient_id, split):
    """Deterministic 80/20 patient split (same patient -> same split on every run)."""
    bucket = int(hashlib.sha256(patient_id.encode()).hexdigest(), 16) % 10
    return (bucket < 8) if split == "train" else (bucket >= 8)


def cost_between(con, start, end, end_of_data):
    """Per-patient cost in [start, end): encounter costs + medication cost prorated by overlapping days."""
    return con.execute("""
        WITH enc AS (
            SELECT patient_id, SUM(cost) AS c FROM encounters
            WHERE start_time >= ? AND start_time < ? GROUP BY 1),
        med AS (
            SELECT patient_id,
                   SUM(total_cost
                       * GREATEST(0, DATE_DIFF('second', GREATEST(start_time, ?::TIMESTAMPTZ),
                                                         LEAST(COALESCE(stop_time, ?::TIMESTAMPTZ), ?::TIMESTAMPTZ)))
                       / GREATEST(1, DATE_DIFF('second', start_time, COALESCE(stop_time, ?::TIMESTAMPTZ)))) AS c
            FROM medications
            WHERE start_time < ? AND COALESCE(stop_time, ?::TIMESTAMPTZ) > ?
            GROUP BY 1)
        SELECT COALESCE(enc.patient_id, med.patient_id) AS patient_id,
               COALESCE(enc.c, 0) AS enc_cost, COALESCE(med.c, 0) AS med_cost
        FROM enc FULL OUTER JOIN med USING (patient_id)
    """, [start, end, start, end_of_data, end, end_of_data, end, end_of_data, start]).df()


def build(con, t0, split, end_of_data, condition_vocab=None):
    """One row per eligible patient at index date t0. Features < t0, label in [t0, t0+365d)."""
    t1 = t0 + timedelta(days=365)
    lookback = t0 - timedelta(days=365)

    people = con.execute("""
        SELECT p.patient_id, p.gender, p.race, p.ethnicity,
               DATE_SUB('year', p.birth_date, CAST(? AS DATE)) AS age  -- complete years, not year boundaries
        FROM patients p
        WHERE p.birth_date <= CAST(? AS DATE) - INTERVAL 18 YEAR
          AND (p.death_date IS NULL OR p.death_date > CAST(? AS DATE))
          AND EXISTS (SELECT 1 FROM encounters e WHERE e.patient_id = p.patient_id
                      AND e.start_time >= ?::TIMESTAMPTZ - INTERVAL 730 DAY AND e.start_time < ?)
    """, [t0, t0, t0, t0, t0]).df()
    people = people[people.patient_id.map(lambda pid: in_split(pid, split))].copy()
    people["female"] = (people.gender == "F").astype(int)

    # --- features: everything strictly before t0 ---
    prior = cost_between(con, lookback, t0, end_of_data).rename(columns={"enc_cost": "prior_enc_cost", "med_cost": "prior_med_cost"})
    visits = con.execute(f"""
        SELECT patient_id, {", ".join(f"COUNT(*) FILTER (WHERE encounter_class = '{c}') AS visits_{c}" for c in VISIT_CLASSES)}
        FROM encounters WHERE start_time >= ? AND start_time < ? GROUP BY 1
    """, [lookback, t0]).df()
    active = con.execute("""
        SELECT patient_id, description FROM conditions
        WHERE start_date < CAST(? AS DATE) AND (stop_date IS NULL OR stop_date >= CAST(? AS DATE))
    """, [t0, t0]).df()
    n_conditions = active.groupby("patient_id").size().rename("n_active_conditions").reset_index()
    meds = con.execute("""
        SELECT patient_id, COUNT(*) AS n_active_meds FROM medications
        WHERE start_time < ? AND (stop_time IS NULL OR stop_time >= ?) GROUP BY 1
    """, [t0, t0]).df()
    pregnancy = con.execute("""
        SELECT patient_id,
               MAX(CASE WHEN stop_date IS NULL OR stop_date >= CAST(? AS DATE) THEN 1 ELSE 0 END) AS preg_at_index,
               COUNT(*) AS preg_prior_count
        FROM pregnancies WHERE start_date < CAST(? AS DATE)   -- only pregnancies that began before t0
        GROUP BY 1
    """, [t0, t0]).df()
    labs = []
    for name, code in LABS.items():
        lab = con.execute("""
            SELECT patient_id, ARG_MAX(value, obs_time) AS v FROM observations
            WHERE code = ? AND value IS NOT NULL AND obs_time < ? AND obs_time >= ?::TIMESTAMPTZ - INTERVAL 1095 DAY
            GROUP BY 1
        """, [code, t0, t0]).df().rename(columns={"v": f"lab_{name}"})
        labs.append(lab)

    # --- outcomes: only events in [t0, t1) ---
    future = cost_between(con, t0, t1, end_of_data)
    future["future_cost"] = future.enc_cost + future.med_cost
    # Health need (Obermeyer et al. 2019 use active chronic illnesses): disorders still active at the END
    # of the outcome year, so short acute episodes (bronchitis, sinusitis) that resolved do not count.
    need = con.execute("""
        SELECT patient_id, COUNT(DISTINCT description) AS future_chronic_conditions FROM conditions
        WHERE start_date < CAST(? AS DATE) AND (stop_date IS NULL OR stop_date >= CAST(? AS DATE))
        GROUP BY 1
    """, [t1, t1]).df()
    acute = con.execute("""
        SELECT patient_id, COUNT(*) AS future_acute_visits FROM encounters
        WHERE start_time >= ? AND start_time < ? AND encounter_class IN ('emergency', 'inpatient')
        GROUP BY 1
    """, [t0, t1]).df()

    df = people
    for part in [prior, visits, n_conditions, meds, pregnancy, *labs, future[["patient_id", "future_cost"]], need, acute]:
        df = df.merge(part, on="patient_id", how="left")
    count_cols = ["prior_enc_cost", "prior_med_cost", "n_active_conditions", "n_active_meds", "future_cost",
                  "preg_at_index", "preg_prior_count",
                  "future_chronic_conditions", "future_acute_visits"]
    count_cols += [f"visits_{c}" for c in VISIT_CLASSES]
    df[count_cols] = df[count_cols].fillna(0)
    df["prior_cost"] = df.prior_enc_cost + df.prior_med_cost

    # condition flags: vocabulary is chosen from the TRAIN cohort only, then reused for test
    if condition_vocab is None:
        eligible = active[active.patient_id.isin(df.patient_id)]
        condition_vocab = eligible.description.value_counts().head(TOP_CONDITIONS).index.tolist()
    for i, cond in enumerate(condition_vocab):
        holders = set(active.loc[active.description == cond, "patient_id"])
        df[f"cond_{i:02d}"] = df.patient_id.isin(holders).astype(int)

    df["index_date"] = pd.Timestamp(t0).date()
    df["split"] = split
    return df.drop(columns=["gender"]), condition_vocab


if __name__ == "__main__":
    con = connect(CSV_DIR)
    END_OF_DATA = data_end(con)
    # Test year = the last full year of data; train year = the year before (out-of-time validation)
    t0_test = END_OF_DATA - timedelta(days=365)
    t0_train = t0_test - timedelta(days=365)

    train, vocab = build(con, t0_train, "train", END_OF_DATA)
    test, _ = build(con, t0_test, "test", END_OF_DATA, condition_vocab=vocab)

    threshold = train.future_cost.quantile(0.90)  # "high cost" = top 10%, threshold set on TRAIN only
    for df in (train, test):
        df["high_cost"] = (df.future_cost >= threshold).astype(int)

    assert not set(train.patient_id) & set(test.patient_id), "patient overlap between train and test"
    os.makedirs(OUT_DIR, exist_ok=True)
    train.to_parquet(f"{OUT_DIR}/train.parquet", index=False)
    test.to_parquet(f"{OUT_DIR}/test.parquet", index=False)
    pd.Series(vocab, name="condition").to_csv(f"{OUT_DIR}/condition_vocab.csv", index_label="flag")

    print(f"Data ends {END_OF_DATA:%Y-%m-%d}. Train index {t0_train:%Y-%m-%d}, test index {t0_test:%Y-%m-%d}.")
    print(f"High-cost threshold (train 90th percentile of next-12-month cost): ${threshold:,.0f}")
    for name, df in [("train", train), ("test", test)]:
        print(f"  {name:5s} {len(df):5d} patients | high-cost {df.high_cost.mean():5.1%} | "
              f"median prior cost ${df.prior_cost.median():,.0f} | median next-year cost ${df.future_cost.median():,.0f}")
    print("  patient overlap between train and test: 0")
    print(f"Features: {len(feature_columns(train))} (including {sum(c.startswith('preg_') for c in feature_columns(train))} pregnancy features)")
