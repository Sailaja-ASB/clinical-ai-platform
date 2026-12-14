"""Tests for care_gaps.py on a tiny hand-made database: each rule on both sides of its cutoff."""
from datetime import datetime, timedelta, timezone

import duckdb
import pytest

from care_gaps import patient_gaps, summary

AS_OF = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
DAY = timedelta(days=1)


@pytest.fixture
def db():
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute("CREATE TABLE patients (patient_id VARCHAR, birth_date DATE, deceased_date TIMESTAMPTZ, gender VARCHAR)")
    con.execute("""CREATE TABLE conditions (patient_id VARCHAR, display VARCHAR, clinical_status VARCHAR)""")
    con.execute("""CREATE TABLE observations (patient_id VARCHAR, loinc_code VARCHAR, effective_time TIMESTAMPTZ,
                   value_num DOUBLE)""")
    con.execute("CREATE TABLE medications (patient_id VARCHAR, display VARCHAR, status VARCHAR)")
    con.execute("CREATE TABLE immunizations (patient_id VARCHAR, display VARCHAR, occurrence_time TIMESTAMPTZ)")
    con.execute("CREATE TABLE procedures (patient_id VARCHAR, display VARCHAR, start_time TIMESTAMPTZ)")
    con.execute("CREATE TABLE encounters (patient_id VARCHAR, start_time TIMESTAMPTZ)")
    con.execute("INSERT INTO encounters VALUES ('anyone', ?)", [AS_OF])  # sets the as-of date
    return con


def person(con, pid, age, gender="male", deceased=None):
    birth = AS_OF.date().replace(year=AS_OF.year - age) - timedelta(days=10)
    con.execute("INSERT INTO patients VALUES (?, ?, ?, ?)", [pid, birth, deceased, gender])
    # recent flu shot by default, so only the gap under test shows up
    con.execute("INSERT INTO immunizations VALUES (?, 'Influenza, split virus, trivalent, PF', ?)", [pid, AS_OF - 30 * DAY])


def gap_ids(con, pid):
    return {g["id"] for g in patient_gaps(con, pid)}


def test_diabetes_a1c_overdue_after_six_months(db):
    for pid, days_ago in [("recent", 90), ("overdue", 200)]:
        person(db, pid, 35)
        db.execute("INSERT INTO conditions VALUES (?, 'Diabetes mellitus type 2 (disorder)', 'active')", [pid])
        db.execute("INSERT INTO observations VALUES (?, '4548-4', ?, 7.1)", [pid, AS_OF - days_ago * DAY])
    assert "diabetes_a1c" not in gap_ids(db, "recent")
    assert "diabetes_a1c" in gap_ids(db, "overdue")
    evidence = next(g["evidence"] for g in patient_gaps(db, "overdue") if g["id"] == "diabetes_a1c")
    assert "7.1%" in evidence


def test_only_active_type2_diabetes_counts(db):
    person(db, "resolved", 50)
    db.execute("INSERT INTO conditions VALUES ('resolved', 'Diabetes mellitus type 2 (disorder)', 'resolved')")
    person(db, "prediabetes", 50)
    db.execute("INSERT INTO conditions VALUES ('prediabetes', 'Prediabetes (finding)', 'active')")
    assert not {"diabetes_a1c", "diabetes_statin"} & (gap_ids(db, "resolved") | gap_ids(db, "prediabetes"))


def test_diabetes_statin_needs_active_statin_and_age_40_to_75(db):
    for pid, age, statin_status in [("on_statin", 50, "active"), ("stopped", 50, "completed"),
                                    ("none", 50, None), ("young", 35, None)]:
        person(db, pid, age)
        db.execute("INSERT INTO conditions VALUES (?, 'Diabetes mellitus type 2 (disorder)', 'active')", [pid])
        db.execute("INSERT INTO observations VALUES (?, '4548-4', ?, 6.5)", [pid, AS_OF - 30 * DAY])
        if statin_status:
            db.execute("INSERT INTO medications VALUES (?, 'Simvastatin 20 MG Oral Tablet', ?)", [pid, statin_status])
    assert "diabetes_statin" not in gap_ids(db, "on_statin")
    assert "diabetes_statin" in gap_ids(db, "stopped")
    assert "diabetes_statin" in gap_ids(db, "none")
    assert "diabetes_statin" not in gap_ids(db, "young")


def test_blood_pressure_uses_latest_single_reading(db):
    for pid, (old_sys, old_dia), (new_sys, new_dia) in [("controlled_now", (160, 100), (128, 78)),
                                                        ("high_diastolic", (120, 70), (132, 92)),
                                                        ("high_systolic", (120, 70), (150, 80))]:
        person(db, pid, 60)
        db.execute("INSERT INTO conditions VALUES (?, 'Essential hypertension (disorder)', 'active')", [pid])
        for when, s, d in [(AS_OF - 200 * DAY, old_sys, old_dia), (AS_OF - 20 * DAY, new_sys, new_dia)]:
            db.execute("INSERT INTO observations VALUES (?, '8480-6', ?, ?)", [pid, when, s])
            db.execute("INSERT INTO observations VALUES (?, '8462-4', ?, ?)", [pid, when, d])
    assert "bp_not_controlled" not in gap_ids(db, "controlled_now")
    assert "bp_not_controlled" in gap_ids(db, "high_diastolic")
    assert "bp_not_controlled" in gap_ids(db, "high_systolic")
    person(db, "no_hypertension", 60)
    db.execute("INSERT INTO observations VALUES ('no_hypertension', '8480-6', ?, 170)", [AS_OF - DAY])
    db.execute("INSERT INTO observations VALUES ('no_hypertension', '8462-4', ?, 100)", [AS_OF - DAY])
    assert "bp_not_controlled" not in gap_ids(db, "no_hypertension")


def test_flu_vaccine_yearly_for_adults(db):
    person(db, "adult", 30)
    db.execute("DELETE FROM immunizations WHERE patient_id = 'adult'")
    db.execute("INSERT INTO immunizations VALUES ('adult', 'Influenza, split virus, trivalent, PF', ?)", [AS_OF - 400 * DAY])
    person(db, "teen", 17)
    db.execute("DELETE FROM immunizations WHERE patient_id = 'teen'")
    assert "flu_vaccine" in gap_ids(db, "adult")
    assert "flu_vaccine" not in gap_ids(db, "teen")
    assert "flu_vaccine" not in gap_ids(db, "nobody")  # unknown patient: no gaps


def test_colorectal_screening_windows(db):
    cases = [("colonoscopy_9y", "Colonoscopy (procedure)", 9 * 365), ("colonoscopy_11y", "Colonoscopy (procedure)", 11 * 365),
             ("stool_6m", "Screening for occult blood in feces (procedure)", 180),
             ("stool_2y", "Screening for occult blood in feces (procedure)", 730)]
    for pid, proc, days_ago in cases:
        person(db, pid, 55)
        db.execute("INSERT INTO procedures VALUES (?, ?, ?)", [pid, proc, AS_OF - days_ago * DAY])
    person(db, "too_young", 40)
    assert "colorectal_screen" not in gap_ids(db, "colonoscopy_9y")
    assert "colorectal_screen" in gap_ids(db, "colonoscopy_11y")
    assert "colorectal_screen" not in gap_ids(db, "stool_6m")
    assert "colorectal_screen" in gap_ids(db, "stool_2y")
    assert "colorectal_screen" not in gap_ids(db, "too_young")


def test_breast_screening_women_40_to_74(db):
    person(db, "recent", 50, "female")
    db.execute("INSERT INTO procedures VALUES ('recent', 'Screening mammography (procedure)', ?)", [AS_OF - 400 * DAY])
    person(db, "overdue", 50, "female")
    db.execute("INSERT INTO procedures VALUES ('overdue', 'Mammography (procedure)', ?)", [AS_OF - 900 * DAY])
    person(db, "man", 50, "male")
    person(db, "older", 80, "female")
    assert "breast_screen" not in gap_ids(db, "recent")
    assert "breast_screen" in gap_ids(db, "overdue")
    assert "breast_screen" not in gap_ids(db, "man") | gap_ids(db, "older")


def test_records_after_as_of_date_are_ignored(db):
    person(db, "p", 50, "female")
    db.execute("INSERT INTO procedures VALUES ('p', 'Mammography (procedure)', ?)", [AS_OF + 5 * DAY])
    assert "breast_screen" in gap_ids(db, "p")
    person(db, "d", 35)  # diabetic whose only recent HbA1c is dated after the as-of date
    db.execute("INSERT INTO conditions VALUES ('d', 'Diabetes mellitus type 2 (disorder)', 'active')")
    db.execute("INSERT INTO observations VALUES ('d', '4548-4', ?, 6.0)", [AS_OF - 300 * DAY])
    db.execute("INSERT INTO observations VALUES ('d', '4548-4', ?, 6.2)", [AS_OF + 3 * DAY])
    assert "diabetes_a1c" in gap_ids(db, "d")


def test_deceased_patients_get_no_gaps_and_summary_counts(db):
    person(db, "alive", 50, "female")
    person(db, "dead", 50, "female", deceased=AS_OF - 100 * DAY)
    assert gap_ids(db, "dead") == set()
    _, n_living, counts = summary(db)
    assert n_living == 1
    assert counts["breast_screen"] == [1, 1] and counts["flu_vaccine"] == [0, 1]
