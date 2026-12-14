"""Care-gap detection: recommended care with no record of it being done (HEDIS-style, simplified).

Every rule is a short, readable check on the FHIR-derived DuckDB tables, based on a public guideline,
and every gap comes with its evidence (the last date found, or "no record"). Gaps are gaps IN THE
RECORD: care given elsewhere or not documented also shows up as a gap, so each one is a prompt to
check, not proof that care was missed.

Rules (as of the last encounter date in the data, living patients only):
  diabetes_a1c        type 2 diabetes (active) and no HbA1c in the last 6 months      ADA Standards of Care
  diabetes_statin     type 2 diabetes (active), age 40-75, no active statin            ADA Standards of Care
  bp_not_controlled   hypertension (active) and latest blood pressure >= 140/90         HEDIS-style control target
  flu_vaccine         age 18+ and no influenza vaccine in the last 12 months           CDC (annual vaccination)
  colorectal_screen   age 45-75, no colonoscopy in 10 years and no stool test in 1 year USPSTF 2021
  breast_screen       women 40-74 and no mammogram in 2 years                           USPSTF 2024

Usage:
    python care_gaps.py                  # how many patients have each gap
    python care_gaps.py <patient_id>     # one patient's gaps with evidence
"""
import sys
from datetime import timedelta

import duckdb

DB = "data/clinical.duckdb"

DIABETES = "Diabetes mellitus type 2%"
HYPERTENSION = "Essential hypertension%"
HBA1C, SYSTOLIC, DIASTOLIC = "4548-4", "8480-6", "8462-4"
STATINS = ["atorvastatin", "simvastatin", "rosuvastatin", "pravastatin", "lovastatin", "fluvastatin", "pitavastatin"]
COLONOSCOPY, STOOL_TEST = "Colonoscopy%", "Screening for occult blood in feces%"
MAMMOGRAM = "%ammograph%"  # "Mammography (procedure)", "Screening mammography (procedure)"
FLU = "Influenza%"

RULES = {
    "diabetes_a1c": ("Diabetes: HbA1c test overdue", "ADA Standards of Care: HbA1c at least every 6 months"),
    "diabetes_statin": ("Diabetes: no statin on record", "ADA Standards of Care: statin for adults 40-75 with diabetes"),
    "bp_not_controlled": ("Blood pressure not controlled", "HEDIS-style target: blood pressure below 140/90"),
    "flu_vaccine": ("Flu vaccine due", "CDC: influenza vaccine every year"),
    "colorectal_screen": ("Colorectal cancer screening due", "USPSTF 2021: screen ages 45-75"),
    "breast_screen": ("Breast cancer screening due", "USPSTF 2024: mammogram every 2 years, women 40-74"),
}


def as_of_date(con):
    return con.execute("SELECT MAX(start_time) FROM encounters").fetchone()[0]


def _last(con, sql, params):
    row = con.execute(sql, params).fetchone()
    return row[0] if row else None


def _fmt(ts):
    return f"{ts:%Y-%m-%d}" if ts is not None else "no record"


def patient_gaps(con, patient_id, as_of=None):
    """List of open gaps for one patient: dicts with id, title, evidence, guideline."""
    as_of = as_of or as_of_date(con)
    person = con.execute("""
        SELECT gender, DATE_SUB('year', birth_date, CAST(? AS DATE)) AS age, deceased_date
        FROM patients WHERE patient_id = ?""", [as_of, patient_id]).fetchone()
    if person is None or (person[2] is not None and person[2] <= as_of):
        return []  # unknown or deceased: no outreach
    gender, age, _ = person

    def has_active(pattern):
        return con.execute("""SELECT COUNT(*) FROM conditions WHERE patient_id = ? AND clinical_status = 'active'
                              AND display LIKE ?""", [patient_id, pattern]).fetchone()[0] > 0

    def last_obs(code):
        """(time, value) of the latest numeric observation with this LOINC code, or None."""
        return con.execute("""SELECT effective_time, value_num FROM observations WHERE patient_id = ?
                              AND loinc_code = ? AND effective_time <= ? AND value_num IS NOT NULL
                              ORDER BY effective_time DESC LIMIT 1""", [patient_id, code, as_of]).fetchone()

    def last_time(table, time_col, pattern):
        return _last(con, f"""SELECT MAX({time_col}) FROM {table} WHERE patient_id = ? AND display LIKE ?
                              AND {time_col} <= ?""", [patient_id, pattern, as_of])

    gaps = []

    def add(gap_id, evidence):
        title, guideline = RULES[gap_id]
        gaps.append({"id": gap_id, "title": title, "evidence": evidence, "guideline": guideline})

    diabetic = has_active(DIABETES)
    if diabetic:
        a1c = last_obs(HBA1C)
        if a1c is None or a1c[0] < as_of - timedelta(days=183):
            add("diabetes_a1c", f"last HbA1c: {_fmt(a1c[0]) + f' ({a1c[1]:.1f}%)' if a1c else 'no record'}")
        if 40 <= age <= 75:
            statin = con.execute(f"""SELECT COUNT(*) FROM medications WHERE patient_id = ? AND status = 'active'
                                     AND ({' OR '.join('LOWER(display) LIKE ?' for _ in STATINS)})""",
                                 [patient_id, *[f"%{s}%" for s in STATINS]]).fetchone()[0]
            if not statin:
                add("diabetes_statin", f"age {age}; no active statin among current medications")

    if has_active(HYPERTENSION):
        sys_bp = last_obs(SYSTOLIC)
        dia = sys_bp and _last(con, """SELECT value_num FROM observations WHERE patient_id = ? AND loinc_code = ?
                                       AND effective_time = ?""", [patient_id, DIASTOLIC, sys_bp[0]])  # same reading
        if sys_bp and dia is not None and (sys_bp[1] >= 140 or dia >= 90):
            add("bp_not_controlled", f"latest blood pressure {sys_bp[1]:.0f}/{dia:.0f} on {_fmt(sys_bp[0])}")

    if age >= 18:
        flu = last_time("immunizations", "occurrence_time", FLU)
        if flu is None or flu < as_of - timedelta(days=365):
            add("flu_vaccine", f"last influenza vaccine: {_fmt(flu)}")

    if 45 <= age <= 75:
        colonoscopy = last_time("procedures", "start_time", COLONOSCOPY)
        stool = last_time("procedures", "start_time", STOOL_TEST)
        colo_ok = colonoscopy is not None and colonoscopy >= as_of - timedelta(days=3652)
        stool_ok = stool is not None and stool >= as_of - timedelta(days=365)
        if not (colo_ok or stool_ok):
            add("colorectal_screen", f"age {age}; last colonoscopy: {_fmt(colonoscopy)}; last stool test: {_fmt(stool)}")

    if gender == "female" and 40 <= age <= 74:
        mammo = last_time("procedures", "start_time", MAMMOGRAM)
        if mammo is None or mammo < as_of - timedelta(days=730):
            add("breast_screen", f"age {age}; last mammogram: {_fmt(mammo)}")
    return gaps


def eligible(con, gap_id, patient_id, as_of):
    """Is this patient in the rule's population (denominator)? Used for rates in the summary."""
    gender, age = con.execute("SELECT gender, DATE_SUB('year', birth_date, CAST(? AS DATE)) FROM patients WHERE patient_id = ?",
                              [as_of, patient_id]).fetchone()
    active = lambda p: con.execute("""SELECT COUNT(*) FROM conditions WHERE patient_id = ? AND clinical_status = 'active'
                                      AND display LIKE ?""", [patient_id, p]).fetchone()[0] > 0
    return {"diabetes_a1c": active(DIABETES), "diabetes_statin": active(DIABETES) and 40 <= age <= 75,
            "bp_not_controlled": active(HYPERTENSION), "flu_vaccine": age >= 18,
            "colorectal_screen": 45 <= age <= 75, "breast_screen": gender == "female" and 40 <= age <= 74}[gap_id]


def summary(con, as_of=None):
    as_of = as_of or as_of_date(con)
    living = [r[0] for r in con.execute("""SELECT patient_id FROM patients
                                           WHERE deceased_date IS NULL OR deceased_date > ?""", [as_of]).fetchall()]
    counts = {g: [0, 0] for g in RULES}  # [open gaps, eligible]
    for pid in living:
        open_ids = {g["id"] for g in patient_gaps(con, pid, as_of)}
        for g in RULES:
            if eligible(con, g, pid, as_of):
                counts[g][1] += 1
                counts[g][0] += g in open_ids
    return as_of, len(living), counts


if __name__ == "__main__":
    con = duckdb.connect(DB, read_only=True)
    if len(sys.argv) > 1:
        gaps = patient_gaps(con, sys.argv[1])
        print(f"As of {as_of_date(con):%Y-%m-%d}: {len(gaps)} open care gap(s)")
        for g in gaps:
            print(f"  - {g['title']}: {g['evidence']}  [{g['guideline']}]")
    else:
        as_of, n, counts = summary(con)
        print(f"As of {as_of:%Y-%m-%d}, {n} living patients:")
        print(f"  {'gap':38s} {'open':>5s} / {'eligible':<8s} rate")
        for g, (open_n, elig) in counts.items():
            rate = f"{open_n / elig:.0%}" if elig else "-"
            print(f"  {RULES[g][0]:38s} {open_n:5d} / {elig:<8d} {rate}")
