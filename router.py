"""Question router: exact questions -> SQL on structured tables, everything else -> RAG.

Why: LLM + note search is good at "summarize / has the patient had ...",
but numbers, dates and counts should come straight from the database.

Routes:
  sql:latest_lab     "What was the latest HbA1c?"          -> observations
  sql:count_visits   "How many ER visits in the last year?" -> encounters
  sql:medications    "What medications is she taking?"      -> medications
  rag                anything else                          -> answer.py

Usage:
    python router.py <patient_id> "your question"
"""
import re
import sys
from datetime import timedelta

import duckdb

DB_PATH = "data/clinical.duckdb"

# lab name -> (LOINC codes, regex that recognizes it in a question). Order matters:
# specific patterns (LDL, HDL) are checked before the general "cholesterol".
LABS = {
    "HbA1c": (["4548-4"], r"\b(hb)?a1c\b|hemoglobin a1c|glycated"),
    "blood pressure": (["8480-6", "8462-4"], r"blood pressure|\bbp\b"),
    "BMI": (["39156-5"], r"\bbmi\b|body mass index"),
    "body weight": (["29463-7"], r"\bweight\b|\bweigh\b"),
    "LDL cholesterol": (["18262-6"], r"\bldl\b"),
    "HDL cholesterol": (["2085-9"], r"\bhdl\b"),
    "total cholesterol": (["2093-3"], r"cholesterol"),
    "glucose": (["2345-7", "2339-0"], r"glucose|blood sugar"),
    "eGFR": (["33914-3"], r"\begfr\b|\bgfr\b|kidney function"),
    "creatinine": (["2160-0", "38483-4"], r"creatinine"),
    "heart rate": (["8867-4"], r"heart rate|\bpulse\b"),
}

VISIT_TYPES = {
    "EMER": r"\ber\b|emergency",
    "IMP": r"inpatient|hospitali[sz]|admitted|admission|hospital stay",
}


def parse_window(q, as_of):
    """Return (start, end, label) for phrases like 'last year', 'in 2025', 'last 6 months'."""
    if m := re.search(r"\bin (19|20)(\d{2})\b", q):
        year = int(m.group(1) + m.group(2))
        return f"{year}-01-01", f"{year + 1}-01-01", f"in {year}"
    if m := re.search(r"\b(?:last|past) (\d+) (month|year)s?\b", q):
        n, unit = int(m.group(1)), m.group(2)
        days = n * (365 if unit == "year" else 30)
        return as_of - timedelta(days=days), as_of, f"in the last {n} {unit}s"
    if re.search(r"\b(?:last|past) (?:year|12 months)\b", q):
        return as_of - timedelta(days=365), as_of, "in the last 12 months"
    return None, None, "ever"


def classify(question):
    """Pure function: question -> (route, params). Easy to unit-test."""
    q = question.lower()
    if re.search(r"\bhow many\b|\bnumber of\b|\bcount\b", q) and re.search(
        r"visit|admission|admitted|hospital|\ber\b|emergency|encounter", q
    ):
        visit_class = next((c for c, pat in VISIT_TYPES.items() if re.search(pat, q)), None)
        return "sql:count_visits", {"encounter_class": visit_class}
    if re.search(r"\bmedications?\b|\bmeds\b|\bprescri|\bdrugs?\b|\btak(?:e|es|en|ing)\b", q):
        cond = re.search(r"\bfor (?:his |her |their |the patient's )?([a-z][a-z \-]+?)\??$", q)
        drug = re.search(r"\b(?:prescribed|taken|take|takes|taking|on)\s+([a-z][a-z\-]+)\??$", q)
        drug_name = drug.group(1) if drug else None
        if drug_name in {"medications", "medication", "meds", "anything", "any", "drugs"}:
            drug_name = None
        return "sql:medications", {
            "condition": cond.group(1).strip() if cond else None,
            "drug": drug_name,
            "history": bool(re.search(r"\bever\b|\bhistory\b|\bpast\b|\bprevious", q)),
        }
    for lab, (codes, pattern) in LABS.items():
        if re.search(pattern, q):
            trend = bool(re.search(r"\btrend\b|\bhistory\b|\bover time\b|\ball\b", q))
            return "sql:latest_lab", {"lab": lab, "codes": codes, "trend": trend}
    return "rag", {}


class SqlAnswerer:
    def __init__(self, db_path=DB_PATH):
        self.con = duckdb.connect(db_path, read_only=True)
        # Fixed "as of" date = last recorded encounter, so time windows are reproducible
        self.as_of = self.con.execute("SELECT MAX(start_time) FROM encounters").fetchone()[0]

    def latest_lab(self, patient_id, lab, codes, trend):
        rows = self.con.execute(
            """SELECT observation_id, loinc_code, display, value_num, unit, effective_time
               FROM observations
               WHERE patient_id = ? AND loinc_code IN (SELECT UNNEST(?)) AND value_num IS NOT NULL
               ORDER BY effective_time DESC""",
            [patient_id, codes],
        ).fetchall()
        if not rows:
            return {"status": "not_documented", "answer": f"No {lab} results are recorded for this patient.", "evidence": []}
        if lab == "blood pressure":
            latest_time = rows[0][5]
            same = {r[1]: r for r in rows if r[5] == latest_time}
            sys_r, dia_r = same.get("8480-6"), same.get("8462-4")
            text = f"Latest blood pressure: {sys_r[3]:.0f}/{dia_r[3]:.0f} mmHg on {latest_time:%Y-%m-%d}."
            evidence = [r for r in (sys_r, dia_r) if r]
        elif trend:
            last = rows[:5]
            values = ", ".join(f"{r[3]:g} {r[4]} ({r[5]:%Y-%m-%d})" for r in last)
            text = f"Most recent {lab} results (newest first): {values}."
            evidence = last
        else:
            r = rows[0]
            text = f"Latest {lab}: {r[3]:g} {r[4]} on {r[5]:%Y-%m-%d} ({len(rows)} results on record)."
            evidence = [r]
        return {
            "status": "answered", "answer": text,
            "evidence": [{"table": "observations", "row_id": r[0], "date": f"{r[5]:%Y-%m-%d}", "detail": r[2]} for r in evidence],
        }

    def count_visits(self, patient_id, encounter_class, question):
        start, end, label = parse_window(question.lower(), self.as_of)
        sql = "SELECT encounter_id, encounter_class, type_display, start_time FROM encounters WHERE patient_id = ?"
        params = [patient_id]
        if encounter_class:
            sql += " AND encounter_class = ?"
            params.append(encounter_class)
        if start is not None:
            sql += " AND start_time >= ? AND start_time < ?"
            params += [start, end]
        rows = self.con.execute(sql + " ORDER BY start_time DESC", params).fetchall()
        kind = {"EMER": "emergency", "IMP": "inpatient", None: "total"}[encounter_class]
        text = f"{len(rows)} {kind} visit(s) {label}"
        if start is not None:
            text += f" (as of {self.as_of:%Y-%m-%d})"
        return {
            "status": "answered", "answer": text + ".",
            "evidence": [{"table": "encounters", "row_id": r[0], "date": f"{r[3]:%Y-%m-%d}", "detail": r[2]} for r in rows[:10]],
        }

    def medications(self, patient_id, condition, drug, history):
        sql = """SELECT med_request_id, display, status, authored_on, reason
                 FROM medications WHERE patient_id = ?"""
        params = [patient_id]
        if not history:
            sql += " AND status = 'active'"
        if condition:
            sql += " AND reason ILIKE ?"
            params.append(f"%{condition}%")
        if drug:
            sql += " AND display ILIKE ?"
            params.append(f"%{drug}%")
        rows = self.con.execute(sql + " ORDER BY authored_on DESC", params).fetchall()
        scope = "ever prescribed" if history else "currently active"
        target = f" for {condition}" if condition else ""
        target += f" matching '{drug}'" if drug else ""
        if not rows:
            total = self.con.execute("SELECT COUNT(*) FROM medications WHERE patient_id = ?", [patient_id]).fetchone()[0]
            # Documented negative: the prescription record exists and contains none of these
            return {
                "status": "answered",
                "answer": f"None. The prescription record has no {'' if history else 'active '}medications{target}"
                          f"{' at any time' if history else ''} (checked all {total} prescriptions on file).",
                "evidence": [],
            }
        latest = {}
        for r in rows:  # newest first, so keep the first row per drug
            latest.setdefault(r[1], r)
        names = "; ".join(f"{name} (last {r[3]:%Y-%m-%d})" for name, r in latest.items())
        return {
            "status": "answered", "answer": f"{len(latest)} {scope} medication(s){target}: {names}.",
            "evidence": [{"table": "medications", "row_id": r[0], "date": f"{r[3]:%Y-%m-%d}", "detail": r[1]} for r in latest.values()],
        }


def ask(patient_id, question, sql=None, retriever=None):
    route, params = classify(question)
    if route == "rag":
        from answer import answer  # heavy models load only when needed
        from retrieval import PatientRetriever

        result = answer(retriever or PatientRetriever(), patient_id, question)
        return {"route": route, **result}
    sql = sql or SqlAnswerer()
    if route == "sql:latest_lab":
        result = sql.latest_lab(patient_id, **params)
    elif route == "sql:count_visits":
        result = sql.count_visits(patient_id, params["encounter_class"], question)
    else:
        result = sql.medications(patient_id, **params)
    return {"route": route, **result}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit('Usage: python router.py <patient_id> "your question"')
    out = ask(sys.argv[1], sys.argv[2])
    print(f"\nQuestion: {sys.argv[2]}\nRoute:    {out['route']}\nStatus:   {out['status']}\nAnswer:   {out['answer']}")
    for e in out.get("evidence", []):
        print(f"  [{e['table']}] {e['date']}  {e['detail']}  ({e['row_id']})")
    for c in out.get("citations", []):
        print(f"  [{c['source']}] {c['date']}  {c['section']}  ({c['chunk_id']})")
