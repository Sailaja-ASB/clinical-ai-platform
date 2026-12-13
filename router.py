"""Question router: exact questions -> SQL on structured tables, everything else -> RAG.

Why: LLM + note search is good at "summarize / has the patient had ...",
but numbers, dates and counts should come straight from the database.

Routes:
  sql:latest_lab     "What was the latest HbA1c?"          -> observations
  sql:count_visits   "How many ER visits in the last year?" -> encounters
  sql:medications    "What medications is she taking?"      -> medications
  rag                anything else                          -> answer.py (time-aware)

Two classifiers decide the route:
  classify()       regex rules: instant, but brittle to new phrasing
  classify_llm()   local LLM with structured output: understands paraphrases;
                   falls back to regex if the LLM is unavailable

Safety: a medication question about a condition we cannot map to a diagnosis
term in the records is sent to RAG instead of answering a possibly false "None".

Usage:
    python router.py <patient_id> "your question"            # LLM classifier
    python router.py <patient_id> "your question" --regex    # regex classifier
"""
import json
import re
import sys
from datetime import datetime, timedelta, timezone

import duckdb

_ANY_DATE = datetime(2000, 1, 1, tzinfo=timezone.utc)  # only the window *label* is needed here
DB_PATH = "data/clinical.duckdb"
OLLAMA_URL = "http://localhost:11434/api/chat"
CLASSIFIER_MODEL = "qwen2.5:3b"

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

# Questions our SQL routes CANNOT compute. Forcing them into the nearest route would
# answer a different question (e.g. "readmitted within 30 days?" -> a count of admissions).
OUT_OF_SCOPE = re.compile(
    r"\bcosts?\b|\bpaid\b|\bpay(?:ment)?s?\b|\bcharges?\b|\bprice|\bbill(?:ed|ing)?\b|\bspend"
    r"|readmi|discontinu|\bstopped\b|\bstop(?:s|ping)?\b|\bended\b"
    r"|abnormal|\bflagged\b|out of range|\bhigh or low\b"
    r"|\bdiagnos(?:ed|is|es)\b"
)

# Wants several values over time, not just the latest one
TREND = re.compile(
    r"\btrend|\bchang(?:e|ed|es|ing)\b|\bover time\b|\bhistory\b|\bgoing (?:up|down)\b|\bimprov|\bworse"
    r"|\blast (?:\d+|two|three|four|five|few|several) (?:readings|results|values|measurements)\b|\breadings\b"
)

# Words an LLM or regex may extract as a "drug" that are not drug names
NOT_A_DRUG = {"", "none", "null", "n/a", "na", "unknown", "any", "anything", "all", "some", "medication",
              "medications", "meds", "drug", "drugs", "treatment", "treatments", "pills", "prescriptions"}

# Everyday words -> the diagnosis term used in the medication "reason" field.
# Built from the reason vocabulary in the data (SELECT DISTINCT reason FROM medications).
CONDITION_TERMS = {
    "hypertension": r"hypertension|blood pressure|\bbp\b|\bhtn\b",
    "diabetes": r"diabet|blood sugar|\bsugars?\b|\bt2dm\b|\ba1c\b",
    "hyperlipidemia": r"hyperlipid|cholesterol|\blipids?\b",
    "asthma": r"asthma",
    "heart failure": r"heart failure|\bchf\b",
    "emphysema": r"emphysema|\bcopd\b",
    "opioid abuse": r"opioid",
    "seizure": r"seizure|epilep",
    "osteoarthritis": r"arthritis",
    "osteoporosis": r"osteoporosis",
    "posttraumatic stress": r"ptsd|post-?traumatic",
    "dermatitis": r"dermatitis|eczema",
}


def normalize_condition(text):
    """'his blood pressure' -> 'hypertension'; unknown terms -> None."""
    if not text:
        return None
    t = text.lower()
    return next((term for term, pattern in CONDITION_TERMS.items() if re.search(pattern, t)), None)


def parse_window(q, as_of):
    """Return (start, end, label) for phrases like 'last year', 'in 2025', 'last 6 months'."""
    if m := re.search(r"\bin (19|20)(\d{2})\b", q):
        year = int(m.group(1) + m.group(2))
        return f"{year}-01-01", f"{year + 1}-01-01", f"in {year}"
    if m := re.search(r"\b(?:last|past) (\d+) (month|year)s?\b", q):
        n, unit = int(m.group(1)), m.group(2)
        days = n * 365 if unit == "year" else round(n * 365 / 12)  # 12 months = 365 days
        return as_of - timedelta(days=days), as_of, f"in the last {n} {unit}s"
    if re.search(r"\b(?:last|past) (?:year|12 months)\b", q):
        return as_of - timedelta(days=365), as_of, "in the last 12 months"
    return None, None, "ever"


def classify(question):
    """Regex classifier: question -> (route, params). Instant and easy to unit-test."""
    q = question.lower()
    if OUT_OF_SCOPE.search(q):
        return "rag", {}
    if re.search(r"\bhow many\b|\bnumber of\b|\bcount\b", q) and re.search(
        r"visit|admission|admitted|hospital|\ber\b|emergency|encounter", q
    ):
        visit_class = next((c for c, pat in VISIT_TYPES.items() if re.search(pat, q)), None)
        return "sql:count_visits", {"encounter_class": visit_class, "window_text": q}
    if re.search(r"\bmedications?\b|\bmeds\b|\bprescri|\bdrugs?\b|\btak(?:e|es|en|ing)\b", q):
        cond = re.search(r"\bfor (?:his |her |their |the patient's )?([a-z][a-z \-]+?)\??$", q)
        drug = re.search(r"\b(?:prescribed|taken|take|takes|taking|on)\s+([a-z][a-z\-]+)\??$", q)
        drug_name = drug.group(1) if drug else None
        if drug_name in NOT_A_DRUG:
            drug_name = None
        raw_condition = cond.group(1).strip() if cond else None
        return "sql:medications", {
            "condition": normalize_condition(raw_condition or q) or raw_condition,
            "drug": drug_name,
            "history": bool(re.search(r"\bever\b|\bhistory\b|\bpast\b|\bprevious", q)),
        }
    for lab, (codes, pattern) in LABS.items():
        if re.search(pattern, q):
            return "sql:latest_lab", {"lab": lab, "codes": codes, "trend": bool(TREND.search(q))}
    return "rag", {}


# ---------------------------------------------------------------- LLM classifier
INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["latest_lab", "count_visits", "medications", "other"]},
        "lab": {"type": "string", "enum": list(LABS) + ["none"]},
        "trend": {"type": "boolean"},
        "visit_type": {"type": "string", "enum": ["emergency", "inpatient", "any"]},
        "months_back": {"type": "integer"},
        "year": {"type": "integer"},
        "condition": {"type": "string"},
        "drug": {"type": "string"},
        "history": {"type": "boolean"},
    },
    "required": ["route", "lab", "trend", "visit_type", "months_back", "year", "condition", "drug", "history"],
}

INTENT_PROMPT = f"""You classify questions a clinician asks about ONE patient's record. Reply in JSON.

route:
- "latest_lab": asks for a lab value or vital sign (current, latest, or how it changed). Labs: {", ".join(LABS)}.
- "count_visits": asks HOW MANY / HOW OFTEN visits, ER/ED trips, admissions or hospital stays happened.
- "medications": asks what the patient takes / is prescribed / is on / was given, for a condition or a named drug.
- "other": anything else (symptoms, history, notes, summaries, social history, allergies, procedures, reasons, advice).
  Also "other" when the question needs something these routes cannot compute: costs or payments, readmissions,
  discontinued or stopped medications, abnormal or flagged results, when a diagnosis was made, new diagnoses.
Fields (use these defaults when not mentioned: lab "none", trend false, visit_type "any", months_back 0, year 0, condition "", drug "", history false):
- lab: which lab (only for latest_lab). trend: true if they want values over time / history / change.
- visit_type: "emergency" (ER, ED, emergency room), "inpatient" (admitted, hospitalized, hospital stay), or "any".
- months_back: time window in months (last year = 12, last 2 years = 24). year: a calendar year like 2025.
- condition: the disease the medication is for, in plain words. drug: a specific drug name.
- history: true if they ask about past or all-time medications, false for current ones.

Examples:
"latest potassium?" is not in the lab list -> {{"route": "other", ...}}
"How has his HDL changed?" -> route latest_lab, lab "HDL cholesterol", trend true
"Hospital stays since 2023?" -> route count_visits, visit_type "inpatient"
"Any ED visits in the past 3 months?" -> route count_visits, visit_type "emergency", months_back 3
"Is she on something for her gout?" -> route medications, condition "gout"
"Did he ever get ciprofloxacin?" -> route medications, drug "ciprofloxacin", history true
"What did the nurse write about his diet?" -> route other"""


def classify_llm(question, timeout=60):
    """LLM classifier with structured output. Falls back to regex if the LLM fails."""
    import requests

    try:
        response = requests.post(OLLAMA_URL, json={
            "model": CLASSIFIER_MODEL,
            "messages": [{"role": "system", "content": INTENT_PROMPT}, {"role": "user", "content": question}],
            "format": INTENT_SCHEMA, "stream": False, "options": {"temperature": 0},
        }, timeout=timeout)
        response.raise_for_status()
        intent = json.loads(response.json()["message"]["content"])
    except Exception:  # LLM down or bad output: the regex router still works
        return classify(question)
    return intent_to_route(intent, question)


EMPTY = {"", "none", "null", "n/a", "na", "unknown"}
TIME_WORDS = re.compile(r"\b(?:year|years|month|months|week|weeks|since|recent|recently|ago|(?:19|20)\d{2})\b")


def _clean(value):
    value = (value or "").strip().lower()
    return None if value in EMPTY else value


def intent_to_route(intent, question):
    """Turn the LLM's JSON into the same (route, params) shape as the regex classifier.

    Division of labor: the LLM decides the INTENT; deterministic code checks the details.
    - Time windows are parsed from the question itself (the LLM does not know today's
      date and misreads "last year" as a calendar year).
    - Grounding: a condition or drug is kept only if the question actually mentions it,
      so details the LLM invented cannot narrow the SQL query.
    - Scope guard: questions our SQL cannot compute (cost, readmission, ...) go to RAG.
    - Trend (latest value vs. several values) is read from the question's wording.
    """
    q = question.lower()
    route = intent.get("route")
    if OUT_OF_SCOPE.search(q):  # deterministic scope guard, whatever the LLM chose
        return "rag", {}
    if route == "latest_lab" and intent.get("lab") in LABS:
        lab = intent["lab"]
        # trend is decided from the question's wording, not the LLM's guess
        return "sql:latest_lab", {"lab": lab, "codes": LABS[lab][0], "trend": bool(TREND.search(q))}
    if route == "count_visits":
        visit_class = {"emergency": "EMER", "inpatient": "IMP"}.get(intent.get("visit_type"))
        window_text = q
        if parse_window(q, _ANY_DATE)[2] == "ever" and TIME_WORDS.search(q):
            # The question has time words our parser does not know: use the LLM's numbers
            months, year = int(intent.get("months_back") or 0), int(intent.get("year") or 0)
            if year:
                window_text = f"in {year}"
            elif months and months % 12 == 0 and months > 12:
                window_text = f"last {months // 12} years"
            elif months:
                window_text = f"last {months} months"
        return "sql:count_visits", {"encounter_class": visit_class, "window_text": window_text}
    if route == "medications":
        condition = normalize_condition(q)  # grounded: the condition must be in the question
        if condition is None:
            raw = _clean(intent.get("condition"))
            condition = raw if raw and raw in q else None  # unknown wording -> SQL falls back to RAG
        drug = _clean(intent.get("drug"))
        if drug in NOT_A_DRUG or (drug and drug not in q):
            drug = None
        return "sql:medications", {"condition": condition, "drug": drug, "history": bool(intent.get("history"))}
    return "rag", {}


# ---------------------------------------------------------------- SQL answers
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
            # pair systolic + diastolic taken at the same time, newest first
            readings = {}
            for r in rows:
                readings.setdefault(r[5], {})[r[1]] = r
            pairs = [(t, v) for t, v in readings.items() if "8480-6" in v and "8462-4" in v][: 5 if trend else 1]
            values = ", ".join(f"{v['8480-6'][3]:.0f}/{v['8462-4'][3]:.0f} mmHg ({t:%Y-%m-%d})" for t, v in pairs)
            text = (f"Most recent blood pressure readings (newest first): {values}." if trend
                    else f"Latest blood pressure: {values}.")
            evidence = [r for _, v in pairs for r in (v["8480-6"], v["8462-4"])]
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

    def count_visits(self, patient_id, encounter_class, window_text):
        start, end, label = parse_window(window_text.lower(), self.as_of)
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
        if condition and normalize_condition(condition) is None:
            # Unknown condition wording: an empty SQL result would be a FALSE "None".
            return {"status": "fallback", "answer": f"Condition '{condition}' not recognized", "evidence": []}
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


def ask(patient_id, question, sql=None, retriever=None, classifier="llm"):
    route, params = classify_llm(question) if classifier == "llm" else classify(question)
    sql = sql or SqlAnswerer()
    if route != "rag":
        if route == "sql:latest_lab":
            result = sql.latest_lab(patient_id, **params)
        elif route == "sql:count_visits":
            result = sql.count_visits(patient_id, **params)
        else:
            result = sql.medications(patient_id, **params)
        if result["status"] != "fallback":
            return {"route": route, **result}
        route = "rag (fallback)"

    from answer import answer  # heavy models load only when needed
    from retrieval import PatientRetriever

    result = answer(retriever or PatientRetriever(corpus="all"), patient_id, question, as_of=sql.as_of)
    return {"route": route if route.startswith("rag") else "rag", **result}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--regex"]
    if len(args) < 2:
        sys.exit('Usage: python router.py <patient_id> "your question" [--regex]')
    out = ask(args[0], args[1], classifier="regex" if "--regex" in sys.argv else "llm")
    print(f"\nQuestion: {args[1]}\nRoute:    {out['route']}\nStatus:   {out['status']}\nAnswer:   {out['answer']}")
    for e in out.get("evidence", []):
        print(f"  [{e['table']}] {e['date']}  {e['detail']}  ({e['row_id']})")
    for c in out.get("citations", []):
        print(f"  [{c['source']}] {c['date']}  {c['section']}  ({c['chunk_id']})")
