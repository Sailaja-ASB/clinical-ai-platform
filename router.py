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
import difflib
import json
import re
import sys
from datetime import datetime, timedelta, timezone

import duckdb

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
    "glucose": (["2345-7", "2339-0"], r"glucose|\bsugars?\b"),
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
    r"|\bwhy\b|\breasons?\b|\bfirst\b|\bstart(?:ed|ing)?\b|\binitiat"
)

# Visit types our encounter data cannot filter by (we only know emergency / inpatient / all)
UNSUPPORTED_VISIT = re.compile(
    r"\bpcp\b|primary care|urgent care|out-?patient|\bclinic\b|specialist|specialty|\b[a-z]+olog(?:y|ist)\b"
    r"|tele-?health|virtual|video|dental|dentist|\beye\b|well(?:ness)?[- ]?(?:visit|check)|check-?ups?"
    r"|physical therapy|home health|follow-?ups?|annual"
)

# Count questions must count VISITS. Whitelist of visit nouns, and of words allowed right before them.
VISIT_NOUN = re.compile(r"([a-z']+)\s+(visits?|encounters?|appointments?|admissions?|stays?|trips?|hospitali[sz]ations?)\b")
VISIT_QUALIFIERS_OK = {
    "er", "ed", "emergency", "room", "department", "inpatient", "hospital", "total", "all", "any", "many", "of",
    "her", "his", "their", "the", "patient's", "pt's", "these", "those", "had", "have", "has", "prior", "previous",
    "recent", "past", "separate", "different", "such",
    "she", "he", "they", "patient", "pt", "did", "to", "a", "an", "for", "its",  # "did she visit the ER"
}
# Things people count that are NOT encounters in our data
NOT_A_VISIT = re.compile(
    r"\b(?:sessions?|classes|calls?|procedures?|tests?|labs?|surger(?:y|ies)|therap(?:y|ies)|infusions?"
    r"|injections?|shots?|doses?|refills?|messages?|consults?|referrals?)\b"
)
# "more admissions this year THAN last year": our SQL answers one window, not a comparison
COMPARISON = re.compile(r"\bthan\b|\bcompar(?:e|ed|ing|ison)\b|\bvs\.?(?=\s)|\bversus\b|\bdifference\b")

# Drug CLASSES: we have no class -> drug mapping, so a name search would wrongly return "None"
DRUG_CLASS = re.compile(
    r"antibiotic|antiviral|antifungal|\bstatins?\b|blood thinner|anticoagulant|painkiller|pain med"
    r"|steroid|antidepressant|antihypertensive|\bvaccines?\b|\bshots?\b|\bsupplements?\b|\bvitamins?\b"
    r"|beta[- ]?blockers?|ace inhibitors?|\barbs?\b|diuretics?|insulins\b|opioids? (?:pain|med)|sedatives?"
    r"|calcium channel blockers?|\bccbs?\b|\bnsaids?\b|anti-?platelets?|proton pump inhibitors?|\bppis?\b|\bssris?\b"
    r"|antipsychotics?|anticonvulsants?|antihistamines?|bisphosphonates?"
)

# Windows RELATIVE to an event ("within 72 hours of discharge", "since the last hospitalization",
# "after the admission"): SQL counts calendar windows only, so these would be silently ignored.
RELATIVE_TIME = re.compile(
    r"\bwithin\b|\bduring\b|\b(?:hours?|hrs?|minutes?|mins?)\b"
    r"|\b(?:after|before|following|prior to|since)\s+(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+)?(?:last\s+|most recent\s+|first\s+)?"
    r"(?:discharge|admission|hospitali[sz]ation|hospital stay|surgery|procedure|visit|diagnosis|starting|start)"
    r"|\bcalendar year\b|\bquarter\b|\bfiscal\b"
)

AGGREGATE = re.compile(r"\baverage\b|\bavg\b|\bmean\b|\bmedian\b|\bhighest\b|\blowest\b|\bmax(?:imum)?\b"
                       r"|\bmin(?:imum)?\b|\bpeak\b|\bworst\b|\bbest\b")

# Any time expression; if parse_window() cannot read it, SQL cannot honor it
TIME_WORDS = re.compile(
    r"\b(?:days?|weeks?|wks?|months?|mos?|years?|yrs?|hours?|hrs?|since|recent|recently|ago|today|yesterday|ytd"
    r"|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sept?(?:ember)?"
    r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|(?:19|20)\d{2})\b"
)
_ANY_DATE = datetime(2000, 6, 15, tzinfo=timezone.utc)  # only the window *label* is needed for checks


def unsupported_reason(route, question):
    """Coverage check: SQL may answer only if EVERY part of the question is supported.
    Returns why not (a short string), or None when the SQL route fully covers the question."""
    q = question.lower()
    if m := OUT_OF_SCOPE.search(q):
        return f"needs something SQL cannot compute ('{m.group(0)}')"
    if m := COMPARISON.search(q):
        return f"comparisons are not supported ('{m.group(0)}')"
    if m := RELATIVE_TIME.search(q):
        return f"this kind of time window is not supported ('{m.group(0).strip()}')"
    if route == "sql:latest_lab":
        # SQL returns the latest value(s), never a summary over a period (held-out v5: "average heart rate")
        if m := AGGREGATE.search(q):
            return f"summaries of lab values are not supported ('{m.group(0)}')"
        # "urine albumin-to-creatinine ratio" names creatinine but is a different test (held-out v4)
        if m := re.search(r"\bratios?\b|\b[a-z]+-to-[a-z]+\b|\burin(?:e|ary)\b", q):
            return f"lab not supported ('{m.group(0)}' is a different test)"
        return None
    if route == "sql:count_visits":
        if m := UNSUPPORTED_VISIT.search(q):
            return f"visit type '{m.group(0)}' is not in the encounter data"
        if m := NOT_A_VISIT.search(q):
            return f"'{m.group(0)}' are not visits in the encounter data"
        for qualifier, noun in VISIT_NOUN.findall(q):
            # whitelist: the word right before "visits" must be one we can filter by (or a filler word)
            if qualifier not in VISIT_QUALIFIERS_OK:
                return f"visit type '{qualifier} {noun}' is not in the encounter data"
        if TIME_WORDS.search(q) and parse_window(q, _ANY_DATE)[2] == "ever":
            return "time window not understood"
    if route == "sql:medications":
        if m := DRUG_CLASS.search(q):
            return f"drug class '{m.group(0)}' has no drug mapping"
        if re.search(r"\b(?:last|past|in the last) (?:\d+|year|month|week)|\bsince\b|\bthis (?:year|month|week)\b"
                     r"|\bin (?:19|20)\d{2}\b|\b\d+ (?:days?|weeks?|months?|years?)\b", q):
            return "medication time windows are not supported"
    return None

# Wants several values over time, not just the latest one
TREND = re.compile(
    r"\btrend|\bchang(?:e|ed|es|ing)\b|\bover time\b|\bhistory\b|\bgoing (?:up|down)\b|\bimprov|\bworse"
    r"|\blast (?:\d+|two|three|four|five|few|several) (?:readings|results|values|measurements)\b|\breadings\b"
)

# Wording that asks about CURRENT medications; otherwise a named-drug question means all-time history
CURRENT_MEDS = re.compile(
    r"\bcurrent(?:ly)?\b|\bactive\b|\bstill\b|\bnow\b|\bright now\b|\bthese days\b|\bat present\b"
    r"|\b(?:is|are) (?:she|he|they|pt|the patient|patient) (?:on|taking|using)\b"
    r"|\b(?:does|do) (?:she|he|they|pt|the patient|patient) (?:use|take|have)\b"
)
HISTORY_MEDS = re.compile(r"\bever\b|\bhistory\b|\bpast\b|\bprevious|\bover the years\b|\bwhen was\b|\blast prescribed\b")


def wants_history(q, drug, llm_history=None):
    """Deterministic current-vs-history decision for medication questions."""
    if CURRENT_MEDS.search(q):
        return False
    if HISTORY_MEDS.search(q):
        return True
    if drug:  # "Has she been on metformin?" with no tense cue -> look at all time
        return True
    return bool(llm_history) if llm_history is not None else False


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


MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
UNIT = {"day": "day", "days": "day", "d": "day", "week": "week", "weeks": "week", "wk": "week", "wks": "week",
        "month": "month", "months": "month", "mo": "month", "mos": "month",
        "year": "year", "years": "year", "yr": "year", "yrs": "year"}


def parse_window(q, as_of):
    """Deterministic time windows -> (start, end, label). Unknown phrasing -> (None, None, "ever").

    Supported: "in 2025", "since 2023", "since Jan", "this year", "last/past year",
    "last/past N days|weeks|months|years" (abbreviations like "2 yrs", "6 mos" too).
    """
    if m := re.search(r"\bin ((?:19|20)\d{2})\b", q):
        year = int(m.group(1))
        return f"{year}-01-01", f"{year + 1}-01-01", f"in {year}"
    if m := re.search(r"\bsince ((?:19|20)\d{2})\b", q):
        return f"{m.group(1)}-01-01", as_of, f"since {m.group(1)}"
    if m := re.search(r"\bsince (jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\b", q):
        month = MONTHS[m.group(1)]
        year = as_of.year if month <= as_of.month else as_of.year - 1
        return as_of.replace(year=year, month=month, day=1, hour=0, minute=0, second=0, microsecond=0), as_of, \
            f"since {m.group(1).title()} {year}"
    if re.search(r"\bthis year\b|\byear to date\b|\bytd\b", q):
        start = as_of.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
        return start, as_of, f"in {as_of.year} so far"
    if m := re.search(r"\b(?:last|past) (\d+) ?(days?|d|weeks?|wks?|wk|months?|mos?|years?|yrs?|yr)\b", q):
        n, unit = int(m.group(1)), UNIT[m.group(2)]
        days = {"day": n, "week": 7 * n, "month": round(n * 365 / 12), "year": 365 * n}[unit]
        return as_of - timedelta(days=days), as_of, f"in the last {n} {unit}s"
    if re.search(r"\b(?:last|past) (?:year|12 months)\b", q):
        return as_of - timedelta(days=365), as_of, "in the last 12 months"
    return None, None, "ever"


def classify(question):
    """Regex classifier: question -> (route, params). Instant and easy to unit-test."""
    route, params = _classify_rules(question)
    if route != "rag" and (reason := unsupported_reason(route, question)):
        return "rag", {"reason": reason}
    return route, params


def _classify_rules(question):
    q = question.lower()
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
            "history": wants_history(q, drug_name),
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
        "condition": {"type": "string"},
        "drug": {"type": "string"},
        "history": {"type": "boolean"},
    },
    "required": ["route", "lab", "trend", "visit_type", "condition", "drug", "history"],
}

INTENT_PROMPT = f"""You classify questions a clinician asks about ONE patient's record. Reply in JSON.

route:
- "latest_lab": asks for a lab value or vital sign (current, latest, or how it changed). Labs: {", ".join(LABS)}.
- "count_visits": asks HOW MANY / HOW OFTEN visits, ER/ED trips, admissions or hospital stays happened.
- "medications": asks what the patient takes / is prescribed / is on / was given, for a condition or a named drug.
- "other": anything else (symptoms, history, notes, summaries, social history, allergies, procedures, reasons, advice).
  Also "other" when the question needs something these routes cannot compute: costs or payments, readmissions,
  discontinued or stopped medications, abnormal or flagged results, when a diagnosis was made, new diagnoses,
  WHY something happened, labs not in the list, visit types other than ER or hospital stays (PCP, specialists,
  urgent care, outpatient), or drug classes (antibiotics, statins).
Fields (use these defaults when not mentioned: lab "none", trend false, visit_type "any", condition "", drug "", history false):
- lab: which lab (only for latest_lab). trend: true if they want values over time / history / change.
- visit_type: "emergency" (ER, ED, emergency room), "inpatient" (admitted, hospitalized, hospital stay), or "any".
- condition: the disease the medication is for, in plain words. drug: a specific drug name.
- history: true if they ask about past or all-time medications, false for current ones.

Examples:
"latest potassium?" is not in the lab list -> {{"route": "other", ...}}
"How has his HDL changed?" -> route latest_lab, lab "HDL cholesterol", trend true
"Hospital stays since 2023?" -> route count_visits, visit_type "inpatient"
"Any ED visits in the past 3 months?" -> route count_visits, visit_type "emergency"
"How many dermatology visits?" -> route other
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


def _clean(value):
    value = (value or "").strip().lower()
    return None if value in EMPTY else value


def intent_to_route(intent, question):
    """Turn the LLM's JSON into the same (route, params) shape as the regex classifier.

    Division of labor: the LLM decides the INTENT; deterministic code checks the details.
    - Lab grounding: the chosen lab must be named in the question ("TSH" must not become cholesterol).
    - Time windows are parsed from the question by code only; the LLM never supplies dates.
    - Condition/drug grounding: kept only if the question mentions them (no invented details).
    - Trend (latest value vs. several values) is read from the question's wording.
    - Coverage check (unsupported_reason): if any part of the question is beyond what the
      SQL route can honor, the question goes to RAG instead of getting a wrong exact answer.
    """
    q = question.lower()
    route, params = "rag", {}
    if intent.get("route") == "latest_lab" and intent.get("lab") in LABS:
        lab = intent["lab"]
        if re.search(LABS[lab][1], q):
            route, params = "sql:latest_lab", {"lab": lab, "codes": LABS[lab][0], "trend": bool(TREND.search(q))}
        else:
            return "rag", {"reason": f"lab not supported (LLM guessed '{lab}')"}
    elif intent.get("route") == "count_visits":
        visit_class = {"emergency": "EMER", "inpatient": "IMP"}.get(intent.get("visit_type"))
        route, params = "sql:count_visits", {"encounter_class": visit_class, "window_text": q}
    elif intent.get("route") == "medications":
        condition = normalize_condition(q)  # grounded: the condition must be in the question
        if condition is None:
            raw = _clean(intent.get("condition"))
            condition = raw if raw and raw not in NOT_A_DRUG and raw in q else None
        drug = _clean(intent.get("drug"))
        if drug in NOT_A_DRUG or (drug and drug not in q):
            drug = None
        route, params = "sql:medications", {"condition": condition, "drug": drug,
                                            "history": wants_history(q, drug, intent.get("history"))}
    if route != "rag" and (reason := unsupported_reason(route, q)):
        return "rag", {"reason": reason}
    return route, params


# Common brand names -> generic names (the records use generic names). Without this, "Is she on Lipitor?"
# would find nothing although atorvastatin is prescribed.
BRANDS = {
    "lipitor": "atorvastatin", "zocor": "simvastatin", "crestor": "rosuvastatin", "pravachol": "pravastatin",
    "norvasc": "amlodipine", "lasix": "furosemide", "zestril": "lisinopril", "prinivil": "lisinopril",
    "glucophage": "metformin", "coumadin": "warfarin", "eliquis": "apixaban", "xarelto": "rivaroxaban",
    "plavix": "clopidogrel", "synthroid": "levothyroxine", "toprol": "metoprolol", "lopressor": "metoprolol",
    "prilosec": "omeprazole", "nexium": "esomeprazole", "zoloft": "sertraline", "prozac": "fluoxetine",
    "lexapro": "escitalopram", "advil": "ibuprofen", "motrin": "ibuprofen", "tylenol": "acetaminophen",
    "neurontin": "gabapentin", "singulair": "montelukast", "ventolin": "albuterol", "proair": "albuterol",
    "lantus": "insulin glargine", "humalog": "insulin lispro", "jardiance": "empagliflozin",
    "ozempic": "semaglutide", "cozaar": "losartan", "hydrodiuril": "hydrochlorothiazide",
}

# Real generic names (public knowledge). A real drug name is never treated as a typo of another drug,
# even when it looks similar: atorvastatin vs rosuvastatin scores 0.75 (multi-patient v7 miss).
KNOWN_GENERICS = set(BRANDS.values()) | {
    "atenolol", "carvedilol", "bisoprolol", "propranolol", "nebivolol", "labetalol", "hydralazine",
    "spironolactone", "eplerenone", "valsartan", "olmesartan", "candesartan", "irbesartan", "telmisartan",
    "ramipril", "enalapril", "benazepril", "quinapril", "fosinopril", "captopril", "diltiazem", "verapamil",
    "nifedipine", "digoxin", "amiodarone", "nitroglycerin", "isosorbide", "chlorthalidone", "bumetanide",
    "torsemide", "lovastatin", "fluvastatin", "pitavastatin", "ezetimibe", "fenofibrate", "gemfibrozil",
    "aspirin", "heparin", "enoxaparin", "dabigatran", "edoxaban", "ticagrelor", "prasugrel",
    "insulin", "glipizide", "glyburide", "glimepiride", "pioglitazone", "sitagliptin", "linagliptin",
    "liraglutide", "dulaglutide", "tirzepatide", "dapagliflozin", "canagliflozin",
    "prednisone", "prednisolone", "methylprednisolone", "dexamethasone", "hydrocortisone",
    "amoxicillin", "azithromycin", "doxycycline", "cephalexin", "ciprofloxacin", "levofloxacin",
    "nitrofurantoin", "clindamycin", "penicillin", "vancomycin", "ceftriaxone",
    "allopurinol", "colchicine", "naproxen", "meloxicam", "tramadol", "oxycodone", "hydrocodone",
    "morphine", "fentanyl", "alprazolam", "lorazepam", "clonazepam", "diazepam", "trazodone",
    "bupropion", "venlafaxine", "duloxetine", "citalopram", "paroxetine", "mirtazapine", "quetiapine",
    "aripiprazole", "risperidone", "olanzapine", "lamotrigine", "levetiracetam", "topiramate",
    "pregabalin", "pantoprazole", "lansoprazole", "famotidine", "ondansetron", "tamsulosin",
    "finasteride", "fluticasone", "budesonide", "tiotropium", "cetirizine", "loratadine",
    "estradiol", "medroxyprogesterone", "norethindrone", "levonorgestrel", "methotrexate",
}


# ---------------------------------------------------------------- SQL answers
class SqlAnswerer:
    def __init__(self, db_path=DB_PATH):
        self.con = duckdb.connect(db_path, read_only=True)
        # Fixed "as of" date = last recorded encounter, so time windows are reproducible
        self.as_of = self.con.execute("SELECT MAX(start_time) FROM encounters").fetchone()[0]

    def has_patient(self, patient_id):
        return self.con.execute("SELECT 1 FROM encounters WHERE patient_id = ? LIMIT 1", [patient_id]).fetchone() is not None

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
        caveat = ""
        if drug in BRANDS:
            caveat = f" ('{drug}' was searched as its generic name, {BRANDS[drug]})"
            drug = BRANDS[drug]
        if drug and not self.con.execute(
                "SELECT 1 FROM medications WHERE display ILIKE ? LIMIT 1", [f"%{drug}%"]).fetchone():
            # Not in ANY patient's records. A typo of a real drug must not become a false "None":
            words = {w for (d,) in self.con.execute("SELECT DISTINCT LOWER(display) FROM medications").fetchall()
                     for w in re.findall(r"[a-z]{4,}", d)}
            close = difflib.get_close_matches(drug, words, n=1, cutoff=0.75)
            if drug not in KNOWN_GENERICS and (close or not re.fullmatch(r"[a-z][a-z \-]{3,}", drug)):
                hint = f" (did you mean '{close[0]}'?)" if close else ""
                return {"status": "fallback", "answer": f"Drug '{drug}' not in the medication vocabulary{hint}",
                        "evidence": []}
            # A plausible drug name that nobody in the data takes (held-out v6: atorvastatin): a real "None",
            # with the matching rule stated.
            caveat += "; names are matched as written, so check spelling and brand names"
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
        if not rows and drug and not history:
            past = self.con.execute(
                """SELECT med_request_id, display, status, authored_on FROM medications
                   WHERE patient_id = ? AND display ILIKE ? ORDER BY authored_on DESC LIMIT 1""",
                [patient_id, f"%{drug}%"]).fetchone()
            if past:  # not active now, but it IS in the history: say so instead of a bare "None"
                return {
                    "status": "answered",
                    "answer": f"No active prescription matching '{drug}'. It was last prescribed on "
                              f"{past[3]:%Y-%m-%d} ({past[1]}, status: {past[2]}){caveat}.",
                    "evidence": [{"table": "medications", "row_id": past[0], "date": f"{past[3]:%Y-%m-%d}", "detail": past[1]}],
                }
        if not rows:
            total = self.con.execute("SELECT COUNT(*) FROM medications WHERE patient_id = ?", [patient_id]).fetchone()[0]
            # Documented negative: the prescription record exists and contains none of these
            return {
                "status": "answered",
                "answer": f"None. The prescription record has no {'' if history else 'active '}medications{target}"
                          f"{' at any time' if history else ''} (checked all {total} prescriptions on file){caveat}.",
                "evidence": [],
            }
        latest = {}
        for r in rows:  # newest first, so keep the first row per drug
            latest.setdefault(r[1], r)
        names = "; ".join(f"{name} (last {r[3]:%Y-%m-%d}{', ' + r[2] if history else ''})" for name, r in latest.items())
        return {
            "status": "answered", "answer": f"{len(latest)} {scope} medication(s){target}: {names}{caveat}.",
            "evidence": [{"table": "medications", "row_id": r[0], "date": f"{r[3]:%Y-%m-%d}", "detail": r[1]} for r in latest.values()],
        }


def describe(route, params, as_of):
    """Plain-English statement of exactly what the system looked up, shown with every answer,
    so a clinician can spot a misunderstood question ("counted ALL visits, not PT sessions")."""
    if route == "sql:latest_lab":
        what = "the 5 most recent" if params["trend"] else "the most recent"
        return f"Looked up {what} {params['lab']} result(s) (LOINC {', '.join(params['codes'])}) in structured labs."
    if route == "sql:count_visits":
        kind = {"EMER": "emergency", "IMP": "inpatient", None: "all"}[params["encounter_class"]]
        start, end, label = parse_window(params["window_text"].lower(), as_of)
        span = ""
        if start is not None:
            fmt = lambda d: d if isinstance(d, str) else f"{d:%Y-%m-%d}"
            span = f" ({fmt(start)} to {fmt(end)})"
        return f"Counted {kind} encounters {label}{span} in the encounter table."
    if route == "sql:medications":
        text = f"Listed {'all-time' if params['history'] else 'currently active'} prescriptions"
        if params.get("condition"):
            text += f" whose reason matches '{params['condition']}'"
        if params.get("drug"):
            text += f" named like '{params['drug']}'"
        return text + " in the medication table."
    reason = params.get("reason") if isinstance(params, dict) else None
    return "Searched this patient's notes and records by meaning (time-aware RAG)" + (f", because {reason}." if reason else ".")


# Router reasons that mean "this kind of data is outside what the assistant can look up"
# (not "SQL cannot compute it", e.g. a comparison, which the notes might still answer).
SCOPE_REASON = re.compile(r"lab not supported|not in the encounter data|are not visits|no drug mapping"
                          r"|not in the medication vocabulary|not recognized|time window")


def ask(patient_id, question, sql=None, retriever=None, classifier="llm"):
    sql = sql or SqlAnswerer()
    if not sql.has_patient(patient_id):
        # An unknown or shortened ID matches no rows, so every SQL answer would be a false "None" / "0 visits"
        return {"route": "none", "interpretation": "patient check", "status": "patient_not_found",
                "answer": f"Patient '{patient_id}' was not found in the database; nothing was looked up.",
                "evidence": [], "citations": [], "dropped_citations": []}
    route, params = classify_llm(question) if classifier == "llm" else classify(question)
    if route.startswith("sql:"):
        if route == "sql:latest_lab":
            result = sql.latest_lab(patient_id, **params)
        elif route == "sql:count_visits":
            result = sql.count_visits(patient_id, **params)
        else:
            result = sql.medications(patient_id, **params)
        if result["status"] != "fallback":
            return {"route": route, "interpretation": describe(route, params, sql.as_of), **result}
        params = {"reason": result["answer"][0].lower() + result["answer"][1:]}  # e.g. drug not in vocabulary
        route = "rag"

    from answer import COUNT_Q, OVER_TIME, answer  # heavy models load only when needed
    from retrieval import PatientRetriever

    q = question.lower()
    if (m := OVER_TIME.search(q)) or (m := RELATIVE_TIME.search(q)):
        # Multi-patient run (5 patients x 60 held-out questions): all 5 wrong answers were RAG comparisons over
        # time or "during <event>" answers built from the wrong periods (e.g. "vs last year" from 2019 and 2023)
        label = f"rag ({params['reason']})" if params.get("reason") else "rag"
        return {"route": label, "interpretation": describe("rag", params, sql.as_of), "status": "out_of_scope",
                "answer": f"Comparisons over time and questions about a period around an event ('{m.group(0).strip()}') "
                          f"are not answered from notes: the right time periods cannot be checked.",
                "citations": [], "dropped_citations": []}
    if COUNT_Q.search(question.lower()):
        # RAG can only count what it retrieves (at most 10 chunks): held-out v5 answered 5 when the record had 15
        label = f"rag ({params['reason']})" if params.get("reason") else "rag"
        why = params.get("reason") or "this count is not one the structured data supports"
        return {"route": label, "interpretation": describe("rag", params, sql.as_of), "status": "out_of_scope",
                "answer": f"Counts are only given from structured visit data (all, emergency or inpatient visits); "
                          f"{why}.", "citations": [], "dropped_citations": []}

    result = answer(retriever or PatientRetriever(corpus="all"), patient_id, question, as_of=sql.as_of)
    reason = params.get("reason")
    if reason and result["status"] == "not_documented" and SCOPE_REASON.search(reason):
        # we KNOW the data type is outside what this assistant can look up: say that, not just "not found"
        result = {**result, "status": "out_of_scope",
                  "answer": f"This needs something this assistant cannot look up: "
                            f"{re.sub(r' [(]LLM guessed [^)]*[)]', '', reason)}. {result['answer']}"}
    label = f"rag ({reason})" if reason else "rag"
    return {"route": label, "interpretation": describe("rag", params, sql.as_of), **result}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--regex"]
    if len(args) < 2:
        sys.exit('Usage: python router.py <patient_id> "your question" [--regex]')
    out = ask(args[0], args[1], classifier="regex" if "--regex" in sys.argv else "llm")
    print(f"\nQuestion:      {args[1]}\nUnderstood as: {out['interpretation']}\nRoute:         {out['route']}"
          f"\nStatus:        {out['status']}\nAnswer:        {out['answer']}")
    for e in out.get("evidence", []):
        print(f"  [{e['table']}] {e['date']}  {e['detail']}  ({e['row_id']})")
    for c in out.get("citations", []):
        print(f"  [{c['source']}] {c['date']}  {c['section']}  ({c['chunk_id']})")
