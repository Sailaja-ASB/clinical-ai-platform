"""Answer a question about one patient, grounded in retrieved note chunks.

Pipeline: retrieve (hybrid + rerank) -> local LLM via Ollama -> validate citations.

Safety rules enforced in code, not just in the prompt:
- The LLM only sees this patient's de-identified chunks.
- Every citation must point to a source we actually gave it; invented ones are dropped.
- An "answered" response with no valid citation is downgraded to "unsupported" and withheld.
- Claim check: every number in an answer must appear in a cited source; for measurement questions
  the measurement's name must appear next to that number (held-out v4: "respiratory rate 178.58"
  came from a real source that did not contain a respiratory rate).
- Premise check: "why was X increased / started / stopped ..." needs a cited source showing that change.
- An "answered" response whose text says there is no information is treated as an abstention.
- Counting needs a time window the parser understood; otherwise no count is given.
- A comparison or change over time needs cited sources from at least two different dates
  (held-out v5: "kidney function declined" was "answered" from a single 2017 note).

Usage:
    python answer.py <patient_id> "your question"
"""
import json
import re
import sys

import requests

from retrieval import PatientRetriever

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b"
TOP_K = 5

SYSTEM_PROMPT = """You answer questions about ONE patient's medical record for a clinical reviewer.
Rules:
- Use ONLY the numbered sources provided. Never use outside knowledge about the patient.
- Cite every fact with its source number, e.g. [S2].
- If the sources do not contain the answer, set status to "not_documented" and say so plainly.
- Do not give medical advice or diagnoses beyond what the sources state.
Respond in JSON with keys: "status" ("answered" or "not_documented"), "answer" (short text), "citations" (list of source numbers like ["S1","S3"])."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "not_documented"]},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "answer", "citations"],
}


TIME_RULES = """Time rules:
- Today's date is {as_of}. Sources are sorted newest first.
- "Most recent" / "latest" means the value from the source with the latest date.
- Only use sources inside the time window the question asks about.
- When counting visits, count each distinct date once (a visit record and a note can describe the same visit)."""

RECENT = re.compile(r"\b(?:latest|most recent|newest|current(?:ly)?)\b")


def build_prompt(question, chunks, as_of=None):
    sources = "\n\n".join(
        f"[S{i}] ({c['note_date']:%Y-%m-%d}, {c['section']})\n{c['text']}" for i, c in enumerate(chunks, 1)
    )
    rules = TIME_RULES.format(as_of=f"{as_of:%Y-%m-%d}") + "\n\n" if as_of is not None else ""
    return f"{rules}Sources:\n{sources}\n\nQuestion: {question}"


def call_llm(prompt):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "format": ANSWER_SCHEMA,  # Ollama structured output: forces valid JSON
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=180,
    )
    response.raise_for_status()
    return json.loads(response.json()["message"]["content"])


# Fixed wording when nothing is found: the data may exist outside what this assistant can search
# (e.g. lab types it does not index), so it must never claim the record itself is silent.
NOT_FOUND = "Not found in the notes and records this assistant can search."
WITHHELD = "An answer was generated but it is not backed by the cited sources, so it is withheld."
NO_WINDOW = "The time window in this question was not understood, so no count is given."

NO_INFO = re.compile(r"\bno (?:information|record|data|mention|evidence)\b|\bnot (?:mentioned|documented|found|provided"
                     r"|available|recorded|stated)\b|\bdo(?:es)? not (?:contain|mention|show|include)\b|not_documented",
                     re.IGNORECASE)  # multi-patient run: "Not documented" slipped through as "answered"
COUNT_Q = re.compile(r"\bhow many\b|\bnumber of\b|\bhow often\b|\bhow frequently\b|\bcount (?:of|the)\b")
# "why was the insulin dose increased?" assumes an increase happened
CHANGE_PREMISE = re.compile(r"\bwhy\b.*?\b(increas|decreas|rais|lower|reduc|start|stopp?|discontinu|refer|chang|switch"
                            r"|add|adjust|doubl|halv)\w*")
MEASURE_Q = re.compile(r"\b(?:level|value|rate|result|reading|measurement|ratio|pressure|weight|bmi|a1c|hba1c|cholesterol"
                       r"|glucose|creatinine|potassium|sodium|platelets?|hemoglobin|egfr|triglycerides?|temperature|pulse)\b")
MED_Q = re.compile(r"\bmed(?:ication)?s?\b|\bprescri|\btaking\b|\bdrugs?\b|\bdose\b|\btablets?\b")
GENERIC = {"level", "levels", "value", "values", "rate", "result", "results", "reading", "readings", "measurement",
           "latest", "recent", "recorded", "last", "most", "what", "when", "which", "show", "patient", "patients",
           "trend", "trending", "past", "over", "months", "years", "weeks", "days", "change", "current", "currently",
           "serum", "blood", "total", "average", "this", "that", "with", "from", "have", "does"}
OVER_TIME = re.compile(r"\bthan\b|\bcompar|\bvs\.?(?=\s)|\bversus\b|\bdifference\b|\bdeclin|\bimprov|\bworsen"
                       r"|\bchang(?:e|ed|es|ing)\b|\btrend|\bgo(?:ne|ing)? (?:up|down)\b")
DATE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")


def _key_term(question):
    """Most specific word of a measurement question ('respiratory' in 'last recorded respiratory rate')."""
    words = [w for w in re.findall(r"[a-z][a-z0-9]+", question.lower()) if len(w) >= 4 and w not in GENERIC]
    return max(words, key=len)[:7] if words else None


def _numbers(text):
    return [float(n) for n in NUMBER.findall(DATE.sub(" ", re.sub(r"\[?S\d+\]?", " ", text)))]


def _claim_supported(question, text, cited):
    """Every number in the answer appears in a cited source; for measurement questions the measurement's
    name is within 80 characters of that number in the same source. Dates must be a cited source's date
    or appear in its text."""
    for d in DATE.findall(text):
        if not any(d == f"{c['note_date']:%Y-%m-%d}" or d in c["text"] for c in cited):
            return False
    if COUNT_Q.search(question.lower()):
        return True  # counts are not written in any single source; guarded by the time-window rule
    q = question.lower()
    term = _key_term(q) if MEASURE_Q.search(q) and not MED_Q.search(q) else None
    for value in _numbers(text):
        found = False
        for c in cited:
            src = c["text"].lower()
            for m in NUMBER.finditer(src):
                if abs(float(m.group(0)) - value) < 1e-9:
                    if term is None or term in src[max(0, m.start() - 80): m.end() + 80]:
                        found = True
                        break
            if found:
                break
        if not found:
            return False
    return True


def validate(raw, chunks, question=None):
    """Keep only citations that refer to sources we provided; enforce the status rules.
    With the question, also run the claim and premise checks."""
    valid_ids = {f"S{i}": c for i, c in enumerate(chunks, 1)}
    cited = [s.strip("[] ") for s in raw.get("citations", [])]
    good = [s for s in dict.fromkeys(cited) if s in valid_ids]
    status = raw.get("status", "not_documented")
    text = raw.get("answer", "").strip()
    if status == "answered" and not good:
        status = "unsupported"  # an answer with no evidence must not be shown as fact
    if status == "answered" and NO_INFO.search(text):
        status = "not_documented"  # "answered" but the text says there is nothing: an abstention
    if status == "answered" and question:
        sources = [valid_ids[s] for s in good]
        premise = CHANGE_PREMISE.search(question.lower())
        if premise and not any(premise.group(1) in c["text"].lower() for c in sources):
            status = "premise_not_found"
            text = (f"The records this assistant can search do not show the change the question assumes "
                    f"('{premise.group(0).split()[-1]}'), so no reason can be given.")
        elif not _claim_supported(question, text, sources):
            status = "unsupported"
        elif OVER_TIME.search(question.lower()) and len({f"{c['note_date']:%Y-%m-%d}" for c in sources}) < 2:
            status = "unsupported"  # a comparison cannot come from sources on a single date
    if status == "unsupported":
        text = WITHHELD
    if status == "not_documented":
        text = NOT_FOUND
    shown = good if status == "answered" else []  # abstentions and withheld answers carry no citations
    return {
        "status": status,
        "answer": text,
        "citations": [
            {"source": s, "chunk_id": valid_ids[s]["chunk_id"],
             "date": f"{valid_ids[s]['note_date']:%Y-%m-%d}", "section": valid_ids[s]["section"]}
            for s in shown
        ],
        "dropped_citations": [s for s in cited if s not in valid_ids],
    }


def answer(retriever, patient_id, question, as_of=None):
    """as_of=None: plain RAG. as_of=<datetime>: time-aware RAG (date-window filter,
    newest-first ordering for 'latest' questions, and time rules in the prompt)."""
    if as_of is None:
        chunks = retriever.search(patient_id, question, k=TOP_K, mode="hybrid_rerank")
        return validate(call_llm(build_prompt(question, chunks)), chunks, question)

    from router import RELATIVE_TIME, TIME_WORDS, parse_window  # same time rules the SQL route uses

    q = question.lower()
    start, end, label = parse_window(q, as_of)
    if COUNT_Q.search(q) and (RELATIVE_TIME.search(q) or (TIME_WORDS.search(q) and label == "ever")):
        return {"status": "out_of_scope", "answer": NO_WINDOW, "citations": [], "dropped_citations": []}
    recent = bool(RECENT.search(q))
    chunks = retriever.search(
        patient_id, question, mode="hybrid_rerank",
        k=10 if start is not None else TOP_K,  # counting needs to see more records
        date_from=start, date_to=end, recent_first=recent,
    )
    chunks.sort(key=lambda c: c["note_date"], reverse=True)  # newest first in the prompt
    if not chunks:
        return {"status": "not_documented", "answer": f"{NOT_FOUND} (No searchable records in the requested time window.)",
                "citations": [], "dropped_citations": []}
    return validate(call_llm(build_prompt(question, chunks, as_of)), chunks, question)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit('Usage: python answer.py <patient_id> "your question"')
    patient_id, question = sys.argv[1], sys.argv[2]
    result = answer(PatientRetriever(), patient_id, question)

    print(f"\nQuestion: {question}")
    print(f"Status:   {result['status']}")
    print(f"Answer:   {result['answer']}")
    for c in result["citations"]:
        print(f"  [{c['source']}] {c['date']}  {c['section']}  ({c['chunk_id']})")
    if result["dropped_citations"]:
        print(f"  Dropped invalid citations: {result['dropped_citations']}")
