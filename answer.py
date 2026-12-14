"""Answer a question about one patient, grounded in retrieved note chunks.

Pipeline: retrieve (hybrid + rerank) -> local LLM via Ollama -> validate citations.

Safety rules enforced in code, not just in the prompt:
- The LLM only sees this patient's de-identified chunks.
- Every citation must point to a source we actually gave it; invented ones are dropped.
- An "answered" response with no valid citation is downgraded to "unsupported".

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


def validate(raw, chunks):
    """Keep only citations that refer to sources we provided; enforce the status rules."""
    valid_ids = {f"S{i}": c for i, c in enumerate(chunks, 1)}
    cited = [s.strip("[] ") for s in raw.get("citations", [])]
    good = [s for s in dict.fromkeys(cited) if s in valid_ids]
    status = raw.get("status", "not_documented")
    if status == "answered" and not good:
        status = "unsupported"  # an answer with no evidence must not be shown as fact
    text = raw.get("answer", "").strip()
    if status == "not_documented":
        text = NOT_FOUND
    return {
        "status": status,
        "answer": text,
        "citations": [
            {"source": s, "chunk_id": valid_ids[s]["chunk_id"],
             "date": f"{valid_ids[s]['note_date']:%Y-%m-%d}", "section": valid_ids[s]["section"]}
            for s in good
        ],
        "dropped_citations": [s for s in cited if s not in valid_ids],
    }


def answer(retriever, patient_id, question, as_of=None):
    """as_of=None: plain RAG. as_of=<datetime>: time-aware RAG (date-window filter,
    newest-first ordering for 'latest' questions, and time rules in the prompt)."""
    if as_of is None:
        chunks = retriever.search(patient_id, question, k=TOP_K, mode="hybrid_rerank")
        return validate(call_llm(build_prompt(question, chunks)), chunks)

    from router import parse_window  # same time-window parser the SQL route uses

    q = question.lower()
    start, end, _ = parse_window(q, as_of)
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
    return validate(call_llm(build_prompt(question, chunks, as_of)), chunks)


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
