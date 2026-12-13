"""Unit tests for question routing (no database or models needed)."""
from datetime import datetime, timezone

import pytest

from router import classify, parse_window


@pytest.mark.parametrize("question, route", [
    ("What was the latest HbA1c?", "sql:latest_lab"),
    ("What is her most recent blood pressure?", "sql:latest_lab"),
    ("Show the LDL trend", "sql:latest_lab"),
    ("What's his BMI?", "sql:latest_lab"),
    ("How many ER visits in the last year?", "sql:count_visits"),
    ("How many times was the patient admitted to the hospital?", "sql:count_visits"),
    ("What medications is the patient taking for diabetes?", "sql:medications"),
    ("Has the patient ever been prescribed lisinopril?", "sql:medications"),
    ("Has the patient had a chest cold or lung infection?", "rag"),
    ("Summarize the patient's social history", "rag"),
    ("Does the patient have any allergies?", "rag"),
])
def test_routes(question, route):
    assert classify(question)[0] == route


def test_lab_specific_before_general():
    assert classify("latest LDL cholesterol")[1]["lab"] == "LDL cholesterol"
    assert classify("latest cholesterol")[1]["lab"] == "total cholesterol"


def test_visit_type_and_condition_params():
    assert classify("How many emergency visits?")[1]["encounter_class"] == "EMER"
    assert classify("How many visits in 2025?")[1]["encounter_class"] is None
    params = classify("What medications is the patient taking for diabetes?")[1]
    assert params == {"condition": "diabetes", "drug": None, "history": False}
    insulin = classify("Has she ever taken insulin?")
    assert insulin[0] == "sql:medications"
    assert insulin[1]["history"] is True and insulin[1]["drug"] == "insulin"
    assert classify("Has the patient been prescribed lisinopril?")[1]["drug"] == "lisinopril"
    assert classify("What medications is she taking?")[1]["drug"] is None


def test_time_windows():
    as_of = datetime(2026, 12, 10, tzinfo=timezone.utc)
    assert parse_window("visits in 2025", as_of)[:2] == ("2025-01-01", "2026-01-01")
    start, end, label = parse_window("er visits in the last year", as_of)
    assert (end - start).days == 365 and label == "in the last 12 months"
    start, _, label = parse_window("past 6 months", as_of)
    assert (as_of - start).days == 182 and label == "in the last 6 months"
    start, _, _ = parse_window("in the last 12 months (as of 2026-12-10)", as_of)
    assert (as_of - start).days == 365
    assert parse_window("ever", as_of)[2] == "ever"


def test_normalize_condition():
    from router import normalize_condition
    assert normalize_condition("his blood pressure") == "hypertension"
    assert normalize_condition("high cholesterol") == "hyperlipidemia"
    assert normalize_condition("sugar") == "diabetes"
    assert normalize_condition("CHF") == "heart failure"
    assert normalize_condition("a broken toe") is None
    assert normalize_condition(None) is None


def test_intent_to_route():
    from router import intent_to_route
    base = {"lab": "none", "trend": False, "visit_type": "any", "months_back": 0, "year": 0,
            "condition": "", "drug": "", "history": False}
    assert intent_to_route({**base, "route": "latest_lab", "lab": "HbA1c"}, "latest a1c?")[1]["codes"] == ["4548-4"]
    assert intent_to_route({**base, "route": "latest_lab", "lab": "none"}, "latest potassium?")[0] == "rag"
    r, p = intent_to_route({**base, "route": "count_visits", "visit_type": "emergency", "year": 2023},
                           "ER trips this past year")
    assert r == "sql:count_visits" and p["encounter_class"] == "EMER"
    assert "past year" in p["window_text"]  # dates come from the question, not the LLM's 2023
    # no time words in the question -> the LLM's invented window is ignored
    assert intent_to_route({**base, "route": "count_visits", "months_back": 12}, "How many ED visits?")[1][
        "window_text"] == "how many ed visits?"
    # time words our parser does not know -> the LLM's numbers are used
    assert intent_to_route({**base, "route": "count_visits", "year": 2023}, "visits since 2023?")[1][
        "window_text"] == "in 2023"
    r, p = intent_to_route({**base, "route": "medications", "condition": "high blood pressure"},
                           "Is he on anything for his blood pressure?")
    assert p == {"condition": "hypertension", "drug": None, "history": False}
    assert intent_to_route({**base, "route": "other"}, "Does he smoke?") == ("rag", {})


def test_grounding_drops_invented_details():
    from router import intent_to_route
    base = {"route": "medications", "lab": "none", "trend": False, "visit_type": "any", "months_back": 0,
            "year": 0, "history": False}
    p = intent_to_route({**base, "condition": "diabetes", "drug": "insulin"}, "Is the patient on insulin?")[1]
    assert p["condition"] is None and p["drug"] == "insulin"
    p = intent_to_route({**base, "condition": "emphysema", "drug": "metformin"}, "Has she ever been on metformin?")[1]
    assert p["condition"] is None
    p = intent_to_route({**base, "condition": "hyperlipidemia", "drug": "none"}, "drugs for high cholesterol?")[1]
    assert p["condition"] == "hyperlipidemia" and p["drug"] is None
    p = intent_to_route({**base, "condition": "bad knees", "drug": ""}, "anything for her bad knees?")[1]
    assert p["condition"] == "bad knees"  # unknown but grounded -> SQL will fall back to RAG


def test_llm_unavailable_falls_back_to_regex(monkeypatch):
    import router
    monkeypatch.setattr(router, "OLLAMA_URL", "http://127.0.0.1:9/api/chat")  # nothing listens here
    assert router.classify_llm("What was the latest HbA1c?", timeout=2)[0] == "sql:latest_lab"
