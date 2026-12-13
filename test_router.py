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
    assert (as_of - start).days == 180 and label == "in the last 6 months"
    assert parse_window("ever", as_of)[2] == "ever"
