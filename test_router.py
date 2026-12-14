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
    # dates never come from the LLM: "since 2023" is parsed by code
    p = intent_to_route({**base, "route": "count_visits", "year": 2021}, "visits since 2023?")[1]
    assert parse_window(p["window_text"], datetime(2026, 12, 10, tzinfo=timezone.utc))[2] == "since 2023"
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


BASE_INTENT = {"lab": "none", "trend": False, "visit_type": "any", "months_back": 0, "year": 0,
               "condition": "", "drug": "", "history": False}


@pytest.mark.parametrize("question, llm_route", [
    ("Was the patient readmitted within 30 days of their last discharge?", "count_visits"),
    ("What was the total cost of ER visits last year?", "count_visits"),
    ("Which medications were discontinued in the past six months?", "medications"),
    ("Which labs were flagged as abnormal?", "latest_lab"),
    ("When was she first diagnosed with diabetes?", "other"),
])
def test_scope_guard_sends_uncomputable_questions_to_rag(question, llm_route):
    from router import intent_to_route
    assert intent_to_route({**BASE_INTENT, "route": llm_route, "lab": "HbA1c"}, question)[0] == "rag"
    assert classify(question)[0] == "rag"


def test_trend_comes_from_question_wording():
    from router import intent_to_route
    wrong_true = {**BASE_INTENT, "route": "latest_lab", "lab": "HbA1c", "trend": True}
    q = "What is the most recent HbA1c result, and when was it recorded?"
    assert intent_to_route(wrong_true, q)[1]["trend"] is False
    wrong_false = {**BASE_INTENT, "route": "latest_lab", "lab": "blood pressure", "trend": False}
    assert intent_to_route(wrong_false, "What were the last three blood pressure readings?")[1]["trend"] is True
    assert classify("How has her A1c changed?")[1]["trend"] is True


def test_filler_words_are_not_drugs():
    from router import intent_to_route
    intent = {**BASE_INTENT, "route": "medications", "condition": "diabetes", "drug": "any", "history": True}
    p = intent_to_route(intent, "Summarize diabetes medication history, including any changes.")[1]
    assert p["drug"] is None and p["condition"] == "diabetes"


# ---- held-out v2 failures: every part of the question must be supported -------------------
@pytest.mark.parametrize("question, llm_intent", [
    ("Any recent TSH results?", {"route": "latest_lab", "lab": "total cholesterol"}),
    ("What's the latest SpO2 reading?", {"route": "latest_lab", "lab": "blood pressure"}),
    ("How many PCP visits this year?", {"route": "count_visits"}),
    ("How many urgent care visits in the last 90 days?", {"route": "count_visits", "visit_type": "emergency"}),
    ("Total outpatient visits since Jan?", {"route": "count_visits"}),
    ("How many cardiology visits in the past 2 yrs?", {"route": "count_visits"}),
    ("When was atorvastatin first prescribed?", {"route": "medications", "drug": "atorvastatin", "history": True}),
    ("Any antibiotics prescribed in the last 30 days?", {"route": "medications", "condition": "any", "drug": "antibiotic"}),
    ("Why was the patient's last BP med changed?", {"route": "medications", "condition": "hypertension"}),
    ("How many ER visits recently?", {"route": "count_visits", "visit_type": "emergency"}),
    ("What meds was she on in 2020?", {"route": "medications", "history": True}),
])
def test_unsupported_parts_go_to_rag_with_a_reason(question, llm_intent):
    from router import intent_to_route
    route, params = intent_to_route({**BASE_INTENT, **llm_intent}, question)
    assert route == "rag" and params.get("reason"), (route, params)
    assert classify(question)[0] == "rag"


@pytest.mark.parametrize("question, llm_intent, expected_route", [
    ("Latest LDL on file?", {"route": "latest_lab", "lab": "LDL cholesterol"}, "sql:latest_lab"),
    ("Last fasting glucose level?", {"route": "latest_lab", "lab": "glucose"}, "sql:latest_lab"),
    ("what is patient sugar", {"route": "latest_lab", "lab": "glucose"}, "sql:latest_lab"),
    ("Is pt currently on insulin?", {"route": "medications", "drug": "insulin"}, "sql:medications"),
    ("What's the current lisinopril dose?", {"route": "medications", "drug": "lisinopril"}, "sql:medications"),
    ("How many ER visits since Jan?", {"route": "count_visits", "visit_type": "emergency"}, "sql:count_visits"),
    ("How many hospital stays in the past 2 yrs?", {"route": "count_visits", "visit_type": "inpatient"}, "sql:count_visits"),
    ("What has been prescribed for her hypertension over the years?",
     {"route": "medications", "condition": "hypertension", "history": True}, "sql:medications"),
])
def test_supported_questions_still_use_sql(question, llm_intent, expected_route):
    from router import intent_to_route
    assert intent_to_route({**BASE_INTENT, **llm_intent}, question)[0] == expected_route


def test_new_time_windows():
    as_of = datetime(2026, 12, 10, tzinfo=timezone.utc)
    assert parse_window("since 2023", as_of)[2] == "since 2023"
    assert parse_window("visits since jan?", as_of)[0] == datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert parse_window("this year", as_of)[2] == "in 2026 so far"
    start, _, label = parse_window("in the last 90 days", as_of)
    assert (as_of - start).days == 90 and label == "in the last 90 days"
    assert parse_window("past 2 yrs", as_of)[2] == "in the last 2 years"
    assert parse_window("recently", as_of)[2] == "ever"


# ---- held-out v3 unsafe failures ----------------------------------------------------------------
@pytest.mark.parametrize("question, llm_intent", [
    ("How many PT sessions in the last 90 days?", {"route": "count_visits"}),
    ("How many physical therapy sessions this year?", {"route": "count_visits"}),
    ("How many doctor visits in 2025?", {"route": "count_visits"}),
    ("Number of lab tests last year?", {"route": "count_visits"}),
    ("Were there more hospital admissions this year than last year?", {"route": "count_visits", "visit_type": "inpatient"}),
    ("Compare her ER visits in 2025 vs 2026", {"route": "count_visits", "visit_type": "emergency"}),
    ("Is pt currently on any beta-blockers?", {"route": "medications", "drug": "beta-blockers"}),
])
def test_v3_unsafe_cases_go_to_rag(question, llm_intent):
    from router import intent_to_route
    route, params = intent_to_route({**BASE_INTENT, **llm_intent}, question)
    assert route == "rag" and params.get("reason"), (route, params)
    assert classify(question)[0] == "rag"


@pytest.mark.parametrize("question, drug, expected", [
    ("When was amlodipine last prescribed?", "amlodipine", True),
    ("Has she been on metformin?", "metformin", True),           # named drug, no tense cue -> all time
    ("Is aspirin still on the active med list?", "aspirin", False),
    ("Is pt currently on insulin?", "insulin", False),
    ("Is the patient on insulin?", "insulin", False),
    ("Does she use an inhaler for her asthma?", "inhaler", False),
    ("What has been prescribed for her hypertension over the years?", None, True),
])
def test_current_vs_history_is_deterministic(question, drug, expected):
    from router import wants_history
    assert wants_history(question.lower(), drug, llm_history=not expected) is expected  # LLM guess ignored


@pytest.mark.parametrize("question", [
    "How frequently did she visit the emergency room over the past year?",
    "How many emergency department visits has the patient had in the last 12 months?",
    "How many ER trips in the last 6 months?",
    "Total number of visits last year",
    "How many appointments did she have in 2024?",
    "How many inpatient stays in the past 2 years?",
])
def test_whitelist_keeps_real_visit_counts(question):
    from router import unsupported_reason
    assert unsupported_reason("sql:count_visits", question) is None


# ---- interpretation echo ------------------------------------------------------------------------
def test_describe_states_exactly_what_was_looked_up():
    from router import describe
    as_of = datetime(2026, 12, 10, tzinfo=timezone.utc)
    lab = describe("sql:latest_lab", classify("Show the A1c trend")[1], as_of)
    assert "5 most recent HbA1c" in lab and "4548-4" in lab
    visits = describe("sql:count_visits", classify("How many ER visits in the last 12 months?")[1], as_of)
    assert visits == "Counted emergency encounters in the last 12 months (2025-12-10 to 2026-12-10) in the encounter table."
    assert "all encounters ever" in describe("sql:count_visits", classify("How many visits?")[1], as_of)
    meds = describe("sql:medications", classify("What medications is she taking for her blood pressure?")[1], as_of)
    assert meds == "Listed currently active prescriptions whose reason matches 'hypertension' in the medication table."
    from router import intent_to_route
    _, params = intent_to_route({**BASE_INTENT, "route": "count_visits"}, "How many PT sessions in the last 90 days?")
    rag = describe("rag", params, as_of)
    assert rag.startswith("Searched this patient's notes") and "sessions" in rag


# ---- held-out v4 failure: relative / calendar windows must never reach SQL -----------------------
@pytest.mark.parametrize("question", [
    "How many ER visits occurred within 72 hours of discharge?",    # v4: answered "1 emergency visit ever"
    "How many dental encounters in the previous calendar year?",
    "Number of ER visits since the last hospitalization?",
    "How many ER visits after the surgery?",
    "Any admissions in the 48 hours before the ER visit?",
    "How many ER visits this quarter?",
])
def test_relative_and_calendar_windows_go_to_rag(question):
    from router import unsupported_reason
    for route in ["sql:count_visits", "sql:latest_lab", "sql:medications"]:
        assert unsupported_reason(route, question.lower()) is not None, (route, question)


@pytest.mark.parametrize("question", [
    "How many ER visits in the last 12 months?", "How many admissions since 2024?",
    "Any ER visits since March?", "How many ER visits in the past 90 days?",
])
def test_calendar_windows_we_support_still_reach_sql(question):
    from router import unsupported_reason
    assert unsupported_reason("sql:count_visits", question.lower()) is None


# ---- explicit "out of scope" instead of a generic "not found" ------------------------------------
class _FakeSql:
    as_of = datetime(2026, 12, 10, tzinfo=timezone.utc)

    def has_patient(self, patient_id):
        return True


def _ask_with(monkeypatch, reason, rag_status):
    import answer
    import router
    monkeypatch.setattr(router, "classify_llm", lambda q: ("rag", {"reason": reason} if reason else {}))
    monkeypatch.setattr(answer, "answer", lambda *a, **k: {"status": rag_status, "answer": answer.NOT_FOUND,
                                                           "citations": [], "dropped_citations": []})
    return router.ask("p1", "question", sql=_FakeSql(), retriever=object())


def test_known_unsupported_data_type_is_reported_as_out_of_scope(monkeypatch):
    out = _ask_with(monkeypatch, "lab not supported (LLM guessed 'total cholesterol')", "not_documented")
    assert out["status"] == "out_of_scope"
    assert out["answer"].startswith("This needs something this assistant cannot look up: lab not supported.")
    assert "LLM guessed" not in out["answer"]
    out = _ask_with(monkeypatch, "visit type 'neurology' is not in the encounter data", "not_documented")
    assert out["status"] == "out_of_scope" and "neurology" in out["answer"]


def test_out_of_scope_only_replaces_abstentions(monkeypatch):
    # a comparison may still be answered from notes: plain "not found", not "cannot look up"
    assert _ask_with(monkeypatch, "comparisons are not supported ('than')", "not_documented")["status"] == "not_documented"
    assert _ask_with(monkeypatch, None, "not_documented")["status"] == "not_documented"
    assert _ask_with(monkeypatch, "lab not supported (LLM guessed 'x')", "answered")["status"] == "answered"


def test_ratio_and_urine_tests_are_not_the_plain_lab():
    # held-out v4 (rule-based fallback): "urine albumin-to-creatinine ratio" was answered with serum creatinine
    from router import unsupported_reason
    for q in ["Most recent urine albumin-to-creatinine ratio?", "Latest urine creatinine?", "BUN/creatinine ratio?"]:
        assert unsupported_reason("sql:latest_lab", q.lower()) is not None, q
    assert unsupported_reason("sql:latest_lab", "latest serum creatinine?") is None


# ---- held-out v5 failures -------------------------------------------------------------------------
def test_v5_summaries_and_during_event_never_reach_sql():
    # v5: "average heart rate during the last hospitalization" returned the latest heart rate (2026)
    from router import unsupported_reason
    for q in ["What was the average heart rate during the last hospitalization?", "Highest glucose this year?",
              "Lowest eGFR ever recorded?", "Mean systolic BP in the last 6 months?", "BMI during the pregnancy?"]:
        assert unsupported_reason("sql:latest_lab", q.lower()) is not None, q
    for q in ["Latest heart rate?", "Show the HbA1c trend", "Most recent BMI?"]:
        assert unsupported_reason("sql:latest_lab", q.lower()) is None, q


def test_v5_drug_classes_are_not_drug_names():
    # v5: "Any active calcium channel blockers?" was treated as a condition name
    from router import unsupported_reason
    for q in ["Any active calcium channel blockers?", "Is she on an NSAID?", "Any PPIs currently?", "On any SSRIs?"]:
        assert "drug class" in (unsupported_reason("sql:medications", q.lower()) or ""), q
    assert unsupported_reason("sql:medications", "does she use an inhaler for her asthma?") is None


def test_v5_rag_never_counts(monkeypatch):
    # v5: RAG answered "5 outpatient encounters"; the record had 15
    import answer
    import router
    monkeypatch.setattr(router, "classify_llm", lambda q: ("rag", {"reason": "visit type 'outpatient' is not in the encounter data"}))
    monkeypatch.setattr(answer, "answer", lambda *a, **k: (_ for _ in ()).throw(AssertionError("RAG must not count")))
    out = router.ask("p1", "How many outpatient encounters in the past 12 months?", sql=_FakeSql(), retriever=object())
    assert out["status"] == "out_of_scope" and "outpatient" in out["answer"] and out["citations"] == []


def _ask_rag(monkeypatch, question):
    import answer
    import router
    monkeypatch.setattr(router, "classify_llm", lambda q: ("rag", {}))
    monkeypatch.setattr(answer, "answer", lambda *a, **k: {"status": "answered", "answer": "from notes",
                                                           "citations": [], "dropped_citations": []})
    return router.ask("p1", question, sql=_FakeSql(), retriever=object())


@pytest.mark.parametrize("question", [
    "Has kidney function declined compared with the previous year?",   # multi-patient: compared 2023 vs 2019
    "Was average systolic BP higher this quarter than last quarter?",  # multi-patient: 2021 vs 2019
    "What meds were started during the last admission?",               # multi-patient: cited 2016-2022, admission 2017
    "Did LDL improve after starting a statin?",
    "Any labs within 30 days of the surgery?",
])
def test_multi_patient_rag_never_answers_comparisons_or_event_windows(monkeypatch, question):
    out = _ask_rag(monkeypatch, question)
    assert out["status"] == "out_of_scope" and out["citations"] == []


def test_plain_note_questions_still_reach_rag(monkeypatch):
    out = _ask_rag(monkeypatch, "What does the latest note say about shortness of breath?")
    assert out["status"] == "answered" and out["answer"] == "from notes"


# ---- drug names that nobody in the data takes (held-out v6 safe miss), typos, brand names ---------
@pytest.fixture
def med_db(tmp_path):
    import duckdb
    path = str(tmp_path / "m.duckdb")
    con = duckdb.connect(path)
    con.execute("CREATE TABLE encounters (patient_id VARCHAR, start_time TIMESTAMPTZ)")
    con.execute("INSERT INTO encounters VALUES ('p1', '2026-12-01')")
    con.execute("""CREATE TABLE medications (med_request_id VARCHAR, patient_id VARCHAR, display VARCHAR,
                   status VARCHAR, authored_on TIMESTAMPTZ, reason VARCHAR)""")
    con.execute("""INSERT INTO medications VALUES
        ('m1', 'p1', 'Simvastatin 20 MG Oral Tablet', 'active', '2026-06-01', 'Hyperlipidemia'),
        ('m2', 'p1', 'Furosemide 40 MG Oral Tablet', 'completed', '2025-01-01', 'Heart failure'),
        ('m3', 'p2', 'Atorvastatin 40 MG Oral Tablet', 'active', '2026-01-01', 'Hyperlipidemia')""")
    con.close()
    from router import SqlAnswerer
    return SqlAnswerer(path)


def test_drug_nobody_takes_is_a_documented_none(med_db):
    # v6: "Is atorvastatin listed?" fell back to "cannot look up"; a real drug name absent from all
    # records is a plain "None" for this patient, with the matching rule stated
    out = med_db.medications("p1", None, "metformin", False)
    assert out["status"] == "answered" and out["answer"].startswith("None.") and "spelling" in out["answer"]


def test_drug_other_patients_take_is_a_none_for_this_patient(med_db):
    out = med_db.medications("p1", None, "atorvastatin", False)
    assert out["status"] == "answered" and out["answer"].startswith("None.")


def test_real_drug_similar_to_another_is_not_called_a_typo(med_db):
    # Multi-patient v7: atorvastatin vs rosuvastatin scored 0.75 and was wrongly treated as a typo.
    # Here rosuvastatin is in nobody's records and looks like atorvastatin (p2's drug).
    out = med_db.medications("p1", None, "rosuvastatin", False)
    assert out["status"] == "answered" and out["answer"].startswith("None.") and "did you mean" not in out["answer"]


def test_typo_of_a_real_drug_is_not_a_false_none(med_db):
    out = med_db.medications("p1", None, "simvastatn", False)
    assert out["status"] == "fallback" and "did you mean 'simvastatin'" in out["answer"]


def test_brand_name_is_searched_as_its_generic(med_db):
    out = med_db.medications("p1", None, "zocor", False)
    assert out["status"] == "answered" and "Simvastatin 20 MG" in out["answer"] and "generic name, simvastatin" in out["answer"]
    out = med_db.medications("p1", None, "lasix", False)  # in the history, not active
    assert "last prescribed on 2025-01-01" in out["answer"] and "furosemide" in out["answer"]


# ---- unknown patient ID: a shortened ID once produced "None (checked all 0 prescriptions)" ---------
def test_unknown_patient_is_reported_not_answered(med_db, monkeypatch):
    import router
    monkeypatch.setattr(router, "classify_llm", lambda q: pytest.fail("must not classify for an unknown patient"))
    out = router.ask("p1-short", "Is she on atorvastatin?", sql=med_db)
    assert out["status"] == "patient_not_found" and "not found" in out["answer"]
    assert med_db.has_patient("p1") and not med_db.has_patient("p1-short")
