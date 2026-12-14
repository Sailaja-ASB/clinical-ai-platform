"""Tests for answer.validate: citation checks and honest abstention wording (no models needed)."""
from datetime import datetime

from answer import NO_WINDOW, NOT_FOUND, WITHHELD, answer, validate

CHUNKS = [{"chunk_id": "c1", "note_date": datetime(2026, 1, 5), "section": "Plan"},
          {"chunk_id": "c2", "note_date": datetime(2026, 3, 9), "section": "Medications"}]


def test_abstention_never_claims_the_record_is_silent():
    # the LLM's own wording ("not documented in the record") can be false when data exists outside
    # what the assistant searches, so it is replaced by a fixed, honest message
    out = validate({"status": "not_documented", "answer": "Not documented in the record.", "citations": []}, CHUNKS)
    assert out["status"] == "not_documented" and out["answer"] == NOT_FOUND
    assert "can search" in NOT_FOUND


def test_answer_with_only_invented_citations_is_unsupported():
    out = validate({"status": "answered", "answer": "Potassium 4.1", "citations": ["S7", "[S9]"]}, CHUNKS)
    assert out["status"] == "unsupported" and out["citations"] == []
    assert out["dropped_citations"] == ["S7", "S9"]


def test_valid_citations_are_kept_with_dates():
    out = validate({"status": "answered", "answer": "On lisinopril [S2]", "citations": ["[S2]", "S2"]}, CHUNKS)
    assert out["status"] == "answered"
    assert [(c["source"], c["date"]) for c in out["citations"]] == [("S2", "2026-03-09")]


# ---- held-out v4 failures, reproduced ------------------------------------------------------------
def chunk(text, date, cid="c"):
    return {"chunk_id": cid, "note_date": datetime.fromisoformat(date), "section": "Labs", "text": text}


def test_v4_respiratory_rate_from_a_source_without_respiratory_rate_is_withheld():
    # v4 #3: "178.58 /min on 2021-02-05" cited a real source that held a different measurement
    src = [chunk("Lab results: Total cholesterol 178.58 mg/dL; Heart rate 72 /min", "2021-02-05")]
    raw = {"status": "answered", "answer": "The last recorded respiratory rate was 178.58 /min on 2021-02-05.",
           "citations": ["S1"]}
    out = validate(raw, src, "What was the last recorded respiratory rate?")
    assert out["status"] == "unsupported" and out["answer"] == WITHHELD and out["citations"] == []


def test_supported_measurement_answer_is_kept():
    src = [chunk("Vitals: Respiratory rate 15 /min; Heart rate 72 /min", "2026-09-03")]
    raw = {"status": "answered", "answer": "Respiratory rate was 15 /min on 2026-09-03 [S1].", "citations": ["S1"]}
    assert validate(raw, src, "What was the last recorded respiratory rate?")["status"] == "answered"
    src = [chunk("Lab results: HbA1c 5.6 %; Glucose 98 mg/dL", "2026-04-24")]
    raw = {"status": "answered", "answer": "Latest HbA1c was 5.6% (2026-04-24) [S1].", "citations": ["S1"]}
    assert validate(raw, src, "What was the latest HbA1c?")["status"] == "answered"


def test_numbers_and_dates_must_appear_in_cited_sources():
    src = [chunk("Lab results: HbA1c 5.6 %", "2026-04-24")]
    wrong_value = {"status": "answered", "answer": "Latest HbA1c was 6.1% [S1].", "citations": ["S1"]}
    wrong_date = {"status": "answered", "answer": "Latest HbA1c was 5.6% on 2025-01-01 [S1].", "citations": ["S1"]}
    assert validate(wrong_value, src, "What was the latest HbA1c?")["status"] == "unsupported"
    assert validate(wrong_date, src, "What was the latest HbA1c?")["status"] == "unsupported"


def test_medication_answers_need_the_number_but_not_the_word_medication():
    src = [chunk("Prescriptions: lisinopril 10 MG Oral Tablet (reason: Hypertension)", "2026-03-09")]
    raw = {"status": "answered", "answer": "She takes lisinopril 10 MG [S1].", "citations": ["S1"]}
    assert validate(raw, src, "What medications is she taking for blood pressure?")["status"] == "answered"


def test_v4_false_premise_dose_increase():
    # v4 #16: explained an insulin dose increase that never happened
    src = [chunk("Prescribed insulin isophane 70 UNT/ML (reason: Prediabetes)", "2016-06-30")]
    raw = {"status": "answered", "answer": "The dose was increased due to prediabetes [S1].", "citations": ["S1"]}
    out = validate(raw, src, "Why was the patient's insulin dose increased?")
    assert out["status"] == "premise_not_found" and "increased" in out["answer"] and out["citations"] == []
    shown = [chunk("Insulin dose increased to 30 units because of rising glucose", "2026-01-10")]
    raw2 = {"status": "answered", "answer": "Because of rising glucose [S1].", "citations": ["S1"]}
    assert validate(raw2, shown, "Why was the patient's insulin dose increased?")["status"] == "answered"


def test_v4_answered_but_says_no_information_is_an_abstention():
    # v4 #4: status "answered" with 10 citations, text "There is no information about triglycerides"
    src = [chunk("Lab results: LDL 98 mg/dL", "2026-07-09")]
    raw = {"status": "answered", "answer": "There is no information about triglycerides in the provided sources.",
           "citations": ["S1"]}
    out = validate(raw, src, "Any change in triglycerides over the past year?")
    assert out["status"] == "not_documented" and out["answer"] == NOT_FOUND and out["citations"] == []


def test_v4_unsupported_never_shows_raw_model_text():
    # v4 #15: the user saw the raw text "not_documented"
    out = validate({"status": "answered", "answer": "not_documented", "citations": []}, [chunk("x", "2026-01-01")])
    assert out["status"] == "unsupported" and out["answer"] == WITHHELD


class NoSearch:
    def search(self, *args, **kwargs):
        raise AssertionError("must not search or count without an understood time window")


def test_v4_counting_without_an_understood_window_gives_no_count():
    # v4 #9: "previous calendar year" was not parsed, and RAG counted visits from 2020-2025
    as_of = datetime(2026, 12, 10)
    for q in ["How many dental encounters in the previous calendar year?",
              "How many ER visits occurred within 72 hours of discharge?"]:
        out = answer(NoSearch(), "p1", q, as_of=as_of)
        assert out["status"] == "out_of_scope" and out["answer"] == NO_WINDOW


def test_v5_comparison_from_a_single_date_is_withheld():
    # v5: "eGFR declined from 45.9 to 27.0", both from one 2017 note, as a year-over-year comparison
    one_day = [chunk("eGFR 45.9 mL/min; creatinine-based eGFR repeat 27.0 mL/min", "2017-10-19")]
    raw = {"status": "answered", "answer": "eGFR declined from 45.9 to 27.0 [S1].", "citations": ["S1"]}
    out = validate(raw, one_day, "Has kidney function declined compared with the previous year?")
    assert out["status"] == "unsupported" and out["answer"] == WITHHELD
    two_dates = [chunk("eGFR 45.9 mL/min", "2025-11-02", "a"), chunk("eGFR 40.9 mL/min", "2026-09-03", "b")]
    raw2 = {"status": "answered", "answer": "eGFR went from 45.9 to 40.9 [S1][S2].", "citations": ["S1", "S2"]}
    assert validate(raw2, two_dates, "Has kidney function declined compared with the previous year?")["status"] == "answered"


def test_multi_patient_capitalized_no_information_is_an_abstention():
    # multi-patient run: "Not documented" (capital N) was shown with status "answered"
    src = [chunk("BP 118/76", "2021-08-14", "a"), chunk("BP 117/75", "2019-07-18", "b")]
    raw = {"status": "answered", "answer": "Not documented", "citations": ["S1", "S2"]}
    out = validate(raw, src, "Was average systolic BP higher this quarter than last quarter?")
    assert out["status"] == "not_documented" and out["answer"] == NOT_FOUND
