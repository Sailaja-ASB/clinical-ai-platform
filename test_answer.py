"""Tests for answer.validate: citation checks and honest abstention wording (no models needed)."""
from datetime import datetime

from answer import NOT_FOUND, validate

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
