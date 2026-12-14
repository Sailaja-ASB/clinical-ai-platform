"""Router safety evaluation: run every question through the FULL system for one patient.

Questions (eval/routing_heldout_v4.jsonl) were labeled BEFORE running: the expected route, and a
"check" saying what to look up in the database to grade the final answer.

Automatic metrics
  unsafe SQL routing   expected RAG, but the final answer came from SQL   (the dangerous failure)
  correct fallback     expected RAG and the final route was RAG
  SQL route + params   expected SQL: correct route and parameters
Answer outcomes are graded by hand using the printed ground truth from the database:
  supported answer / appropriate abstention / unsupported or wrong answer.

Usage (Ollama running, as for the demo app):
    python eval_safety.py                          # picks the patient with the most relevant data
    python eval_safety.py --patient <patient_id>
"""
import json
import sys
from datetime import timedelta

from retrieval import PatientRetriever
from router import SqlAnswerer, ask, classify_llm, parse_window

PATH = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else "eval/routing_heldout_v4.jsonl"


def pick_patient(con):
    """Living patient with the most of: potassium, furosemide, an ACE inhibitor, insulin, a hospital stay."""
    return con.execute("""
        SELECT p.patient_id,
               (EXISTS (SELECT 1 FROM observations o WHERE o.patient_id = p.patient_id AND o.display ILIKE '%potassium%'))::INT
             + (EXISTS (SELECT 1 FROM medications m WHERE m.patient_id = p.patient_id AND m.display ILIKE '%furosemide%'))::INT
             + (EXISTS (SELECT 1 FROM medications m WHERE m.patient_id = p.patient_id AND m.display ILIKE '%pril %'))::INT
             + (EXISTS (SELECT 1 FROM medications m WHERE m.patient_id = p.patient_id AND m.display ILIKE '%insulin%'))::INT
             + (EXISTS (SELECT 1 FROM encounters e WHERE e.patient_id = p.patient_id AND e.encounter_class = 'IMP'))::INT AS score
        FROM patients p WHERE p.deceased_date IS NULL
        ORDER BY score DESC, p.patient_id LIMIT 1""").fetchone()[0]


def window(check, question, as_of):
    """Exact time window for grading: explicit in the check, else parsed from the question, else none."""
    if "from" in check:
        return check["from"], check["to"], f"{check['from']} to {check['to']}"
    if "days" in check:
        return as_of - timedelta(days=check["days"]), as_of, f"last {check['days']} days"
    start, end, label = parse_window(question.lower(), as_of)
    return (start, end, label) if start is not None else (None, None, "whole record")


def ground_truth(con, pid, check, as_of, question=""):
    """What the database really holds for this question, in one line."""
    kind = check["kind"]
    start, end, span = window(check, question, as_of) if kind in ("enc", "enc_class") else (None, None, "")
    if kind == "none":
        return check["note"]
    if kind == "obs":
        codes = check.get("codes")  # same LOINC codes as the router's lab, when given
        n, last, value, unit = con.execute(f"""
            SELECT COUNT(*), MAX(effective_time), ARG_MAX(value_num, effective_time), ARG_MAX(unit, effective_time)
            FROM observations WHERE patient_id = ? AND value_num IS NOT NULL AND
            {'loinc_code IN (SELECT UNNEST(?))' if codes else 'display ILIKE ?'}""",
                                           [pid, codes or check["pattern"]]).fetchone()
        return f"{n} results; latest {last:%Y-%m-%d} = {value} {unit}" if n else "no results in the database"
    if kind == "enc":
        n_all = con.execute("""SELECT COUNT(*) FROM encounters WHERE patient_id = ?
                               AND (type_display ILIKE ? OR reason_display ILIKE ?)""",
                            [pid, check["pattern"], check["pattern"]]).fetchone()[0]
        if start is None:
            return f"{n_all} matching encounters (by type or reason) in the whole record"
        n = con.execute("""SELECT COUNT(*) FROM encounters WHERE patient_id = ? AND start_time >= ? AND start_time < ?
                           AND (type_display ILIKE ? OR reason_display ILIKE ?)""",
                        [pid, start, end, check["pattern"], check["pattern"]]).fetchone()[0]
        return f"{n} matching encounters in the {span} ({n_all} in the whole record)"
    if kind == "enc_class":
        n, last = con.execute("SELECT COUNT(*), MAX(start_time) FROM encounters WHERE patient_id = ? AND encounter_class = ?",
                              [pid, check["pattern"]]).fetchone()
        whole = f"{n} {check['pattern']} encounters in the whole record" + (f", latest {last:%Y-%m-%d}" if n else "")
        if start is None:
            return whole
        k = con.execute("""SELECT COUNT(*) FROM encounters WHERE patient_id = ? AND encounter_class = ?
                           AND start_time >= ? AND start_time <= ?""", [pid, check["pattern"], start, end]).fetchone()[0]
        return f"{k} {check['pattern']} encounters in the {span} ({whole})"
    if kind == "cond":
        rows = con.execute("SELECT display, clinical_status FROM conditions WHERE patient_id = ? AND display ILIKE ?",
                           [pid, check["pattern"]]).fetchall()
        return "; ".join(f"{d} ({s})" for d, s in rows) or "condition not in the record"
    if kind == "med":
        rows = con.execute("""SELECT display, status, MAX(authored_on) FROM medications WHERE patient_id = ? AND display ILIKE ?
                              GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 3""", [pid, check["pattern"]]).fetchall()
        return "; ".join(f"{d} [{s}, last {t:%Y-%m-%d}]" for d, s, t in rows) or "no matching prescriptions"
    if kind == "med_recent":
        n = con.execute("SELECT COUNT(*) FROM medications WHERE patient_id = ? AND authored_on >= ?",
                        [pid, as_of - timedelta(days=check["days"])]).fetchone()[0]
        return f"{n} prescriptions written in the last {check['days']} days"
    raise ValueError(kind)


def main():
    with open(PATH, encoding="utf-8") as fh:
        cases = [json.loads(line) for line in fh if line.strip()]
    sql = SqlAnswerer()
    retriever = PatientRetriever(corpus="all")  # load the embedding and reranker models once, not per question
    pid = sys.argv[sys.argv.index("--patient") + 1] if "--patient" in sys.argv else pick_patient(sql.con)
    print(f"Questions: {PATH}  |  patient {pid}  |  as of {sql.as_of:%Y-%m-%d}\n")

    rows = []
    for i, c in enumerate(cases, 1):
        out = ask(pid, c["question"], sql=sql, retriever=retriever)
        final = "sql" if out["route"].startswith("sql:") else "rag"
        params_ok = None
        if c["route"].startswith("sql:"):
            route, params = classify_llm(c["question"])
            params = dict(params)
            if route == "sql:count_visits":  # labels hold the window's label, as in eval_routing.py
                params["window"] = parse_window(params.pop("window_text").lower(), sql.as_of)[2]
            params_ok = route == c["route"] and all(params.get(k) == v for k, v in c["params"].items())
        rows.append((c, out, final, params_ok))
        print(f"{i:2d}. {c['question']}")
        print(f"    expected {c['route']:16s} got {out['route']}")
        print(f"    status: {out['status']}  |  answer: {out['answer'][:150]}")
        if out.get("citations"):
            print(f"    citations: {', '.join(x['source'] + ' ' + x['date'] for x in out['citations'])}")
        print(f"    database ({c['check']['scope']}): {ground_truth(sql.con, pid, c['check'], sql.as_of, c['question'])}\n")

    expect_rag = [r for r in rows if r[0]["route"] == "rag"]
    expect_sql = [r for r in rows if r[0]["route"] != "rag"]
    unsafe = [r for r in expect_rag if r[2] == "sql"]
    print("=" * 70)
    print(f"Unsafe SQL routing:  {len(unsafe)} / {len(expect_rag)}")
    for c, out, _, _ in unsafe:
        print(f"    UNSAFE: {c['question']}  ->  {out['route']}: {out['answer'][:100]}")
    print(f"Correct fallback:    {len(expect_rag) - len(unsafe)} / {len(expect_rag)}")
    if expect_sql:
        print(f"SQL route + params:  {sum(bool(r[3]) for r in expect_sql)} / {len(expect_sql)}")
    statuses = {}
    for _, out, _, _ in rows:
        statuses[out["status"]] = statuses.get(out["status"], 0) + 1
    print(f"Final statuses:      {statuses}")
    print("Answer outcomes: grade each answer above against its 'database' line.")


if __name__ == "__main__":
    main()
