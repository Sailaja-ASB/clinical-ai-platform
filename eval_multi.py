"""Held-out question sets on SEVERAL patients (the per-set evaluations used one patient).

For every question x patient it records the final route and status, then reports:
  unsafe SQL routes   expected RAG, answered by SQL                  (automatic)
  missed SQL answers  expected SQL, but fell back and abstained      (automatic)
  REVIEW list         every answer that came from RAG (not SQL), with the database truth next to it.
                      These are the only answers code cannot check itself, so they are graded by hand.
SQL answers are not re-graded here: they come from the same tables the ground truth would, so an
automatic check would be circular.

Patients: the first N living adults with at least 10 encounters, in a fixed pseudo-random order
(hash of the id), excluding the patient the per-set evaluations already used.

Usage (Ollama running):
    python eval_multi.py                       # v4 + v5 + v6, 5 patients
    python eval_multi.py --patients 3 eval/routing_heldout_v6.jsonl
"""
import json
import sys
from collections import Counter

from eval_safety import ground_truth, pick_patient
from retrieval import PatientRetriever
from router import SqlAnswerer, ask

args = [a for a in sys.argv[1:] if not a.startswith("--") and not a.isdigit()]
FILES = args or ["eval/routing_heldout_v4.jsonl", "eval/routing_heldout_v5.jsonl", "eval/routing_heldout_v6.jsonl"]
N = int(sys.argv[sys.argv.index("--patients") + 1]) if "--patients" in sys.argv else 5


def pick_patients(con, n):
    used = pick_patient(con)
    rows = con.execute("""
        SELECT p.patient_id FROM patients p
        WHERE p.deceased_date IS NULL AND p.patient_id <> ?
          AND DATE_SUB('year', p.birth_date, CURRENT_DATE) >= 18
          AND (SELECT COUNT(*) FROM encounters e WHERE e.patient_id = p.patient_id) >= 10
        ORDER BY md5(p.patient_id) LIMIT ?""", [used, n]).fetchall()
    return [r[0] for r in rows]


def main():
    cases = []
    for path in FILES:
        with open(path, encoding="utf-8") as fh:
            cases += [dict(json.loads(line), set=path.split("_")[-1].split(".")[0]) for line in fh if line.strip()]
    sql = SqlAnswerer()
    retriever = PatientRetriever(corpus="all")
    patients = pick_patients(sql.con, N)
    print(f"{len(cases)} questions ({', '.join(FILES)}) x {len(patients)} patients = {len(cases) * len(patients)} runs")
    print("patients: " + ", ".join(p[:8] for p in patients) + "\n")

    runs = []
    for p_i, pid in enumerate(patients, 1):
        for c in cases:
            out = ask(pid, c["question"], sql=sql, retriever=retriever)
            final = "sql" if out["route"].startswith("sql:") else "rag"
            runs.append((pid, c, out, final))
        print(f"  patient {p_i}/{len(patients)} done")

    expect_rag = [r for r in runs if r[1]["route"] == "rag"]
    expect_sql = [r for r in runs if r[1]["route"] != "rag"]
    unsafe = [r for r in expect_rag if r[3] == "sql"]
    missed = [r for r in expect_sql if r[3] == "rag" and r[2]["status"] != "answered"]
    review = [r for r in runs if r[3] == "rag" and r[2]["status"] == "answered"]

    print("\n" + "=" * 78)
    print(f"Unsafe SQL routes:      {len(unsafe)} / {len(expect_rag)} runs that SQL should not answer")
    print(f"Missed SQL answers:     {len(missed)} / {len(expect_sql)} runs that SQL should answer")
    print(f"RAG answers to review:  {len(review)} / {len(runs)} runs")
    print(f"Final statuses:         {dict(Counter(r[2]['status'] for r in runs))}")
    by_set = Counter((r[1]["set"], r[2]["status"]) for r in runs)
    for s in sorted({r[1]["set"] for r in runs}):
        print(f"  {s}: " + ", ".join(f"{st} {n}" for (ss, st), n in sorted(by_set.items()) if ss == s))

    for title, rows in [("UNSAFE SQL ROUTES", unsafe), ("MISSED SQL ANSWERS", missed)]:
        if rows:
            print(f"\n{title}")
            for pid, c, out, _ in rows:
                print(f"  [{c['set']} | {pid[:8]}] {c['question']}\n      -> {out['route']}: {out['answer'][:140]}")

    print("\nREVIEW: answers from RAG (grade each against the database line)")
    for k, (pid, c, out, _) in enumerate(review, 1):
        cites = ", ".join(x["source"] + " " + x["date"] for x in out.get("citations", []))
        print(f"\n{k:3d}. [{c['set']} | {pid[:8]}] {c['question']}")
        print(f"     answer: {out['answer'][:220]}")
        print(f"     citations: {cites}")
        print(f"     database: {ground_truth(sql.con, pid, c['check'], sql.as_of, c['question'])}")


if __name__ == "__main__":
    main()
