"""Write structured records as short text chunks so RAG can read them too.

Creates two tables in data/clinical.duckdb:
  fact_chunks  one chunk per visit's lab results, per visit, and per prescription
  all_chunks   note_chunks + fact_chunks (the "all" retrieval corpus)

This makes the RAG-vs-SQL comparison fair: RAG v2 sees the same facts the
SQL router uses, just as text. No identifiers are included, only patient_id.
"""
import duckdb

from router import LABS

DB_PATH = "data/clinical.duckdb"
CLASS_LABEL = {"AMB": "outpatient visit", "EMER": "emergency visit", "IMP": "inpatient stay",
               "VR": "virtual visit", "HH": "home health visit"}

con = duckdb.connect(DB_PATH)
lab_names = {code: name for name, (codes, _) in LABS.items() for code in codes}
lab_names.update({"8480-6": "systolic blood pressure", "8462-4": "diastolic blood pressure"})
con.execute("CREATE OR REPLACE TEMP TABLE lab_names (loinc_code VARCHAR, lab VARCHAR)")
con.executemany("INSERT INTO lab_names VALUES (?, ?)", list(lab_names.items()))
con.execute("CREATE OR REPLACE TEMP TABLE class_labels (encounter_class VARCHAR, label VARCHAR)")
con.executemany("INSERT INTO class_labels VALUES (?, ?)", list(CLASS_LABEL.items()))

con.execute("""
CREATE OR REPLACE TABLE fact_chunks AS
-- 1) Key lab results and vitals, one chunk per visit
SELECT 'labs:' || o.encounter_id AS chunk_id, o.patient_id, MIN(o.effective_time) AS note_date,
       'Lab results' AS section,
       'Lab results and vitals on ' || strftime(MIN(o.effective_time), '%Y-%m-%d') || ': ' ||
       string_agg(n.lab || ' ' || CAST(ROUND(o.value_num, 2) AS VARCHAR) || ' ' || COALESCE(o.unit, ''), '; '
                  ORDER BY n.lab) AS chunk_text
FROM observations o JOIN lab_names n USING (loinc_code)
WHERE o.value_num IS NOT NULL
GROUP BY o.encounter_id, o.patient_id

UNION ALL
-- 2) Every visit with its type and reason
SELECT 'visit:' || e.encounter_id, e.patient_id, e.start_time, 'Visit',
       'Visit on ' || strftime(e.start_time, '%Y-%m-%d') || ': ' || COALESCE(e.type_display, 'visit') ||
       ' (' || COALESCE(l.label, e.encounter_class) || '). Reason: ' || COALESCE(e.reason_display, 'not recorded') || '.'
FROM encounters e LEFT JOIN class_labels l USING (encounter_class)

UNION ALL
-- 3) Every prescription with status and reason
SELECT 'rx:' || m.med_request_id, m.patient_id, m.authored_on, 'Prescription',
       'Prescription on ' || strftime(m.authored_on, '%Y-%m-%d') || ': ' || m.display ||
       ' (status: ' || m.status || '). Reason: ' || COALESCE(m.reason, 'not recorded') || '.'
FROM medications m
""")

con.execute("""
CREATE OR REPLACE TABLE all_chunks AS
SELECT chunk_id, patient_id, note_date, section, chunk_text FROM note_chunks
UNION ALL
SELECT chunk_id, patient_id, note_date, section, chunk_text FROM fact_chunks
""")

print(con.sql("SELECT section, COUNT(*) AS chunks FROM fact_chunks GROUP BY 1 ORDER BY 2 DESC"))
print("all_chunks:", con.execute("SELECT COUNT(*) FROM all_chunks").fetchone()[0], "rows")
print("\nExamples:")
for (text,) in con.execute("""SELECT chunk_text FROM fact_chunks
                              QUALIFY ROW_NUMBER() OVER (PARTITION BY section ORDER BY chunk_id) = 1""").fetchall():
    print(" ", text[:200])
con.close()
