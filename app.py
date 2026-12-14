"""Demo UI for the FHIR Patient Copilot.

Run:  streamlit run app.py
Needs: data/clinical.duckdb, both embedding corpora, and Ollama running qwen2.5:3b.
Shows no names or addresses: patients are listed by an index, age, sex and conditions.
"""
import time

import duckdb
import streamlit as st

from care_gaps import patient_gaps
from retrieval import PatientRetriever
from router import DB_PATH, SqlAnswerer, ask

st.set_page_config(page_title="FHIR Patient Copilot", page_icon="🩺", layout="wide")

EXAMPLES = [
    "What was the latest HbA1c?",
    "Show the blood pressure trend",
    "How many ER visits in the last 12 months?",
    "What medications is the patient taking for blood pressure?",
    "Has the patient had a chest cold or lung infection?",
    "How many PT sessions in the last 90 days?",
]


@st.cache_resource(show_spinner="Loading database and models (first time only)...")
def load():
    return SqlAnswerer(), PatientRetriever(corpus="all")


@st.cache_data
def patient_list():
    con = duckdb.connect(DB_PATH, read_only=True)
    rows = con.execute("""
        WITH as_of AS (SELECT MAX(start_time) AS t FROM encounters)
        SELECT p.patient_id, p.gender,
               DATE_SUB('year', p.birth_date, CAST((SELECT t FROM as_of) AS DATE)) AS age,
               COUNT(DISTINCT c.display) FILTER (WHERE c.clinical_status = 'active'
                                                 AND c.display LIKE '%(disorder)%') AS active_conditions
        FROM patients p LEFT JOIN conditions c USING (patient_id)
        WHERE p.deceased_date IS NULL
        GROUP BY 1, 2, 3 ORDER BY active_conditions DESC, p.patient_id
    """).fetchall()
    con.close()
    return rows


@st.cache_data
def patient_summary(patient_id):
    con = duckdb.connect(DB_PATH, read_only=True)
    conditions = [r[0] for r in con.execute("""
        SELECT DISTINCT REPLACE(display, ' (disorder)', '') FROM conditions
        WHERE patient_id = ? AND clinical_status = 'active' AND display LIKE '%(disorder)%' ORDER BY 1""",
        [patient_id]).fetchall()]
    meds = con.execute("SELECT COUNT(DISTINCT display) FROM medications WHERE patient_id = ? AND status = 'active'",
                       [patient_id]).fetchone()[0]
    visits = con.execute("SELECT COUNT(*) FROM encounters WHERE patient_id = ?", [patient_id]).fetchone()[0]
    con.close()
    return conditions, meds, visits


@st.cache_data
def care_gaps_for(patient_id):
    con = duckdb.connect(DB_PATH, read_only=True)
    gaps = patient_gaps(con, patient_id)
    con.close()
    return gaps


sql, retriever = load()
patients = patient_list()

# ------------------------------------------------------------------ sidebar: patient
with st.sidebar:
    st.header("Patient")
    labels = {f"Patient {i + 1:03d} · {g.upper()}, {age} y · {n} active conditions": pid
              for i, (pid, g, age, n) in enumerate(patients)}
    choice = st.selectbox("Choose a synthetic patient", list(labels))
    patient_id = labels[choice]
    conditions, n_meds, n_visits = patient_summary(patient_id)
    st.caption(f"Record as of {sql.as_of:%Y-%m-%d}")
    st.metric("Active medications", n_meds)
    st.metric("Encounters on file", n_visits)
    st.write("**Active conditions**")
    st.write("\n".join(f"- {c}" for c in conditions) or "None recorded")
    gaps = care_gaps_for(patient_id)
    st.write(f"**Care gaps ({len(gaps)})**")
    for g in gaps:
        st.warning(f"**{g['title']}**  \n{g['evidence']}  \n_{g['guideline']}_")
    if not gaps:
        st.success("No open care gaps in the record")
    st.caption("Gaps are in the record: care given elsewhere or not documented also shows up.")
    st.divider()
    classifier = st.radio("Question router", ["llm", "regex"], horizontal=True,
                          help="LLM: understands paraphrases. Regex: instant rules (fallback).")
    st.caption("Synthetic data only (Synthea). No real patients. Names are never shown or sent to the LLM.")

# ------------------------------------------------------------------ main: ask
st.title("🩺 FHIR Patient Copilot")
st.write("Exact facts come from **SQL** over structured records; everything else from **time-aware RAG** "
         "over de-identified notes. Every answer says how the question was understood.")

if "question" not in st.session_state:
    st.session_state.question = EXAMPLES[0]
cols = st.columns(3)
for i, example in enumerate(EXAMPLES):
    if cols[i % 3].button(example, width="stretch"):
        st.session_state.question = example

question = st.text_input("Ask about this patient", key="question")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Thinking..."):
        t0 = time.time()
        out = ask(patient_id, question, sql=sql, retriever=retriever, classifier=classifier)
        seconds = time.time() - t0

    route = out["route"]
    badge = "🟦 SQL" if route.startswith("sql:") else "🟩 RAG"
    st.info(f"**Understood as:** {out['interpretation']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Route", badge)
    c2.metric("Status", out["status"])
    c3.metric("Time", f"{seconds:.2f} s")

    st.subheader("Answer")
    if out["status"] in ("not_documented", "unsupported", "out_of_scope", "premise_not_found", "patient_not_found"):
        st.warning(out["answer"])
    else:
        st.success(out["answer"])

    if out.get("evidence"):
        st.subheader("Evidence (database rows)")
        st.dataframe([{"table": e["table"], "date": e["date"], "detail": e["detail"], "row id": e["row_id"]}
                      for e in out["evidence"]], width="stretch", hide_index=True)
    if out.get("citations"):
        st.subheader("Evidence (cited note chunks)")
        by_id = {c["chunk_id"]: c for c in retriever.chunks if c["patient_id"] == patient_id}
        for c in out["citations"]:
            with st.expander(f"[{c['source']}] {c['date']} · {c['section']}"):
                st.text(by_id.get(c["chunk_id"], {}).get("text", ""))
    if out.get("dropped_citations"):
        st.caption(f"Dropped invalid citations: {out['dropped_citations']}")
    st.caption(f"Route detail: {route}")
