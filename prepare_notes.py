"""De-identify clinical notes and split them into section chunks for RAG.

Reads `notes` + `patient_identity` from data/clinical.duckdb and writes a new
table `note_chunks` (one row per note section). Fails (exit code 1) if any
patient name survives masking.

Masking rules (inspired by HIPAA Safe Harbor):
- Patient given names (first + middle) -> [PATIENT]
- Ages 90 and above -> "90+" (Safe Harbor groups ages over 89)
Dates are kept: clinical questions need them. In a real deployment that makes
this a "limited data set", which requires a data use agreement or date shifting.
"""
import re
import sys

import duckdb
import pandas as pd

DB_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/clinical.duckdb"

# Synthea names look like "Corie618": a capitalized word followed by digits.
SYNTHEA_NAME = re.compile(r"\b[A-Z][a-z]+\d+\b")
AGE = re.compile(r"\b(\d{2,3})([ -])year-old\b")
SECTION = re.compile(r"^# (.+)$", re.MULTILINE)


def mask_names(text, given_name):
    """Replace the full given name, then each single name token, with [PATIENT]."""
    text = text.replace(given_name, "[PATIENT]")
    for token in given_name.split():
        text = re.sub(rf"\b{re.escape(token)}\b", "[PATIENT]", text)
    return text


def cap_age(match):
    age = int(match.group(1))
    return f"90+{match.group(2)}year-old" if age >= 90 else match.group(0)


def dedupe_bullets(body):
    """Synthea repeats plan bullets many times (often alternating), so keep the
    first occurrence of each bullet with a count, e.g. "- oxygen by mask (x19)"."""
    counts, order = {}, []
    for line in body.splitlines():
        if line.startswith("- "):
            if line not in counts:
                order.append(("bullet", line))
            counts[line] = counts.get(line, 0) + 1
        else:
            order.append(("text", line))
    out = []
    for kind, line in order:
        n = counts.get(line, 1) if kind == "bullet" else 1
        out.append(f"{line} (x{n})" if n > 1 else line)
    return "\n".join(out)


def split_sections(text):
    """Return [(section_name, section_text)] using the '# Heading' lines."""
    matches = list(SECTION.finditer(text))
    sections = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        if body:
            sections.append((m.group(1).strip(), body))
    return sections


con = duckdb.connect(DB_PATH)
notes = con.execute("""
    SELECT n.note_id, n.patient_id, n.encounter_id, n.note_date, n.note_text, i.given_name
    FROM notes n JOIN patient_identity i USING (patient_id)
""").fetchall()
identity_tokens = {
    tok for (given,) in con.execute("SELECT given_name FROM patient_identity").fetchall()
    for tok in given.split()
}

rows, leaks = [], []
for note_id, patient_id, encounter_id, note_date, text, given in notes:
    clean = AGE.sub(cap_age, mask_names(text, given))
    leftover = set(SYNTHEA_NAME.findall(clean)) | {t for t in identity_tokens if t in clean}
    if leftover:
        leaks.append((note_id, sorted(leftover)[:3]))
    for idx, (section, body) in enumerate(split_sections(clean)):
        body = dedupe_bullets(body)
        rows.append({
            "chunk_id": f"{note_id}:{idx}",
            "note_id": note_id,
            "patient_id": patient_id,
            "encounter_id": encounter_id,
            "note_date": note_date,
            "section": section,
            # A self-contained header helps both retrieval and citations
            "chunk_text": f"Clinical note {note_date:%Y-%m-%d} - {section}\n{body}",
        })

chunks = pd.DataFrame(rows)
con.execute("DROP TABLE IF EXISTS note_chunks")
con.register("chunks_view", chunks)
con.execute("CREATE TABLE note_chunks AS SELECT * FROM chunks_view")
con.unregister("chunks_view")

print(f"Notes processed: {len(notes):,}")
print(f"Chunks written:  {len(chunks):,}")
print(con.sql("""
    SELECT section, COUNT(*) AS chunks, CAST(MEDIAN(LENGTH(chunk_text)) AS INT) AS median_chars
    FROM note_chunks GROUP BY section ORDER BY chunks DESC
"""))
print("\nPHI leak check (patient names left in chunks):", "PASS - 0 leaks" if not leaks else f"FAIL - {len(leaks)} notes")
for note_id, sample in leaks[:5]:
    print("   ", note_id, sample)
con.close()
sys.exit(1 if leaks else 0)
