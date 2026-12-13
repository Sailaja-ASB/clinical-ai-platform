"""Load Synthea FHIR R4 bundles into clean DuckDB tables.

Usage:
    python build_db.py                      # reads output/fhir, writes data/clinical.duckdb
    python build_db.py <fhir_dir> <db_path>

Design notes:
- Names, addresses and other direct identifiers go ONLY into `patient_identity`.
  Every analytic table is keyed by patient_id, so downstream code (RAG, models,
  logs) never needs to touch identifiers.
- FHIR references inside a Synthea bundle look like "urn:uuid:<id>"; we strip the prefix.
"""
import base64
import glob
import json
import os
import sys

import duckdb
import pandas as pd

FHIR_DIR = sys.argv[1] if len(sys.argv) > 1 else "output/fhir"
DB_PATH = sys.argv[2] if len(sys.argv) > 2 else "data/clinical.duckdb"


def ref_id(ref):
    """'urn:uuid:abc' -> 'abc'; None stays None."""
    if not ref:
        return None
    return ref.get("reference", "").replace("urn:uuid:", "") or None


def first_coding(concept):
    """Return (system, code, display) of the first coding in a CodeableConcept."""
    codings = (concept or {}).get("coding", [])
    if not codings:
        return None, None, (concept or {}).get("text")
    c = codings[0]
    return c.get("system"), c.get("code"), c.get("display")


def extension_text(patient, url_suffix):
    for ext in patient.get("extension", []):
        if ext["url"].endswith(url_suffix):
            for sub in ext.get("extension", []):
                if sub["url"] == "text":
                    return sub.get("valueString")
    return None


tables = {name: [] for name in [
    "patient_identity", "patients", "encounters", "conditions", "observations",
    "medications", "procedures", "immunizations", "allergies", "claims", "eobs", "notes",
]}

files = sorted(f for f in glob.glob(os.path.join(FHIR_DIR, "*.json")) if "Information" not in f)
if not files:
    sys.exit(f"No FHIR bundles found in {FHIR_DIR}")

for path in files:
    with open(path, encoding="utf-8") as fh:
        bundle = json.load(fh)
    resources = [e["resource"] for e in bundle["entry"]]
    # Medication resources are referenced by MedicationRequest.medicationReference
    meds_by_id = {r["id"]: r for r in resources if r["resourceType"] == "Medication"}

    for r in resources:
        t = r["resourceType"]

        if t == "Patient":
            name = r["name"][0]
            addr = (r.get("address") or [{}])[0]
            tables["patient_identity"].append({
                "patient_id": r["id"],
                "given_name": " ".join(name.get("given", [])),
                "family_name": name.get("family"),
                "address_line": " ".join(addr.get("line", [])),
                "postal_code": addr.get("postalCode"),
            })
            tables["patients"].append({
                "patient_id": r["id"],
                "birth_date": r.get("birthDate"),
                "deceased_date": r.get("deceasedDateTime"),
                "gender": r.get("gender"),
                "race": extension_text(r, "us-core-race"),
                "ethnicity": extension_text(r, "us-core-ethnicity"),
                "city": addr.get("city"),
                "state": addr.get("state"),
            })

        elif t == "Encounter":
            _, type_code, type_display = first_coding((r.get("type") or [{}])[0])
            _, reason_code, reason_display = first_coding((r.get("reasonCode") or [{}])[0])
            tables["encounters"].append({
                "encounter_id": r["id"],
                "patient_id": ref_id(r["subject"]),
                "encounter_class": r["class"]["code"],  # AMB, EMER, IMP, ...
                "type_code": type_code,
                "type_display": type_display,
                "reason_code": reason_code,
                "reason_display": reason_display,
                "start_time": r["period"]["start"],
                "end_time": r["period"].get("end"),
                "provider_org": r.get("serviceProvider", {}).get("display"),
            })

        elif t == "Condition":
            system, code, display = first_coding(r["code"])
            tables["conditions"].append({
                "condition_id": r["id"],
                "patient_id": ref_id(r["subject"]),
                "encounter_id": ref_id(r.get("encounter")),
                "code_system": system,
                "code": code,
                "display": display,
                "clinical_status": first_coding(r.get("clinicalStatus"))[1],
                "onset_time": r.get("onsetDateTime"),
                "abatement_time": r.get("abatementDateTime"),
            })

        elif t == "Observation":
            base = {
                "observation_id": r["id"],
                "patient_id": ref_id(r["subject"]),
                "encounter_id": ref_id(r.get("encounter")),
                "category": first_coding((r.get("category") or [{}])[0])[1],
                "effective_time": r.get("effectiveDateTime"),
            }
            # Panels such as blood pressure keep their values in `component`
            parts = r.get("component") or [r]
            for p in parts:
                _, code, display = first_coding(p["code"])
                vq = p.get("valueQuantity") or {}
                tables["observations"].append({
                    **base,
                    "loinc_code": code,
                    "display": display,
                    "value_num": vq.get("value"),
                    "unit": vq.get("unit"),
                    "value_text": first_coding(p.get("valueCodeableConcept"))[2] or p.get("valueString"),
                })

        elif t == "MedicationRequest":
            concept = r.get("medicationCodeableConcept")
            if concept is None and "medicationReference" in r:
                med = meds_by_id.get(ref_id(r["medicationReference"]), {})
                concept = med.get("code")
            _, code, display = first_coding(concept)
            tables["medications"].append({
                "med_request_id": r["id"],
                "patient_id": ref_id(r["subject"]),
                "encounter_id": ref_id(r.get("encounter")),
                "rxnorm_code": code,
                "display": display,
                "status": r.get("status"),
                "authored_on": r.get("authoredOn"),
                "reason": ((r.get("reasonReference") or [{}])[0]).get("display"),
            })

        elif t == "Procedure":
            _, code, display = first_coding(r["code"])
            tables["procedures"].append({
                "procedure_id": r["id"],
                "patient_id": ref_id(r["subject"]),
                "encounter_id": ref_id(r.get("encounter")),
                "snomed_code": code,
                "display": display,
                "start_time": r.get("performedPeriod", {}).get("start") or r.get("performedDateTime"),
            })

        elif t == "Immunization":
            _, code, display = first_coding(r["vaccineCode"])
            tables["immunizations"].append({
                "immunization_id": r["id"],
                "patient_id": ref_id(r["patient"]),
                "encounter_id": ref_id(r.get("encounter")),
                "cvx_code": code,
                "display": display,
                "occurrence_time": r.get("occurrenceDateTime"),
            })

        elif t == "AllergyIntolerance":
            _, code, display = first_coding(r["code"])
            tables["allergies"].append({
                "allergy_id": r["id"],
                "patient_id": ref_id(r["patient"]),
                "snomed_code": code,
                "display": display,
                "criticality": r.get("criticality"),
                "recorded_date": r.get("recordedDate"),
            })

        elif t == "Claim":
            encounter = None
            for item in r.get("item", []):
                if item.get("encounter"):
                    encounter = ref_id(item["encounter"][0])
                    break
            tables["claims"].append({
                "claim_id": r["id"],
                "patient_id": ref_id(r["patient"]),
                "encounter_id": encounter,
                "claim_type": first_coding(r["type"])[1],  # professional / pharmacy / institutional
                "billable_start": r["billablePeriod"]["start"],
                "total_amount": r.get("total", {}).get("value"),
                "payer": (r.get("insurance") or [{}])[0].get("coverage", {}).get("display"),
                "n_items": len(r.get("item", [])),
            })

        elif t == "ExplanationOfBenefit":
            submitted = None
            for tot in r.get("total", []):
                if first_coding(tot["category"])[1] == "submitted":
                    submitted = tot["amount"]["value"]
            tables["eobs"].append({
                "eob_id": r["id"],
                "patient_id": ref_id(r["patient"]),
                "claim_id": ref_id(r.get("claim")),
                "created": r.get("created"),
                "submitted_amount": submitted,
                "payment_amount": r.get("payment", {}).get("amount", {}).get("value"),
                "insurer": r.get("insurer", {}).get("display"),
            })

        elif t == "DocumentReference":
            att = r["content"][0]["attachment"]
            text = base64.b64decode(att["data"]).decode("utf-8") if "data" in att else None
            encs = r.get("context", {}).get("encounter") or [{}]
            tables["notes"].append({
                "note_id": r["id"],
                "patient_id": ref_id(r["subject"]),
                "encounter_id": ref_id(encs[0]),
                "note_date": r.get("date"),
                "note_text": text,
            })

TIME_COLS = {
    "deceased_date", "start_time", "end_time", "onset_time", "abatement_time",
    "effective_time", "authored_on", "occurrence_time", "billable_start", "created", "note_date",
    "recorded_date",
}
DATE_COLS = {"birth_date"}

os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)  # rebuild from scratch each run (only our own generated file)
con = duckdb.connect(DB_PATH)

for name, rows in tables.items():
    df = pd.DataFrame(rows)
    for col in df.columns:
        if col in TIME_COLS:
            # ISO8601: FHIR timestamps mix offsets (-05:00/-06:00, DST) and fractional seconds
            df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601")
        elif col in DATE_COLS:
            df[col] = pd.to_datetime(df[col], format="ISO8601").dt.date
    con.register("df_view", df)
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM df_view")
    con.unregister("df_view")

print(f"Loaded {len(files)} patient bundles into {DB_PATH}\n")
for name in tables:
    n = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
    print(f"  {name:18s} {n:>8,} rows")

# --- Basic data-quality checks: every row must belong to a known patient ---
print("\nData-quality checks:")
problems = 0
for name in tables:
    if name in ("patients", "patient_identity"):
        continue
    orphans = con.execute(
        f"SELECT COUNT(*) FROM {name} t LEFT JOIN patients p USING (patient_id) WHERE p.patient_id IS NULL"
    ).fetchone()[0]
    status = "OK" if orphans == 0 else f"FAIL ({orphans} orphan rows)"
    problems += orphans
    print(f"  {name:18s} patient link: {status}")
missing_codes = con.execute("SELECT COUNT(*) FROM medications WHERE rxnorm_code IS NULL").fetchone()[0]
print(f"  medications        missing RxNorm code: {missing_codes}")
con.close()
sys.exit(1 if problems else 0)
