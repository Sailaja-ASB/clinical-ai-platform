"""First questions over the clinical database: the kind the copilot's SQL route will answer."""
import duckdb

con = duckdb.connect("data/clinical.duckdb", read_only=True)

print("1) Most common chronic conditions (still active):")
print(con.sql("""
    SELECT display, COUNT(DISTINCT patient_id) AS patients
    FROM conditions
    WHERE clinical_status = 'active' AND display LIKE '%(disorder)%'
    GROUP BY display ORDER BY patients DESC LIMIT 8
"""))

print("2) Visits by type (AMB=outpatient, EMER=emergency, IMP=inpatient):")
print(con.sql("""
    SELECT encounter_class, COUNT(*) AS visits, COUNT(DISTINCT patient_id) AS patients
    FROM encounters GROUP BY 1 ORDER BY visits DESC
"""))

print("3) Latest HbA1c per patient (diabetes control), highest first:")
print(con.sql("""
    SELECT patient_id, value_num AS hba1c_pct, CAST(effective_time AS DATE) AS test_date
    FROM observations
    WHERE loinc_code = '4548-4'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY patient_id ORDER BY effective_time DESC) = 1
    ORDER BY hba1c_pct DESC LIMIT 5
"""))

print("4) Claims: billed vs. paid by claim type:")
print(con.sql("""
    SELECT c.claim_type, COUNT(*) AS claims,
           ROUND(SUM(e.submitted_amount)) AS billed_usd,
           ROUND(SUM(e.payment_amount)) AS paid_usd
    FROM claims c JOIN eobs e USING (claim_id)
    GROUP BY 1 ORDER BY billed_usd DESC
"""))
