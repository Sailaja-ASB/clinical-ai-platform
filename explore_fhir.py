"""Quick look at Synthea FHIR bundles: what resources and code systems do we have?"""
import glob
import json
import sys
from collections import Counter

folder = sys.argv[1] if len(sys.argv) > 1 else "output/fhir"
files = [f for f in glob.glob(f"{folder}/*.json") if "Information" not in f]

resource_counts = Counter()
code_systems = {"Condition": Counter(), "Observation": Counter(), "MedicationRequest": Counter()}
alive = deceased = 0

for path in files:
    with open(path, encoding="utf-8") as fh:
        bundle = json.load(fh)
    for entry in bundle["entry"]:
        res = entry["resource"]
        rtype = res["resourceType"]
        resource_counts[rtype] += 1
        if rtype == "Patient":
            if "deceasedDateTime" in res:
                deceased += 1
            else:
                alive += 1
        if rtype in code_systems:
            concept = res.get("code") or res.get("medicationCodeableConcept") or {}
            for coding in concept.get("coding", []):
                code_systems[rtype][coding.get("system", "?")] += 1

print(f"Patient files: {len(files)}  (alive {alive}, deceased {deceased})\n")
print("Resources across all patients:")
for rtype, n in resource_counts.most_common():
    print(f"  {rtype:28s} {n:>8,}")
print("\nCode systems used:")
for rtype, systems in code_systems.items():
    for system, n in systems.most_common():
        print(f"  {rtype:18s} {system:40s} {n:>7,}")
