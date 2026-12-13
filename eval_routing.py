"""How well does the router understand real phrasing? (no database or models needed)

eval/routing_paraphrases.jsonl holds hand-written questions with the expected
route and parameters, written in everyday clinical language - NOT in the
templates the router was built from.

Split: questions alternate dev / test. Fix the router using DEV failures only,
then report TEST, so the final number is not tuned to the questions it is scored on.

Scores:
  route  correct route (sql:latest_lab / sql:count_visits / sql:medications / rag)
  full   correct route AND all expected parameters (lab, visit type, window, condition, drug, ...)

Usage:
    python eval_routing.py                 # regex classifier
    python eval_routing.py --llm           # LLM classifier (Ollama must be running)
    python eval_routing.py --llm --show    # also list every failure
    python eval_routing.py --llm --file eval/routing_heldout.jsonl   # score another question file
"""
import json
import sys
import time
from datetime import datetime, timezone

from router import classify, classify_llm, parse_window

AS_OF = datetime(2026, 12, 10, tzinfo=timezone.utc)  # any fixed date works for window labels


USE_LLM = "--llm" in sys.argv


def predicted(question):
    route, params = (classify_llm if USE_LLM else classify)(question)
    params = dict(params)
    params.pop("codes", None)
    if route == "sql:count_visits":
        params["window"] = parse_window(params.pop("window_text").lower(), AS_OF)[2]
    return route, params


def condition_matches(expected, got):
    """'hypertension' expected: accept any phrase that would find 'Essential hypertension' etc."""
    if expected is None or got is None:
        return expected == got
    return expected.lower() in got.lower() or got.lower() in expected.lower()


def score(case, route, params):
    if route != case["route"]:
        return False, False
    for key, want in case["params"].items():
        got = params.get(key)
        ok = condition_matches(want, got) if key == "condition" else got == want
        if not ok:
            return True, False
    return True, True


path = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else "eval/routing_paraphrases.jsonl"
with open(path, encoding="utf-8") as fh:
    cases = [json.loads(line) for line in fh if line.strip()]
held_out = "--file" in sys.argv
for i, c in enumerate(cases):
    c["split"] = "test" if held_out or i % 2 else "dev"  # a separate file is all held-out test

show = "--show" in sys.argv
rows = []
t0 = time.time()
for c in cases:
    route, params = predicted(c["question"])
    route_ok, full_ok = score(c, route, params)
    rows.append((c, route, params, route_ok, full_ok))

print(f"Questions: {path}")
print(f"Classifier: {'LLM' if USE_LLM else 'regex'}   ({(time.time() - t0) / len(cases):.2f} s per question)\n")
print(f"{'split':6s} {'n':>3s} {'route acc':>10s} {'full acc':>9s}")
for split in ["dev", "test", "all"]:
    rs = [r for r in rows if split == "all" or r[0]["split"] == split]
    if not rs:
        continue
    print(f"{split:6s} {len(rs):3d} {sum(r[3] for r in rs) / len(rs):10.1%} {sum(r[4] for r in rs) / len(rs):9.1%}")

print("\nBy expected route (all):")
for route in ["sql:latest_lab", "sql:count_visits", "sql:medications", "rag"]:
    rs = [r for r in rows if r[0]["route"] == route]
    if not rs:
        continue
    print(f"  {route:17s} {len(rs):3d}  route {sum(r[3] for r in rs) / len(rs):6.1%}   full {sum(r[4] for r in rs) / len(rs):6.1%}")

if show:
    print("\nFailures:")
    for c, route, params, route_ok, full_ok in rows:
        if not full_ok:
            why = "WRONG ROUTE" if not route_ok else "WRONG PARAMS"
            print(f"  [{c['split']}] {why}: {c['question']}")
            print(f"        expected {c['route']} {c['params']}")
            print(f"        got      {route} {params}")
