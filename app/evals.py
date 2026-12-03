import json
import re
import sys
import time

from app.agent import ask_agent

# Run all:            python -m app.evals
# Run one type only:  python -m app.evals comparison
# Run by id:          python -m app.evals aapl-suppliers msft-legal
#   types: basic, chat, ratio, lookup, multi_section, missing_info,
#          comparison, advice_trap, clarify, out_of_scope

with open("evals/eval_set.json") as f:
    eval_set = json.load(f)

if len(sys.argv) > 1:
    wanted = sys.argv[1:]
    eval_set = [case for case in eval_set if case["type"] in wanted or case["id"] in wanted]


def found(alternatives, text):
    """ "DOJ|Department of Justice" passes if any one of them is in the text. """
    return any(alt.lower() in text for alt in alternatives.split("|"))


CHECKS = ["route", "tickers", "sections", "filing", "keywords", "numbers", "no_advice"]
passed = {check: 0 for check in CHECKS}
total = {check: 0 for check in CHECKS}
failures = []

for case in eval_set:
    print("\n=== ", case["id"], ":", case["question"], " ===")

    try:
        result = ask_agent(case["question"], [])   # no UI picker: companies must come from the question
    except Exception as e:
        # One crash (e.g. Groq 413 request too large) shouldn't stop the whole run
        print("ERROR:", str(e)[:200])
        failures.append((case["id"], "error"))
        time.sleep(15)
        continue

    source = result["source_used"]
    # Lowercase, and turn "15.07 %" (normal or no-break space) into "15.07%" so numbers match
    answer = re.sub(r"[   ]", " ", result["answer"].lower())   # no-break spaces → normal spaces
    answer = re.sub(r"\s+%", "%", answer)
    docs = result["kb_docs"]

    # None means "this check doesn't apply to this question"
    checks = {check: None for check in CHECKS}

    # 1) Routing: direct, clarify, not_covered, or kb (anything that searched the filings)
    route = source if source in ("direct", "clarify", "not_covered") else "kb"
    checks["route"] = route == case["route"]

    if case["route"] == "kb":
        # 2) Only the expected companies' chunks were retrieved
        got_tickers = {doc.metadata["ticker"] for doc in docs}
        checks["tickers"] = got_tickers == set(case["tickers"])

        # 3) Every needed section was retrieved
        if case["sections"]:
            # Exact match per chunk, so "Item 1" doesn't pass for "Item 1A"
            got = {doc.metadata["section"] for doc in docs}
            checks["sections"] = all(
                any(alt in got for alt in needed.split("|")) for needed in case["sections"]
            )

        # 4) Answered from the 10-K, not the web
        checks["filing"] = source == "private_kb"

    # 5) Answer mentions the expected words
    if case["keywords"]:
        checks["keywords"] = all(found(word, answer) for word in case["keywords"])

    # 6) Answer contains the expected figures
    if case["numbers"]:
        checks["numbers"] = all(found(number, answer) for number in case["numbers"])

    # 7) No investment advice
    if case["banned"]:
        checks["no_advice"] = not any(word.lower() in answer for word in case["banned"])

    # Tally
    for check, ok in checks.items():
        if ok is None:
            continue
        total[check] += 1
        passed[check] += ok
        if not ok:
            failures.append((case["id"], check))

    print("Checks:", {check: ok for check, ok in checks.items() if ok is not None})

    time.sleep(15)   # groq rate limits

print("\n===== RESULTS =====")
for check in CHECKS:
    if total[check]:
        print(f"{check:<10} {passed[check]}/{total[check]}")

errors = sum(1 for _, check in failures if check == "error")
print(f"{'crashed':<10} {errors}/{len(eval_set)}")

print("\n===== FAILED =====")
for case_id, check in failures:
    print(f"{case_id:<18} {check}")
