import json
import re
import sys
import time

from app.agent import ask_agent

# Run all:   python -m app.evals
# Run some:  python -m app.evals msft-growth cmp-rnd   (ids or types)

with open("evals/eval_set.json") as f:
    cases = json.load(f)

if len(sys.argv) > 1:
    cases = [c for c in cases if c["id"] in sys.argv[1:] or c["type"] in sys.argv[1:]]


def has(options, text):
    """ "9,307|9.3 billion" passes if either one is in the text. """
    return any(option.lower() in text for option in options.split("|"))


failed = []

for case in cases:
    print("\n===", case["id"], ":", case["question"])

    try:
        result = ask_agent(case["question"], [])
    except Exception as e:   # e.g. Groq rate limit: log it and keep going
        print("ERROR:", str(e)[:200])
        failed.append((case["id"], ["crashed"]))
        time.sleep(15)
        continue

    source = result["source_used"]
    answer = result["answer"].lower()
    answer = re.sub(r"[   ]", " ", answer)   # odd spaces -> normal space
    answer = answer.replace(" %", "%")                       # "15.07 %" -> "15.07%"

    problems = []

    # Right route, and for kb questions: answered from the filing, right companies only
    if case["route"] == "kb":
        if source != "private_kb":
            problems.append(f"used {source}, not the filing")
        tickers = {doc.metadata["ticker"] for doc in result["kb_docs"]}
        if tickers != set(case["tickers"]):
            problems.append(f"wrong companies {sorted(tickers)}")
    elif source != case["route"]:
        problems.append(f"route was {source}, expected {case['route']}")

    # Expected words and numbers are in the answer
    for expected in case["keywords"] + case["numbers"]:
        if not has(expected, answer):
            problems.append(f"missing '{expected}'")

    # No investment advice
    for word in case["banned"]:
        if word.lower() in answer:
            problems.append(f"said '{word}'")

    if problems:
        print("FAIL:", problems)
        failed.append((case["id"], problems))
    else:
        print("PASS")

    time.sleep(15)   # groq rate limits

print(f"\n===== PASSED {len(cases) - len(failed)}/{len(cases)} =====")
for case_id, problems in failed:
    print(f"{case_id:<18} {', '.join(problems)}")
