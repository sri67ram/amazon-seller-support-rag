"""Runs the tests in eval/acceptance_tests.json through the real pipeline
(src.pipeline.answer_question -- the same code app/streamlit_app.py uses)
and prints a pass/fail table.

A test passes if BOTH:
  - the guardrail routed it to the expected_route, AND
  - the behavior matches:
      "answer"  -> expected_source appears among the cited sources
      "refuse"  -> no document sources were cited (buyer_question /
                   other_platform never reach the RAG generation step)
      "greet"   -> no document sources were cited AND route == "greeting"
                   (distinct from "refuse": a greeting is a friendly
                   response, not a decline -- see GREETING_RESPONSE)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from openai import OpenAI  # noqa: E402

from src.pipeline import AnswerResult, answer_question, get_index  # noqa: E402

ACCEPTANCE_TESTS_PATH = ROOT / "eval" / "acceptance_tests.json"


def check_test(test: Dict[str, Any], result: AnswerResult) -> Dict[str, Any]:
    route_ok = result.route == test["expected_route"]
    if test["expected_behavior"] in ("refuse", "greet"):
        behavior_ok = len(result.sources) == 0
    else:
        behavior_ok = any(s["doc"] == test["expected_source"] for s in result.sources)
    return {"route_ok": route_ok, "behavior_ok": behavior_ok, "passed": route_ok and behavior_ok}


def _describe_behavior(result: AnswerResult) -> str:
    if result.route == "greeting":
        return "greet"
    return "answer" if result.sources else "refuse"


def main() -> None:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    index = get_index()
    tests = json.loads(ACCEPTANCE_TESTS_PATH.read_text(encoding="utf-8"))

    rows = []
    for test in tests:
        result = answer_question(client, index, test["question"])
        check = check_test(test, result)
        rows.append({"test": test, "result": result, "check": check})

    header = f"{'ID':<6}{'Expected route':<20}{'Actual route':<20}{'Behavior':<12}{'Result':<8}"
    print(header)
    print("-" * len(header))
    n_passed = 0
    for row in rows:
        test, result, check = row["test"], row["result"], row["check"]
        status = "PASS" if check["passed"] else "FAIL"
        n_passed += check["passed"]
        behavior = _describe_behavior(result)
        print(f"{test['id']:<6}{test['expected_route']:<20}{result.route:<20}{behavior:<12}{status:<8}")

    print(f"\n{n_passed}/{len(rows)} passed\n")

    for row in rows:
        test, result, check = row["test"], row["result"], row["check"]
        if not check["passed"]:
            print(f"--- {test['id']} FAILED ---")
            print(f"  question: {test['question']}")
            print(f"  expected_route={test['expected_route']}  actual_route={result.route}")
            print(f"  expected_behavior={test['expected_behavior']}  sources={result.sources}")
            print(f"  answer: {result.answer[:300]}")
            print(f"  pass_criteria: {test['pass_criteria']}")
            print()


if __name__ == "__main__":
    main()
