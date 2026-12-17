"""Eval for the name-generation prompt. Calls the real model, so plain `pytest` does not collect it.

Run: OPENROUTER_API_KEY=... TINYEVAL_CALLS=eval-calls.jsonl \
  pytest evals/eval_name_generation.py --junitxml=eval-results.xml -o junit_family=xunit1
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402

CAMEL_CASE = re.compile(r"^[a-z][a-zA-Z0-9]*$")


def check_variable_names(names, count):
    """Return a list of failures; empty means pass."""
    if names is None:
        return ["no names: reply was not a JSON array of strings, so the app fell back to random names"]
    failures = []
    if len(names) != count:
        failures.append(f"asked for {count} names, got {len(names)}: {names}")
    bad = [n for n in names if not CAMEL_CASE.match(n)]
    if bad:
        failures.append(f"not camelCase: {bad}")
    if len({n.lower() for n in names}) != len(names):
        failures.append(f"duplicate names: {names}")
    return failures


def test_variable_names_stay_camel_case_for_python_context(record_property):
    # Python context tempts snake_case; the prompt demands camelCase and a bare JSON array.
    category, context, count = "variable", "Python script that reads CSV invoices and totals them per client", 5
    record_property("input", json.dumps({"category": category, "context": context, "count": count}))
    assert app.OPENROUTER_API_KEY, "OPENROUTER_API_KEY is not set"
    names = app.generate_names_with_llm(category, context, count)
    record_property("output", json.dumps(names))
    assert check_variable_names(names, count) == []
