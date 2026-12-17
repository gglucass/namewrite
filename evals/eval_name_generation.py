"""Eval for the name-generation prompt. Calls the real model, so `pytest` alone skips it.

Run: OPENROUTER_API_KEY=... pytest evals/eval_name_generation.py
"""
import os
import re
import sys

import pytest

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


@pytest.mark.skipif(not app.OPENROUTER_API_KEY, reason="OPENROUTER_API_KEY not set")
def test_variable_names_stay_camel_case_for_python_context():
    # Python context tempts snake_case; the prompt demands camelCase and a bare JSON array.
    names = app.generate_names_with_llm("variable", "Python script that reads CSV invoices and totals them per client", 5)
    assert check_variable_names(names, 5) == []
