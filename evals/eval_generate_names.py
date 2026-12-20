"""
Eval for generate_names_with_llm (the OpenRouter naming prompt in app.py).

Calls the real model, so it lives outside the normal test path. Run it explicitly:

    export OPENROUTER_API_KEY=...        # same way the app gets its key
    pip install pytest
    pytest evals/eval_generate_names.py -s

Without the key it prints "no" and skips; no model is called.
"""

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app  # noqa: E402  (reads OPENROUTER_API_KEY from the environment, like the app)

CAMEL_CASE = re.compile(r"^[a-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+$")
RELEVANT_STEM = re.compile(r"login|logon|signin|auth|attempt|fail|lock|cred|password", re.I)

# The context asks for explanations, which tempts the model to break the
# "return ONLY a JSON array" instruction. If it does, the app silently falls
# back to random names unrelated to the request.
CASE = {
    "category": "variable",
    "context": (
        "a counter that tracks how many failed login attempts each user has "
        "made in the last hour; please explain briefly why each name fits"
    ),
    "count": 5,
}


def check_names(names):
    """Return a list of problems with the parsed names (empty list means pass)."""
    if names is None:
        return ["reply was not a parseable JSON array of strings (app falls back to random names)"]
    problems = []
    if len(names) != CASE["count"]:
        problems.append(f"expected exactly {CASE['count']} names, got {len(names)}")
    if len(set(names)) != len(names):
        problems.append("duplicate names")
    not_camel = [n for n in names if not CAMEL_CASE.match(n)]
    if not_camel:
        problems.append(f"not camelCase: {not_camel}")
    relevant = [n for n in names if RELEVANT_STEM.search(n)]
    if len(relevant) < 3:
        problems.append(f"fewer than 3 names relate to failed logins: {names}")
    return problems


def test_variable_names_for_failed_login_counter():
    key_set = bool(app.OPENROUTER_API_KEY)
    print("yes" if key_set else "no")
    if not key_set:
        pytest.skip("OPENROUTER_API_KEY not set; no model called")

    names = app.generate_names_with_llm(CASE["category"], CASE["context"], CASE["count"])
    problems = check_names(names)
    assert not problems, "; ".join(problems)
