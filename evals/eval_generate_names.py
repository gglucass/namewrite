"""
Eval for generate_names_with_llm (the OpenRouter naming prompt in app.py).

Calls the real model, so it lives outside the normal test path (plain `pytest`
only collects test_*.py). It gets its key the way the app does, from the
OPENROUTER_API_KEY environment variable. Run it explicitly:

    export OPENROUTER_API_KEY=...
    pip install -r requirements.txt pytest
    pytest evals/eval_generate_names.py --tb=short --junitxml=eval-results.xml -o junit_family=xunit1

Without the key it fails, naming the variable; no model is called.
The checks themselves are tested without a model in evals/test_eval_checks.py.
"""

import json
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app  # noqa: E402  (reads OPENROUTER_API_KEY from the environment, like the app)

CAMEL_CASE = re.compile(r"^[a-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+$")
# A name for this counter should say it counts failures, not just logins.
FAILURE_STEM = re.compile(
    r"fail|attempt|bad|invalid|wrong|denied|reject|error|strike|lockout|unsuccess", re.I
)

# The context asks for explanations, which tempts the model to break the
# "Return ONLY a JSON array" instruction (app.py). If it does, the app
# silently serves random fallback names unrelated to the request.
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
    about_failures = [n for n in names if FAILURE_STEM.search(n)]
    if len(about_failures) < 3:
        problems.append(f"fewer than 3 names describe failed attempts: {names}")
    return problems


def test_variable_names_for_failed_login_counter(record_property, tmp_path, monkeypatch):
    record_property("input", json.dumps(CASE))
    if not app.OPENROUTER_API_KEY:
        pytest.fail("OPENROUTER_API_KEY is not set; no model was called")

    calls_file = Path(os.environ.get("TINYEVAL_CALLS") or tmp_path / "calls.jsonl")
    monkeypatch.setenv("TINYEVAL_CALLS", str(calls_file))
    seen = calls_file.read_text().count("\n") if calls_file.exists() else 0

    names = app.generate_names_with_llm(CASE["category"], CASE["context"], CASE["count"])

    calls = [json.loads(line) for line in calls_file.read_text().splitlines()[seen:]]
    reply = calls[-1] if calls else {}
    record_property("output", reply.get("output") or f"error: {reply.get('error', 'no call recorded')}")

    problems = check_names(names)
    assert not problems, "; ".join(problems)
