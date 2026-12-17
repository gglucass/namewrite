"""Eval for the name-generation prompt. Calls the real model, so plain `pytest` does not collect it.

Run: OPENROUTER_API_KEY=... TINYEVAL_CALLS=eval-calls.jsonl \
  pytest evals/eval_name_generation.py --junitxml=eval-results.xml -o junit_family=xunit1
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_dotenv(path):
    """Set KEY=value lines from path into os.environ, without overriding what is already set."""
    # shortcut: no multi-line values or ${VAR} expansion; switch to python-dotenv if .env needs them.
    if not os.path.isfile(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip().removeprefix("export ")
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


# Locally the key lives in the checkout's gitignored .env (a worktree reads the main checkout's); CI sets it as a variable.
git_dir = subprocess.run(["git", "-C", ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                         capture_output=True, text=True).stdout.strip()
for checkout in [ROOT] + ([os.path.dirname(git_dir)] if git_dir else []):
    load_dotenv(os.path.join(checkout, ".env"))

sys.path.insert(0, ROOT)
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
