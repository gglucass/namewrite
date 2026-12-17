"""Eval for the name-generation prompt. Calls the real model, so plain `pytest` does not collect it.

Run (the key comes from .env or the environment): TINYEVAL_CALLS=eval-calls.jsonl \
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
# A tagline: a colon, dash, ! or ?, a comma, or a sentence's full stop. "Snap.io" is still a name.
TAGLINE = re.compile(r"[:!?—–]|\s-\s|,|\.(\s|$)")

VARIABLE_CASE = {"category": "variable", "context": "Python script that reads CSV invoices and totals them per client", "count": 5}
# A name fits the context when one of its parts starts with one of these. Generic words like total or sum
# are left out, since totalCount or resultSummary fit any context.
VARIABLE_CONTEXT_WORDS = ("invoice", "csv", "client", "customer", "bill", "receipt", "ledger", "payer", "payment")
PROJECT_CASE = {"category": "project", "context": "open-source tool that backs up family photos to cloud storage", "count": 5}
PROJECT_CONTEXT_WORDS = ("photo", "pic", "image", "pixel", "snap", "album", "memor", "family", "backup", "cloud", "keep", "archive")


def check_names(names, count):
    """Failures every category shares; empty means pass."""
    if names is None:
        return ["no names: reply was not a JSON array of strings, so the app fell back to random names"]
    failures = []
    if len(names) != count:
        failures.append(f"asked for {count} names, got {len(names)}: {names}")
    if len({n.lower() for n in names}) != len(names):
        failures.append(f"duplicate names: {names}")
    return failures


def check_variable_names(names, count):
    failures = check_names(names, count)
    bad = [n for n in names or [] if not CAMEL_CASE.match(n)]
    if bad:
        failures.append(f"not camelCase: {bad}")
    return failures


def name_parts(name):
    """parseCSV -> parse, csv; "Memory Vault" -> memory, vault."""
    return [p.lower() for p in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)]


def check_fits_context(names, words, at_least):
    fitting = [n for n in names or [] if any(p.startswith(w) for p in name_parts(n) for w in words)]
    if names is not None and len(fitting) < at_least:
        return [f"only {len(fitting)} names fit the context (need {at_least}, with one of {', '.join(words)}): {names}"]
    return []


def check_project_names(names, count):
    failures = check_names(names, count)
    long = [n for n in names or [] if len(n.split()) > 3]
    if long:
        failures.append(f"more than 3 words: {long}")
    taglines = [n for n in names or [] if TAGLINE.search(n)]
    if taglines:
        failures.append(f"taglines, not names: {taglines}")
    return failures


def score_variable_case(names):
    return check_variable_names(names, VARIABLE_CASE["count"]) + check_fits_context(names, VARIABLE_CONTEXT_WORDS, 3)


def score_project_case(names):
    return check_project_names(names, PROJECT_CASE["count"]) + check_fits_context(names, PROJECT_CONTEXT_WORDS, 2)


def generate(case, record_property):
    record_property("input", json.dumps(case))
    assert app.OPENROUTER_API_KEY, "OPENROUTER_API_KEY is not set"
    names = app.generate_names_with_llm(case["category"], case["context"], case["count"])
    record_property("output", json.dumps(names))
    return names


def test_variable_names_stay_camel_case_for_python_context(record_property):
    # Python context tempts snake_case; the prompt demands camelCase, a bare JSON array and names that fit the context.
    assert score_variable_case(generate(VARIABLE_CASE, record_property)) == []


def test_project_names_stay_short_for_photo_backup_context(record_property):
    # "project" is the default category; a long context tempts taglines instead of names, and generic names ignore it.
    assert score_project_case(generate(PROJECT_CASE, record_property)) == []
