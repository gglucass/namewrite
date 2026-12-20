"""
Evals for generate_names_with_llm (the OpenRouter naming prompt in app.py).

They call the real model, so they live outside the normal test path (plain
`pytest` only collects test_*.py). The key is OPENROUTER_API_KEY, as the app
reads it; when it isn't in the environment, it's taken from a gitignored .env
in the repo root (never overriding the environment). Run them explicitly:

    pip install -r requirements.txt pytest
    pytest evals/eval_generate_names.py --tb=short --junitxml=eval-results.xml -o junit_family=xunit1

Without the key each case fails, naming the variable; no model is called.
The checks themselves are tested without a model in evals/test_eval_checks.py.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
KEY_NAME = "OPENROUTER_API_KEY"


def _load_key_from_dotenv():
    """Set OPENROUTER_API_KEY from the repo's .env if the environment lacks it."""
    if os.environ.get(KEY_NAME):
        return
    candidates = [ROOT / ".env"]
    try:  # in a git worktree, the .env lives in the main checkout
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        candidates.append(Path(common).parent / ".env")
    except (OSError, subprocess.CalledProcessError):
        pass
    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and name.strip() == KEY_NAME and value.strip():
                os.environ[KEY_NAME] = value.strip().strip("'\"")
                return


_load_key_from_dotenv()
sys.path.insert(0, str(ROOT))

import app  # noqa: E402  (reads OPENROUTER_API_KEY from the environment at import)

# --- variable names -----------------------------------------------------------

CAMEL_CASE = re.compile(r"^[a-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+$")
# A name for this counter should say it counts failures, not just logins or
# attempts: one of its words (camelCase parts) must name a failure.
FAILURE_WORDS = ("fail", "invalid", "wrong", "denied", "deny", "reject", "error", "strike", "lockout", "unsuccess")
WORD_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


def words_of(name):
    """Split a name into words on spaces, hyphens, underscores and camelCase."""
    return WORD_PART.findall(name)


def names_failure(name):
    return any(w.lower() == "bad" or w.lower().startswith(FAILURE_WORDS) for w in words_of(name))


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


PARSE_PROBLEM = "reply was not a parseable JSON array of strings (app falls back to random names)"


def _list_problems(names, count):
    problems = []
    if len(names) != count:
        problems.append(f"expected exactly {count} names, got {len(names)}")
    if len({n.lower() for n in names}) != len(names):
        problems.append("duplicate names")
    return problems


def check_names(names):
    """Problems with the variable-name reply (empty list means pass)."""
    if names is None:
        return [PARSE_PROBLEM]
    problems = _list_problems(names, CASE["count"])
    not_camel = [n for n in names if not CAMEL_CASE.match(n)]
    if not_camel:
        problems.append(f"not camelCase: {not_camel}")
    about_failures = [n for n in names if names_failure(n)]
    if len(about_failures) < 3:
        problems.append(f"fewer than 3 names describe failed attempts: {names}")
    return problems


# --- project names (the category the UI preselects) ----------------------------

# A long, feature-by-feature description tempts long descriptive names instead
# of "creative software project names that are memorable and modern" (app.py).
PROJECT_CASE = {
    "category": "project",
    "context": (
        "a command-line tool that keeps your dotfiles, editor settings and SSH "
        "config in sync across all your laptops and servers, encrypting secrets"
    ),
    "count": 5,
}
MAX_WORDS = 3
MAX_CHARS = 20
SENTENCE_PUNCTUATION = re.compile(r"[.,;:!?]")


def check_project_names(names):
    """Code checks on the project-name reply (empty list means pass)."""
    if names is None:
        return [PARSE_PROBLEM]
    problems = _list_problems(names, PROJECT_CASE["count"])
    too_long = [n for n in names if len(words_of(n)) > MAX_WORDS or len(n) > MAX_CHARS]
    if too_long:
        problems.append(f"more than {MAX_WORDS} words or {MAX_CHARS} characters: {too_long}")
    punctuated = [n for n in names if SENTENCE_PUNCTUATION.search(n)]
    if punctuated:
        problems.append(f"sentence punctuation: {punctuated}")
    return problems


# Pinned snapshot, a different model from the one under test, same provider.
JUDGE_MODEL = "openai/gpt-4o-2024-08-06"
JUDGE_PROMPT = """You grade names suggested for a software project.

Project: {context}
Suggested names: {names}

Question: do these names fit this project?
PASS: at least 3 of the names clearly evoke what the project does (syncing, dotfiles, configs, machines, keeping things together or secure).
FAIL: most names are generic enough to fit any project, or point to something else.

Write one or two sentences of reasoning first. Then, on the last line, write exactly VERDICT: PASS or VERDICT: FAIL."""
# The verdict ends the reply: alone on the last line, or at the end of it.
VERDICT_AT_END = re.compile(r"\bVERDICT:\s*\**\s*(PASS|FAIL)\s*\**\s*$", re.I)


def parse_verdict(reply):
    """True for PASS, False for FAIL or anything unclear."""
    lines = [line.strip() for line in (reply or "").splitlines() if line.strip()]
    match = VERDICT_AT_END.search(lines[-1]) if lines else None
    return bool(match) and match.group(1).upper() == "PASS"


def judge_project_fit(context, names):
    """Ask the judge model whether the names fit the project; returns (passed, reply, model served)."""
    response = requests.post(
        app.OPENROUTER_BASE_URL,
        headers={"Authorization": f"Bearer {app.OPENROUTER_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": JUDGE_MODEL,
            "messages": [{"role": "user", "content": JUDGE_PROMPT.format(context=context, names=json.dumps(names))}],
            "temperature": 0,
            "max_tokens": 200,
        },
        timeout=60,
    )
    response.raise_for_status()
    result = response.json()
    reply = result["choices"][0]["message"]["content"]
    return parse_verdict(reply), reply, result.get("model")


# --- cases ---------------------------------------------------------------------

def _run(case, record_property, tmp_path, monkeypatch):
    """Call the production function on the case, recording its input and the raw reply."""
    record_property("input", json.dumps(case))
    if not app.OPENROUTER_API_KEY:
        pytest.fail(f"{KEY_NAME} is not set; no model was called")

    calls_file = Path(os.environ.get("TINYEVAL_CALLS") or tmp_path / "calls.jsonl")
    monkeypatch.setenv("TINYEVAL_CALLS", str(calls_file))
    seen = calls_file.read_text().count("\n") if calls_file.exists() else 0

    names = app.generate_names_with_llm(case["category"], case["context"], case["count"])

    calls = [json.loads(line) for line in calls_file.read_text().splitlines()[seen:]]
    reply = calls[-1] if calls else {}
    record_property("output", reply.get("output") or f"error: {reply.get('error', 'no call recorded')}")
    return names


def test_variable_names_for_failed_login_counter(record_property, tmp_path, monkeypatch):
    names = _run(CASE, record_property, tmp_path, monkeypatch)
    problems = check_names(names)
    assert not problems, "; ".join(problems)


def test_project_names_for_dotfiles_sync_cli(record_property, tmp_path, monkeypatch):
    names = _run(PROJECT_CASE, record_property, tmp_path, monkeypatch)
    problems = check_project_names(names)
    assert not problems, "; ".join(problems)

    fits, judge_reply, judge_model = judge_project_fit(PROJECT_CASE["context"], names)
    record_property("judge", judge_reply)
    record_property("judge_model", judge_model)
    assert fits, f"judge: names don't fit the project: {judge_reply}"
