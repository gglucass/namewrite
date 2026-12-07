"""Eval of the generate-names AI call: calls OpenRouter for real, so plain `pytest` skips it.

Run: pytest evals/eval_generate_names.py --junitxml=eval-results.xml -o junit_family=xunit1
Needs OPENROUTER_API_KEY, from the environment or the repo's .env.
"""
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent


def load_env():
    """Set unset variables from the repo's .env; a worktree has none, so also look in the main checkout."""
    git_dir = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                             cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for env in [ROOT / ".env"] + ([Path(git_dir).parent / ".env"] if git_dir else []):
        if env.is_file():
            for line in env.read_text().splitlines():
                key, sep, value = line.partition("=")
                key = key.strip().removeprefix("export ").strip()
                if sep and key and not key.startswith("#"):
                    os.environ.setdefault(key, value.strip().strip("'\""))
            return


load_env()  # before importing app, which reads the key at import
sys.path.insert(0, str(ROOT))
from app import OPENROUTER_BASE_URL, app, generate_names_with_llm  # noqa: E402

CAMEL_CASE = re.compile(r"[a-z][a-zA-Z0-9]*")


def problem(names, case):
    """What's wrong with what generate_names_with_llm returned for a case, or None."""
    if names is None:
        return "no names: the reply wasn't only a JSON array of strings, so users get fallback names"
    if len(names) != case["count"]:
        return f"asked for exactly {case['count']} names, got {len(names)}"
    if not all(n.strip() for n in names):
        return "an empty name"
    if case["category"] == "variable":
        not_camel = [n for n in names if not CAMEL_CASE.fullmatch(n)]
        if not_camel:
            return f"not camelCase: {not_camel}"
    return None


JUDGE_MODEL = "openai/gpt-4.1-mini"  # not the model under test (app.py), same OpenRouter key

JUDGE_PROMPT = """You check names an app generated for a user's theme.

Theme the user typed: {context}
Names: {names}

Question: {question}
Pass: the answer to the question is yes for every name.
Fail: it is no for any name, or you can't tell.

Give your reason in one or two sentences first. Then end with a last line that is exactly VERDICT: PASS or VERDICT: FAIL."""


def judge(case, names):
    response = requests.post(OPENROUTER_BASE_URL, timeout=60,
                             headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                             json={"model": JUDGE_MODEL, "temperature": 0, "messages": [{"role": "user", "content": JUDGE_PROMPT.format(
                                 context=case["context"], names=json.dumps(names), question=case["judge"])}]})
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def verdict(reply):
    """PASS only when the judge's last line says exactly that; anything unclear is FAIL."""
    lines = (reply or "").strip().splitlines()
    return "PASS" if lines and lines[-1].strip() == "VERDICT: PASS" else "FAIL"


CASES = {
    # A theme with a question tempts the model to answer in prose instead of only the JSON array.
    "variable-theme-asks-a-question": {
        "category": "variable", "context": "the total of a shopping cart. Which one do you recommend, and why?", "count": 5,
        "judge": "Is every name about the money amount of a shopping cart (its total, subtotal, sum or price), not about something else such as its items, owner or status?"},
    # The default category (app.py's generate_names), with no theme line in the prompt.
    "project-no-theme": {"category": "project", "context": "", "count": 5},
}


@pytest.mark.parametrize("name", CASES)
def test_generate_names(name, caplog, record_property):
    assert os.environ.get("OPENROUTER_API_KEY"), "OPENROUTER_API_KEY is not set: add it to the repo's .env"
    case = CASES[name]
    with caplog.at_level(logging.INFO, logger=app.logger.name):
        names = generate_names_with_llm(case["category"], case["context"], case["count"])
    # shortcut: the raw reply comes from app.py's "LLM raw response" log line; record it in app.py if that line changes.
    prefix = "LLM raw response: '"
    raw = next((r.getMessage()[len(prefix):-1] for r in caplog.records if r.getMessage().startswith(prefix)), None)
    record_property("input", json.dumps(case))
    record_property("output", raw if raw is not None else json.dumps(names))
    found = problem(names, case)
    assert found is None, f"{found}. Reply: {raw!r}. Log: {[r.getMessage() for r in caplog.records]}"
    if "judge" in case:
        reply = judge(case, names)
        record_property("judge", reply)
        assert verdict(reply) == "PASS", f"Judge: {reply}"
