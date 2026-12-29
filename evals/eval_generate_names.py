"""Evals for the name prompt in app.py. They call the real model, so plain pytest skips this file.

Run from the repo root:
    uv run --env-file .env --with-requirements requirements.txt --with pytest python -m pytest evals/eval_generate_names.py
"""

import os
import re
import sys
from pathlib import Path

import pytest
import requests

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # the made-up requests below stay out of Monitor
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402

CASES = {
    # Long names need a long reply, and the app must not cut it off. Asked for forty words, the model writes 11 to 48.
    "long-names": {
        "category": "pet",
        "context": "full royal titles for my cat, each at least forty words long, with all its lands and honours",
        "count": 10,
        "min_words": 10,
    },
    "pet": {
        "category": "pet",
        "context": "two kittens, one black and one white",
        "count": 10,
        "fit": "at least 3 of these are pet names that evoke black, white or a pair",
    },
    # Python tempts the model to use snake_case. The prompt asks for camelCase.
    "variable": {
        "category": "variable",
        "context": "a Python variable for login_stats.py that counts each user's failed logins in the last hour",
        "count": 5,
        "pattern": r"[a-z]+([A-Z][a-z0-9]*)+",
    },
    "project": {
        "category": "project",
        "context": "a command-line tool that keeps config files in sync across laptops",
        "count": 5,
        "fit": "at least 2 of these names hint at syncing, files, settings or computers",
    },
    "company": {
        "category": "company",
        "context": "we rent electric cargo bikes to families by the month",
        "count": 5,
        "fit": "at least 2 of these names hint at bikes, riding, carrying things or families",
    },
}

JUDGE_MODEL = "openai/gpt-4o-2024-08-06"  # not the model under test
JUDGE_PROMPT = """An app suggested these names: {names}

The user asked for: {context}

Is this true? "{fit}"

Write one sentence of reasoning. Then write VERDICT: PASS or VERDICT: FAIL as the last line."""


def judge(names, case):
    response = requests.post(
        app.OPENROUTER_BASE_URL,
        headers={"Authorization": f"Bearer {app.OPENROUTER_API_KEY}"},
        json={
            "model": JUDGE_MODEL,
            "messages": [{"role": "user", "content": JUDGE_PROMPT.format(names=names, context=case["context"], fit=case["fit"])}],
            "temperature": 0,
            "max_tokens": 200,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def find_problem(names, case):
    """Say what is wrong with the suggestions, or return None."""
    if names is None:
        return "the reply was no complete JSON array, so the user gets random names instead"
    if len(names) != case["count"]:
        return f"{len(names)} names instead of {case['count']}"
    if len({name.lower() for name in names}) != len(names):
        return "the same name twice"
    for name in names:
        if len(name.split()) < case.get("min_words", 1):
            return f"shorter than asked: {name!r}"
        if "pattern" in case and not re.fullmatch(case["pattern"], name):
            return f"not camelCase: {name!r}"
    if "fit" in case:
        verdict = judge(names, case)
        if not re.search(r"VERDICT: PASS\W*$", verdict):
            return f"Not true of {names}: {case['fit']}\n{verdict}"
    return None


@pytest.mark.parametrize("case_name", CASES)
def test_names(case_name, record_property, caplog):
    case = CASES[case_name]
    record_property("input", f"{case['category']}, {case['count']} names: {case['context']}")
    assert app.OPENROUTER_API_KEY, "OPENROUTER_API_KEY is not set, so no model was called"

    # The model answers differently each time, so one unlucky reply doesn't fail the eval. Two do.
    for _ in range(2):
        with caplog.at_level("INFO", logger=app.app.logger.name):
            names = app.generate_names_with_llm(case["category"], case["context"], case["count"])
        problem = find_problem(names, case)
        if problem is None:
            break
    record_property("output", "\n".join(caplog.messages))
    assert problem is None, problem
