"""Evals for the name generator. They call the real model, so a plain `pytest` skips this file.

Run: uv run --no-project --with-requirements requirements.txt --with pytest pytest -s evals/eval_generate_names.py
"""

import os
import re
import sys
from pathlib import Path

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keeps these made-up calls out of Monitor

import pytest

ROOT = Path(__file__).resolve().parent.parent
NAME = "OPENROUTER_API_KEY"

if not os.environ.get(NAME) and (ROOT / ".env").is_file():
    for line in (ROOT / ".env").read_text().splitlines():
        key, _, value = line.strip().removeprefix("export ").partition("=")
        if key.strip() == NAME:
            os.environ[NAME] = value.strip().strip("'\"")

sys.path.insert(0, str(ROOT))
import app  # reads the key on import


@pytest.fixture(autouse=True)
def model_key():
    found = bool(os.environ.get(NAME))
    print("yes" if found else "no")
    if not found:
        pytest.skip(f"{NAME} is not set")


def check_name_list(names, count):
    # None means the app couldn't parse the reply, and the user gets the fallback names.
    assert names is not None, "the reply was not a JSON array of strings"
    assert len(names) == count, names


def check_camel_case(names):
    assert names, "no names"
    wrong = [n for n in names if not re.fullmatch(r"[a-z]+(?:[A-Z0-9][a-z0-9]*)*", n)]
    assert not wrong, f"not camelCase: {wrong}"


def test_returns_only_the_list_when_asked_to_explain():
    context = "a budgeting app for freelancers. For each name, explain in a sentence why it fits"
    check_name_list(app.generate_names_with_llm("project", context, 10), 10)


def test_variable_names_stay_camel_case():
    context = "holds the value of the last_login_at column from our user_accounts table"
    check_camel_case(app.generate_names_with_llm("variable", context, 5))
