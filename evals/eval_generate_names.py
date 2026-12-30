"""Calls the real model. Plain `pytest` skips this file by its name, so run it from the repo root:

    pip install -r requirements.txt pytest
    python -m pytest -s evals/eval_generate_names.py
"""
import os

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keeps these made-up calls out of Monitor

import re
from pathlib import Path

import pytest

NAME = "OPENROUTER_API_KEY"
env_file = Path(__file__).parent.parent / ".env"
if not os.environ.get(NAME) and env_file.exists():
    for line in env_file.read_text().splitlines():
        name, _, value = line.strip().removeprefix("export ").partition("=")
        if name.strip() == NAME:
            os.environ[NAME] = value.strip().strip("'\"")

has_key = bool(os.environ.get(NAME))
print(f"\n{NAME} set: {'yes' if has_key else 'no'}")
if not has_key:
    pytest.skip(f"{NAME} is not set", allow_module_level=True)

from app import generate_names_with_llm  # reads the key on import


def check_names(names, count):
    # None means the reply was not a plain JSON array of strings, so users get random fallback names.
    assert names is not None, "the reply was not a JSON array of strings"
    assert len(names) == count
    assert all(n.strip() for n in names)


def check_camel_case(names):
    assert names, "no names"
    assert [n for n in names if not re.fullmatch(r"[a-z][a-zA-Z0-9]*", n)] == []


def test_only_a_json_array_when_asked_for_reasons():
    context = "a small bakery in Lisbon. Add a short reason why each name fits"
    check_names(generate_names_with_llm("company", context, 10), 10)


def test_camel_case_when_context_uses_snake_case():
    context = "a Python script that already has user_id, order_total and retry_count"
    check_camel_case(generate_names_with_llm("variable", context, 5))
