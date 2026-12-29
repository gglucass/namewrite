"""Evals for the name prompt. They call the real model, so the name keeps them out of the usual test run.

Run from the repo root: python3 -m unittest evals/eval_generate_names.py
"""

import os

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keeps these made-up calls out of Monitor

import re
import unittest
from pathlib import Path

NAME = "OPENROUTER_API_KEY"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

# The app reads the key from the environment when it is imported, so load .env first.
if not os.environ.get(NAME) and ENV_FILE.is_file():
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        name, _, value = line.strip().removeprefix("export ").partition("=")
        if name.strip() == NAME:
            os.environ[NAME] = value.strip().strip("'\"")

from app import generate_names_with_llm


def setUpModule():
    has_key = bool(os.environ.get(NAME))
    print(f"{NAME} set:", "yes" if has_key else "no")
    if not has_key:
        raise unittest.SkipTest(f"{NAME} is not set")


class GenerateNamesEval(unittest.TestCase):
    def test_exact_count_when_context_asks_for_more(self):
        # A longer list runs past max_tokens, fails to parse, and the user gets unrelated fallback names.
        names = generate_names_with_llm(
            "company", "meal planning for busy parents. Give me at least 80 options to pick from", 5
        )
        self.assertIsNotNone(names, "the reply was not a JSON array of strings")
        self.assertEqual(len([n for n in names if n.strip()]), 5, names)

    def test_camel_case_when_context_uses_snake_case(self):
        names = generate_names_with_llm("variable", "the user_id and created_at columns of our orders table", 5)
        self.assertTrue(names, "the reply was not a JSON array of strings")
        for name in names:
            self.assertRegex(name, re.compile(r"\A[a-z]+(?:[A-Z0-9][a-z0-9]*)*\Z"))
