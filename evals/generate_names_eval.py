"""Evals for the name prompt. They call the real model: python -m unittest evals/generate_names_eval.py"""

import os
import re
import unittest
from pathlib import Path

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keeps these made-up calls out of Monitor

KEY = "OPENROUTER_API_KEY"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
if not os.environ.get(KEY) and ENV_FILE.exists():
    for line in ENV_FILE.read_text().splitlines():
        name, _, value = line.partition("=")
        if name.removeprefix("export ").strip() == KEY:
            os.environ[KEY] = value.strip().strip("'\"")

import app  # noqa: E402  (reads the key when it is imported)

app.app.logger.setLevel("INFO")  # shows the model's raw reply next to a failure


def setUpModule():
    print(f"{KEY} set:", "yes" if os.environ.get(KEY) else "no")
    if not os.environ.get(KEY):
        raise unittest.SkipTest(f"{KEY} is not set")


class GenerateNamesEval(unittest.TestCase):
    def test_only_json_when_asked_to_explain(self):
        names = app.generate_names_with_llm(
            "project", "a recipe-sharing app for home cooks. Explain why each name fits.", 5
        )
        self.assertIsNotNone(names, "the reply was no JSON array of strings, so the user gets fallback names")
        self.assertEqual(len([n for n in names if n.strip()]), 5, names)

    def test_camel_case_when_context_is_snake_case(self):
        names = app.generate_names_with_llm(
            "variable", "a Python script that reads user_id and order_total from orders_export.csv", 5
        )
        self.assertTrue(names, "no usable names came back")
        self.assertEqual([n for n in names if not re.fullmatch(r"[a-z][a-zA-Z0-9]*", n)], [], "not camelCase")
