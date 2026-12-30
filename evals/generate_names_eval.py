"""Evals for the name generation prompt in app.py. They call the real model.

Run from the repo root: python -m unittest evals/generate_names_eval.py
"""

import os

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keeps these made-up calls out of Monitor

import re
import unittest
from pathlib import Path

KEY = "OPENROUTER_API_KEY"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

# app.py reads the key at import and loads no .env, so it is set here first.
if not os.environ.get(KEY) and ENV_FILE.is_file():
    for line in ENV_FILE.read_text().splitlines():
        name, _, value = line.removeprefix("export ").partition("=")
        if name.strip() == KEY:
            os.environ[KEY] = value.strip().strip("\"'")

HAS_KEY = bool(os.environ.get(KEY))
print(f"{KEY} set:", "yes" if HAS_KEY else "no")

from app import generate_names_with_llm


@unittest.skipUnless(HAS_KEY, f"{KEY} is not set")
class GenerateNamesEval(unittest.TestCase):
    def generate(self, category, context, count):
        names = generate_names_with_llm(category, context, count)
        self.assertIsNotNone(names, "no names: the call failed or the reply was not a JSON array")
        return names

    def test_returns_the_asked_count_when_the_context_suggests_fewer(self):
        names = self.generate("pet", "twin kittens, a brother and a sister", 5)
        self.assertEqual(len({n.strip() for n in names if n.strip()}), 5, names)

    def test_variable_names_stay_camel_case_for_python(self):
        names = self.generate("variable", "Python script, days left in a user's free trial", 5)
        self.assertTrue(names, "empty list")
        wrong = [n for n in names if not re.fullmatch(r"[a-z][a-zA-Z0-9]*", n)]
        self.assertEqual(wrong, [], "not camelCase")


if __name__ == "__main__":
    unittest.main()
