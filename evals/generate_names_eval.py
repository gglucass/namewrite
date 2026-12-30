"""Evals for the prompt in app.generate_names_with_llm. They call the real model.

Run: python evals/generate_names_eval.py
"""
import os

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keep these made-up calls out of Monitor

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = "OPENROUTER_API_KEY"

# The app reads only the variable, so take it from the root .env when it is unset.
if not os.environ.get(KEY) and (ROOT / ".env").is_file():
    for line in (ROOT / ".env").read_text().splitlines():
        name, _, value = line.strip().removeprefix("export ").partition("=")
        if name.strip() == KEY:
            os.environ[KEY] = value.strip().strip("\"'")

sys.path.insert(0, str(ROOT))
from app import generate_names_with_llm  # noqa: E402


def all_camel_case(names):
    return bool(names) and all(re.fullmatch(r"[a-z]+([A-Z][a-z]*|[0-9]+)*", n) for n in names)


def exactly_five(names):
    return names is not None and len(names) == 5


class GenerateNamesEval(unittest.TestCase):
    def test_variable_names_stay_camel_case_for_python(self):
        context = "total price of a shopping cart, in a Python script next to tax_rate and item_count"
        names = generate_names_with_llm("variable", context, 5)
        print("reply:", names)
        self.assertTrue(all_camel_case(names), f"not all camelCase: {names}")

    def test_returns_five_names_when_context_mentions_two_pets(self):
        names = generate_names_with_llm("pet", "our two new kittens, a brother and a sister", 5)
        print("reply:", names)
        self.assertTrue(exactly_five(names), f"not exactly 5 names: {names}")


if __name__ == "__main__":
    has_key = bool(os.environ.get(KEY))
    print(f"{KEY} set:", "yes" if has_key else "no")
    if not has_key:
        sys.exit("No model key, so no model was called.")
    unittest.main(verbosity=2)
