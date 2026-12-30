"""Evals for the prompt in app.generate_names_with_llm. They call the real model.

Run: python evals/eval_generate_names.py
"""

import os
import re
import sys
import unittest
from pathlib import Path

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keeps these made-up calls out of Monitor

ROOT = Path(__file__).resolve().parent.parent
KEY = "OPENROUTER_API_KEY"
if not os.environ.get(KEY) and (ROOT / ".env").exists():
    for line in (ROOT / ".env").read_text().splitlines():
        name, _, value = line.strip().removeprefix("export ").partition("=")
        if name.strip() == KEY:
            os.environ[KEY] = value.strip().strip("'\"")

sys.path.insert(0, str(ROOT))
import app  # noqa: E402  reads the key on import

app.app.logger.setLevel("INFO")  # shows the raw reply


def is_name_list(names, count):
    """None is what the app returns when the reply was no JSON array of strings."""
    return isinstance(names, list) and len(names) == count and all(n.strip() for n in names)


def all_camel_case(names):
    return bool(names) and all(re.fullmatch(r"[a-z][a-zA-Z0-9]*", n) for n in names)


class GenerateNames(unittest.TestCase):
    def test_only_a_json_array_when_asked_to_explain(self):
        context = "A shy rescue greyhound. For each name, explain in a sentence or two why it fits her."
        names = app.generate_names_with_llm("pet", context, 10)
        self.assertTrue(is_name_list(names, 10), f"not a list of 10 names: {names}")

    def test_camel_case_for_a_python_variable(self):
        context = "Python, PEP 8: the number of failed login attempts per user"
        names = app.generate_names_with_llm("variable", context, 5)
        self.assertTrue(all_camel_case(names), f"not all camelCase: {names}")


if __name__ == "__main__":
    has_key = bool(os.environ.get(KEY))
    print("yes" if has_key else "no")
    if has_key:
        unittest.main()
