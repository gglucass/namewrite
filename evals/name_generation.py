"""Runs the name prompt on the real model: python3 -m unittest evals/name_generation.py

Not named test_*, so a plain `python3 -m unittest` never calls the model.
"""

import os

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # made-up calls stay out of Monitor

import re
import unittest
from pathlib import Path

KEY = "OPENROUTER_API_KEY"
env_file = Path(__file__).resolve().parents[1] / ".env"
if not os.environ.get(KEY) and env_file.exists():
    for line in env_file.read_text().splitlines():
        name, _, value = line.strip().removeprefix("export ").partition("=")
        if name.strip() == KEY:
            os.environ[KEY] = value.strip().strip("'\"")
print(f"{KEY} set:", "yes" if os.environ.get(KEY) else "no")

import app  # reads the key when imported

app.app.logger.setLevel("INFO")  # a failing case shows the model's raw reply


def is_camel_case(names):
    return bool(names) and all(re.fullmatch(r"[a-z][a-zA-Z0-9]*", n) for n in names)


def is_only_names(names, count):
    return bool(names) and len(names) == count and all(0 < len(n.split()) <= 4 for n in names)


@unittest.skipUnless(os.environ.get(KEY), f"{KEY} is not set")
class NameGeneration(unittest.TestCase):
    def test_variable_names_stay_camel_case(self):
        """Python code tempts the model into snake_case."""
        names = app.generate_names_with_llm(
            "variable", "Python script, total of a customer's unpaid invoices", 5
        )
        self.assertTrue(is_camel_case(names), names)

    def test_reply_is_only_names(self):
        """A request for reasons tempts the model to add more than the names."""
        names = app.generate_names_with_llm(
            "pet", "a shy rescue greyhound. Explain why each name fits", 5
        )
        self.assertTrue(is_only_names(names, 5), names)


if __name__ == "__main__":
    unittest.main()
