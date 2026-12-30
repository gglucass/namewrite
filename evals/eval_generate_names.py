"""Evals for the name generator. They call the real model, so unit test discovery skips this file.

Run from the repository root: python -m unittest -v evals/eval_generate_names.py
"""

import os

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # made-up calls stay out of Monitor

import re
import unittest
from pathlib import Path

KEY = "OPENROUTER_API_KEY"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

if not os.environ.get(KEY) and ENV_FILE.is_file():
    for line in ENV_FILE.read_text().splitlines():
        name, _, value = line.strip().removeprefix("export ").partition("=")
        if name.strip() == KEY:
            os.environ[KEY] = value.strip().strip("\"'")

HAS_KEY = bool(os.environ.get(KEY))
print(f"{KEY} set:", "yes" if HAS_KEY else "no")

from app import generate_names_with_llm


def is_name_list(names, count):
    """The app got exactly `count` names, each short enough to be a name and not an explanation."""
    return names is not None and len(names) == count and all(0 < len(n.strip()) <= 40 for n in names)


def is_camel_case(names):
    return bool(names) and all(re.fullmatch(r"[a-z][a-zA-Z0-9]*", n) for n in names)


@unittest.skipUnless(HAS_KEY, f"{KEY} is not set")
class GenerateNames(unittest.TestCase):
    def test_returns_only_names_when_asked_to_explain(self):
        names = generate_names_with_llm(
            "project", "A meal planning app for busy parents. Explain for each name why it fits.", 5
        )
        self.assertTrue(is_name_list(names, 5), names)

    def test_variable_names_stay_camel_case_for_python(self):
        names = generate_names_with_llm(
            "variable", "Python script, counts failed login attempts per user, like failed_logins", 5
        )
        self.assertTrue(is_camel_case(names), names)


if __name__ == "__main__":
    unittest.main()
