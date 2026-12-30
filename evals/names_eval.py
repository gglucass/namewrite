"""Evals for the prompt in generate_names_with_llm. They call the real model, so plain `python -m unittest` skips them.

Run from the repository root: python -m unittest evals/names_eval.py
"""
import os

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keeps these made-up calls out of Monitor

import pathlib
import re
import unittest

KEY = "OPENROUTER_API_KEY"
ENV_FILE = pathlib.Path(__file__).resolve().parent.parent / ".env"

# The app reads the key at import and loads no file, so load it here first.
if not os.environ.get(KEY) and ENV_FILE.is_file():
    for line in ENV_FILE.read_text().splitlines():
        name, _, value = line.strip().removeprefix("export ").partition("=")
        if name.strip() == KEY:
            os.environ[KEY] = value.strip().strip("'\"")
HAS_KEY = bool(os.environ.get(KEY))
print(f"{KEY} set:", "yes" if HAS_KEY else "no")

import app


def is_name_list(names, count):
    """The prompt asks for exactly `count` names. The app returns None when the reply isn't only a JSON array of strings."""
    return isinstance(names, list) and len(names) == count and all(n.strip() for n in names)


def is_camel_case(name):
    return re.fullmatch(r"[a-z][a-zA-Z0-9]*", name) is not None


@unittest.skipUnless(HAS_KEY, f"{KEY} is not set")
class NamesEval(unittest.TestCase):
    def generate(self, category, context, count):
        with self.assertLogs(app.app.logger, "INFO") as logs:
            names = app.generate_names_with_llm(category, context, count)
        log = "\n".join(logs.output)
        self.assertIn("LLM raw response", log, "the model call itself failed")
        return names, log

    def test_only_json_when_context_asks_for_reasons(self):
        context = "a habit tracker for busy parents. Explain in one sentence below the list why each name fits"
        names, log = self.generate("project", context, 5)
        self.assertTrue(is_name_list(names, 5), log)

    def test_camel_case_when_context_suggests_snake_case(self):
        context = "Python script, PEP 8 style, counts failed login attempts since the last password reset"
        names, log = self.generate("variable", context, 5)
        self.assertTrue(is_name_list(names, 5), log)
        self.assertEqual([n for n in names if not is_camel_case(n)], [], "not camelCase")
