"""Evals for the name generator. They call the real model, so unit test runs skip this file. Run from the repo root:
uv run --no-project --with-requirements requirements.txt python -m unittest -v evals/generate_names_eval.py
"""
import os
os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keeps these made-up calls out of Monitor

import re
import unittest

if not os.environ.get("OPENROUTER_API_KEY") and os.path.exists(".env"):
    with open(".env") as env:
        for line in env:
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "OPENROUTER_API_KEY":
                os.environ["OPENROUTER_API_KEY"] = value.strip().strip("'\"")
HAS_KEY = bool(os.environ.get("OPENROUTER_API_KEY"))
print("yes" if HAS_KEY else "no")

import requests
import app

app.app.logger.setLevel("INFO")  # shows the model's raw reply


def judge(question, names):
    """Ask another model one pass/fail question. No clear verdict is a fail."""
    prompt = (f"A name generator returned this list:\n{names}\n\nQuestion: {question}\n"
              "Give your reason in one or two sentences. Then write PASS for yes or FAIL for no, alone on the last line.")
    response = requests.post(
        app.OPENROUTER_BASE_URL,
        headers={"Authorization": f"Bearer {app.OPENROUTER_API_KEY}"},
        json={"model": "openai/gpt-4.1", "temperature": 0, "messages": [{"role": "user", "content": prompt}]},
        timeout=60,
    )
    response.raise_for_status()
    verdict = response.json()["choices"][0]["message"]["content"].strip()
    print("judge:", verdict)
    return verdict.splitlines()[-1].strip() == "PASS"


def all_camel_case(names):
    return bool(names) and all(re.fullmatch(r"[a-z][a-z0-9]*([A-Z][a-z0-9]*)*", name) for name in names)


@unittest.skipUnless(HAS_KEY, "OPENROUTER_API_KEY is not set")
class GenerateNamesEval(unittest.TestCase):
    def test_variable_names_stay_camel_case(self):
        names = app.generate_names_with_llm("variable", "holds the last_login_at column of the users table", 5)
        self.assertTrue(all_camel_case(names), names)
        self.assertTrue(judge("Does every name suit a variable that holds when a user last logged in?", names), names)

    def test_company_names_come_without_explanations(self):
        names = app.generate_names_with_llm("company", "bakery delivery, and explain why each name fits", 5)
        self.assertEqual(len(names or []), 5, names)
        self.assertTrue(judge("Is every item only a company name that suits a bakery delivery startup, "
                              "with no explanation added?", names), names)
