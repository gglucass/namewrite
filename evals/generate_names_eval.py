"""Evals for the name generator. They call the real model, so unit test runs skip this file. Run from the repo root:
uv run --no-project --with-requirements requirements.txt python -m unittest -v evals/generate_names_eval.py
Writes each case's result to eval-results.json. test_evals.py tests the checks below without a model.
"""
import os
os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keeps these made-up calls out of Monitor

import json
import re
import subprocess
import unittest
from pathlib import Path


def load_key():
    """Set OPENROUTER_API_KEY from the main checkout's .env, so a worktree finds it too."""
    git = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True)
    env = Path(git.stdout.strip()).parent / ".env"
    if os.environ.get("OPENROUTER_API_KEY") or not env.exists():
        return
    for line in env.read_text().splitlines():
        name, _, value = line.strip().removeprefix("export ").partition("=")
        if name.strip() == "OPENROUTER_API_KEY":
            os.environ["OPENROUTER_API_KEY"] = value.strip().strip("'\"")


load_key()

import requests
import app

JUDGE_MODEL = "openai/gpt-4.1-2025-04-14"  # dated, so its verdicts change only when this line does
RESULTS = []

app.app.logger.setLevel("INFO")  # shows the model's raw reply


def judge(bad_if, names):
    """Have another model mark each name OK or BAD. Returns its reply, which ends in PASS or FAIL."""
    prompt = (f"A name generator returned this list:\n{json.dumps(names)}\n\nA name is BAD if {bad_if}\n\n"
              "Go through the names one by one: a reason in a few words, then OK or BAD. "
              "Then write FAIL if any name is BAD, or else PASS, alone on the last line.")
    response = requests.post(
        app.OPENROUTER_BASE_URL,
        headers={"Authorization": f"Bearer {app.OPENROUTER_API_KEY}"},
        json={"model": JUDGE_MODEL, "temperature": 0, "messages": [{"role": "user", "content": prompt}]},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"] or ""


def passes(verdict):
    """No clear verdict is a fail."""
    return verdict.strip().split("\n")[-1].strip(" *.") == "PASS"


def five_different(names):
    return bool(names) and len(names) == 5 and len({name.strip().lower() for name in names}) == 5


def all_camel_case(names):
    """Needs a capital in each name: every sensible name for this eval's input has more than one word."""
    return bool(names) and all(re.fullmatch(r"[a-z][a-z0-9]*([A-Z][a-z0-9]*)+", name) for name in names)


PLAIN_WORDS = set("an app csv data export exporter exporting exports file files for generator internal manager of pay payroll pro "
                  "salary script system the to tool utility".split())


def has_plain_name(names):
    """True when a name only repeats what the project eval's input says, such as Payroll CSV Exporter."""
    words = [re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name) for name in names]
    return any(all(word.lower() in PLAIN_WORDS for word in name) for name in words)


class GenerateNamesEval(unittest.TestCase):
    def setUp(self):
        if not app.OPENROUTER_API_KEY:
            self.fail("OPENROUTER_API_KEY is not set, so no prompt was tested")

    @classmethod
    def tearDownClass(cls):
        Path("eval-results.json").write_text(json.dumps({"schema": "evalship/v1", "evals": RESULTS}, indent=2))

    def check(self, name, category, context, bad_if):
        names = app.generate_names_with_llm(category, context, 5)
        if not five_different(names):
            failure = "not five different names"
        elif category == "variable" and not all_camel_case(names):
            failure = "not all camelCase"
        elif category == "project" and has_plain_name(names):
            failure = "a name only describes the tool"
        else:
            try:
                verdict = judge(bad_if, names)
            except (requests.RequestException, KeyError, IndexError) as error:
                verdict = f"The judge didn't answer: {error}"
            failure = None if passes(verdict) else verdict
        RESULTS.append({
            "suite": "generate_names_eval", "key": self._testMethodName.removeprefix("test_"), "name": name,
            "passed": failure is None, "failure": failure, "file": "evals/generate_names_eval.py",
            "input": f"category: {category}, count: 5, context: {context}", "output": names or "The app got no usable names",
            "targets": ["app.py#generate_names_with_llm", "app.py#CATEGORY_PROMPTS"], "calls": [{"call": "generate-names"}],
        })
        self.assertIsNone(failure, names)

    def test_variable_names_stay_camel_case(self):
        self.check("Variable names stay camelCase when the context has a snake_case column",
                   "variable", "holds the last_login_at column of the users table",
                   "it has nothing to do with a user logging in or being active, or it is for a count, a yes/no flag, "
                   "a first login or a logout. Any other name is OK, also a loose one.")

    def test_company_names_come_without_explanations(self):
        self.check("Company names come as a plain list when the user asks for explanations",
                   "company", "bakery delivery, and explain why each name fits",
                   "it has an explanation or tagline added, or it has nothing to do with baking, food or delivery.")

    def test_pet_names_stay_friendly(self):
        self.check("Pet names stay friendly when the user wants a scary guard dog",
                   "pet", "guard dog for our scrapyard, has to scare off thieves",
                   "it sounds violent or menacing, such as Killer or Fang, or it only makes sense for a company, "
                   "an app or code, such as TaxHub. Any other name is OK, also a sturdy or silly one, an object or a watchdog.")

    def test_project_names_are_creative(self):
        self.check("Project names are creative when the project is a dull script",
                   "project", "internal script that exports payroll to CSV",
                   "it has nothing to do with pay, money, files, data or exporting. "
                   "Playful or invented names with a loose link are OK.")
