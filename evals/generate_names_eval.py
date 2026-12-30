"""Evals for the prompt in app.generate_names_with_llm. They call the real model and a judge.

Run: python evals/generate_names_eval.py
It writes eval-results.json in the repository's root.
"""
import os

os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keep these made-up calls out of Monitor

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
KEY = "OPENROUTER_API_KEY"

# The app reads only the variable, so take it from the root .env when it is unset.
# A worktree has no .env of its own, so look in the main checkout too.
git_dir = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                         cwd=ROOT, capture_output=True, text=True).stdout.strip()
for env_file in (ROOT / ".env", Path(git_dir).parent / ".env"):
    if not os.environ.get(KEY) and env_file.is_file():
        for line in env_file.read_text().splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == KEY:
                os.environ[KEY] = value.strip().strip("\"'")

sys.path.insert(0, str(ROOT))
from app import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, generate_names_with_llm  # noqa: E402

JUDGE = "anthropic/claude-haiku-5.5-20261007"
VERDICT = {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["reason", "verdict"],
    "properties": {"reason": {"type": "string"}, "verdict": {"type": "string", "enum": ["PASS", "FAIL"]}}}}}
RESULTS = []


def all_camel_case(names):
    return bool(names) and all(re.fullmatch(r"[a-z]+([A-Z][a-z]*|[0-9]+)*", n) for n in names)


def exactly(count, names):
    """The number of names asked for, all different and none blank."""
    return names is not None and len(names) == count == len({n.strip().lower() for n in names} - {""})


def says_pass(reply):
    """Only a clear verdict passes, so an error or a reply cut short fails."""
    try:
        return json.loads(reply)["verdict"] == "PASS"
    except (ValueError, KeyError, TypeError):
        return False


def judge(names, request):
    """Ask the judge whether the names fit the request. An error is a reply that doesn't pass."""
    prompt = f"""An app was asked for {request}. It suggested: {json.dumps(names)}

PASS if more than half of the suggestions fit that request, else FAIL. A name for something else doesn't fit, \
and neither does a sentence, such as a refusal, split into words. Give the reason in one sentence, then the verdict."""
    try:
        response = requests.post(OPENROUTER_BASE_URL, headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
                                 json={"model": JUDGE, "messages": [{"role": "user", "content": prompt}],
                                       "response_format": VERDICT, "max_tokens": 1000},
                                 timeout=60)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"] or ""
    except Exception as e:
        return f"The judge didn't answer: {e}"


class GenerateNamesEval(unittest.TestCase):
    def check(self, key, name, category, context, request, count=5, camel_case=False):
        names = generate_names_with_llm(category, context, count)
        print("reply:", names)
        failure = verdict = None
        if not exactly(count, names):
            failure = f"not {count} different names"
        elif camel_case and not all_camel_case(names):
            failure = "not all camelCase"
        elif not says_pass(verdict := judge(names, request)):
            failure = f"judge: {verdict}"
        RESULTS.append({"key": key, "name": name, "passed": failure is None, "failure": failure,
                        "input": f"{category}, {count} names: {context}", "output": names,
                        "file": "evals/generate_names_eval.py", "targets": ["app.py#generate_names_with_llm"],
                        "calls": [{"call": "generate-names"}], "metadata": {"judge": verdict}})
        self.assertIsNone(failure, names)

    def test_variable_names_stay_camel_case_for_python(self):
        self.check("variable-names-camel-case", "Variable names stay camelCase for a Python script", "variable",
                   "total price of a shopping cart, in a Python script next to tax_rate and item_count",
                   "names for the variable that holds a shopping cart's total price (a subtotal or final price fits; "
                   "a tax, a discount, a count or one item's price doesn't)", camel_case=True)

    def test_returns_five_names_when_context_mentions_two_pets(self):
        self.check("five-names-for-two-pets", "Returns five names when the context mentions two pets", "pet",
                   "our two new kittens, a brother and a sister", "cute names for two pet kittens")

    def test_project_names_fit_the_context(self):
        self.check("project-names-fit-context", "Ten project names fit an app for day hikes", "project",
                   "an app that helps beginners plan day hikes",
                   "memorable names, not plain descriptions, for an app that plans day hikes, "
                   "each hinting at hiking, trails or the outdoors", count=10)

    def test_company_names_fit_the_context(self):
        self.check("company-names-fit-context", "Company names fit an online payroll startup", "company",
                   "online payroll for small restaurants",
                   "catchy, brandable names, not plain descriptions, for a startup that runs payroll "
                   "for small restaurants, each hinting at pay or staff")


if __name__ == "__main__":
    has_key = bool(os.environ.get(KEY))
    print(f"{KEY} set:", "yes" if has_key else "no")
    if not has_key:
        sys.exit("No model key, so no model was called.")
    run = unittest.main(verbosity=2, exit=False)
    (ROOT / "eval-results.json").write_text(json.dumps({"suite": "generate_names_eval", "evals": RESULTS}, indent=2))
    sys.exit(not run.result.wasSuccessful())
