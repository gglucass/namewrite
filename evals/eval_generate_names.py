"""Evals for the name prompts in app.py: a case per category, one that asks for reasons
too and one without context. Calls the real models.

Run from the repo root, after pip install -r requirements.txt pytest:
    python -m pytest evals/eval_generate_names.py
Plain pytest skips this file, because its name doesn't start with "test".
"""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import requests

KEY = "OPENROUTER_API_KEY"
ROOT = Path(__file__).resolve().parents[1]


def load_key():
    """Set the key from the root .env when the shell didn't. In a worktree, the main checkout has the .env."""
    if os.environ.get(KEY):
        return
    git_dir = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    for env_file in (ROOT / ".env", Path(git_dir).parent / ".env"):
        if env_file.is_file():
            for line in env_file.read_text().splitlines():
                name, _, value = line.strip().removeprefix("export ").partition("=")
                if name.strip() == KEY:
                    os.environ[KEY] = value.strip().strip("\"'")
                    return


load_key()
import app  # noqa: E402  It reads the key when it is imported.

# Asked apart from "fit": in one question, the judge let generic names through.
COINED = "at least 3 of these contain a coined, playful or metaphorical name, and are more than a plain description"

# Asked of the judge, because a reason can follow a name in too many ways for a pattern: "Crust because bread".
ONLY_NAMES = "every one of these is only a name, and none has its meaning, a reason or a description after it"

CASES = {
    "pet": {
        # A pair tempts the model to nest or group names, which the app can't read.
        "context": "brother and sister kittens, one black and one white, names that go together",
        "count": 10,
        # Leaves room for a pair, such as "Sir Pounce and Lady Purr".
        "max_words": 6,
        "fit": "at least 4 of these are pet names that evoke black, white, or a matching pair, and would not fit just any pet",
    },
    "variable": {
        # Python tempts the model to use snake_case. The prompt asks for camelCase.
        "context": "for my Python script: a counter of the failed login attempts each user made in the last hour",
        "count": 5,
        "max_words": 8,
        # A one-word name fails too: the prompt asks for descriptive names.
        "pattern": r"[a-z][a-z0-9]*([A-Z][a-z0-9]*)+",
        "fit": "at least 3 of these variable names say that the logins failed, not only that there were logins or attempts",
    },
    "project": {
        # A list of features tempts the model to describe the project instead of naming it.
        "context": "a command-line tool that keeps your dotfiles, editor settings and SSH config in sync "
        "across all your laptops and servers, encrypting secrets",
        "count": 5,
        "max_words": 3,
        "fit": "at least 3 of these names evoke what this tool does (syncing, config files, machines, keeping secrets safe), "
        "and would not fit just any software project",
        "also": COINED,
    },
    "company": {
        "context": "we rent electric cargo bikes to families by the month",
        "count": 5,
        # Leaves room for "EcoCycle Family Rentals", which counts as 4.
        "max_words": 5,
        "fit": "at least 3 of these names evoke what this company does (bikes, riding, carrying things, families), "
        "and would not fit just any tech company",
        "also": COINED,
    },
    "company-reasons": {
        "category": "company",
        # Asking for reasons tempts the model to explain the names. The app shows every string as a name.
        "context": "a small sourdough bakery in Utrecht, with a short reason why each name fits",
        "count": 5,
        "max_words": 4,
        "fit": "at least 3 of these names evoke bread, dough or baking",
        "also": ONLY_NAMES,
    },
    "project-no-context": {
        "category": "project",
        # What the app sends when the user only presses the button.
        "context": "",
        "count": 5,
        "max_words": 3,
        "fit": "at least 3 of these sound like names of a software project, and not like names of pets or people, "
        "or like a message to the user",
        "also": COINED,
    },
}

# A dated model, and not the one under test.
JUDGE_MODEL = "openai/gpt-4o-2024-08-06"
JUDGE_PROMPT = """An app suggests names. A user asked it for names for this:
{context}

It suggested:
{names}

Is this statement true? "{statement}"

First write one or two sentences of reasoning. Then write VERDICT: PASS if it is true, or VERDICT: FAIL if it is not, as the last line."""


def raw_reply(log):
    """Return the model's reply from the app's log, or None when there was none."""
    match = re.search(r"LLM raw response: '(.*)'", log, re.DOTALL)
    return match and match[1]


def find_problem(names, case, reply):
    """Say what is wrong with the suggestions, or return None."""
    if names is None:
        return "the reply was not a JSON array of strings, so the user gets random fallback names"
    if len(names) != case["count"]:
        return f"{len(names)} names instead of {case['count']}"
    # The app cuts extra names off, so count them in the reply.
    sent = len(json.loads(reply[reply.index("[") : reply.rindex("]") + 1]))
    if sent != case["count"]:
        return f"the model sent {sent} names instead of {case['count']}"
    if len({name.strip().lower() for name in names}) != len(names):
        return "the same name twice"
    for name in names:
        # Counts the words in "DotfileSyncTool" too.
        words = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)
        if not name.strip() or re.search(r":|\s[-–—(]", name) or len(words) > case["max_words"]:
            return f"not a name: {name!r}"
        if re.fullmatch(r"name\d*", name.strip(), re.IGNORECASE):
            return f"the prompt's own example: {name!r}"
        if not re.fullmatch(case.get("pattern", ".*"), name):
            return f"not camelCase: {name!r}"
    return None


def passes(judge_reply):
    """True only when the judge's reply ends in a clear PASS."""
    return bool(re.search(r"\bVERDICT: PASS\W*$", judge_reply or ""))


def ask_judge(names, case, statement):
    """Return the judge's reply on whether the statement about the names is true."""
    prompt = JUDGE_PROMPT.format(context=case["context"] or "(no details given)", names=json.dumps(names), statement=statement)
    response = requests.post(
        app.OPENROUTER_BASE_URL,
        headers={"Authorization": f"Bearer {app.OPENROUTER_API_KEY}"},
        json={"model": JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 200},
        timeout=60,
    )
    assert response.ok and "choices" in response.json(), f"The judge gave no reply: {response.status_code} {response.text}"
    return response.json()["choices"][0]["message"]["content"]


@pytest.mark.parametrize("case_name", CASES)
def test_names(case_name, record_property, caplog):
    case = CASES[case_name]
    category = case.get("category", case_name)
    record_property("input", f"{category}, {case['count']} names: {case['context']}")
    assert app.OPENROUTER_API_KEY, f"{KEY} is not set, so no model was called"

    with caplog.at_level("INFO", logger=app.app.logger.name):
        names = app.generate_names_with_llm(category, case["context"], case["count"])
    log = "\n".join(caplog.messages)
    record_property("output", log)
    reply = raw_reply(log)
    assert reply, f"The model gave no reply: {log}"

    problem = find_problem(names, case, reply)
    assert problem is None, f"{problem}\n{log}"

    for statement in filter(None, [case["fit"], case.get("also")]):
        verdict = ask_judge(names, case, statement)
        record_property("judge", verdict)
        assert passes(verdict), f"Not true of {names}: {statement}\n{verdict}"
