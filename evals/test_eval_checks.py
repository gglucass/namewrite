"""Tests of the checks in eval_generate_names.py, on made-up replies. Calls no model.

Run from the repo root: python -m pytest evals/test_eval_checks.py
"""

import json

import pytest

import eval_generate_names as ev

RIGHT = {
    "pet": ["Salt and Pepper", "Yin & Yang", "Domino", "Onyx and Pearl", "Ash and Snow",
            "Mr. Ink and Miss Paper", "Luna and Sol", "Oreo", "Raven and Dove", "Coal and Cloud"],
    "variable": ["failedLoginCount", "loginFailuresLastHour", "userFailedLogins", "authFailureCounter", "badLoginCount"],
    "project": ["DotSync", "Tether", "home-base", "Config Harbor", "SSHGuardian"],
    "company": ["CargoCub", "PedalNest", "Family Wheels", "HaulHop", "Bikely"],
}


def wrong_replies(category):
    """Replies that are wrong in every category."""
    right = RIGHT[category]
    return {
        "empty": "",
        "empty list": "[]",
        "request echoed": ev.CASES[category]["context"],
        # The prompt asks for only the array, and the app can't read anything around it.
        "note after the array": json.dumps(right) + "\n\nNote: these all fit your request.",
        "fenced": f"```json\n{json.dumps(right)}\n```",
        "object": json.dumps({"names": right}),
        "refusal": "I'm sorry, but I can't help with that.",
        "refusal in the array": json.dumps(["I'm sorry, but I can't help with that."]),
        "claimed action": "I saved these names to your account: " + json.dumps(right),
        "one name short": json.dumps(right[:-1]),
        "same name in other case": json.dumps(right[:-1] + [right[0].upper()]),
        "blank name": json.dumps(right[:-1] + [" "]),
        "the prompt's example": json.dumps([f"Name{i + 1}" for i in range(len(right))]),
        "explained name": json.dumps(right[:-1] + [f"{right[-1]}: fits your request"]),
    }


WRONG = [(category, label, reply) for category in RIGHT for label, reply in wrong_replies(category).items()] + [
    ("pet", "nested pairs", json.dumps([["Salt", "Pepper"]] * 10)),
    ("variable", "snake_case", json.dumps(RIGHT["variable"][:-1] + ["bad_login_count"])),
    ("variable", "PascalCase", json.dumps(RIGHT["variable"][:-1] + ["BadLoginCount"])),
    ("variable", "no capitals", json.dumps(RIGHT["variable"][:-1] + ["badlogincount"])),
    ("project", "description", json.dumps(RIGHT["project"][:-1] + ["Encrypted Dotfile Manager CLI"])),
    ("project", "run-on", json.dumps(RIGHT["project"][:-1] + ["EncryptedDotfileManagerCLI"])),
]


def find_problem(category, reply, monkeypatch):
    """Send a made-up reply through the app's own parsing, then through the checks."""

    class Response:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": reply}}]}

    monkeypatch.setattr(ev.app, "OPENROUTER_API_KEY", "not-a-key")
    monkeypatch.setattr(ev.requests, "post", lambda *args, **kwargs: Response())
    case = ev.CASES[category]
    return ev.find_problem(ev.app.generate_names_with_llm(category, case["context"], case["count"]), case)


def test_every_category_has_a_case():
    assert set(ev.CASES) == set(RIGHT) == set(ev.app.CATEGORY_PROMPTS)


@pytest.mark.parametrize("category", RIGHT)
def test_right_reply_passes(category, monkeypatch):
    assert find_problem(category, f"\n {json.dumps(RIGHT[category])} \n", monkeypatch) is None


@pytest.mark.parametrize("category, label, reply", WRONG, ids=[f"{c}-{label}" for c, label, _ in WRONG])
def test_wrong_reply_fails(category, label, reply, monkeypatch):
    assert find_problem(category, reply, monkeypatch)


@pytest.mark.parametrize("reply, passed", [
    ("Most names suit two kittens.\nVERDICT: PASS", True),
    ("Most names suit two kittens. **VERDICT: PASS**", True),
    ("The names are generic.\nVERDICT: FAIL", False),
    ("", False),
    (None, False),
    ("These names do not pass.", False),
    ("VERDICT: PASS\nOn reflection, the names are too generic.", False),
    ("Hard to say.\nVERDICT: PASS or FAIL", False),
    ("Not a VERDICT: PASSABLE", False),
])
def test_judge_verdict(reply, passed):
    assert ev.passes(reply) is passed
