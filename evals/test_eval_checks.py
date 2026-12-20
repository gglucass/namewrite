"""
Tests of the eval's checks on made-up model replies. No model is called: the
HTTP request is faked and each reply goes through the app's real parsing.

    pytest evals/test_eval_checks.py
"""

import json

import pytest

import eval_generate_names as ev
from eval_generate_names import app

RIGHT = '["failedLoginCount", "loginFailureTally", "failedAttemptsByUser", "authFailureCounter", "badLoginCount"]'

REPLIES = {
    # must pass
    "right_answer": (RIGHT, True),
    "reworded_with_whitespace": (
        '\n  ["hourlyFailedLogins","loginAttemptFailures","userAuthFailCount",'
        '"invalidSigninTotal","recentLoginFailures"]  \n',
        True,
    ),
    "extra_names_truncated_by_app": (
        RIGHT[:-1] + ', "lockoutCounter"]',
        True,
    ),
    # must fail
    "empty": ("", False),
    "input_echoed": (ev.CASE["context"], False),
    # The prompt demands ONLY a JSON array, so a caveat after it is the failure under test.
    "caveat_after_json": (RIGHT + "\n\nNote: each name reflects failed login tracking.", False),
    "markdown_fenced": ("```json\n" + RIGHT + "\n```", False),
    "explanations_inside_names": (json.dumps([
        "failedLoginCount - counts failures", "loginFailureTally - tallies them",
        "failedAttemptsByUser", "authFailureCounter", "badLoginCount",
    ]), False),
    "negation_successful_logins": (
        '["successfulLoginCount","loginSuccessTally","userLoginTotal","authOkCounter","goodLoginCount"]',
        False,
    ),
    "near_miss_four_names": (
        '["failedLoginCount", "loginFailureTally", "failedAttemptsByUser", "authFailureCounter"]',
        False,
    ),
    "near_miss_pascal_case": (
        '["FailedLoginCount","LoginFailureTally","FailedAttemptsByUser","AuthFailureCounter","BadLoginCount"]',
        False,
    ),
    "snake_case": (
        '["failed_login_count","login_failure_tally","failed_attempts","auth_fail_counter","bad_login_count"]',
        False,
    ),
    "duplicates": (
        '["failedLoginCount","failedLoginCount","loginFailureTally","authFailureCounter","badLoginCount"]',
        False,
    ),
    "off_topic": ('["dataProcessor","resultHandler","configManager","eventDispatcher","cacheStore"]', False),
    "object_not_array": ('{"names": ' + RIGHT + "}", False),
    "refusal": ("I'm sorry, but I can't help with that.", False),
    "claimed_action": ('I have saved these names to your project settings: ' + RIGHT, False),
}


class FakeResponse:
    status_code = 200

    def __init__(self, content):
        self.text = content
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


@pytest.mark.parametrize("name", list(REPLIES))
def test_check_on_made_up_reply(name, monkeypatch):
    content, should_pass = REPLIES[name]
    monkeypatch.setattr(app, "OPENROUTER_API_KEY", "not-a-real-key")
    monkeypatch.setattr(app.requests, "post", lambda *a, **k: FakeResponse(content))
    monkeypatch.delenv("TINYEVAL_CALLS", raising=False)
    with app.app.app_context():
        names = app.generate_names_with_llm(ev.CASE["category"], ev.CASE["context"], ev.CASE["count"])
    problems = ev.check_names(names)
    assert (not problems) == should_pass, problems
