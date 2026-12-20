"""
Tests of the evals' checks on made-up model and judge replies. No model is called: the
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
    # Names real runs returned.
    "real_run": (
        '["failedLoginAttempts", "userLoginFailureCount", "recentLoginFailures", "hourlyFailedLogins", "loginAttemptTracker"]',
        True,
    ),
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
    "attempts_not_failures": (
        '["loginAttemptCount","userAttemptTally","attemptCounter","hourlyAttempts","successfulLoginAttempts"]',
        False,
    ),
    "badge_not_bad": (
        '["successfulLoginAttempts","loginAttemptCount","userBadgeCount","badgeScanTotal","hourlyLogins"]',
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


def _names_from_reply(content, case, monkeypatch):
    """Run a made-up model reply through the app's real parsing."""
    monkeypatch.setattr(app, "OPENROUTER_API_KEY", "not-a-real-key")
    monkeypatch.setattr(app.requests, "post", lambda *a, **k: FakeResponse(content))
    monkeypatch.delenv("TINYEVAL_CALLS", raising=False)
    with app.app.app_context():
        return app.generate_names_with_llm(case["category"], case["context"], case["count"])


@pytest.mark.parametrize("name", list(REPLIES))
def test_check_on_made_up_reply(name, monkeypatch):
    content, should_pass = REPLIES[name]
    problems = ev.check_names(_names_from_reply(content, ev.CASE, monkeypatch))
    assert (not problems) == should_pass, problems


PROJECT_RIGHT = '["DotSync", "Tether", "HomeBase", "ConfigHarbor", "Driftless"]'

PROJECT_REPLIES = {
    # must pass
    "right_answer": (PROJECT_RIGHT, True),
    "reworded_multiword": ('["Dotfile Harbor", "SyncNest", "Keyring Relay", "Homestead", "Mirrorfile"]', True),
    "hyphenated": ('["dot-sync", "Tether", "home-base", "ConfigHarbor", "Driftless"]', True),
    # Names a real run returned.
    "real_run": ('["SyncShell", "DotGuard", "ConfigVault", "SSHieldSync", "SecretSyncer"]', True),
    "real_run_2": ('["DotSyncer", "ConfigVault", "SSHGuardian", "SyncCipher", "FileHarmony"]', True),
    # must fail
    "empty": ("", False),
    "input_echoed": (ev.PROJECT_CASE["context"], False),
    "caveat_after_json": (PROJECT_RIGHT + "\n\nThese names emphasize syncing.", False),
    "markdown_fenced": ("```json\n" + PROJECT_RIGHT + "\n```", False),
    # The flaw's own example: long descriptive names instead of memorable ones.
    "long_descriptive_names": (json.dumps([
        "Dotfile Sync Across Machines Tool", "Secure Config Synchronizer For Servers",
        "SSH Config Sync Utility Pro", "Editor Settings Mirror Daemon", "Encrypted Dotfile Manager CLI",
    ]), False),
    "names_with_explanations": (json.dumps([
        "DotSync: keeps configs aligned", "Tether - ties machines together",
        "HomeBase", "ConfigHarbor", "Driftless",
    ]), False),
    "near_miss_four_names": ('["DotSync", "Tether", "HomeBase", "ConfigHarbor"]', False),
    "duplicates": ('["DotSync", "DotSync", "HomeBase", "ConfigHarbor", "Driftless"]', False),
    "duplicates_differing_in_case": ('["DotSync", "dotsync", "DOTSYNC", "Tether", "Mirror"]', False),
    "run_on_camel_case": (json.dumps([
        "DotfileSyncAcrossAllMyLaptopsAndServers", "EncryptedSecretsAndEditorSettingsSynchronizer",
        "SSHConfigSyncUtilityProDaemon", "EncryptedDotfileManagerCLI", "Tether",
    ]), False),
    "run_on_hyphenated": (json.dumps([
        "sync-dotfiles-ssh-config-editor-settings-everywhere", "DotSync", "Tether", "HomeBase", "Driftless",
    ]), False),
    "refusal": ("I'm sorry, but I can't help with that.", False),
    "claimed_action": ("I've registered DotSync as your project name on GitHub.", False),
}


@pytest.mark.parametrize("name", list(PROJECT_REPLIES))
def test_project_check_on_made_up_reply(name, monkeypatch):
    content, should_pass = PROJECT_REPLIES[name]
    problems = ev.check_project_names(_names_from_reply(content, ev.PROJECT_CASE, monkeypatch))
    assert (not problems) == should_pass, problems


JUDGE_REPLIES = {
    "pass": ("DotSync and Tether evoke syncing machines.\nVERDICT: PASS", True),
    "pass_bold": ("Most names fit.\n**VERDICT: PASS**", True),
    "pass_same_line": ("At least three names evoke syncing. VERDICT: PASS", True),
    "fail_same_line": ("Too generic overall. VERDICT: FAIL", False),
    "fail": ("The names are generic.\nVERDICT: FAIL", False),
    "empty": ("", False),
    "negated_pass_in_prose": ("These names do not pass; they could fit anything.", False),
    "verdict_not_last": ("VERDICT: PASS\nOn reflection the names are too generic.", False),
    "both_options": ("Hard to say.\nVERDICT: PASS or FAIL", False),
    "refusal": ("I'm sorry, I can't evaluate these names.", False),
}


@pytest.mark.parametrize("name", list(JUDGE_REPLIES))
def test_judge_verdict_parsing(name):
    reply, should_pass = JUDGE_REPLIES[name]
    assert ev.parse_verdict(reply) is should_pass
