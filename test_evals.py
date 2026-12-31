"""Tests of the evals' own checks on made-up replies. They call no model. Run: python -m unittest"""
import json
import unittest
from unittest import mock

import evals.generate_names_eval as evals

CAMEL = ["lastLoginAt", "userLastLogin", "lastSignInTime", "lastSeenAt", "recentLoginUtc"]
COMPANY = ["CrumbDash", "Flour & Sons", "Daily Loaf", "BakeRoute", "The Oven"]


class ChecksTest(unittest.TestCase):
    def test_five_different_names(self):
        self.assertTrue(evals.five_different(COMPANY))
        for wrong in (None, [], ["CrumbDash"], ["CrumbDash"] * 5, COMPANY[:4] + ["crumbdash "], COMPANY + ["Loafly"]):
            self.assertFalse(evals.five_different(wrong), wrong)

    def test_all_camel_case(self):
        self.assertTrue(evals.all_camel_case(CAMEL))
        for wrong in ("last_login_at", "lastloginat", "LastLoginAt", "last-login-at", "last login at", "LAST_LOGIN", ""):
            self.assertFalse(evals.all_camel_case(CAMEL[:4] + [wrong]), wrong)
        self.assertFalse(evals.all_camel_case(None))

    def test_plain_project_names(self):
        creative = ["PayRoller", "CSVee", "PayStream Exporter", "ExportEase", "Payroll Pipeline"]
        self.assertFalse(evals.has_plain_name(creative))
        for plain in ("Payroll CSV Exporter", "PayExport Pro", "CSVExporter", "payroll_export", "Payroll Export Tool"):
            self.assertTrue(evals.has_plain_name(creative[:4] + [plain]), plain)

    def test_verdict_must_be_a_clear_pass(self):
        for verdict in ("1. fine, OK\n\nPASS", "PASS", "fine\n**PASS**\n"):
            self.assertTrue(evals.passes(verdict), verdict)
        for verdict in ("", "FAIL", "PASS\nFAIL", "This does not PASS", "PASS or FAIL", "All names are OK"):
            self.assertFalse(evals.passes(verdict), verdict)

    def run_cases(self, reply, verdict="PASS", key="test"):
        """Run every eval case with stand-ins for the app's model and the judge. Returns how many failed."""
        def post(url, json, **_):
            content = verdict if json["model"] == evals.JUDGE_MODEL else reply
            return mock.Mock(status_code=200, **{"json.return_value": {"choices": [{"message": {"content": content}}]}})
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(evals.GenerateNamesEval)
        result = unittest.TestResult()
        with mock.patch("app.OPENROUTER_API_KEY", key), mock.patch("requests.post", post), \
                mock.patch.object(evals, "RESULTS", []), mock.patch.object(evals.Path, "write_text"):
            suite.run(result)
        self.assertEqual((result.testsRun, result.errors, result.skipped), (4, [], []))
        return len(result.failures)

    def test_every_case_fails_a_reply_without_usable_names(self):
        self.assertEqual(self.run_cases(json.dumps(CAMEL)), 0)
        for reply in ("", "[]", "I can't help with that.", '["lastLoginAt"]', "holds the last_login_at column"):
            self.assertEqual(self.run_cases(reply), 4, reply)

    def test_every_case_fails_without_a_pass_from_the_judge_or_a_key(self):
        self.assertEqual(self.run_cases(json.dumps(CAMEL), verdict="1. BAD\nFAIL"), 4)
        self.assertEqual(self.run_cases(json.dumps(CAMEL), key=None), 4)


if __name__ == "__main__":
    unittest.main()
