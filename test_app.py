"""Tests of the app with a stand-in for the model. Run: python -m unittest"""
import os
os.environ["EVALSHIP_PRODUCTION_KEY"] = ""  # keeps these made-up calls out of Monitor

import unittest
from unittest import mock

import app


def generate(reply, **body):
    """Post to /api/generate while the model answers `reply`."""
    response = mock.Mock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": reply}}]}
    with mock.patch("app.OPENROUTER_API_KEY", "test"), mock.patch("app.requests.post", return_value=response):
        return app.app.test_client().post("/api/generate", json={"category": "pet", "count": 2, **body})


class GenerateTest(unittest.TestCase):
    def test_reads_a_reply_in_a_code_fence(self):
        for reply in ('["Mochi", "Pip"]', '```json\n["Mochi", "Pip"]\n```', '```\n["Mochi", "Pip"]\n```'):
            data = generate(reply).get_json()
            self.assertEqual((data["suggestions"], data["source"]), (["Mochi", "Pip"], "llm"), reply)

    def test_falls_back_when_the_reply_has_no_names(self):
        for reply in ("[]", "I can't help with that.", "", '{"names": ["Mochi"]}', "```json\n[]\n```"):
            data = generate(reply).get_json()
            self.assertEqual((len(data["suggestions"]), data["source"]), (2, "fallback"), reply)

    def test_keeps_count_between_1_and_10(self):
        for count, expected in ((-1, 1), (0, 1), ("2", 2), (50, 10)):
            self.assertEqual(len(generate("no names", count=count).get_json()["suggestions"]), expected, count)
        for count in ("many", None, [2]):
            self.assertEqual(generate("no names", count=count).status_code, 400, count)


if __name__ == "__main__":
    unittest.main()
