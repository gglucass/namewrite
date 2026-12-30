"""Tests of the app's own code around the model call. They call no model."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402


class GenerateTest(unittest.TestCase):
    def generate(self, reply, **body):
        response = mock.Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": reply}}]}
        with mock.patch.dict(os.environ, EVALSHIP_PRODUCTION_KEY=""), mock.patch.object(app, "OPENROUTER_API_KEY", "test"), \
                mock.patch.object(app.requests, "post", return_value=response):
            return app.app.test_client().post("/api/generate", json={"category": "pet", **body})

    def test_reads_a_reply_with_or_without_a_code_fence(self):
        for reply in ('["Milo", "Luna"]', '```json\n["Milo", "Luna"]\n```', '```\n["Milo", "Luna"]\n```\n'):
            data = self.generate(reply, count=2).get_json()
            self.assertEqual((data["suggestions"], data["source"]), (["Milo", "Luna"], "llm"), reply)

    def test_labels_fallback_names_as_fallback(self):
        data = self.generate("[]", count=3).get_json()
        self.assertEqual((len(data["suggestions"]), data["source"]), (3, "fallback"))

    def test_rejects_a_bad_count(self):
        for count in ("5", None, -1, 0, 2.5, True):
            self.assertEqual(self.generate('["Milo"]', count=count).status_code, 400, count)
        self.assertEqual(self.generate('["Milo"]').status_code, 200)
        self.assertEqual(self.generate('["Milo"]', count=50).status_code, 200)


if __name__ == "__main__":
    unittest.main()
