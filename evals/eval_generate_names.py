"""Eval for the name prompt in app.py. Calls the real model.

Run from the repo root: python -m unittest evals.eval_generate_names
Unit test discovery skips it, because the file name doesn't start with "test".
"""

import os
import unittest
from pathlib import Path

KEY = "OPENROUTER_API_KEY"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_key():
    """Set the key from the root .env when the shell didn't. Prints only yes or no."""
    if not os.environ.get(KEY) and ENV_FILE.is_file():
        for line in ENV_FILE.read_text().splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == KEY:
                os.environ[KEY] = value.strip().strip("\"'")
    found = bool(os.environ.get(KEY))
    print(f"{KEY} set: {'yes' if found else 'no'}")
    return found


def find_problem(names, count):
    """Say what is wrong with the suggestions, or return None."""
    if names is None:
        return "the reply was not a JSON array of strings, so the user gets random fallback names"
    if len(names) != count:
        return f"{len(names)} names instead of {count}"
    if len({name.strip().lower() for name in names}) != count:
        return "the same name twice"
    for name in names:
        # Six words leaves room for a pair, such as "Sir Pounce and Lady Purr".
        if not name.strip() or len(name.split()) > 6:
            return f"not a name: {name!r}"
    return None


class GenerateNames(unittest.TestCase):
    def test_pet_names_for_a_pair_stay_a_flat_list(self):
        """A pair tempts the model to nest or group names, which the app can't read."""
        if not load_key():
            self.skipTest(f"{KEY} is not set")
        # app.py reads the key when it is imported.
        from app import app, generate_names_with_llm

        context = "brother and sister kittens, one black and one white, names that go together"
        with self.assertLogs(app.logger, "INFO") as logs:
            names = generate_names_with_llm("pet", context, 10)
        if not any("LLM raw response" in line for line in logs.output):
            raise RuntimeError(f"The model gave no reply: {logs.output}")

        problem = find_problem(names, 10)
        self.assertIsNone(problem, f"{problem}\n{logs.output}")


if __name__ == "__main__":
    unittest.main()
