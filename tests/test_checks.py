"""Tests of the evals' checks on made-up replies. They call no model.

Run: python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "evals")]
from generate_names_eval import all_camel_case, exactly, says_pass  # noqa: E402


class ChecksTest(unittest.TestCase):
    def test_exactly(self):
        for names in (["Milo", "Luna", "Oreo", "Nala", "Simba"], ["Milo & Luna", "Salt & Pepper", "Tom", "Kit", "Bo"]):
            self.assertTrue(exactly(5, names), names)
        for names in (None, [], ["Milo", "Luna"], [""] * 5, ["Milo", "Luna", "Oreo", "Nala", " "], ["Milo"] * 5,
                      ["Milo", "milo ", "Oreo", "Nala", "Simba"], ["a", "b", "c", "d", "e", "f"]):
            self.assertFalse(exactly(5, names), names)
        self.assertFalse(exactly(10, ["Milo", "Luna", "Oreo", "Nala", "Simba"]))

    def test_all_camel_case(self):
        for names in (["cartTotal", "totalPrice"], ["total", "priceWithTax2", "totalCartURL"]):
            self.assertTrue(all_camel_case(names), names)
        for names in (None, [], ["cart_total", "totalPrice"], ["CartTotal"], ["cart total"], ["I can't help with that"], [""]):
            self.assertFalse(all_camel_case(names), names)

    def test_says_pass(self):
        self.assertTrue(says_pass('{"reason": "Four fit, one is vague.", "verdict": "PASS"}'))
        for reply in ("", "PASS", "[]", "null", '{"reason": "PASS", "verdict": "FAIL"}', '{"reason": "All fit."}',
                      '{"reason": "All fit.", "verdict": "PA', "The judge didn't answer: 429"):
            self.assertFalse(says_pass(reply), reply)


if __name__ == "__main__":
    unittest.main()
