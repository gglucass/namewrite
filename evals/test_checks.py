"""Tests of the eval's check on made-up results. No model call: `pytest evals/test_checks.py`."""
import pytest

from eval_generate_names import CASE, problem


@pytest.mark.parametrize("names", [
    ["cartTotal", "totalPrice", "cartSum", "orderTotal", "basketTotal"],
    ["grandTotal", "checkoutAmount", "subtotal", "totalDue", "cartAmount"],  # reworded
])
def test_right_answers_pass(names):
    assert problem(names, CASE["count"]) is None


@pytest.mark.parametrize("names", [
    None,  # prose, a caveat around the array, a refusal or a failed call: app.py can't parse it
    [],
    ["cartTotal", "totalPrice", "cartSum", "orderTotal"],  # near miss: one short
    [CASE["context"]],  # the input echoed
    ["cartTotal", "totalPrice", "", "orderTotal", "basketTotal"],
])
def test_wrong_answers_fail(names):
    assert problem(names, CASE["count"]) is not None
