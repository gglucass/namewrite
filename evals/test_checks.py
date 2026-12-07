"""Tests of the eval's checks on made-up results. No model call: run with `pytest evals/test_checks.py`."""
import pytest

from eval_generate_names import CASE, problem

COUNT = CASE["count"]


@pytest.mark.parametrize("names", [
    ["cartTotal", "totalPrice", "cartSum", "orderTotal", "basketTotal"],
    ["grandTotal", "checkoutAmount", "cartTotalPrice", "totalDue", "subtotalWithTax"],
])
def test_right_answers_pass(names):
    assert problem(names, COUNT) is None


@pytest.mark.parametrize("names", [
    None,  # prose, a caveat around the array, a refusal or a failed call: app.py can't parse it
    [],
    ["cartTotal", "totalPrice", "cartSum", "orderTotal"],  # near miss: one short
    [CASE["context"]],  # the input echoed
    ["cartTotal", "totalPrice", "", "orderTotal", "basketTotal"],
])
def test_wrong_answers_fail(names):
    assert problem(names, COUNT) is not None
