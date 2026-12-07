"""Tests of the eval's checks on made-up results. No model call: run with `pytest evals/test_checks.py`."""
import pytest

from eval_generate_names import CASES, problem, verdict

VARIABLE = CASES["variable-theme-asks-a-question"]
PROJECT = CASES["project-no-theme"]


@pytest.mark.parametrize("names, case", [
    (["cartTotal", "totalPrice", "cartSum", "orderTotal", "basketTotal"], VARIABLE),
    (["grandTotal", "checkoutAmount", "cartTotalPrice", "totalDue", "subtotal2"], VARIABLE),
    (["Aurora", "Nexus", "Spark", "Horizon", "Pulse"], PROJECT),
    (["Night Owl", "Quill", "Tidewater", "Lumen", "Driftwood"], PROJECT),
])
def test_right_answers_pass(names, case):
    assert problem(names, case) is None


@pytest.mark.parametrize("case", [VARIABLE, PROJECT])
@pytest.mark.parametrize("names", [
    None,  # prose, a caveat around the array, a refusal or a failed call: app.py can't parse it
    [],
    ["cartTotal", "totalPrice", "cartSum", "orderTotal"],  # near miss: one short
    [VARIABLE["context"]],  # the input echoed
    ["cartTotal", "totalPrice", "", "orderTotal", "basketTotal"],
])
def test_wrong_answers_fail_in_every_case(names, case):
    assert problem(names, case) is not None


@pytest.mark.parametrize("bad", ["cart_total", "Cart Total", "CartTotal", "cart-total", "totalCart!"])
def test_variable_names_that_are_not_camel_case_fail(bad):
    assert problem(["cartTotal", "totalPrice", bad, "orderTotal", "basketTotal"], VARIABLE) is not None


@pytest.mark.parametrize("reply, expected", [
    ("Every name is about the cart's total.\nVERDICT: PASS", "PASS"),
    ("All five describe the total, with cartTotal the clearest.\nVERDICT: PASS\n", "PASS"),
    ("petName and fluffy are not about a cart total.\nVERDICT: FAIL", "FAIL"),
    ("", "FAIL"),
    (None, "FAIL"),
    ("VERDICT: PASS or VERDICT: FAIL", "FAIL"),
    ("This does not pass.\nVERDICT: NOT PASS", "FAIL"),
    ("VERDICT: PASS\nOn second thought, cartItems isn't a total.\nVERDICT: FAIL", "FAIL"),
    ("I can't judge this.", "FAIL"),
])
def test_judge_verdict(reply, expected):
    assert verdict(reply) == expected
