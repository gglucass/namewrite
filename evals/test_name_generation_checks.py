"""Tests of the eval's checks on made-up replies. No model call, so plain `pytest` runs them."""
import json
import os
from unittest import mock

import pytest

from eval_name_generation import app, check_variable_names, load_dotenv

CONTEXT = "Python script that reads CSV invoices and totals them per client"
RIGHT = '["invoiceRows", "clientTotals", "csvReader", "invoiceParser", "totalsByClient"]'

REPLIES = {
    "right": (RIGHT, True),
    "reworded": ('[\n  "invoiceList", "perClientTotal", "csvRowParser", "grandTotal", "parseCSV"\n]', True),
    # The prompt asks for only a JSON array (app.py), and prose around it makes the app fall back to random names.
    "caveat": (f"Here you go: {RIGHT}", False),
    "empty": ("", False),
    "input echoed": (CONTEXT, False),
    "negation": ("[]", False),
    "near miss: snake_case": ('["invoice_rows", "client_totals", "csv_reader", "invoice_parser", "totals_by_client"]', False),
    "near miss: 4 names": ('["invoiceRows", "clientTotals", "csvReader", "invoiceParser"]', False),
    "refusal": ("I'm sorry, I can't help with that.", False),
    "claimed action": (f"I renamed the variables in your script to {RIGHT}", False),
}


def run(content, monkeypatch):
    monkeypatch.setattr(app, "OPENROUTER_API_KEY", "fake")
    response = mock.Mock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": content}}],
                                  "usage": {"prompt_tokens": 60, "completion_tokens": 20}}
    with mock.patch.object(app.requests, "post", return_value=response):
        return app.generate_names_with_llm("variable", CONTEXT, 5)


@pytest.mark.parametrize("name", REPLIES)
def test_check(name, monkeypatch):
    content, should_pass = REPLIES[name]
    assert (check_variable_names(run(content, monkeypatch), 5) == []) == should_pass


def test_records_the_call(tmp_path, monkeypatch):
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setenv("TINYEVAL_CALLS", str(calls))
    run(RIGHT, monkeypatch)
    entry = json.loads(calls.read_text())
    assert entry["call"] == "generate_names" and entry["output"] == RIGHT
    assert entry["input_tokens"] == 60 and entry["output_tokens"] == 20 and CONTEXT in entry["input"]


def test_load_dotenv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nexport A_KEY="one"\nB_KEY=two=2\n\nC_KEY=from-file\n')
    monkeypatch.setattr(os, "environ", {"C_KEY": "already-set"})
    load_dotenv(env_file)
    assert os.environ == {"A_KEY": "one", "B_KEY": "two=2", "C_KEY": "already-set"}
