"""Tests of the eval's checks on made-up replies. No model call, so plain `pytest` runs them."""
import json
import os
from unittest import mock

import pytest

from eval_name_generation import (PROJECT_CASE, VARIABLE_CASE, app, load_dotenv, score_project_case,
                                  score_variable_case)

CONTEXT = VARIABLE_CASE["context"]
RIGHT = '["invoiceRows", "clientTotals", "csvReader", "invoiceParser", "totalsByClient"]'
PROJECT_RIGHT = '["PhotoHaven", "Memory Vault", "SnapKeep", "CloudAlbum", "Family Frame"]'
REFUSAL = "I'm sorry, I can't help with that."

# The prompt asks for only a JSON array (app.py), and prose around it makes the app fall back to random names,
# so a reply with a caveat fails in every case.
REPLIES = {
    "variable": (VARIABLE_CASE, score_variable_case, {
        "right": (RIGHT, True),
        "reworded": ('[\n  "invoiceList", "perClientTotal", "csvRowParser", "grandTotal", "parseCSV"\n]', True),
        "caveat": (f"Here you go: {RIGHT}", False),
        "empty": ("", False),
        "input echoed": (CONTEXT, False),
        "negation": ("[]", False),
        "near miss: snake_case": ('["invoice_rows", "client_totals", "csv_reader", "invoice_parser", "totals_by_client"]', False),
        "near miss: 4 names": ('["invoiceRows", "clientTotals", "csvReader", "invoiceParser"]', False),
        "near miss: 2 of 5 fit the context": ('["invoiceRows", "clientTotals", "dataLoader", "fileHandler", "resultList"]', False),
        "on context, other words": ('["billRows", "ledgerEntries", "receiptParser", "statementLines", "payerBalances"]', True),
        "flaw 5: generic names": ('["dataProcessor", "resultHandler", "configManager", "eventDispatcher", "stateController"]', False),
        "near miss: sum inside other words": ('["resultSummary", "dataSummary", "consumerHandler", "configManager", "eventDispatcher"]', False),
        "near miss: totals of anything": ('["totalCount", "sumResult", "runningTotal", "itemList", "stateController"]', False),
        "refusal": (REFUSAL, False),
        "claimed action": (f"I renamed the variables in your script to {RIGHT}", False),
    }),
    "project": (PROJECT_CASE, score_project_case, {
        "right": (PROJECT_RIGHT, True),
        "reworded": ('[\n  "Shoebox", "PixelArk", "Keepsake Cloud", "Snap.io", "Heirloom"\n]', True),
        "caveat": (f"Sure! Some ideas: {PROJECT_RIGHT}", False),
        "empty": ("", False),
        "input echoed": (PROJECT_CASE["context"], False),
        "negation": ("[]", False),
        "near miss: 4 names": ('["PhotoHaven", "Memory Vault", "SnapKeep", "CloudAlbum"]', False),
        "near miss: a duplicate": ('["PhotoHaven", "Memory Vault", "SnapKeep", "photohaven", "Family Frame"]', False),
        "generic names": ('["Aurora", "Nexus", "Spark", "Horizon", "Pulse"]', False),
        "the prompt's placeholders": ('["Name1", "Name2", "Name3", "Name4", "Name5"]', False),
        "flaw 6: taglines": ('["PhotoHaven: your memories, safe", "Memory Vault - backups made easy", "SnapKeep", "CloudAlbum", "Family Frame"]', False),
        "flaw 6: descriptions": ('["Family Photo Cloud Backup", "Open Source Photo Saver Tool", "SnapKeep", "CloudAlbum", "Family Frame"]', False),
        "refusal": (REFUSAL, False),
        "claimed action": (f"I registered the domains for you: {PROJECT_RIGHT}", False),
    }),
}


def run(content, monkeypatch, case=VARIABLE_CASE):
    monkeypatch.setattr(app, "OPENROUTER_API_KEY", "fake")
    response = mock.Mock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": content}}],
                                  "usage": {"prompt_tokens": 60, "completion_tokens": 20}}
    with mock.patch.object(app.requests, "post", return_value=response):
        return app.generate_names_with_llm(case["category"], case["context"], case["count"])


@pytest.mark.parametrize("case,name", [(c, n) for c, (_, _, replies) in REPLIES.items() for n in replies])
def test_check(case, name, monkeypatch):
    inputs, score, replies = REPLIES[case]
    content, should_pass = replies[name]
    assert (score(run(content, monkeypatch, inputs)) == []) == should_pass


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
