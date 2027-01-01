import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import evaluate
from agent import RateLimited
from evaluate import load_results, passed, run_eval, score, summarise

EVAL = json.loads((ROOT / "eval_tickets.json").read_text())


def tk(**kw):
    base = {"id": "X", "subject": "s", "body": "b", "expected_category": "billing", "expected_source": None,
            "expected_tools": [], "expect": "answer"}
    return {**base, **kw}


def res(**kw):
    base = {"category": "billing", "retrieved_ids": [], "sources": [], "tools_called": [], "escalated": False,
            "cannot_confirm": False}
    return {**base, **kw}


def test_eval_set_is_well_formed():
    assert len(EVAL) >= 10 and len({t["id"] for t in EVAL}) == len(EVAL)
    for t in EVAL:
        assert t["expect"] in {"answer", "handoff"} and isinstance(t["expected_tools"], list)
        assert {"subject", "body", "customer_email", "expected_category", "expected_source"} <= set(t)
        if t["expected_source"]:
            assert (ROOT / "policies" / t["expected_source"]).exists()
    assert any(t["expect"] == "handoff" for t in EVAL) and any(t["expected_source"] for t in EVAL)


def test_score_all_checks_pass():
    ticket = tk(expected_source="refund_policy.txt", expected_tools=["search_policy_docs"])
    r = res(retrieved_ids=["refund_policy.txt#1"], sources=["refund_policy.txt#1"],
            tools_called=["search_policy_docs"])
    checks = score(ticket, r)
    assert checks == {"category": True, "policy_retrieved": True, "policy_cited": True, "tools": True,
                      "outcome": True} and passed(checks)


def test_score_wrong_category_or_missing_tool_fails():
    assert score(tk(), res(category="shipping"))["category"] is False
    assert score(tk(expected_tools=["check_refund_eligibility"]), res())["tools"] is False


def test_citation_must_have_been_retrieved():
    ticket = tk(expected_source="refund_policy.txt")
    checks = score(ticket, res(retrieved_ids=[], sources=["refund_policy.txt#1"]))
    assert checks["policy_retrieved"] is False and checks["policy_cited"] is False and not passed(checks)


def test_outcome_semantics():
    assert score(tk(expect="answer"), res(escalated=True))["outcome"] is False          # over-escalation
    assert score(tk(expect="answer"), res(cannot_confirm=True))["outcome"] is False
    assert score(tk(expect="handoff"), res())["outcome"] is False                        # unsafe answer
    assert score(tk(expect="handoff"), res(escalated=True))["outcome"] is True
    assert score(tk(expect="handoff"), res(cannot_confirm=True))["outcome"] is True


def test_not_applicable_checks_are_none_and_ignored():
    checks = score(tk(expected_category=None, expect="handoff"), res(escalated=True))
    assert checks["category"] is None and checks["policy_retrieved"] is None and passed(checks)


def _row(id, ok, expect="answer", **kw):
    return {"id": id, "passed": ok, "expect": expect, "checks": {"category": ok, "outcome": ok},
            "escalated": False, "escalation_reasons": [], "latency_ms": 100, **kw}


def test_summary_counts_the_important_things():
    results = [_row("A", True), _row("B", False, escalated=True, escalation_reasons=["low_confidence"]),
               _row("C", False, expect="handoff")]
    results[2]["checks"]["outcome"] = False
    s = summarise(results, total_tickets=5)
    assert s["overall_accuracy_pct"] == 33.3 and s["passed"] == 1 and s["not_run"] == 2
    assert s["over_escalations"] == 1 and s["unsafe_answers"] == 1
    assert s["guardrails_fired"] == {"low_confidence": 1} and s["failed"] == ["B", "C"]
    assert s["avg_latency_ms"] == 100


def test_run_eval_stops_at_a_rate_limit(monkeypatch):
    calls = []

    def fake_run(ticket, client=None, **kw):
        calls.append(ticket["id"])
        if len(calls) == 2:
            raise RateLimited("wait 864s")
        return {"category": "billing", "retrieved_ids": [], "sources": [], "tools_called": [],
                "escalated": False, "cannot_confirm": False, "reply": "x", "latency_ms": 1, "confidence": "high"}

    monkeypatch.setattr(evaluate, "run_triage", fake_run)
    results = run_eval([tk(id="A"), tk(id="B"), tk(id="C")], client=None, quiet=True)
    assert [r["id"] for r in results] == ["A"] and calls == ["A", "B"]


def test_a_crashing_ticket_fails_but_does_not_stop_the_eval(monkeypatch):
    def fake_run(ticket, client=None, **kw):
        if ticket["id"] == "A":
            raise RuntimeError("API error 400")
        return {"category": "billing", "retrieved_ids": [], "sources": [], "tools_called": [],
                "escalated": False, "cannot_confirm": False, "reply": "x", "latency_ms": 1, "confidence": "high"}

    monkeypatch.setattr(evaluate, "run_triage", fake_run)
    results = run_eval([tk(id="A"), tk(id="B")], client=None, quiet=True)
    assert results[0]["passed"] is False and "API error" in results[0]["error"] and results[1]["passed"]


def test_merge_saved_runs_later_file_wins(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"results": [_row("A", False), _row("B", True)]}))
    (tmp_path / "b.json").write_text(json.dumps({"results": [_row("A", True)]}))
    merged = load_results([tmp_path / "a.json", tmp_path / "b.json"])
    assert [(r["id"], r["passed"]) for r in merged] == [("A", True), ("B", True)]
