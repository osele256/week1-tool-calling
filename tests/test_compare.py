import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compare_runs import citation_ok, metrics

TICKETS = {
    "A": {"expected_source": "refund_policy.txt", "expect_cannot_confirm": False},
    "B": {"expected_source": None, "expect_cannot_confirm": True},
}


def _r(**kw):
    base = {"id": "A", "category": "billing", "correct": True, "retrieved": True, "retrieved_ids": [],
            "sources": [], "unretrieved_citations": [], "cannot_confirm": False, "reply": "ok",
            "tools_called": ["search_policy_docs"], "hit_cap": False}
    return {**base, **kw}


def test_citation_must_be_retrieved_and_from_the_right_file():
    t = TICKETS["A"]
    assert citation_ok(_r(sources=["refund_policy.txt#1"], retrieved_ids=["refund_policy.txt#1"]), t) is True
    assert citation_ok(_r(sources=["refund_policy.txt#1"], retrieved_ids=[]), t) is False  # fabricated
    assert citation_ok(_r(sources=["billing_policy.txt#1"], retrieved_ids=["billing_policy.txt#1"]), t) is False
    assert citation_ok(_r(), TICKETS["B"]) is None


def test_metrics_exclude_errored_tickets_and_count_problems():
    results = [
        _r(sources=["refund_policy.txt#1"], retrieved_ids=["refund_policy.txt#1"]),
        _r(id="B", category="other", cannot_confirm=True, reply="", tools_called=[], retrieved=False),
        {"id": "C", "error": "Rate limit reached", "category": "unparsed", "correct": False},
    ]
    m = metrics(results, {**TICKETS, "C": {}})
    assert m["tickets completed"] == "2/3" and m["API errors (e.g. rate limit)"] == 1
    assert m["category correct (completed)"] == "2/2"
    assert m["policy tickets with a correct, retrieved citation"] == "1/1"
    assert m["cannot-confirm correct (completed)"] == "2/2"
    assert m["empty replies"] == 1 and m["tickets that used no tool at all"] == 1
