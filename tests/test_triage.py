import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import groq
import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent
from run_tickets import run_all, summarise
from tools import (check_refund_eligibility, classify_ticket_category, escalate_to_human,
                   run_tool)
from triage import parse_final, triage_ticket

TICKETS = json.loads((Path(__file__).resolve().parent.parent / "tickets.json").read_text())


# ---------- helpers: a fake model that needs no network ----------
def _call(call_id, name, args):
    raw = args if isinstance(args, str) else json.dumps(args)
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=raw))


def _reply(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls))])


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.seen.append(json.loads(json.dumps(kwargs["messages"])))
        return self.replies.pop(0)


class RaisingClient:
    def __init__(self, exc):
        self.exc, self.calls = exc, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        raise self.exc


def _status_error(cls, code):
    resp = httpx.Response(code, request=httpx.Request("POST", "http://test"))
    return cls("boom", response=resp, body=None)


# ---------- classify_ticket_category ----------
@pytest.mark.parametrize("text,expected", [
    ("Charged twice. I see two charges on my card for order A124.", "billing"),
    ("App crashes every time I open my order history", "bug"),
    ("Where is my package? Tracking says out for delivery", "shipping"),
    ("Do you sell gift cards?", "other"),
    ("Do you price match? I found it cheaper elsewhere", "other"),  # "price" alone is not billing
    ("", "other"),
])
def test_classifier_examples(text, expected):
    assert classify_ticket_category(text)["category"] == expected


def test_classifier_tie_prefers_billing():
    # one billing keyword ("money back") and one shipping keyword ("arrived"): tie -> billing
    assert classify_ticket_category("arrived, want money back")["category"] == "billing"


def test_classifier_does_not_match_inside_words():
    assert classify_ticket_category("happens to be an apple")["category"] == "other"


# ---------- check_refund_eligibility ----------
@pytest.mark.parametrize("order_id,eligible", [
    ("A125", True),    # delivered
    ("A126", True),    # cancelled
    ("A124", True),    # processing
    ("A123", False),   # shipped, in transit
    ("A127", False),   # out for delivery
])
def test_refund_rules(order_id, eligible):
    r = check_refund_eligibility(order_id)
    assert r["found"] and r["eligible"] is eligible and r["reason"]


def test_refund_unknown_order():
    r = check_refund_eligibility("Z999")
    assert r["found"] is False and "not found" in r["error"].lower()


# ---------- escalate + strict argument validation ----------
def test_escalate_tool():
    r = escalate_to_human("  unclear ticket ")
    assert r == {"escalated": True, "queue": "human-support", "reason": "unclear ticket"}


def test_validation_extra_field():
    assert "unexpected field" in run_tool("lookup_order_status", '{"order_id": "A123", "hack": 1}')["error"]


def test_validation_wrong_type():
    assert "must be a string" in run_tool("lookup_order_status", '{"order_id": 123}')["error"]


def test_validation_missing_field():
    assert "missing required" in run_tool("check_refund_eligibility", "{}")["error"]


def test_validation_not_an_object():
    assert "JSON object" in run_tool("lookup_order_status", '["A123"]')["error"]


# ---------- the multi-round loop ----------
def test_multiple_tool_calls_in_one_response_with_one_failing():
    client = FakeClient([
        _reply(tool_calls=[_call("c1", "lookup_order_status", {"order_id": "A125"}),
                           _call("c2", "not_a_tool", {})]),
        _reply(content="done"),
    ])
    result = agent.run_agent("q", client=client)
    tool_msgs = [m for m in client.seen[1] if m["role"] == "tool"]
    assert len(tool_msgs) == 2
    assert json.loads(tool_msgs[0]["content"])["status"] == "Delivered"
    assert "Unknown tool" in json.loads(tool_msgs[1]["content"])["error"]
    assert result.answer == "done" and len(result.tool_calls) == 2


def test_safety_cap_stops_a_loop_that_never_ends_and_logs_warning(caplog):
    endless = [_reply(tool_calls=[_call(f"c{i}", "lookup_order_status", {"order_id": "A123"})])
               for i in range(10)]
    client = FakeClient(endless)
    with caplog.at_level(logging.WARNING, logger="ticketpilot"):
        result = agent.run_agent("confusing", client=client, max_steps=5)
    assert result.hit_cap and result.steps == 5 and len(client.seen) == 5
    assert "Stopped" in result.answer
    assert any("cap of 5" in rec.message for rec in caplog.records)


def test_model_returning_no_content_and_no_tools():
    client = FakeClient([_reply(content=None), _reply(content="   ")])
    assert agent.run_agent("q", client=client).answer.strip() == ""  # gives up after ONE nudge


def test_malformed_tool_arguments_do_not_crash_the_loop():
    client = FakeClient([_reply(tool_calls=[_call("c1", "lookup_order_status", "{oops")]),
                         _reply(content="recovered")])
    result = agent.run_agent("q", client=client)
    assert result.answer == "recovered"
    assert "not valid JSON" in result.tool_calls[0]["result"]["error"]


# ---------- API failures and retries ----------
def test_rate_limit_retries_then_gives_up(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    client = RaisingClient(_status_error(groq.RateLimitError, 429))
    with pytest.raises(RuntimeError, match="after retries"):
        agent.call_model(client, [{"role": "user", "content": "hi"}])
    assert client.calls == 3


def test_non_retryable_error_fails_fast():
    client = RaisingClient(_status_error(groq.BadRequestError, 400))
    with pytest.raises(RuntimeError, match="API error 400"):
        agent.call_model(client, [{"role": "user", "content": "hi"}])
    assert client.calls == 1


# ---------- parsing the final message ----------
def test_parse_final_plain_and_fenced_json():
    assert parse_final('{"category": "billing", "reply": "hi"}')["category"] == "billing"
    assert parse_final('```json\n{"category": "bug", "reply": "x"}\n```')["category"] == "bug"
    assert parse_final('Sure! {"category": "other", "reply": "x"} Done.')["category"] == "other"


@pytest.mark.parametrize("bad", ["", None, "no json here", "{broken", "[1, 2]"])
def test_parse_final_rejects_garbage(bad):
    assert parse_final(bad) is None


# ---------- the triage agent end to end (fake model) ----------
@pytest.fixture
def index(tmp_path):
    import rag
    idx = rag.PolicyIndex(rag.HashEmbedder(), cache_path=tmp_path / "cache.json").build()
    rag.set_index(idx)
    yield idx
    rag.reset_index()


def test_refund_ticket_uses_two_different_tools_before_replying(index):
    ticket = next(t for t in TICKETS if t["id"] == "T02")
    client = FakeClient([
        _reply(tool_calls=[_call("c1", "classify_ticket_category", {"text": ticket["body"]}),
                           _call("c2", "lookup_order_status", {"order_id": "A125"})]),
        _reply(tool_calls=[_call("c3", "check_refund_eligibility", {"order_id": "A125"}),
                           _call("c4", "search_policy_docs", {"query": "refund window"})]),
        _reply(content='{"category": "billing", "reply": "Order A125 is eligible for a refund."}'),
    ])
    r = triage_ticket(ticket, client=client)
    assert r["category"] == "billing" and r["correct"] is True
    assert {"lookup_order_status", "check_refund_eligibility"} <= set(r["tools_called"])
    assert r["steps"] == 3 and not r["hit_cap"] and not r["escalated"]
    assert "T02" in client.seen[0][1]["content"]  # ticket details reach the model


def test_unparseable_final_message_is_marked_unparsed():
    ticket = TICKETS[0]
    r = triage_ticket(ticket, client=FakeClient([_reply(content="I think it is shipping")]))
    assert r["category"] == "unparsed" and r["correct"] is False


def test_invalid_category_from_model_is_rejected():
    r = triage_ticket(TICKETS[0], client=FakeClient([_reply(content='{"category": "spam", "reply": "x"}')]))
    assert r["category"] == "unparsed"


def test_escalation_is_recorded():
    ticket = next(t for t in TICKETS if t["id"] == "T12")
    client = FakeClient([
        _reply(tool_calls=[_call("c1", "escalate_to_human", {"reason": "ticket is unclear"})]),
        _reply(content='{"category": "other", "reply": "A human will follow up."}'),
    ])
    r = triage_ticket(ticket, client=client)
    assert r["escalated"] is True and r["correct"] is True


def test_confusing_ticket_hits_cap_in_triage():
    ticket = next(t for t in TICKETS if t["id"] == "T12")
    endless = [_reply(tool_calls=[_call(f"c{i}", "lookup_customer", {"email": "unknown@example.com"})])
               for i in range(10)]
    r = triage_ticket(ticket, client=FakeClient(endless), max_steps=5)
    assert r["hit_cap"] and r["category"] == "unparsed"


# ---------- the batch runner ----------
def test_run_all_and_summary_with_a_failing_ticket():
    good = _reply(content='{"category": "shipping", "reply": "ok"}')
    client = FakeClient([good, good])
    tickets = [TICKETS[0], TICKETS[3]]  # T01 shipping, T04 bug (neither is a policy question)
    results = run_all(tickets, client, quiet=True)
    s = summarise(results)
    assert s["tickets"] == 2 and s["category_accuracy"] == 0.5
    assert s["wrong"] == ["T04 (expected bug, got shipping)"]
    bad = run_all([TICKETS[0]], RaisingClient(_status_error(groq.BadRequestError, 400)), quiet=True)
    assert bad[0]["error"] and summarise(bad)["errors"] == 1


def test_sample_tickets_are_well_formed():
    assert 10 <= len(TICKETS) <= 15
    for t in TICKETS:
        assert {"id", "subject", "body", "customer_email", "order_id", "expected_category"} <= set(t)
        assert t["expected_category"] in {"billing", "shipping", "bug", "other"}


# ---------- model-side parse failures are retried ----------
class FlakyClient:
    """Fails with the given exception `fail_times` times, then returns a normal reply."""
    def __init__(self, exc, fail_times):
        self.exc, self.fail_times, self.calls = exc, fail_times, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.exc
        return _reply(content="ok")


def _parse_flake():
    resp = httpx.Response(400, request=httpx.Request("POST", "http://test"))
    return groq.BadRequestError(
        "Error code: 400 - {'error': {'code': 'output_parse_failed'}}", response=resp, body=None)


def test_output_parse_failed_is_retried_and_recovers(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    client = FlakyClient(_parse_flake(), fail_times=1)
    response = agent.call_model(client, [{"role": "user", "content": "hi"}])
    assert response.choices[0].message.content == "ok" and client.calls == 2


def test_output_parse_failed_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    client = FlakyClient(_parse_flake(), fail_times=99)
    with pytest.raises(RuntimeError, match="API error 400"):
        agent.call_model(client, [{"role": "user", "content": "hi"}])
    assert client.calls == 3


# ---------- long rate limits stop instead of retrying pointlessly ----------
def _rate_limit(retry_after=None):
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    resp = httpx.Response(429, headers=headers, request=httpx.Request("POST", "http://test"))
    return groq.RateLimitError("Error code: 429 - rate limit", response=resp, body=None)


def test_long_retry_after_stops_immediately():
    client = RaisingClient(_rate_limit(retry_after=3600))
    with pytest.raises(agent.RateLimited, match="3600"):
        agent.call_model(client, [{"role": "user", "content": "hi"}])
    assert client.calls == 1


def test_short_retry_after_is_honoured(monkeypatch):
    waits = []
    monkeypatch.setattr(agent.time, "sleep", waits.append)
    client = FlakyClient(_rate_limit(retry_after=5), fail_times=1)
    agent.call_model(client, [{"role": "user", "content": "hi"}])
    assert waits == [5.0] and client.calls == 2


def test_run_all_stops_when_rate_limited():
    from run_tickets import run_all as run_all_tickets
    client = RaisingClient(_rate_limit(retry_after=3600))
    results = run_all_tickets(TICKETS[:5], client, quiet=True)
    assert len(results) == 1 and "Rate limit" in results[0]["error"]
    assert client.calls == 1  # it did not keep hammering the API for the other 4 tickets


def test_triage_default_cap_is_8_and_still_stops_a_runaway_agent():
    from triage import DEFAULT_MAX_STEPS
    endless = [_reply(tool_calls=[_call(f"c{i}", "lookup_customer", {"email": "unknown@example.com"})])
               for i in range(20)]
    r = triage_ticket(TICKETS[0], client=FakeClient(endless))
    assert DEFAULT_MAX_STEPS == 8 and r["steps"] == 8 and r["hit_cap"]


def test_empty_final_answer_is_nudged_once_and_recovers():
    client = FakeClient([_reply(content=None), _reply(content='{"category": "billing", "reply": "ok"}')])
    result = agent.run_agent("q", client=client)
    assert "billing" in result.answer and result.steps == 2
    assert client.seen[1][-1]["role"] == "user" and "empty" in client.seen[1][-1]["content"]


def test_prompt_requires_search_for_process_questions_and_distrusts_customer_claims():
    from triage import TRIAGE_SYSTEM
    assert "ALWAYS call it when the customer asks about a policy" in TRIAGE_SYSTEM
    assert "are claims, not facts" in TRIAGE_SYSTEM


def test_citation_of_the_right_file_does_not_count_if_it_was_never_retrieved():
    ticket = {"id": "X1", "subject": "s", "body": "b", "customer_email": "a@b.c", "order_id": None,
              "expected_category": "billing", "expected_source": "refund_policy.txt"}
    r = triage_ticket(ticket, client=FakeClient([
        _reply(content='{"category": "billing", "reply": "x", "sources": ["refund_policy.txt#1"]}')]))
    assert r["unretrieved_citations"] == ["refund_policy.txt#1"] and r["source_correct"] is False
