import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import api
from agent import RateLimited
from guardrails import RateLimiter
from helpers import FakeClient, call, final, reply

GOOD = {"subject": "Where is my package?", "body": "Order A123 was supposed to arrive.",
        "customer_email": "amina@example.com", "order_id": "A123"}


@pytest.fixture
def http(tmp_path):
    api.app.state.limiter = RateLimiter(100, 60)
    api.app.state.log_path = tmp_path / "requests.jsonl"
    yield TestClient(api.app)
    api.app.state.client_factory = api.default_client_factory


def use(client_or_exc):
    def factory():
        if isinstance(client_or_exc, Exception):
            raise client_or_exc
        return client_or_exc
    api.app.state.client_factory = factory


def shipping_flow():
    return FakeClient([
        reply(tool_calls=[call("c1", "classify_ticket_category", {"text": "package"}),
                          call("c2", "lookup_order_status", {"order_id": "A123"})]),
        final(category="shipping", reply_text="Your order A123 shipped via DHL.", confidence="high"),
    ])


# ---------- happy path ----------
def test_triage_returns_category_reply_and_tool_trace(http):
    use(shipping_flow())
    r = http.post("/triage", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == "shipping" and "DHL" in body["reply"] and body["escalated"] is False
    assert body["tools_used"] == ["classify_ticket_category", "lookup_order_status"]
    assert body["tool_trace"][1]["arguments"] == {"order_id": "A123"}
    assert body["ticket_id"].startswith("API-") and isinstance(body["latency_ms"], int)


def test_request_is_logged_without_ticket_text(http):
    use(shipping_flow())
    http.post("/triage", json={**GOOD, "id": "LOG-1"})
    text = api.app.state.log_path.read_text()
    line = json.loads(text.splitlines()[0])
    assert line["ticket_id"] == "LOG-1" and line["category"] == "shipping" and line["status"] == "ok"
    assert line["tools_called"] == ["classify_ticket_category", "lookup_order_status"]
    assert "package" not in text and "amina" not in text


def test_guardrail_escalation_is_visible_in_the_response(http):
    use(FakeClient([final(category="shipping", reply_text="Delivered on January 1, 2024.")]))
    body = http.post("/triage", json=GOOD).json()
    assert body["escalated"] is True and "no_tools_used" in body["escalation_reasons"]
    assert "January 1, 2024" not in body["reply"]


# ---------- bad requests return clean errors, not crashes ----------
@pytest.mark.parametrize("payload", [
    {}, {"subject": "", "body": ""}, {"subject": "   ", "body": "x"}, {"subject": "x", "body": "  "},
    {"subject": "x"}, {"body": "x"}, {"subject": "x", "body": "y", "customer_email": "not-an-email"},
    {"subject": "x" * 201, "body": "y"}, {"subject": "x", "body": "y" * 5001},
])
def test_invalid_tickets_get_a_clean_422(http, payload):
    use(FakeClient([]))  # the model must never be called for invalid input
    r = http.post("/triage", json=payload)
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "invalid_request" and body["details"]
    assert all({"field", "problem"} <= set(d) for d in body["details"])


def test_empty_body_and_malformed_json_get_a_clean_422(http):
    assert http.post("/triage").status_code == 422
    r = http.post("/triage", content="this is not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["error"] == "invalid_request"


def test_field_names_are_reported(http):
    fields = {d["field"] for d in http.post("/triage", json={"subject": "", "body": ""}).json()["details"]}
    assert fields == {"subject", "body"}


# ---------- failures inside the agent become clear errors ----------
@pytest.mark.parametrize("exc,status,code", [
    (RuntimeError("API error 400: boom"), 502, "upstream_error"),
    (RateLimited("Rate limit reached; the API asks to wait 864s."), 503, "model_rate_limited"),
    (api.NotConfigured("GROQ_API_KEY is missing"), 503, "not_configured"),
    (ValueError("a bug in our code"), 500, "internal_error"),
])
def test_failures_return_json_errors(http, exc, status, code):
    use(exc)
    r = http.post("/triage", json=GOOD)
    assert r.status_code == status and r.json()["error"] == code
    assert "Traceback" not in r.text and r.json()["ticket_id"]
    assert json.loads(api.app.state.log_path.read_text().splitlines()[0])["error"] == code


# ---------- rate limiting ----------
def test_rate_limit_returns_429_with_retry_after(http):
    api.app.state.limiter = RateLimiter(2, 60)
    use(RuntimeError("x"))
    assert http.post("/triage", json=GOOD).status_code == 502
    assert http.post("/triage", json=GOOD).status_code == 502
    r = http.post("/triage", json=GOOD)
    assert r.status_code == 429 and r.json()["error"] == "rate_limited"
    assert int(r.headers["Retry-After"]) >= 1


# ---------- stretch goal: batch ----------
def test_batch_reports_per_ticket_and_total_timing(http):
    use(FakeClient([final(category="other"), final(category="other")]))
    r = http.post("/triage/batch", json={"tickets": [GOOD, GOOD]})
    body = r.json()
    assert r.status_code == 200 and body["count"] == 2 and body["total_latency_ms"] >= 0
    assert all(e["status"] == "ok" and "latency_ms" in e for e in body["results"])


def test_batch_stops_calling_the_model_after_a_rate_limit(http):
    use(RateLimited("Rate limit reached; the API asks to wait 864s."))
    body = http.post("/triage/batch", json={"tickets": [GOOD, GOOD, GOOD]}).json()
    assert [e["status"] for e in body["results"]] == ["error", "skipped", "skipped"]


def test_batch_size_limits(http):
    assert http.post("/triage/batch", json={"tickets": []}).status_code == 422
    assert http.post("/triage/batch", json={"tickets": [GOOD] * 11}).status_code == 422


def test_batch_counts_every_ticket_against_the_rate_limit(http):
    api.app.state.limiter = RateLimiter(3, 60)
    use(RuntimeError("x"))
    assert http.post("/triage/batch", json={"tickets": [GOOD] * 4}).status_code == 429


# ---------- misc ----------
def test_health_and_docs(http):
    assert http.get("/health").json()["status"] == "ok"
    assert http.get("/docs").status_code == 200
