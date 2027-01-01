"""One entry point for triage: agent + guardrails. The API and evaluate.py both call run_triage(),
so the eval tests the real code path, not a copy of it."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from guardrails import SAFE_REPLY, check_input, check_output
from tools import run_tool
from triage import CATEGORIES, triage_ticket

ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "logs" / "requests.jsonl"


def _blank_result(ticket: dict) -> dict:
    """Result shape for a ticket that was blocked before the model was called."""
    return {"id": ticket["id"], "subject": ticket["subject"], "expected": ticket.get("expected_category"),
            "category": "other", "correct": None, "tools_called": [], "reply": "", "steps": 0,
            "hit_cap": False, "escalated": False, "retrieved": False, "retrieved_ids": [], "sources": [],
            "unretrieved_citations": [], "cannot_confirm": False, "source_correct": None,
            "cannot_confirm_correct": None, "confidence": "unknown", "tool_trace": []}


def force_escalation(result: dict, reasons: list) -> dict:
    """Replace the agent's reply with a safe hand-off and really call escalate_to_human."""
    reason_text = "Guardrail: " + ", ".join(reasons)
    outcome = run_tool("escalate_to_human", json.dumps({"reason": reason_text}))
    out = dict(result)
    out["original_reply"] = out.get("reply", "")
    out["reply"] = SAFE_REPLY
    out["escalated"] = True
    out["escalation_reasons"] = list(reasons)
    out["escalation"] = outcome
    out["tools_called"] = list(out.get("tools_called", [])) + ["escalate_to_human"]
    out["tool_trace"] = list(out.get("tool_trace", [])) + [
        {"name": "escalate_to_human", "arguments": {"reason": reason_text}, "source": "guardrail"}]
    if out.get("category") not in CATEGORIES:
        out["category"] = "other"
    if out.get("expected"):
        out["correct"] = out["category"] == out["expected"]
    return out


def run_triage(ticket: dict, client=None, max_steps=None) -> dict:
    started = time.perf_counter()
    reasons = check_input(ticket)
    if reasons:  # blocked up front: the model is never called
        result = _blank_result(ticket)
    else:
        result = triage_ticket(ticket, client=client, max_steps=max_steps)
        reasons = check_output(ticket, result)
    result = dict(result)
    result.setdefault("escalation_reasons", [])
    if reasons:
        result = force_escalation(result, reasons)
    result["latency_ms"] = round((time.perf_counter() - started) * 1000)
    return result


def log_request(path, *, ticket_id, status, result=None, error=None, latency_ms=None) -> None:
    """Append one JSON line per request. Ticket text is deliberately NOT logged."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ticket_id": ticket_id,
        "status": status,
        "category": result.get("category") if result else None,
        "tools_called": result.get("tools_called", []) if result else [],
        "escalated": result.get("escalated") if result else None,
        "guardrails": result.get("escalation_reasons", []) if result else [],
        "latency_ms": latency_ms if latency_ms is not None else (result or {}).get("latency_ms"),
        "error": error,
    }
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        pass  # logging must never break a request
