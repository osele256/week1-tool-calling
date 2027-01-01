"""TicketPilot HTTP API.

    uvicorn api:app --port 8000        then open http://127.0.0.1:8000/docs

The endpoints are thin: they validate input, call service.run_triage() (the same function
evaluate.py uses), and turn every failure into a clear JSON error instead of a crash.
"""
import logging
import math
import os
import re
import time
import uuid
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from agent import MODEL, RateLimited, make_client
from guardrails import RateLimiter
from service import LOG_PATH, log_request, run_triage

logger = logging.getLogger("ticketpilot.api")


# ------------------------------------------------------------------ request / response models
class TicketIn(BaseModel):
    id: Optional[str] = Field(default=None, max_length=64)
    subject: str = Field(max_length=200)
    body: str = Field(max_length=5000)
    customer_email: Optional[str] = Field(default=None, max_length=254)
    order_id: Optional[str] = Field(default=None, max_length=32)

    @field_validator("subject", "body")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("customer_email")
    @classmethod
    def email_shape(cls, value):
        value = (value or "").strip()
        if not value:
            return None
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError("must look like an email address")
        return value

    @field_validator("order_id", "id")
    @classmethod
    def blank_to_none(cls, value):
        value = (value or "").strip()
        return value or None

    def to_ticket(self) -> dict:
        return {"id": self.id or f"API-{uuid.uuid4().hex[:8]}", "subject": self.subject,
                "body": self.body, "customer_email": self.customer_email or "unknown@example.com",
                "order_id": self.order_id}


class BatchIn(BaseModel):
    tickets: list[TicketIn] = Field(min_length=1, max_length=10)


class TriageOut(BaseModel):
    ticket_id: str
    category: str
    reply: str
    escalated: bool
    escalation_reasons: list[str]
    confidence: str
    cannot_confirm: bool
    sources: list[str]
    tools_used: list[str]
    tool_trace: list[dict]
    latency_ms: int


def to_output(result: dict) -> dict:
    return {"ticket_id": result["id"], "category": result["category"], "reply": result["reply"],
            "escalated": result["escalated"], "escalation_reasons": result.get("escalation_reasons", []),
            "confidence": result.get("confidence", "unknown"), "cannot_confirm": result["cannot_confirm"],
            "sources": result["sources"], "tools_used": result["tools_called"],
            "tool_trace": result.get("tool_trace", []), "latency_ms": result["latency_ms"]}


# ------------------------------------------------------------------ app, config, errors
class NotConfigured(Exception):
    """The server has no API key."""


class TooManyRequests(Exception):
    def __init__(self, retry_after: float):
        self.retry_after = retry_after


_client = None


def default_client_factory():
    global _client
    if _client is None:
        try:
            _client = make_client()
        except SystemExit as exc:  # make_client exits when GROQ_API_KEY is missing
            raise NotConfigured(str(exc)) from exc
    return _client


app = FastAPI(title="TicketPilot", version="1.0",
              description="Support-ticket triage agent with policy retrieval and guardrails.")
app.state.client_factory = default_client_factory
app.state.limiter = RateLimiter(int(os.getenv("RATE_LIMIT_PER_MIN", "20")), 60.0)
app.state.log_path = LOG_PATH


def error(status: int, code: str, message: str, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code, "message": message, **extra})


@app.exception_handler(RequestValidationError)
async def on_invalid_request(request: Request, exc: RequestValidationError):
    details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body") or "body", "problem": e["msg"]}
               for e in exc.errors()]
    return error(422, "invalid_request", "The ticket is not valid. Fix the listed fields and retry.",
                 details=details)


@app.exception_handler(TooManyRequests)
async def on_too_many(request: Request, exc: TooManyRequests):
    wait = max(1, math.ceil(exc.retry_after))
    resp = error(429, "rate_limited", f"Too many requests. Retry in {wait}s.", retry_after_s=wait)
    resp.headers["Retry-After"] = str(wait)
    return resp


def _enforce_rate_limit(request: Request, cost: int = 1) -> None:
    key = request.client.host if request.client else "unknown"
    allowed, wait = app.state.limiter.check(key, cost)
    if not allowed:
        raise TooManyRequests(wait)


def _triage_one(ticket: dict):
    """Run one ticket. Returns (http_status, payload). Never raises."""
    started = time.perf_counter()
    try:
        result = run_triage(ticket, client=app.state.client_factory())
    except NotConfigured:
        status, code, message = 503, "not_configured", "The server has no GROQ_API_KEY configured."
    except RateLimited as exc:
        status, code, message = 503, "model_rate_limited", str(exc)
    except RuntimeError as exc:  # upstream API failure or retries exhausted
        status, code, message = 502, "upstream_error", f"The language model service failed: {str(exc)[:200]}"
    except Exception:  # a bug on our side: log it, but still answer with clean JSON
        logger.exception("unexpected error while triaging %s", ticket["id"])
        status, code, message = 500, "internal_error", "Unexpected server error. It has been logged."
    else:
        log_request(app.state.log_path, ticket_id=ticket["id"], status="ok", result=result)
        return 200, to_output(result)
    latency = round((time.perf_counter() - started) * 1000)
    log_request(app.state.log_path, ticket_id=ticket["id"], status="error", error=code, latency_ms=latency)
    return status, {"error": code, "message": message, "ticket_id": ticket["id"]}


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}


@app.post("/triage", response_model=TriageOut, responses={
    422: {"description": "Invalid ticket"}, 429: {"description": "Rate limited"},
    502: {"description": "Model service error"}, 503: {"description": "Model unavailable or not configured"}})
def triage(ticket: TicketIn, request: Request):
    _enforce_rate_limit(request)
    status, payload = _triage_one(ticket.to_ticket())
    return JSONResponse(status_code=status, content=payload)


@app.post("/triage/batch")
def triage_batch(batch: BatchIn, request: Request):
    """Stretch goal: several tickets in one call, with per-ticket and total timing."""
    _enforce_rate_limit(request, cost=len(batch.tickets))
    started = time.perf_counter()
    results, stop_reason = [], None
    for item in batch.tickets:
        ticket = item.to_ticket()
        if stop_reason:
            results.append({"ticket_id": ticket["id"], "status": "skipped", "error": stop_reason})
            continue
        t0 = time.perf_counter()
        code, payload = _triage_one(ticket)
        entry = {"ticket_id": ticket["id"], "status": "ok" if code == 200 else "error",
                 "http_status": code, "latency_ms": round((time.perf_counter() - t0) * 1000)}
        entry.update({"result": payload} if code == 200 else {"error": payload})
        results.append(entry)
        if code in (502, 503):  # the model service is failing or limiting us: stop hammering it
            stop_reason = payload["error"]
    return {"count": len(results), "total_latency_ms": round((time.perf_counter() - started) * 1000),
            "results": results}
