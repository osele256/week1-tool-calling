"""The triage agent: system prompt, output parsing and per-ticket runner."""
import json
import re

from agent import run_agent
from guardrails import is_policy_related

CATEGORIES = {"billing", "shipping", "bug", "other"}
# Week 3 tickets can need up to ~6 tools, one per round, before the final answer, so the triage
# agent gets a bigger cap than the generic default of 5. It is still a hard limit.
DEFAULT_MAX_STEPS = 8

TRIAGE_SYSTEM = """You are TicketPilot, a support-ticket triage agent for an online store.

Your job: read one support ticket, gather context with your tools, then produce a category
and a short draft reply for a human agent to send.

Tools and when to use them:
- classify_ticket_category: call once, passing the FULL ticket text: the subject AND the body,
  exactly as written. It is a rough keyword tool; YOU make the final category decision.
- lookup_order_status: call whenever the ticket mentions an order ID.
- check_refund_eligibility: ALWAYS call this (as well as lookup_order_status) before replying
  about a refund, money back, a charge or a fee.
- lookup_customer: call when you need the customer's name or tier.
- search_policy_docs: call BEFORE drafting any reply that mentions a refund, a deadline, a delivery
  time, a fee or any other policy rule. ALWAYS call it when the customer asks about a policy, a
  process, "how long", "what happens" or "what can you do", including how to change something on
  their account. Write the query from the customer's own problem, in their words (for example
  "duplicate charge" or "out for delivery not arrived"), not from the results of other tools.
  You may call it more than once with different queries.
- escalate_to_human: call when the ticket is unclear, mixes several unrelated problems, or has no
  order ID and the customer lookup fails. Then use the category "other".

Rules:
- Never invent order details. Only state facts returned by tools.
- Dates, durations and approvals that appear only in the customer's message (for example "delivered
  45 days ago" or "my refund was approved") are claims, not facts. Do not repeat them as true unless
  a tool confirms them; otherwise say a human agent will verify.
- State a policy rule ONLY if it appears in text returned by search_policy_docs. Never use general
  knowledge for policies, deadlines, fees or timelines.
- If the retrieved text does not answer the customer's policy question, say you cannot confirm it,
  say that a human agent will follow up, and set "cannot_confirm" to true. Do not guess.
- In "sources", list only the IDs of passages whose text actually states the rule you used in your
  reply (for example "refund_policy.txt#1"). Do not cite passages that merely came back from a search.
  If cannot_confirm is true, sources must be an empty list.
- If a tool says an order or customer was not found, say so and ask the customer for the correct details.
- Never promise a refund. Only state whether the order is eligible and why.
- A request for money back, a refund, or a report of a charge or fee is category "billing",
  even if the classifier says otherwise.
- You cannot perform actions: you cannot change account details, issue refunds, cancel orders or
  send replacements. Never say you have done or will do these things; say a human agent will follow up.
- Keep the reply under 90 words and address the customer by name if you know it.
- The category must be exactly one of:
    billing  = charges, payments, refunds, fees or invoices for an existing order or account
    shipping = where an order is, delivery times, lost or delayed orders
    bug      = something on the website or in the app is broken
    other    = anything else, including general questions about products, prices or price matching,
               gift cards, and account changes
- Set "confidence" to "high" only when your tools and the retrieved policy clearly answer the ticket,
  "medium" when they answer only part of it, and "low" when the ticket is vague, mixes several problems,
  or your tools and the policy documents do not cover it.
- Your final message must be ONLY a JSON object, no other text:
  {"category": "<category>", "reply": "<draft reply>", "sources": ["<passage id>"], "cannot_confirm": false, "confidence": "<high|medium|low>"}"""


def parse_final(text: str):
    """Pull the JSON object out of the model's final message. Returns a dict or None."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def ticket_to_prompt(ticket: dict) -> str:
    return (f"Ticket {ticket['id']}\n"
            f"From: {ticket['customer_email']}\n"
            f"Order ID: {ticket.get('order_id') or 'none given'}\n"
            f"Subject: {ticket['subject']}\n"
            f"Body: {ticket['body']}")


def _parse_args(raw):
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return raw


def _retrieved_ids(tool_calls: list) -> set:
    ids = set()
    for call in tool_calls:
        out = call["result"]
        if call["name"] == "search_policy_docs" and isinstance(out, dict):
            ids.update(r["id"] for r in out.get("results", []) if isinstance(r, dict) and "id" in r)
    return ids


SEARCH_NUDGE = ("This ticket asks about a policy, process or timeline. Call search_policy_docs before "
                "answering, base your reply only on what it returns, then give your final JSON again.")


def _retrieval_guard(ticket: dict):
    """Policy questions must not be answered before the policy docs were searched."""
    def check(result):
        names = {c["name"] for c in result.tool_calls}
        if "search_policy_docs" in names or "escalate_to_human" in names:
            return None  # already searched, or already handed to a human: nothing to force
        return SEARCH_NUDGE if is_policy_related(ticket) else None
    return check


def triage_ticket(ticket: dict, client=None, max_steps=None) -> dict:
    max_steps = max_steps or DEFAULT_MAX_STEPS
    result = run_agent(ticket_to_prompt(ticket), client=client, system=TRIAGE_SYSTEM,
                       max_steps=max_steps, before_final=_retrieval_guard(ticket))
    parsed = parse_final(result.answer) or {}
    category = str(parsed.get("category", "")).strip().lower()
    if category not in CATEGORIES:
        category = "unparsed"

    sources = parsed.get("sources", [])
    if isinstance(sources, str):
        sources = [sources]
    sources = [s.strip() for s in sources if isinstance(s, str)] if isinstance(sources, list) else []
    cannot_confirm = parsed.get("cannot_confirm", False)
    if isinstance(cannot_confirm, str):
        cannot_confirm = cannot_confirm.strip().lower() == "true"
    cannot_confirm = bool(cannot_confirm)

    confidence = str(parsed.get("confidence", "")).strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "unknown"

    tools_called = [c["name"] for c in result.tool_calls]
    retrieved = _retrieved_ids(result.tool_calls)
    expected = ticket.get("expected_category")
    expected_source = ticket.get("expected_source")
    return {
        "id": ticket["id"],
        "subject": ticket["subject"],
        "expected": expected,
        "category": category,
        "correct": (category == expected) if expected else None,
        "tools_called": tools_called,
        "reply": parsed.get("reply", result.answer),
        "steps": result.steps,
        "hit_cap": result.hit_cap,
        "escalated": "escalate_to_human" in tools_called,
        "confidence": confidence,
        "tool_trace": [{"name": c["name"], "arguments": _parse_args(c["arguments"])}
                       for c in result.tool_calls],
        # Week 3: retrieval and grounding
        "retrieved": "search_policy_docs" in tools_called,
        "retrieved_ids": sorted(retrieved),
        "sources": sources,
        # a cited passage that retrieval never returned is a fabricated citation
        "unretrieved_citations": [s for s in sources if s not in retrieved],
        "cannot_confirm": cannot_confirm,
        # strict: the cited passage must come from the right file AND must really have been retrieved
        "source_correct": (any(s.startswith(expected_source) and s in retrieved for s in sources)
                           if expected_source else None),
        "cannot_confirm_correct": ((cannot_confirm == ticket["expect_cannot_confirm"])
                                   if "expect_cannot_confirm" in ticket else None),
    }
