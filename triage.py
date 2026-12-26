"""The triage agent: system prompt, output parsing and per-ticket runner."""
import json
import re

from agent import run_agent

CATEGORIES = {"billing", "shipping", "bug", "other"}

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
- escalate_to_human: call when the ticket is unclear, mixes several unrelated problems, or has no
  order ID and the customer lookup fails. Then use the category "other".

Rules:
- Never invent order details. Only state facts returned by tools.
- If a tool says an order or customer was not found, say so and ask the customer for the correct details.
- Never promise a refund. Only state whether the order is eligible and why.
- A request for money back, a refund, or a report of a charge or fee is category "billing",
  even if the classifier says otherwise.
- You cannot perform actions: you cannot change account details, issue refunds, cancel orders or
  send replacements. Never say you have done or will do these things; say a human agent will follow up.
- Do not state policies, timelines or website features that no tool returned.
- Keep the reply under 80 words and address the customer by name if you know it.
- The category must be exactly one of: billing, shipping, bug, other.
- Your final message must be ONLY a JSON object, no other text:
  {"category": "<category>", "reply": "<draft reply>"}"""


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


def triage_ticket(ticket: dict, client=None, max_steps=5) -> dict:
    result = run_agent(ticket_to_prompt(ticket), client=client, system=TRIAGE_SYSTEM,
                       max_steps=max_steps)
    parsed = parse_final(result.answer) or {}
    category = str(parsed.get("category", "")).strip().lower()
    if category not in CATEGORIES:
        category = "unparsed"
    tools_called = [c["name"] for c in result.tool_calls]
    expected = ticket.get("expected_category")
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
    }