"""Tool functions, fake data, JSON schemas and a safe tool runner."""
import json
import re

ORDERS = {
    "A123": {"status": "Shipped", "eta": "2026-12-22", "carrier": "DHL", "email": "amina@example.com"},
    "A124": {"status": "Processing", "eta": "2026-12-27", "carrier": None, "email": "brian@example.com"},
    "A125": {"status": "Delivered", "eta": "2026-12-10", "carrier": "FedEx", "email": "amina@example.com"},
    "A126": {"status": "Cancelled", "eta": None, "carrier": None, "email": "carol@example.com"},
    "A127": {"status": "Out for delivery", "eta": "2026-12-18", "carrier": "UPS", "email": "david@example.com"},
    "A128": {"status": "Shipped", "eta": "2026-12-24", "carrier": "DHL", "email": "brian@example.com"},
}
CUSTOMERS = {
    "amina@example.com": {"name": "Amina K.", "tier": "Gold"},
    "brian@example.com": {"name": "Brian O.", "tier": "Standard"},
    "carol@example.com": {"name": "Carol N.", "tier": "Standard"},
    "david@example.com": {"name": "David M.", "tier": "Silver"},
}


# ---------------------------------------------------------------- Week 1 tools
def lookup_order_status(order_id: str) -> dict:
    key = order_id.strip().upper()
    order = ORDERS.get(key)
    if order is None:
        return {"found": False, "order_id": order_id, "error": "Order not found"}
    return {"found": True, "order_id": key, **{k: v for k, v in order.items() if k != "email"}}


def lookup_customer(email: str) -> dict:
    key = email.strip().lower()
    customer = CUSTOMERS.get(key)
    if customer is None:
        return {"found": False, "email": email, "error": "Customer not found"}
    order_ids = [oid for oid, o in ORDERS.items() if o["email"] == key]
    return {"found": True, "email": key, **customer, "order_ids": order_ids}


# ---------------------------------------------------------------- Week 2 tools
# Keyword rules (regex fragments, matched at the start of a word). Deliberately simple:
# the interesting part this week is the MODEL deciding when to call the classifier.
KEYWORDS = {
    "billing": ["refund", "charg", "payment", "invoice", "money back", "billed", "fee", "paid"],
    "bug": ["crash", "error", "bug", "broken", "not working", "doesn't work", "nothing happens",
            "does nothing", "glitch", "freez", "app\\b", "button", "checkout"],
    "shipping": ["package", "deliver", "shipping", "shipped", "tracking", "arrive", "where is",
                 "parcel", "courier", "hasn't come"],
}
PRIORITY = ["billing", "bug", "shipping"]  # tie-break order


def classify_ticket_category(text: str) -> dict:
    """Return billing / shipping / bug / other using keyword counts."""
    lowered = text.lower()
    matched = {cat: [kw for kw in kws if re.search(r"\b" + kw, lowered)]
               for cat, kws in KEYWORDS.items()}
    best = max(PRIORITY, key=lambda c: len(matched[c]))  # max() keeps the first on ties
    if not matched[best]:
        return {"category": "other", "matched_keywords": []}
    return {"category": best, "matched_keywords": matched[best]}


REFUND_RULES = {
    "Delivered": (True, "Delivered orders can be refunded within 30 days of delivery."),
    "Cancelled": (True, "Order was cancelled; the refund goes to the original payment method."),
    "Processing": (True, "Order has not shipped yet and can be cancelled for a full refund."),
    "Shipped": (False, "Order is in transit; a refund can be requested after delivery."),
    "Out for delivery": (False, "Order is in transit; a refund can be requested after delivery."),
}


def check_refund_eligibility(order_id: str) -> dict:
    key = order_id.strip().upper()
    order = ORDERS.get(key)
    if order is None:
        return {"found": False, "order_id": order_id, "error": "Order not found"}
    eligible, reason = REFUND_RULES.get(
        order["status"], (False, "Status not recognised; this needs a human to review."))
    return {"found": True, "order_id": key, "status": order["status"],
            "eligible": eligible, "reason": reason}


def escalate_to_human(reason: str) -> dict:
    """Stretch goal: hand the ticket to a person."""
    return {"escalated": True, "queue": "human-support", "reason": reason.strip() or "no reason given"}


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    """Retrieval as a tool: return the policy passages most relevant to the query."""
    from rag import get_index  # imported here so tools.py stays light and rag.py can import freely
    if not query.strip():
        return {"found": False, "error": "Empty query"}
    k = max(1, min(int(top_k), 5))
    results = get_index().search(query, top_k=k)
    return {"found": bool(results), "query": query, "results": results}


AVAILABLE_TOOLS = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
    "search_policy_docs": search_policy_docs,
}


def _tool(name, description, prop, prop_description):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": {prop: {"type": "string", "description": prop_description}},
                       "required": [prop]}}}


TOOLS = [
    _tool("lookup_order_status",
          "Look up the current shipping status of an order by its ID (e.g. 'A123').",
          "order_id", "The order ID, e.g. 'A123'"),
    _tool("lookup_customer",
          "Look up a customer's name, loyalty tier and order IDs by their email address.",
          "email", "Customer email address"),
    _tool("classify_ticket_category",
          "Classify a support ticket as billing, shipping, bug or other using keyword rules. "
          "Pass the ticket subject and body text.",
          "text", "The ticket subject and body"),
    _tool("check_refund_eligibility",
          "Check whether an order is eligible for a refund and why. Use this for ANY ticket "
          "about refunds, money back, charges or fees, in addition to looking up the order status.",
          "order_id", "The order ID, e.g. 'A125'"),
    _tool("escalate_to_human",
          "Hand the ticket to a human agent. Use when the ticket is unclear, missing information "
          "that tools cannot provide, or you are not confident.",
          "reason", "Short explanation of why a human is needed"),
    {"type": "function", "function": {
        "name": "search_policy_docs",
        "description": "Search the company policy documents (refunds, shipping, billing, escalation, "
                       "accounts) and return the most relevant passages with their IDs. Call this before "
                       "stating any policy rule, deadline, fee or timeline. Use a short, specific query "
                       "such as 'refund window for delivered orders'.",
        "parameters": {"type": "object",
                       "properties": {
                           "query": {"type": "string", "description": "The policy question to look up, in the customer's own words"},
                           "top_k": {"type": "integer", "description": "Passages to return, 1 to 5 (default 3)"}},
                       "required": ["query"]}}},
]
_SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


def _validate_args(name: str, args) -> str | None:
    """Strict check against the tool's schema. Returns an error message or None."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    schema = _SCHEMAS[name]
    props, required = schema["properties"], schema.get("required", [])
    missing = [k for k in required if k not in args]
    if missing:
        return f"missing required field(s): {', '.join(missing)}"
    extra = [k for k in args if k not in props]
    if extra:
        return f"unexpected field(s): {', '.join(extra)}"
    for key, value in args.items():
        kind = props[key]["type"]
        if kind == "string" and not isinstance(value, str):
            return f"field '{key}' must be a string"
        if kind == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
            return f"field '{key}' must be an integer"
    return None


def run_tool(name: str, raw_arguments: str) -> dict:
    """Safely execute a tool the model asked for. Never raises."""
    func = AVAILABLE_TOOLS.get(name)
    if func is None:
        return {"error": f"Unknown tool '{name}'"}
    try:
        args = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return {"error": "Tool arguments were not valid JSON"}
    problem = _validate_args(name, args)
    if problem:
        return {"error": f"Bad arguments for {name}: {problem}"}
    try:
        return func(**args)
    except Exception as exc:  # keep the agent alive; report the failure to the model
        return {"error": f"{name} failed: {exc}"}
