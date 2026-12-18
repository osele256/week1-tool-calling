"""Tool functions, fake data and JSON schemas."""
import json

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


AVAILABLE_TOOLS = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}

TOOLS = [
    {"type": "function", "function": {
        "name": "lookup_order_status",
        "description": "Look up the current shipping status of an order by its ID (e.g. 'A123').",
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string", "description": "The order ID, e.g. 'A123'"}},
                       "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "lookup_customer",
        "description": "Look up a customer's name, loyalty tier and order IDs by their email address.",
        "parameters": {"type": "object",
                       "properties": {"email": {"type": "string", "description": "Customer email address"}},
                       "required": ["email"]}}},
]


def run_tool(name: str, raw_arguments: str) -> dict:
    """Safely execute a tool the model asked for. Never raises."""
    func = AVAILABLE_TOOLS.get(name)
    if func is None:
        return {"error": f"Unknown tool '{name}'"}
    try:
        args = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return {"error": "Tool arguments were not valid JSON"}
    try:
        return func(**args)
    except TypeError as exc:
        return {"error": f"Bad arguments for {name}: {exc}"}
    except Exception as exc:  # keep the agent alive; report the failure to the model
        return {"error": f"{name} failed: {exc}"}
