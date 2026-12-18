import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent
from tools import lookup_customer, lookup_order_status, run_tool


# ---- tool functions ----
def test_known_order():
    r = lookup_order_status("A123")
    assert r["found"] and r["status"] == "Shipped" and "email" not in r


def test_order_id_is_case_and_space_insensitive():
    assert lookup_order_status(" a123 ")["found"]


def test_unknown_order():
    r = lookup_order_status("Z999")
    assert r["found"] is False and "not found" in r["error"].lower()


def test_customer_and_orders():
    r = lookup_customer("amina@example.com")
    assert r["found"] and r["order_ids"] == ["A123", "A125"]


def test_unknown_customer():
    assert lookup_customer("nobody@example.com")["found"] is False


# ---- safe tool runner ----
def test_run_tool_bad_json():
    assert "not valid JSON" in run_tool("lookup_order_status", "{oops")["error"]


def test_run_tool_unknown_tool():
    assert "Unknown tool" in run_tool("delete_everything", "{}")["error"]


def test_run_tool_wrong_args():
    assert "Bad arguments" in run_tool("lookup_order_status", '{"wrong": 1}')["error"]


# ---- agent loop with a fake model (no network) ----
def _tool_call(call_id, name, args):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _reply(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))])


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.seen.append(json.loads(json.dumps(kwargs["messages"])))
        return self.replies.pop(0)


def test_loop_sends_tool_result_back_and_returns_final_answer():
    client = FakeClient([
        _reply(tool_calls=[_tool_call("c1", "lookup_order_status", {"order_id": "A123"})]),
        _reply(content="Order A123 has shipped."),
    ])
    answer = agent.ask("status of A123?", client=client, verbose=False)
    assert answer == "Order A123 has shipped."
    tool_msg = client.seen[1][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1"
    assert json.loads(tool_msg["content"])["status"] == "Shipped"


def test_unknown_order_result_reaches_model():
    client = FakeClient([
        _reply(tool_calls=[_tool_call("c1", "lookup_order_status", {"order_id": "Z999"})]),
        _reply(content="Sorry, I couldn't find that order."),
    ])
    agent.ask("status of Z999?", client=client, verbose=False)
    assert json.loads(client.seen[1][-1]["content"])["found"] is False


def test_chained_tools():
    client = FakeClient([
        _reply(tool_calls=[_tool_call("c1", "lookup_customer", {"email": "amina@example.com"})]),
        _reply(tool_calls=[_tool_call("c2", "lookup_order_status", {"order_id": "A123"})]),
        _reply(content="Amina's A123 is shipped."),
    ])
    assert agent.ask("Amina's orders?", client=client, verbose=False) == "Amina's A123 is shipped."
    assert len(client.seen) == 3


def test_max_steps_guard():
    loop = [_reply(tool_calls=[_tool_call(f"c{i}", "lookup_order_status", {"order_id": "A123"})]) for i in range(5)]
    assert "too many" in agent.ask("loop", client=FakeClient(loop), verbose=False, max_steps=5)
