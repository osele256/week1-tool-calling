"""Shared fakes for the Week 4 tests (no network, no API key)."""
import json
from types import SimpleNamespace


def call(call_id, name, args):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def reply(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls))])


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        return self.replies.pop(0)


def final(category="billing", reply_text="A human agent will follow up.", sources=None,
          cannot_confirm=False, confidence="high"):
    return reply(content=json.dumps({"category": category, "reply": reply_text, "sources": sources or [],
                                     "cannot_confirm": cannot_confirm, "confidence": confidence}))
