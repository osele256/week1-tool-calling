"""Experiment: does a vague tool description change what the model does?

Runs the SAME questions twice, once with our specific tool descriptions and once with
deliberately vague ones, and prints which tool (if any) the model chose and with what arguments.
Only the first model step is checked, so no tools are executed.
"""
import copy
import json

from agent import MODEL, SYSTEM, make_client
from tools import TOOLS as ALL_TOOLS

TOOLS = ALL_TOOLS[:2]  # the experiment compares descriptions of the two Week 1 tools

VAGUE = copy.deepcopy(TOOLS)
VAGUE[0]["function"]["description"] = "Gets data."
VAGUE[0]["function"]["parameters"]["properties"]["order_id"]["description"] = "input"
VAGUE[1]["function"]["description"] = "Gets info."
VAGUE[1]["function"]["parameters"]["properties"]["email"]["description"] = "input"

QUESTIONS = [
    "What's the status of order A123?",
    "My email is brian@example.com. What loyalty tier am I?",
    "What is 2 + 2?",
]


def first_step(client, question, tools):
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        tools=tools, tool_choice="auto")
    msg = resp.choices[0].message
    if not msg.tool_calls:
        return "no tool call (answered directly)"
    return "; ".join(f"{tc.function.name}({tc.function.arguments})" for tc in msg.tool_calls)


if __name__ == "__main__":
    client = make_client()
    for q in QUESTIONS:
        print(f"\nQUESTION: {q}")
        print(f"  specific descriptions -> {first_step(client, q, TOOLS)}")
        print(f"  vague descriptions    -> {first_step(client, q, VAGUE)}")
