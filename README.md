# Week 1: My First Tool-Calling LLM Call

A small Python project where an LLM (Groq, free tier) **decides on its own** to call a Python
function, gets the result back, and answers from real data instead of guessing.

## What is a tool call?
Normally an LLM only returns text. With tool calling you describe your functions to the model
(name, description, parameters as JSON schema). When a question needs one, the model returns a
structured request such as `lookup_order_status(order_id="A123")` instead of an answer.
**The model never runs code. Your program does.** You run the function, send the result back as a
`tool` message, and the model writes the final reply from it.

```
User question
     |
     v
Model  --(returns tool_call: name + JSON args)-->  Your code runs the Python function
  ^                                                        |
  |                                                        v
  +----------- tool result sent back as a "tool" message --+
     |
     v
Final natural-language answer
```

## Project layout
| File | Purpose |
|---|---|
| `tools.py` | Tool functions, fake data (6 orders, 4 customers), JSON schemas, safe `run_tool` |
| `agent.py` | The loop: call model, run tools, send results back, retry on rate limits |
| `main.py` | CLI for a single question |
| `demo.py` | Runs 3 scenarios back to back (known order, unknown order, chained tools) |
| `tests/test_tools.py` | 12 tests, including the agent loop with a fake model (no network or key needed) |

## Tools
- `lookup_order_status(order_id)`: current shipping status of an order
- `lookup_customer(email)`: name, tier and order IDs (**stretch goal**; the model can chain both tools)

## Run it
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # paste your free key from console.groq.com
python main.py "What's the status of order A123?"
python main.py "What's the status of order Z999?"
python demo.py                # clean 3-scenario run
python -m pytest              # tests, no API key required
```
If the default model is retired, set `GROQ_MODEL` in `.env` to another tool-capable Groq model.

## Example output
Output from `python demo.py`:

```text
============================================================
1. Known order (tool-grounded answer)
USER: What's the status of order A123?
============================================================
>>> TOOL CALL: lookup_order_status({"order_id":"A123"})
<<< TOOL RESULT: {'found': True, 'order_id': 'A123', 'status': 'Shipped', 'eta': '2026-12-22', 'carrier': 'DHL'}

FINAL ANSWER: Your order **A123** has already shipped!
- **Carrier:** DHL
- **Estimated delivery:** 2026-12-22

============================================================
2. Unknown order (honest 'not found')
USER: What's the status of order Z999?
============================================================
>>> TOOL CALL: lookup_order_status({"order_id":"Z999"})
<<< TOOL RESULT: {'found': False, 'order_id': 'Z999', 'error': 'Order not found'}

FINAL ANSWER: I'm sorry, but I couldn't find any record for order Z999.

============================================================
3. Chained tools (stretch goal)
USER: Amina (amina@example.com) wants to know the status of all her orders.
============================================================
>>> TOOL CALL: lookup_customer({"email":"amina@example.com"})
<<< TOOL RESULT: {'found': True, 'email': 'amina@example.com', 'name': 'Amina K.', 'tier': 'Gold', 'order_ids': ['A123', 'A125']}
>>> TOOL CALL: lookup_order_status({"order_id":"A123"})
<<< TOOL RESULT: {'found': True, 'order_id': 'A123', 'status': 'Shipped', 'eta': '2026-12-22', 'carrier': 'DHL'}
>>> TOOL CALL: lookup_order_status({"order_id":"A125"})
<<< TOOL RESULT: {'found': True, 'order_id': 'A125', 'status': 'Delivered', 'eta': '2026-12-10', 'carrier': 'FedEx'}

FINAL ANSWER: Amina K.'s orders: A123 is Shipped via DHL (ETA 2026-12-22); A125 is Delivered via FedEx.
```

## Experiment: vague vs specific tool descriptions
`experiment.py` asks the same questions with specific and deliberately vague tool descriptions. On these simple questions the model chose the same tool with the same arguments both times, and answered "2 + 2" directly with no tool call. Vague descriptions may matter more when many similar tools exist.

## Reliability
- Tool arguments from the model are parsed defensively: bad JSON, unknown tool names or wrong
  arguments return an error to the model instead of crashing.
- Rate limits and connection errors retry with exponential backoff.
- A max-step guard stops runaway tool-call loops.

## What I learned
- The tool **description** is what the model reads to decide when to call a tool. In my experiment, vague descriptions made no difference on simple questions, but they probably matter more with many similar tools.
- Tool results go back as `tool` messages tied to the call's `id`.
- An "unknown order" is handled by the tool returning `found: false`, so the model can report it honestly.
- Response shapes differ between providers (Groq is OpenAI-style, Gemini uses function-call parts), so glue code is provider-specific.

## Security
The API key lives in `.env`, which is git-ignored. Only `.env.example` is committed.
