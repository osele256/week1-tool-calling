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

| File                  | Purpose                                                                          |
| --------------------- | -------------------------------------------------------------------------------- |
| `tools.py`            | Tool functions, fake data (6 orders, 4 customers), JSON schemas, safe `run_tool` |
| `agent.py`            | The loop: call model, run tools, send results back, retry on rate limits         |
| `main.py`             | CLI for a single question                                                        |
| `demo.py`             | Runs 3 scenarios back to back (known order, unknown order, chained tools)        |
| `tests/test_tools.py` | 12 tests, including the agent loop with a fake model (no network or key needed)  |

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

<!-- Paste a screenshot or terminal output from your own run here -->

## Reliability

- Tool arguments from the model are parsed defensively: bad JSON, unknown tool names or wrong
  arguments return an error to the model instead of crashing.
- Rate limits and connection errors retry with exponential backoff.
- A max-step guard stops runaway tool-call loops.

## What I learned

- The tool **description** is what the model reads to decide when to call it; specific descriptions work better than vague ones.
- Tool results go back as `tool` messages tied to the call's `id`.
- An "unknown order" is handled by the tool returning `found: false`, so the model can report it honestly.
- Response shapes differ between providers (Groq is OpenAI-style, Gemini uses function-call parts), so glue code is provider-specific.

## Week 2: TicketPilot multi-tool triage agent

The Week 1 single tool call is now a triage agent. It reads a support ticket, decides which tools
to call (possibly several, over several rounds), then returns a category and a draft reply.

### Toolset

| Tool                                 | Purpose                                         |
| ------------------------------------ | ----------------------------------------------- |
| `classify_ticket_category(text)`     | Keyword rules: billing / shipping / bug / other |
| `lookup_order_status(order_id)`      | Shipping status of an order (Week 1)            |
| `lookup_customer(email)`             | Name, tier, order IDs (Week 1)                  |
| `check_refund_eligibility(order_id)` | Whether an order can be refunded, and why       |
| `escalate_to_human(reason)`          | Stretch goal: hand the ticket to a person       |

### The multi-round loop (`agent.py`)

```
ticket -> model -> tool calls? --yes--> run tools, send results back --> model ...
                       |
                       no -> final JSON {"category", "reply"}
```

- Each round the model may request several tools at once; every result goes back as a `tool` message.
- **Safety cap:** at most 5 rounds. If the agent is still calling tools, the loop stops and logs a warning.
- Tool arguments are validated strictly against each tool's schema (missing fields, extra fields, wrong types).
- Every tool call and result is logged to the console.

### The system prompt (`triage.py`)

Defines the agent's role, when to use each tool (for example: always call
`check_refund_eligibility` as well as `lookup_order_status` before replying about refunds, charges or fees),
and boundaries: never invent order details, never promise a refund, keep replies short, and answer in strict JSON.

### Run it

```bash
python run_tickets.py                  # all 12 tickets in tickets.json, with a summary
python run_tickets.py --only T02 T12   # specific tickets
python run_tickets.py --out results_after.json
python -m pytest                       # tests, no API key required
```

### Results

_Run `python run_tickets.py` and replace this line with the SUMMARY it prints (accuracy, average tools per ticket, cap hits, escalations)._

### Before / after: fixing a wrong case

_Describe one ticket the agent got wrong, what you changed in the prompt or a tool description, and the accuracy before and after._

## Security

The API key lives in `.env`, which is git-ignored. Only `.env.example` is committed.
