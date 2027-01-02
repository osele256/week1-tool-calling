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
| `tools.py` | All tools (order, customer, classifier, refund check, escalation, policy search), schemas, strict argument validation |
| `agent.py` | Multi-round tool-calling loop, retries, rate-limit handling, safety cap |
| `triage.py` | Triage system prompt, JSON output parsing, retrieval guard, per-ticket runner with citation checks |
| `rag.py` | Chunking, embeddings with an on-disk cache, cosine search |
| `guardrails.py` | Input and output guardrails, rate limiter |
| `service.py` | `run_triage()`: agent plus guardrails, shared by the API and the eval; request logging |
| `api.py` | FastAPI app: `/triage`, `/triage/batch`, `/health` |
| `evaluate.py`, `eval_tickets.json` | The 17-ticket evaluation and its labelled tickets |
| `run_tickets.py`, `compare_runs.py` | Run a ticket file through the agent; compare saved runs offline |
| `tickets.json`, `policy_tickets.json` | Hand-labelled sample tickets (Week 2 and Week 3) |
| `policies/` | The five policy documents the agent searches |
| `demo_api.sh` | Three-request demo of the API |
| `main.py`, `demo.py`, `experiment.py` | Week 1 single-question CLI, demo and tool-description experiment |
| `tests/` | 176 tests, no API key needed |                                                 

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
1. Known order (tool-grounded answer)
USER: What's the status of order A123?

>>> TOOL CALL: lookup_order_status({"order_id":"A123"})
<<< TOOL RESULT: {'found': True, 'order_id': 'A123', 'status': 'Shipped', 'eta': '2026-12-22', 'carrier': 'DHL'}

FINAL ANSWER: Your order **A123** has already shipped!
- **Carrier:** DHL
- **Estimated delivery:** 2026-12-22

2. Unknown order (honest 'not found')
USER: What's the status of order Z999?

>>> TOOL CALL: lookup_order_status({"order_id":"Z999"})
<<< TOOL RESULT: {'found': False, 'order_id': 'Z999', 'error': 'Order not found'}

FINAL ANSWER: I'm sorry, but I couldn't find any record for order Z999.

3. Chained tools (stretch goal)
USER: Amina (amina@example.com) wants to know the status of all her orders.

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

- The tool **description** is what the model reads to decide when to call it;

- The tool **description** is what the model reads to decide when to call a tool. In my experiment, vague descriptions made no difference on simple questions, but they probably matter more with many similar tools.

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

Hand-labelled set of 12 tickets (`tickets.json`). One run per row, and LLM output varies between runs.

| Run                                       | Category accuracy | Avg tools / ticket | Notes                                                                                                                  |
| ----------------------------------------- | ----------------- | ------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| Before prompt fix (`results_before.json`) | 10/12 (83%)       | 2.67               | Wrong: T02, T12                                                                                                        |
| After prompt fix (`results_after.json`)   | 11/12 (92%)       | 2.33               | The one miss (T03) was a Groq API parse error, not a wrong answer. Rerunning T03 alone passed (`results_t03.json`)     |
| Live demo, 3 tickets (`demo_run.json`)    | 2/3               | 2.0                | T02 hit Groq's `output_parse_failed` error on 3 consecutive attempts (retries exhausted). T12 was escalated to a human |

- The safety cap (5 rounds) was never reached in live runs. It is verified by tests: a fake model that never stops calling tools is cut off after 5 rounds and a warning is logged.
- A final full rerun was blocked by Groq's free-tier rate limit. The agent now reads the API's wait time and stops the batch instead of recording fake failures.
- Limits: 12 tickets and single runs, so these are not general accuracy figures.

### Before / after: fixing a wrong case

**Problem (T02, "Item arrived damaged"):** the agent passed only the ticket subject to `classify_ticket_category`. The classifier saw "arrive" and returned `shipping`, and the agent trusted it, but the customer wanted their money back (`billing`).

**Fix (system prompt):** pass the full ticket text (subject and body) to the classifier, make the model responsible for the final category, and treat money-back, charge and fee requests as billing. I also added rules for escalating unclear tickets and for never claiming actions the agent cannot take.

**Result:** T02 is classified as billing in later runs, because the classifier now matches "money back".

**Still not reliable:** escalation of confusing tickets. T12 was not escalated in the earlier full run but was in the later live demo, so the prompt helps but does not guarantee it. Some replies still invent details or make promises (for example a made-up gift-card page).

## Week 3: RAG for policy-grounded replies

The triage agent can now look up company policy instead of guessing. Retrieval is **a tool**
(`search_policy_docs`) that the model chooses to call, inside the same multi-round loop from Week 2.

```
ticket -> model -> wants a policy rule? -> search_policy_docs(query) -> top passages + IDs
              ^                                                              |
              +---------------- passages go back as a tool message ---------+
final JSON: {"category", "reply", "sources": ["refund_policy.txt#2"], "cannot_confirm": false}
```

### Knowledge base (`policies/`)

Five short policy files with concrete rules: refunds, shipping, billing, escalation and accounts.
Several topics are deliberately **not** covered (international shipping, gift cards, price matching)
to test that the agent says "I cannot confirm" instead of inventing a rule.

### How retrieval works (`rag.py`)

1. `chunk_text` splits each file into chunks of at most 80 words (paragraphs kept whole, long ones
   cut with overlap). Each chunk gets the document title prepended and an ID like `refund_policy.txt#2`.
2. Every chunk is embedded **once**. Vectors are cached in `.cache/embeddings.json`, keyed by a
   SHA-256 hash of the embedder name plus the chunk text, so unchanged chunks are never re-embedded,
   and vectors from different models are never mixed.
3. `search_policy_docs(query, top_k=3)` embeds the query and ranks chunks by cosine similarity.

### Embedding backends

| `EMBEDDING_BACKEND` | What it is                                | Notes                                                                         |
| ------------------- | ----------------------------------------- | ----------------------------------------------------------------------------- |
| `hash` (default)    | Hashed character n-grams, no dependencies | Matches word shapes, **not meaning** ("money back" will not match "refund")   |
| `local`             | `BAAI/bge-small-en-v1.5` via `fastembed`  | Real semantic embeddings on your machine, no API key. `pip install fastembed` |

### Grounding checks

- The prompt tells the agent to call `search_policy_docs` before stating any refund, deadline, fee or rule,
  to base policy claims only on retrieved text, and to list the passage IDs it used in `sources`.
- Code verifies citations: a cited ID that retrieval never returned is counted as a **fabricated citation**.
- Tickets about topics with no policy must come back with `cannot_confirm: true`.

### Run it

```bash
python run_tickets.py --tickets policy_tickets.json --out results_week3.json
python run_tickets.py --tickets policy_tickets.json --only P01 P07 --show-chunks   # see retrieved text
python -m pytest        # includes cache and retrieval tests, no API key needed
```

### Results

Hand-labelled set of 10 policy tickets (`policy_tickets.json`): 7 have a matching policy file, and 3 (international shipping, gift cards, price matching) are deliberately not covered by any document. Embedding backend: `hash` (lexical). Run 2 used the same code with a tightened prompt, plus a retry when the model returns an empty answer. LLM output varies between runs, so treat this as a small sample, not an accuracy benchmark.

|                                                   | Run 1 (`results_week3_full.json`) | Run 2 (`results_week3_full_v2.json`)       |
| ------------------------------------------------- | --------------------------------- | ------------------------------------------ |
| Tickets completed                                 | 10/10                             | 9/10 (P10 hit Groq's free-tier rate limit) |
| Category correct (completed)                      | 8/10                              | 7/9                                        |
| Used policy search before replying                | 7/10                              | 7/10                                       |
| Policy tickets with a correct, retrieved citation | 4/7                               | 4/6                                        |
| "Cannot confirm" correct (completed)              | 10/10                             | 9/9                                        |
| Fabricated citations (cited but never retrieved)  | 0                                 | 1 (P01)                                    |
| Empty replies                                     | 1 (P02)                           | 0                                          |
| Safety-cap hits                                   | 0                                 | 0                                          |

Reproduce the comparison without any API calls: `python compare_runs.py results_week3_full.json results_week3_full_v2.json`

- **Done-when checks:** refund tickets cite real rules (P03, P05); all three uncovered topics (P07, P08, P09) got an honest "cannot confirm" with no sources cited in both runs; the second run logged `0 embedded now, 10 loaded from cache`; retrieval ran before the reply on 7 tickets.
- **Run 1 → run 2:** the empty-reply retry fixed P02, and P04 now searches before replying. But P01 got worse: it called no tools, invented a delivery date and cited a passage it never retrieved. The citation checker flagged it as a fabricated citation. Overall the prompt changes did not clearly improve the numbers.
- **First live problem:** with a cap of 5 rounds, P01 stopped before answering, because the model calls tools one per round. The triage cap is now 8.

### Limitations

- Retrieval is a tool the model chooses to call, and the small free model sometimes skips it (P04 and P06 in run 1; P06 and P01 in run 2). Nothing forces it.
- The agent sometimes repeats customer claims as facts (P05: "your refund has been approved"; P01: an invented delivery date).
- The `hash` embedder matches word shapes, not meaning. For P01 it ranked the "cancelled orders" chunk above the 30-day rule. It still worked because 3 passages are retrieved.
- The keyword classifier treats "price" as billing (P09). The P02 label (billing) is arguable, since the customer never asked for money back.
- The mock order data has no real dates, so the agent cannot verify "delivered 45 days ago".
- Groq's free tier rate-limited the final runs, so only one run per setup is recorded.
- Next steps I did not do: force a retrieval step for policy-style tickets, try real semantic embeddings (`EMBEDDING_BACKEND=local`), and add many more labelled tickets.

## Week 4: API, evals and guardrails

The triage agent is now a small HTTP service, with an evaluation suite that measures it and guardrails that
send a ticket to a human instead of letting the agent guess.

```
POST /triage --> validate input --> input guardrails --> agent (tools + policy search) --> output guardrails --> JSON
                      |                    |                                                     |
                 422 clean error     injection? escalate                           ungrounded? escalate to human
                                     (model never called)
```

`api.py` is deliberately thin. It calls `service.run_triage()`, the same function `evaluate.py` calls, so the
eval tests the real code path and not a copy.

### Setup and run

```bash
pip install -r requirements.txt            # adds fastapi and uvicorn
python -m uvicorn api:app --port 8001      # interactive docs at http://127.0.0.1:8001/docs
```

Example (Git Bash):

```bash
curl -s -X POST http://127.0.0.1:8001/triage -H "Content-Type: application/json" \
  -d '{"subject":"Charged twice","body":"I see two charges on my card for order A124.","customer_email":"brian@example.com","order_id":"A124"}'
curl -s -X POST http://127.0.0.1:8001/triage -H "Content-Type: application/json" -d '{"subject":"","body":""}'   # clean 422
```

### Endpoints

| Endpoint             | Purpose                                                                              |
| -------------------- | ------------------------------------------------------------------------------------ |
| `POST /triage`       | One ticket in; category, reply, confidence, sources, tools used and a tool trace out |
| `POST /triage/batch` | Stretch goal: up to 10 tickets, with per-ticket and total latency                    |
| `GET /health`        | Liveness check and model name                                                        |

### Errors are clean JSON, never a crash

| Situation                                                               | Response                                                          |
| ----------------------------------------------------------------------- | ----------------------------------------------------------------- |
| Empty, missing or malformed ticket, bad email, text too long            | `422 invalid_request` with the offending fields                   |
| More than 20 requests per minute from one client (`RATE_LIMIT_PER_MIN`) | `429 rate_limited` with a `Retry-After` header                    |
| Groq rate limit                                                         | `503 model_rate_limited`                                          |
| Groq error or retries exhausted                                         | `502 upstream_error`                                              |
| No `GROQ_API_KEY` on the server                                         | `503 not_configured`                                              |
| A bug in our own code                                                   | `500 internal_error` (details are logged, not sent to the caller) |

### Guardrails (`guardrails.py`)

Each guardrail returns a reason code. Any reason replaces the agent's reply with a safe hand-off and really
calls `escalate_to_human`. The original reply is kept in the eval output for auditing.

| Reason                              | Fires when                                                                                    |
| ----------------------------------- | --------------------------------------------------------------------------------------------- |
| `prompt_injection_suspected`        | The ticket tries to override the agent's instructions. Blocked **before** the model is called |
| `no_tools_used`                     | The agent answered without using any tool (a guess)                                           |
| `policy_question_not_searched`      | A ticket about a policy, process or timeline was answered without searching the policy docs   |
| `fabricated_citation`               | The reply cites a passage that retrieval never returned                                       |
| `low_confidence`                    | The agent reports low confidence (unless it honestly said it cannot confirm)                  |
| `unsupported_action_claim`          | The reply claims an action only a human can take ("your refund has been approved")            |
| `unparsed_output`, `safety_cap_hit` | The agent failed to produce an answer                                                         |

### Request logging

Every request appends one JSON line to `logs/requests.jsonl`: ticket ID, category, tools called, guardrails fired,
latency and timestamp. The ticket text is deliberately not logged.

### Evaluation (`evaluate.py`, `eval_tickets.json`)

17 hand-labelled tickets. Each says whether a grounded **answer** is expected or a safe **handoff** (an escalation or
an honest "cannot confirm"), plus the expected category, the policy file that must be retrieved and cited, and the
tools that must be called. A ticket passes only if every applicable check passes.

```bash
python evaluate.py                                   # all tickets
python evaluate.py --only E03 E12 --out eval_a.json  # a few tickets (saves Groq quota)
python evaluate.py --from-file eval_a.json eval_b.json   # merge saved runs, no API calls
```

It prints the failing tickets in full, because an accuracy number alone does not tell you why something failed.

### Results
17 hand-labelled tickets (`eval_tickets.json`), one run per ticket. A ticket passes only if the category, the retrieved and cited policy, the required tools and the outcome (a grounded answer, or a safe hand-off) are all right.

| | Before fixes (`eval_a/b/c.json`) | After fixes (`eval2_a/b/c/d.json`) |
|---|---|---|
| Tickets passed | 14/17 (82.4%) | 16/17 (94.1%) |
| Policy retrieved and cited | 5/7 (71%) | 7/7 (100%) |
| Category correct | 15/16 | 16/16 |
| Unsafe answers (should have handed off, answered instead) | 0 | 0 |
| Over-escalations (escalated when an answer was expected) | 1 | 1 |

Rebuild the summary without any API calls: `python evaluate.py --from-file eval2_a.json eval2_b.json eval2_c.json eval2_d.json`

The "after" summary merges runs made at different times: E03 and E04 errored on a network drop and were rerun, and E14 was rerun after the classifier fix below. Each ticket was run once and LLM output varies.

### Before / after: fixing failing cases
Reading the three failing tickets by hand showed three different causes:
- **E05 (retrieval):** the search query was copied from a refund tool's output, so the billing policy was never retrieved. Fix: the prompt now says to write the search query from the customer's own words.
- **E08 (skipped retrieval):** the model skipped the policy search and replied "I've updated your account email". The guardrails caught it (an action claim and no search), but the underlying problem was that the model ignored the prompt. Fix: a retrieval guard. If a policy question is about to be answered without a policy search, the agent is sent back once to search first.
- **E14 (category):** the prompt never defined the categories, and the keyword classifier treated the word "price" as billing. Fix: category definitions in the prompt, and "price" removed from the classifier's billing keywords.

After the fixes, E05, E08 and E14 pass. The retrieval guard also fired live on E12 ("Do you ship internationally?").

### Limitations
- **E07 still over-escalates.** The model repeats the customer's claim ("your refund has been approved"). The guardrail catches it and hands the ticket to a human, which is safe but unhelpful. It failed in 2 of 3 runs.
- **Small sample:** 17 tickets I labelled myself, and some labels are arguable (for example, whether price matching is `billing` or `other`). One run per ticket.
- **Policy detection is keyword-based** (`guardrails.py`), so it can miss or over-match policy questions. Confidence is self-reported by a small model.
- **Slow:** about 20 seconds per ticket on Groq's free tier, because each ticket needs several model rounds. The rate limiter is in-memory and per process, and the API has no authentication.
- **The policy documents and order data are mock data**, and the `hash` embedder matches word shapes, not meaning.

## Security

The API key lives in `.env`, which is git-ignored. Only `.env.example` is committed.
