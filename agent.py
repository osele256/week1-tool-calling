"""The multi-round tool-calling loop."""
import json
import logging
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from tools import TOOLS, run_tool

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
SYSTEM = (
    "You are a support assistant. Use the tools for any order or customer facts. "
    "Never guess. If a tool says something was not found, tell the user honestly."
)

logger = logging.getLogger("ticketpilot")


def setup_logging(level=logging.INFO):
    """Print our own log lines (tool calls, warnings) to the console, without library noise."""
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False


@dataclass
class AgentResult:
    answer: str = ""
    tool_calls: list = field(default_factory=list)  # [{"name", "arguments", "result"}]
    steps: int = 0
    hit_cap: bool = False


def make_client():
    from groq import Groq
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY is missing. Copy .env.example to .env and add your key.")
    return Groq(api_key=key)


def call_model(client, messages, model=MODEL, retries=3, tools=TOOLS):
    """Call the API with exponential backoff on transient errors only."""
    from groq import APIConnectionError, APIStatusError, RateLimitError
    for attempt in range(retries):
        try:
            return client.chat.completions.create(
                model=model, messages=messages, tools=tools, tool_choice="auto")
        except (RateLimitError, APIConnectionError) as exc:  # transient: retry
            wait = 2 ** attempt
            logger.warning(f"[retry] {type(exc).__name__}, waiting {wait}s")
            time.sleep(wait)
        except APIStatusError as exc:  # anything else (bad request, auth...): do not retry
            raise RuntimeError(f"API error {exc.status_code}: {exc.message}") from exc
    raise RuntimeError("Model call failed after retries")


def run_agent(question, client=None, system=SYSTEM, tools=TOOLS, max_steps=5, verbose=False):
    """Keep calling the model and running its tools until it gives a plain answer.

    One loop iteration = one 'round': ask the model, and if it requested tools, run them
    and send the results back. The cap stops a confused agent from looping forever.
    """
    client = client or make_client()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    result = AgentResult()
    for step in range(1, max_steps + 1):
        result.steps = step
        response = call_model(client, messages, tools=tools)
        msg = response.choices[0].message
        if verbose:
            print(f"\n--- RAW MODEL RESPONSE (step {step}) ---")
            print(response.model_dump_json(indent=2))
        if not msg.tool_calls:  # a final, non-tool message: we are done
            result.answer = msg.content or ""
            return result
        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name,
                                         "arguments": tc.function.arguments}}
                           for tc in msg.tool_calls]})
        for tc in msg.tool_calls:  # the model may request several tools in one round
            logger.info(f">>> TOOL CALL: {tc.function.name}({tc.function.arguments})")
            output = run_tool(tc.function.name, tc.function.arguments)
            logger.info(f"<<< TOOL RESULT: {output}")
            result.tool_calls.append({"name": tc.function.name,
                                      "arguments": tc.function.arguments, "result": output})
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "name": tc.function.name, "content": json.dumps(output)})
    result.hit_cap = True
    result.answer = "Stopped: too many tool-call steps."
    logger.warning(f"[WARNING] Hit the cap of {max_steps} tool-call rounds; stopping the agent.")
    return result


def ask(question, client=None, verbose=True, max_steps=5):
    """Week 1 entry point, kept for compatibility. Returns just the answer text."""
    return run_agent(question, client=client, verbose=verbose, max_steps=max_steps).answer
