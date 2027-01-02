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
SHOW_CHUNKS = False  # set True to print the retrieved passage text (handy for debugging citations)


def _log_view(name, output) -> str:
    """Keep log lines short: show retrieved passage IDs and scores instead of their full text."""
    if name == "search_policy_docs" and isinstance(output, dict) and "results" in output:
        line = "retrieved: " + ", ".join(f"{r['id']} ({r['score']})" for r in output["results"])
        if SHOW_CHUNKS:
            line += "".join(f"\n    [{r['id']}] {r['text']}" for r in output["results"])
        return line
    return str(output)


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


class RateLimited(RuntimeError):
    """The API is rate limiting us for longer than is worth retrying."""


MAX_RETRY_WAIT = 30  # seconds; if the API asks us to wait longer, stop instead of retrying


def _retry_after(exc, default: float) -> float:
    """How long the API asks us to wait (Retry-After header), else a default backoff."""
    try:
        return float(exc.response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return default


MODEL_FLAKE_CODES = ("output_parse_failed", "tool_use_failed")


def _is_model_flake(exc) -> bool:
    """A 400 where the MODEL produced unparseable output. Unlike a normal bad request,
    these are random and usually succeed on a retry."""
    return exc.status_code == 400 and any(code in str(exc) for code in MODEL_FLAKE_CODES)


def call_model(client, messages, model=MODEL, retries=3, tools=TOOLS):
    """Call the API, retrying transient errors (rate limits, connection drops, model parse flakes)."""
    from groq import APIConnectionError, APIStatusError, RateLimitError
    last = None
    for attempt in range(retries):
        try:
            return client.chat.completions.create(
                model=model, messages=messages, tools=tools, tool_choice="auto")
        except RateLimitError as exc:
            last = exc
            wait = _retry_after(exc, default=2 ** attempt)
            if wait > MAX_RETRY_WAIT:  # e.g. a daily limit: retrying in seconds is pointless
                raise RateLimited(f"Rate limit reached; the API asks to wait {wait:.0f}s. "
                                  f"Try again later.") from exc
            logger.warning(f"[retry] RateLimitError, waiting {wait:g}s")
            time.sleep(wait)
        except APIConnectionError as exc:
            last = exc
            wait = 2 ** attempt
            logger.warning(f"[retry] {type(exc).__name__}, waiting {wait}s")
            time.sleep(wait)
        except APIStatusError as exc:
            last = exc
            if _is_model_flake(exc) and attempt < retries - 1:  # model hiccup: retry
                logger.warning(f"[retry] model produced unparseable output, attempt {attempt + 1}")
                time.sleep(1)
                continue
            # anything else (real bad request, auth...): do not retry
            raise RuntimeError(f"API error {exc.status_code}: {exc.message}") from exc
    if isinstance(last, RateLimitError):
        raise RateLimited("Model call failed after retries (rate limited)")
    raise RuntimeError("Model call failed after retries")


def run_agent(question, client=None, system=SYSTEM, tools=TOOLS, max_steps=5, verbose=False,
              before_final=None):
    """Keep calling the model and running its tools until it gives a plain answer.

    One loop iteration = one 'round': ask the model, and if it requested tools, run them
    and send the results back. The cap stops a confused agent from looping forever.
    """
    client = client or make_client()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    result = AgentResult()
    nudged = False
    hooked = False
    for step in range(1, max_steps + 1):
        result.steps = step
        response = call_model(client, messages, tools=tools)
        msg = response.choices[0].message
        if verbose:
            print(f"\n--- RAW MODEL RESPONSE (step {step}) ---")
            print(response.model_dump_json(indent=2))
        if not msg.tool_calls:  # a final, non-tool message: we are done
            if not (msg.content or "").strip() and not nudged:
                # The model sometimes ends with an empty message. Ask once more instead of
                # accepting an empty answer.
                nudged = True
                logger.warning("[retry] the model returned an empty answer; asking once more")
                messages.append({"role": "user",
                                 "content": "Your last message was empty. Reply now with your final answer only."})
                continue
            if before_final and not hooked:
                # A caller-supplied check (e.g. "policy questions must search the policy docs first").
                # If it returns a message, send it back to the model once and keep going.
                nudge = before_final(result)
                if nudge:
                    hooked = True
                    logger.info("[guard] asking the model to do a required step before answering")
                    if (msg.content or "").strip():
                        messages.append({"role": "assistant", "content": msg.content})
                    messages.append({"role": "user", "content": nudge})
                    continue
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
            logger.info(f"<<< TOOL RESULT: {_log_view(tc.function.name, output)}")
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
