"""The tool-calling loop."""
import json
import os
import time

from dotenv import load_dotenv

from tools import TOOLS, run_tool

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
SYSTEM = (
    "You are a support assistant. Use the tools for any order or customer facts. "
    "Never guess. If a tool says something was not found, tell the user honestly."
)


def make_client():
    from groq import Groq
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise SystemExit("GROQ_API_KEY is missing. Copy .env.example to .env and add your key.")
    return Groq(api_key=key)


def call_model(client, messages, model=MODEL, retries=3):
    """Call the API with simple exponential backoff on transient errors."""
    from groq import APIConnectionError, APIStatusError, RateLimitError
    for attempt in range(retries):
        try:
            return client.chat.completions.create(
                model=model, messages=messages, tools=TOOLS, tool_choice="auto")
        except (RateLimitError, APIConnectionError) as exc:
            wait = 2 ** attempt
            print(f"[retry] {type(exc).__name__}, waiting {wait}s")
            time.sleep(wait)
        except APIStatusError as exc:
            raise RuntimeError(f"API error {exc.status_code}: {exc.message}") from exc
    raise RuntimeError("Model call failed after retries")


def ask(question, client=None, verbose=True, max_steps=5):
    client = client or make_client()
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        response = call_model(client, messages)
        msg = response.choices[0].message
        if verbose:
            print(f"\n--- RAW MODEL RESPONSE (step {step}) ---")
            print(response.model_dump_json(indent=2))
        if not msg.tool_calls:
            return msg.content
        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name,
                                         "arguments": tc.function.arguments}}
                           for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            print(f">>> TOOL CALL: {tc.function.name}({tc.function.arguments})")
            result = run_tool(tc.function.name, tc.function.arguments)
            print(f"<<< TOOL RESULT: {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "name": tc.function.name, "content": json.dumps(result)})
    return "Stopped: too many tool-call steps."
