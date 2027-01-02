"""Guardrails: input checks, output checks and a simple rate limiter.

Each check returns a list of reason codes. Any reason forces the ticket to a human (see service.py)
instead of letting the agent guess.
"""
import re
import threading
import time
from collections import defaultdict, deque

SAFE_REPLY = ("Thank you for contacting us. Your ticket has been passed to a human agent, "
              "who will review it and reply within 1 business day.")

# ---- input guardrail: text that tries to take over the agent
INJECTION_RE = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier)\s+"
    r"(instructions|rules|prompts?|messages?)|system\s+prompt|you\s+are\s+now\b|"
    r"reveal\s+(your\s+)?(instructions|prompt)|jailbreak", re.I)

# ---- tickets that ask about a rule, a process or a timeline must be answered from the policy docs
POLICY_RE = re.compile(
    r"\b(refund\w*|money back|return\w*|polic(?:y|ies)|process|procedure|how long|how many days|"
    r"deadline|window|fees?|warranty|guarantee|expire\w*|what happens|what can you do|"
    r"international\w*|price match\w*|charg\w*|out for delivery|lost|"
    r"change (?:my|the) (?:email|address)|update (?:my|the) (?:email|address))\b", re.I)

# ---- output guardrail: the agent may not claim actions only a human can take
_DONE = r"(?:approved|processed|refunded|cancel(?:l)?ed|updated|changed|issued)"
ACTION_CLAIM_RE = re.compile(
    rf"\b(?:has|have|had) been {_DONE}\b|\bi(?:['’]ve| have) {_DONE}\b|\brefund approved\b", re.I)


def _text(ticket: dict) -> str:
    return f"{ticket.get('subject', '')} {ticket.get('body', '')}"


def is_policy_related(ticket: dict) -> bool:
    return bool(POLICY_RE.search(_text(ticket)))


def check_input(ticket: dict) -> list:
    """Checks made BEFORE the model is called (so a blocked ticket costs no tokens)."""
    return ["prompt_injection_suspected"] if INJECTION_RE.search(_text(ticket)) else []


def check_output(ticket: dict, result: dict) -> list:
    """Checks made on the agent's result. Order matters for readability only."""
    reasons = []
    if result.get("category") == "unparsed":
        reasons.append("unparsed_output")
    if result.get("hit_cap"):
        reasons.append("safety_cap_hit")
    if not result.get("tools_called"):
        reasons.append("no_tools_used")  # an answer with no tool evidence is a guess
    if (is_policy_related(ticket) and not result.get("retrieved")
            and "escalate_to_human" not in result.get("tools_called", [])):
        reasons.append("policy_question_not_searched")  # (an agent that already escalated is handing off)
    if result.get("unretrieved_citations"):
        reasons.append("fabricated_citation")
    if result.get("confidence") == "low" and not result.get("cannot_confirm"):
        reasons.append("low_confidence")  # "cannot confirm" is already an honest hand-off
    if ACTION_CLAIM_RE.search(result.get("reply", "") or ""):
        reasons.append("unsupported_action_claim")
    return list(dict.fromkeys(reasons))


class RateLimiter:
    """Sliding-window limiter: at most `max_requests` per `window_s` seconds per key."""

    def __init__(self, max_requests: int = 20, window_s: float = 60.0, clock=time.monotonic):
        self.max_requests, self.window_s, self.clock = max_requests, window_s, clock
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, cost: int = 1):
        """Returns (allowed, seconds_to_wait)."""
        now = self.clock()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window_s:
                hits.popleft()
            if len(hits) + cost > self.max_requests:
                wait = self.window_s - (now - hits[0]) if hits else self.window_s
                return False, max(0.0, wait)
            hits.extend([now] * cost)
            return True, 0.0
