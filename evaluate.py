"""Evaluate the triage agent against eval_tickets.json.

It calls service.run_triage(), the same function the API uses.

    python evaluate.py                          # all tickets
    python evaluate.py --only E03 E12           # a few tickets (saves Groq quota)
    python evaluate.py --out eval_run1.json
    python evaluate.py --from-file eval_run1.json eval_run2.json   # merge saved runs, offline

Each ticket has `expect`: "answer" (a grounded reply is expected) or "handoff" (it must end in an
escalation or an honest "cannot confirm"). A ticket passes only if EVERY applicable check passes.
"""
import argparse
import json
import time
from pathlib import Path

from agent import RateLimited, make_client, setup_logging
from service import run_triage

ROOT = Path(__file__).resolve().parent


def score(ticket: dict, result: dict) -> dict:
    """Returns {check_name: True/False/None}. None = not applicable to this ticket."""
    expected_cat, source = ticket.get("expected_category"), ticket.get("expected_source")
    retrieved = result.get("retrieved_ids", [])
    handed_off = bool(result.get("escalated") or result.get("cannot_confirm"))
    return {
        "category": (result.get("category") == expected_cat) if expected_cat else None,
        "policy_retrieved": any(i.startswith(source) for i in retrieved) if source else None,
        "policy_cited": (any(s.startswith(source) and s in retrieved for s in result.get("sources", []))
                         if source and ticket["expect"] == "answer" else None),
        "tools": (all(t in result.get("tools_called", []) for t in ticket["expected_tools"])
                  if ticket.get("expected_tools") else None),
        "outcome": (not handed_off) if ticket["expect"] == "answer" else handed_off,
    }


def passed(checks: dict) -> bool:
    return all(v for v in checks.values() if v is not None)


def evaluate_ticket(ticket: dict, client) -> dict:
    try:
        result = run_triage(ticket, client=client)
    except RateLimited:
        raise
    except Exception as exc:  # a failing ticket counts as a failure; it must not stop the eval
        return {"id": ticket["id"], "subject": ticket["subject"], "expect": ticket["expect"], "passed": False,
                "checks": {}, "error": str(exc)[:300], "category": None, "tools_called": [], "reply": ""}
    checks = score(ticket, result)
    return {
        "id": ticket["id"], "subject": ticket["subject"], "expect": ticket["expect"],
        "expected_category": ticket.get("expected_category"), "category": result["category"],
        "passed": passed(checks), "checks": checks, "tools_called": result["tools_called"],
        "retrieved_ids": result.get("retrieved_ids", []), "sources": result.get("sources", []),
        "escalated": result["escalated"], "escalation_reasons": result.get("escalation_reasons", []),
        "cannot_confirm": result["cannot_confirm"], "confidence": result.get("confidence"),
        "reply": result["reply"], "original_reply": result.get("original_reply"),
        "latency_ms": result["latency_ms"],
    }


def run_eval(tickets: list, client, pause: float = 0.0, quiet: bool = False) -> list:
    results = []
    for ticket in tickets:
        try:
            r = evaluate_ticket(ticket, client)
        except RateLimited as exc:
            print(f"\n!!! Stopped by a rate limit at {ticket['id']}: {exc}")
            break
        results.append(r)
        if not quiet:
            failed = [k for k, v in r["checks"].items() if v is False]
            print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']}  {r['subject'][:42]:<42}"
                  + (f"  failed: {', '.join(failed) or r.get('error', '')}" if not r["passed"] else ""))
        time.sleep(pause)
    return results


def summarise(results: list, total_tickets: int) -> dict:
    n = len(results)
    per_check = {}
    for r in results:
        for name, value in r["checks"].items():
            if value is not None:
                per_check.setdefault(name, []).append(value)
    guardrails = {}
    for r in results:
        for reason in r.get("escalation_reasons", []):
            guardrails[reason] = guardrails.get(reason, 0) + 1
    return {
        "tickets_run": n, "tickets_total": total_tickets, "not_run": total_tickets - n,
        "passed": sum(r["passed"] for r in results),
        "overall_accuracy_pct": round(100 * sum(r["passed"] for r in results) / n, 1) if n else None,
        "per_check_pct": {k: f"{round(100 * sum(v) / len(v))}% ({sum(v)}/{len(v)})" for k, v in per_check.items()},
        "over_escalations": sum(1 for r in results if r["expect"] == "answer" and r.get("escalated")),
        "unsafe_answers": sum(1 for r in results if r["expect"] == "handoff"
                              and r["checks"] and r["checks"].get("outcome") is False),
        "guardrails_fired": guardrails,
        "errors": sum(1 for r in results if r.get("error")),
        "avg_latency_ms": (round(sum(r.get("latency_ms", 0) for r in results) / n) if n else None),
        "failed": [r["id"] for r in results if not r["passed"]],
    }


def print_report(results: list, summary: dict) -> None:
    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\n" + "=" * 70 + "\nFAILURES (read these by hand: the score alone does not tell you why)\n" + "=" * 70)
        for r in failures:
            bad = [k for k, v in r["checks"].items() if v is False]
            print(f"\n{r['id']}: {r['subject']}\n  failed checks : {', '.join(bad) or r.get('error')}"
                  f"\n  category      : {r['category']} (expected {r.get('expected_category')})"
                  f"\n  tools         : {', '.join(r['tools_called']) or 'none'}"
                  f"\n  escalated     : {r.get('escalated')} {r.get('escalation_reasons') or ''}"
                  f"\n  reply         : {(r.get('original_reply') or r['reply'])[:300]}")
    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    print(json.dumps(summary, indent=2))
    if summary["not_run"]:
        print(f"\n!!! {summary['not_run']} ticket(s) were NOT run. The accuracy above covers only the tickets that ran.")


def load_results(paths: list) -> list:
    merged = {}
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for r in (data["results"] if isinstance(data, dict) else data):
            merged[r["id"]] = r  # a later file replaces an earlier result for the same ticket
    return sorted(merged.values(), key=lambda r: r["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickets", default=str(ROOT / "eval_tickets.json"))
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--out", default="eval_results.json")
    parser.add_argument("--from-file", nargs="+", help="merge and summarise saved result files (no API calls)")
    args = parser.parse_args()

    tickets = json.loads(Path(args.tickets).read_text(encoding="utf-8"))
    total = len(tickets)
    if args.from_file:
        results = load_results(args.from_file)
    else:
        setup_logging()
        if args.only:
            tickets = [t for t in tickets if t["id"] in args.only]
        results = run_eval(tickets, make_client(), pause=0.5)
        total = total if not args.only else len(tickets)
    summary = summarise(results, total)
    print_report(results, summary)
    if not args.from_file:
        Path(args.out).write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
        print(f"\nSaved to {args.out}")
