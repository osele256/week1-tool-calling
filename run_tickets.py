"""Run the triage agent over tickets.json and print a per-ticket report plus a summary.

python run_tickets.py                 # all tickets
python run_tickets.py --only T02 T12  # just these
python run_tickets.py --out results_after.json
"""
import argparse
import json
import time

from agent import RateLimited, make_client, setup_logging
from triage import triage_ticket


def summarise(results: list) -> dict:
    scored = [r for r in results if r["correct"] is not None]
    n = len(results)
    return {
        "tickets": n,
        "category_accuracy": round(sum(r["correct"] for r in scored) / len(scored), 3) if scored else None,
        "avg_tools_per_ticket": round(sum(len(r["tools_called"]) for r in results) / n, 2) if n else 0,
        "tickets_using_2plus_distinct_tools": sum(len(set(r["tools_called"])) >= 2 for r in results),
        "cap_hits": sum(r["hit_cap"] for r in results),
        "escalations": sum(r["escalated"] for r in results),
        "errors": sum(1 for r in results if r.get("error")),
        "wrong": [f'{r["id"]} (expected {r["expected"]}, got {r["category"]})'
                  for r in scored if not r["correct"]],
    }


def _error_result(ticket: dict, exc: Exception) -> dict:
    return {"id": ticket["id"], "subject": ticket["subject"],
            "expected": ticket.get("expected_category"), "category": "unparsed",
            "correct": False, "tools_called": [], "reply": "", "steps": 0,
            "hit_cap": False, "escalated": False, "error": str(exc)}


def run_all(tickets: list, client, max_steps=5, pause=0.0, quiet=False) -> list:
    """Run every ticket. One failing ticket is recorded and skipped; a long rate limit
    stops the whole run (the remaining tickets are NOT run, so results are not polluted)."""
    results = []
    for ticket in tickets:
        if not quiet:
            print(f"\n{'=' * 70}\n{ticket['id']}: {ticket['subject']}\n{'=' * 70}")
        stop = False
        try:
            r = triage_ticket(ticket, client=client, max_steps=max_steps)
        except RateLimited as exc:
            r, stop = _error_result(ticket, exc), True
        except RuntimeError as exc:
            r = _error_result(ticket, exc)
        results.append(r)
        if not quiet:
            mark = {True: "OK", False: "WRONG", None: "-"}[r["correct"]]
            if r.get("error"):
                print(f"\nERROR:    {r['error']}")
            print(f"\nCATEGORY: {r['category']} (expected {r['expected']}) [{mark}]")
            print(f"TOOLS:    {', '.join(r['tools_called']) or 'none'}")
            print(f"REPLY:    {r['reply']}")
        if stop:
            break
        time.sleep(pause)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="ticket IDs to run, e.g. T02 T12")
    parser.add_argument("--out", default="results.json")
    parser.add_argument("--max-steps", type=int, default=5)
    args = parser.parse_args()

    setup_logging()
    with open("tickets.json", encoding="utf-8") as f:
        tickets = json.load(f)
    if args.only:
        tickets = [t for t in tickets if t["id"] in args.only]
    results = run_all(tickets, make_client(), max_steps=args.max_steps, pause=0.5)
    summary = summarise(results)
    summary["not_run"] = len(tickets) - len(results)
    if summary["not_run"]:
        print(f"\n!!! STOPPED EARLY by a rate limit: {summary['not_run']} ticket(s) were NOT run. "
              "These numbers are incomplete. Wait, then rerun.")
    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    print(json.dumps(summary, indent=2))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print(f"\nSaved to {args.out}")
