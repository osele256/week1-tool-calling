"""Run the triage agent over tickets.json and print a per-ticket report plus a summary.

python run_tickets.py                 # all tickets
python run_tickets.py --only T02 T12  # just these
python run_tickets.py --out results_after.json
"""
import argparse
import json
import time

import agent
from agent import RateLimited, make_client, setup_logging
from triage import triage_ticket


def summarise(results: list) -> dict:
    scored = [r for r in results if r["correct"] is not None]
    n = len(results)
    summary = {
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
    cited = [r for r in results if r.get("source_correct") is not None]
    confirm = [r for r in results if r.get("cannot_confirm_correct") is not None]
    if any(r.get("retrieved") for r in results) or cited or confirm:  # Week 3 metrics
        summary["tickets_using_retrieval"] = sum(bool(r.get("retrieved")) for r in results)
        summary["citation_accuracy"] = (round(sum(r["source_correct"] for r in cited) / len(cited), 3)
                                        if cited else None)
        summary["cannot_confirm_accuracy"] = (
            round(sum(r["cannot_confirm_correct"] for r in confirm) / len(confirm), 3) if confirm else None)
        summary["unretrieved_citations"] = sum(len(r.get("unretrieved_citations", [])) for r in results)
        summary["wrong_citation"] = [r["id"] for r in cited if not r["source_correct"]]
        summary["wrong_cannot_confirm"] = [r["id"] for r in confirm if not r["cannot_confirm_correct"]]
    return summary


def _error_result(ticket: dict, exc: Exception) -> dict:
    return {"id": ticket["id"], "subject": ticket["subject"],
            "expected": ticket.get("expected_category"), "category": "unparsed",
            "correct": False, "tools_called": [], "reply": "", "steps": 0,
            "hit_cap": False, "escalated": False, "retrieved": False, "retrieved_ids": [],
            "sources": [], "unretrieved_citations": [], "cannot_confirm": False,
            "source_correct": None, "cannot_confirm_correct": None, "error": str(exc)}


def run_all(tickets: list, client, max_steps=None, pause=0.0, quiet=False) -> list:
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
            if r.get("retrieved") or r.get("sources"):
                print(f"SOURCES:  {', '.join(r['sources']) or 'none cited'}"
                      f"{'   [UNRETRIEVED: ' + ', '.join(r['unretrieved_citations']) + ']' if r.get('unretrieved_citations') else ''}")
                print(f"CANNOT CONFIRM: {'yes' if r['cannot_confirm'] else 'no'}")
            print(f"REPLY:    {r['reply']}")
        if stop:
            break
        time.sleep(pause)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickets", default="tickets.json", help="ticket file, e.g. policy_tickets.json")
    parser.add_argument("--show-chunks", action="store_true", help="print retrieved passage text")
    parser.add_argument("--only", nargs="*", help="ticket IDs to run, e.g. T02 T12")
    parser.add_argument("--out", default="results.json")
    parser.add_argument("--max-steps", type=int, default=None, help="tool-call round cap (default 8)")
    args = parser.parse_args()

    setup_logging()
    agent.SHOW_CHUNKS = args.show_chunks
    with open(args.tickets, encoding="utf-8") as f:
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
