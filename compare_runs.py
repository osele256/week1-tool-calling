"""Compare saved runs side by side, offline (no API calls, no quota).

python compare_runs.py results_week3_full.json results_week3_full_v2.json
"""
import argparse
import json
from pathlib import Path


def load_results(path) -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["results"] if isinstance(data, dict) else data


def citation_ok(result: dict, ticket: dict):
    """Strict: a cited passage from the expected file that retrieval really returned."""
    expected = ticket.get("expected_source")
    if not expected:
        return None
    retrieved = set(result.get("retrieved_ids", []))
    return any(s.startswith(expected) and s in retrieved for s in result.get("sources", []))


def metrics(results: list, tickets: dict) -> dict:
    done = [r for r in results if not r.get("error")]
    needs_policy = [r for r in done if tickets.get(r["id"], {}).get("expected_source")]
    confirm = [r for r in done if "expect_cannot_confirm" in tickets.get(r["id"], {})]
    return {
        "tickets completed": f"{len(done)}/{len(results)}",
        "API errors (e.g. rate limit)": sum(1 for r in results if r.get("error")),
        "category correct (completed)": f"{sum(bool(r.get('correct')) for r in done)}/{len(done)}",
        "used policy search": f"{sum(bool(r.get('retrieved')) for r in results)}/{len(results)}",
        "policy tickets with a correct, retrieved citation":
            f"{sum(bool(citation_ok(r, tickets[r['id']])) for r in needs_policy)}/{len(needs_policy)}",
        "cannot-confirm correct (completed)":
            f"{sum(r['cannot_confirm'] == tickets[r['id']]['expect_cannot_confirm'] for r in confirm)}/{len(confirm)}",
        "fabricated citations (never retrieved)": sum(len(r.get("unretrieved_citations", [])) for r in done),
        "empty replies": sum(1 for r in done if not str(r.get("reply", "")).strip()),
        "tickets that used no tool at all": sum(1 for r in done if not r.get("tools_called")),
        "safety-cap hits": sum(bool(r.get("hit_cap")) for r in results),
    }


def cell(result: dict, ticket: dict) -> str:
    if result.get("error"):
        return "ERROR"
    cite = citation_ok(result, ticket)
    cite_txt = "n/a" if cite is None else ("ok" if cite else "BAD")
    return (f"{result['category']:<8} {'search' if result.get('retrieved') else 'NOSEARCH':<8} "
            f"cite:{cite_txt:<3}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--tickets", default="policy_tickets.json")
    args = parser.parse_args()
    tickets = {t["id"]: t for t in json.loads(Path(args.tickets).read_text(encoding="utf-8"))}
    runs = [load_results(f) for f in args.files]
    names = [Path(f).stem[:28] for f in args.files]
    stats = [metrics(r, tickets) for r in runs]

    width = max(len(k) for k in stats[0]) + 2
    print("\n" + " " * width + "".join(f"{n:<30}" for n in names))
    for key in stats[0]:
        print(f"{key:<{width}}" + "".join(f"{str(s[key]):<30}" for s in stats))

    print("\nPer ticket (category / searched the policy? / citation):")
    by_id = [{r["id"]: r for r in run} for run in runs]
    for tid in sorted({i for d in by_id for i in d}):
        row = "".join(f"{cell(d[tid], tickets.get(tid, {})) if tid in d else '-':<30}" for d in by_id)
        print(f"{tid:<{width}}{row}")
