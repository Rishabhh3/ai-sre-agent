"""Show incident reports stored in Postgres, as Markdown.

    uv run python -m agent.reports                 # the latest 20, one line each
    uv run python -m agent.reports show ID         # one report's Markdown
    uv run python -m agent.reports show latest
"""
import argparse
import sys

from agent.report import PostgresReports


def list_lines(rows: list[dict]) -> list[str]:
    lines = []
    for r in rows:
        when = r["created_at"].strftime("%Y-%m-%d %H:%M") if r.get("created_at") else "?"
        cost = f" ${float(r['cost_usd']):.4f}" if r.get("cost_usd") is not None else ""
        lines.append(f"#{r['id']}  {when}Z  [{r.get('service') or '-'}]{cost}  {r['title']}")
        lines.append(f"      {r.get('verification') or ''}")
    return lines or ["(no reports yet)"]


def show_text(row: dict | None, ref: str) -> str:
    if row is None:
        return f"no report {ref}"
    if row.get("markdown"):
        return row["markdown"]
    # saved before reports kept their Markdown: show the stored fields
    evidence = "\n".join(f"- {e}" for e in row.get("evidence") or []) or "- (none)"
    return (f"# {row['title']}\n\n- **Likely cause:** {row['likely_cause']}\n"
            f"- **Service:** {row.get('service')}\n- **Action:** {row.get('action')}\n"
            f"- **Verification:** {row.get('verification')}\n\n## Evidence\n{evidence}\n")


def main(argv=None, store=None, out=print) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("command", nargs="?", default="list", choices=["list", "show"])
    p.add_argument("ref", nargs="?", help="report id, or 'latest' (for show)")
    p.add_argument("--limit", type=int, default=20)
    args = p.parse_args(argv)
    store = store or PostgresReports()
    if args.command == "list":
        out("\n".join(list_lines(store.list(args.limit))))
        return 0
    ref = args.ref or "latest"
    report_id = store.latest_id() if ref == "latest" else int(ref.lstrip("#"))
    row = store.get(report_id) if report_id else None
    out(show_text(row, ref))
    return 0 if row else 1


if __name__ == "__main__":
    sys.exit(main())
