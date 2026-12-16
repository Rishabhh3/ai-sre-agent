"""A small web page to approve or reject proposed fixes, and to read incident reports.

    uv run python -m agent.web                 # http://127.0.0.1:8765
    uv run python -m agent.run "ALERT: ..." --approval web

The agent run waits at the approval step until a decision is made here. The page
listens on 127.0.0.1 only (no login: anyone who can reach it can decide). Forms
carry the request's random token, and the page cannot be framed by another site.
"""
import argparse
import html
import json
import re
from urllib.parse import parse_qs

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import (
    HTMLResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from starlette.routing import Route

from agent.approvals import PostgresApprovals
from agent.report import PostgresReports

STYLE = """
body{font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1b1b1b}
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:1.6rem}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.35rem .5rem;
border-bottom:1px solid #ddd;vertical-align:top}
.status{font-weight:600}.pending{color:#a15c00}.approved{color:#1a7f37}.rejected,.expired{color:#b42318}
.box{border:1px solid #ccc;border-radius:6px;padding:1rem;margin:1rem 0}
code{background:#f3f3f3;padding:.1rem .3rem;border-radius:3px}
button{font-size:1rem;padding:.4rem 1.1rem;margin-right:.6rem;cursor:pointer}
input[type=text],textarea{width:100%;font:inherit;padding:.3rem;box-sizing:border-box}
.muted{color:#666}
"""
HEADERS = {
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def e(value) -> str:
    return html.escape("" if value is None else str(value))


def page(title: str, body: str, refresh: int | None = None) -> HTMLResponse:
    meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return HTMLResponse(
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">{meta}<title>{e(title)}</title>'
        f'<style>{STYLE}</style></head><body><p><a href="/">AI SRE approvals and reports</a></p>'
        f"{body}</body></html>", headers=HEADERS)


def when(value) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%SZ") if hasattr(value, "strftime") else e(value)


def action_call(action: dict) -> str:
    if action.get("action") == "rollback_change":
        return f"rollback_change(change_id={action.get('target')})"
    return f"{action.get('action')}(service={action.get('target')})"


# ---------- Markdown (the subset reports use) ----------

BOLD = re.compile(r"\*\*(.+?)\*\*")


def markdown_html(text: str) -> str:
    out, in_list = [], False
    for raw in text.splitlines():
        line = BOLD.sub(r"<strong>\1</strong>", e(raw))
        if raw.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{line[2:]}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if raw.startswith("## "):
            out.append(f"<h2>{line[3:]}</h2>")
        elif raw.startswith("# "):
            out.append(f"<h1>{line[2:]}</h1>")
        elif raw.strip():
            out.append(f"<p>{line}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


# ---------- the app ----------

def make_app(approvals, reports=None) -> Starlette:
    async def index(request: Request) -> Response:
        pending = approvals.list("pending")
        decided = [r for r in approvals.list(limit=30) if r["status"] != "pending"][:10]
        rows = "".join(
            f'<tr><td><a href="/approvals/{r["id"]}">#{r["id"]}</a></td><td>{when(r["requested_at"])}</td>'
            f'<td>{e(r["alert"])}</td><td><code>{e(action_call(r["request"]["proposed_action"]))}</code>'
            f"</td></tr>" for r in pending) or '<tr><td colspan="4" class="muted">nothing waiting</td></tr>'
        done = "".join(
            f'<tr><td><a href="/approvals/{r["id"]}">#{r["id"]}</a></td>'
            f'<td class="status {e(r["status"])}">{e(r["status"])}</td><td>{e(r["approver"])}</td>'
            f'<td><code>{e(action_call(r["request"]["proposed_action"]))}</code></td></tr>'
            for r in decided) or '<tr><td colspan="4" class="muted">none yet</td></tr>'
        body = (f"<h1>Waiting for approval ({len(pending)})</h1><table>"
                f"<tr><th>Request</th><th>Asked at</th><th>Alert</th><th>Proposed action</th></tr>"
                f"{rows}</table><h2>Recent decisions</h2><table>{done}</table>")
        if reports is not None:
            try:
                listed = reports.list(10)
            except Exception as err:  # noqa: BLE001 - the approvals still work
                listed, body = [], body + f'<p class="muted">reports unavailable: {e(err)}</p>'
            body += "<h2>Recent incident reports</h2><table>" + ("".join(
                f'<tr><td><a href="/reports/{r["id"]}">#{r["id"]}</a></td><td>{when(r["created_at"])}</td>'
                f'<td>{e(r["title"])}</td><td>{e(r.get("verification"))}</td></tr>' for r in listed)
                or '<tr><td class="muted">none yet</td></tr>') + "</table>"
        return page("Approvals", body, refresh=5)

    async def approval_page(request: Request) -> Response:
        row = approvals.get(int(request.path_params["id"]))
        if row is None:
            return page("Not found", "<p>No such request.</p>")
        req = row["request"]
        finding, action = req["finding"], req["proposed_action"]
        evidence = "".join(f"<li>{e(x)}</li>" for x in finding.get("evidence", [])) or "<li>(none)</li>"
        body = (
            f"<h1>Approval request #{row['id']}</h1>"
            f'<p>Status: <span class="status {e(row["status"])}">{e(row["status"])}</span>'
            f' | asked at {when(row["requested_at"])} | run {e(row["run_id"])} (thread '
            f'<code>{e(row["thread_id"])}</code>)</p>'
            f'<div class="box"><b>Alert:</b> {e(row["alert"])}<br><b>Likely cause:</b> '
            f'{e(finding.get("likely_cause"))}<br><b>Service:</b> {e(finding.get("service"))} | '
            f'<b>Confidence:</b> {e(finding.get("confidence"))}<h2>Evidence</h2><ul>{evidence}</ul></div>'
            f'<div class="box"><b>Proposed action:</b> <code>{e(action_call(action))}</code><br>'
            f'<b>Reason:</b> {e(action.get("reason"))}</div>')
        if row["status"] == "pending":
            body += (
                f'<form method="post" action="/approvals/{row["id"]}">'
                f'<input type="hidden" name="token" value="{e(row["token"])}">'
                f'<p><label>Your name (recorded as approver)<input type="text" name="approver" '
                f'required maxlength="100"></label></p><p><label>Comment (optional)'
                f'<textarea name="comment" rows="2" maxlength="500"></textarea></label></p>'
                f'<button name="decision" value="approve">Approve</button>'
                f'<button name="decision" value="reject">Reject</button></form>')
        else:
            body += (f"<p>Decided by <b>{e(row['approver'])}</b> at {when(row['decided_at'])}"
                     + (f": {e(row['comment'])}" if row.get("comment") else "") + "</p>")
        return page(f"Approval #{row['id']}", body)

    async def decide(request: Request) -> Response:
        approval_id = int(request.path_params["id"])
        form = {k: v[0] for k, v in parse_qs((await request.body()).decode(errors="replace")).items()}
        decision, approver = form.get("decision"), (form.get("approver") or "").strip()
        if decision not in ("approve", "reject") or not approver:
            return page("Missing answer", "<p>Choose approve or reject and give your name.</p>"
                        f'<p><a href="/approvals/{approval_id}">Back</a></p>')
        row = approvals.decide(approval_id, decision == "approve", approver, form.get("comment"),
                               form.get("token", ""))
        if row is None:
            return page("Not recorded", "<p>Not recorded: the request was already decided, "
                        "has expired, or the form is stale.</p>"
                        f'<p><a href="/approvals/{approval_id}">Back</a></p>')
        return RedirectResponse(f"/approvals/{approval_id}", status_code=303, headers=HEADERS)

    async def report_page(request: Request) -> Response:
        ref = request.path_params["ref"]
        raw = ref.endswith(".md")
        row = reports.get(int(ref.removesuffix(".md"))) if reports is not None else None
        if row is None:
            return page("Not found", "<p>No such report.</p>")
        text = row.get("markdown") or f"# {row['title']}\n\n(saved before reports kept their Markdown)"
        if raw:
            return PlainTextResponse(text, media_type="text/markdown; charset=utf-8", headers=HEADERS)
        return page(row["title"], markdown_html(text) +
                    f'<p class="muted"><a href="/reports/{row["id"]}.md">Markdown</a></p>')

    async def health(request: Request) -> Response:
        return PlainTextResponse("ok")

    return Starlette(routes=[
        Route("/", index),
        Route("/approvals/{id:int}", approval_page, methods=["GET"]),
        Route("/approvals/{id:int}", decide, methods=["POST"]),
        Route("/reports/{ref:str}", report_page),
        Route("/healthz", health),
    ])


def main(argv=None) -> None:
    import uvicorn
    from dotenv import load_dotenv

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1",
                   help="keep 127.0.0.1 unless the page is behind a login (it has none)")
    args = p.parse_args(argv)
    load_dotenv(".env")
    app = make_app(PostgresApprovals(), PostgresReports())
    print(json.dumps({"listening": f"http://{args.host}:{args.port}"}))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
