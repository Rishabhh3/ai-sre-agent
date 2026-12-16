"""The incident report: Markdown in reports/ and a row in the Postgres reports table.

The row keeps the full Markdown too, so a report can be shown from the database
alone:  uv run python -m agent.reports [list | show ID | show latest]
"""
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from agent.state import State

DB_URL = os.getenv("DATABASE_URL", "postgresql://sre:sre@localhost:5433/sre")

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS reports (
    id            BIGSERIAL PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    run_id        TEXT,
    alert         TEXT NOT NULL,
    title         TEXT NOT NULL,
    likely_cause  TEXT NOT NULL,
    service       TEXT,
    confidence    TEXT,
    evidence      JSONB NOT NULL DEFAULT '[]',
    timeline      JSONB NOT NULL DEFAULT '[]',
    action        TEXT,
    approver      TEXT,
    verification  TEXT,
    follow_ups    JSONB NOT NULL DEFAULT '[]',
    markdown_path TEXT
)"""

# Columns added after the first release (existing tables get them on the next save).
MIGRATE_SQL = """
ALTER TABLE reports
    ADD COLUMN IF NOT EXISTS thread_id   TEXT,
    ADD COLUMN IF NOT EXISTS stop_reason TEXT,
    ADD COLUMN IF NOT EXISTS tokens      INTEGER,
    ADD COLUMN IF NOT EXISTS cost_usd    NUMERIC(12, 6),
    ADD COLUMN IF NOT EXISTS markdown    TEXT"""

INSERT_SQL = """
INSERT INTO reports (run_id, thread_id, alert, title, likely_cause, service, confidence, evidence,
                     timeline, action, approver, verification, follow_ups, stop_reason, tokens,
                     cost_usd, markdown, markdown_path)
VALUES (%(run_id)s, %(thread_id)s, %(alert)s, %(title)s, %(likely_cause)s, %(service)s,
        %(confidence)s, %(evidence)s, %(timeline)s, %(action)s, %(approver)s, %(verification)s,
        %(follow_ups)s, %(stop_reason)s, %(tokens)s, %(cost_usd)s, %(markdown)s, %(markdown_path)s)
RETURNING id"""

LIST_SQL = """
SELECT id, created_at, thread_id, alert, title, service, confidence, verification, cost_usd
FROM reports ORDER BY id DESC LIMIT %(n)s"""


class PostgresReports:
    """Stores report rows in the project's Postgres (the change-log database)."""

    def __init__(self, url: str = DB_URL):
        self.url = url

    def _conn(self):
        import psycopg
        from psycopg.rows import dict_row

        conn = psycopg.connect(self.url, row_factory=dict_row)
        conn.execute(CREATE_SQL)
        conn.execute(MIGRATE_SQL)
        return conn

    def save(self, row: dict) -> int:
        from psycopg.types.json import Jsonb

        params = {k: Jsonb(v) if k in ("evidence", "timeline", "follow_ups") else v
                  for k, v in row.items()}
        with self._conn() as conn:
            return conn.execute(INSERT_SQL, params).fetchone()["id"]

    def get(self, report_id: int) -> dict | None:
        with self._conn() as conn:
            return conn.execute("SELECT * FROM reports WHERE id = %(id)s",
                                {"id": report_id}).fetchone()

    def latest_id(self) -> int | None:
        with self._conn() as conn:
            row = conn.execute("SELECT max(id) AS id FROM reports").fetchone()
        return row["id"] if row else None

    def list(self, limit: int = 20) -> list[dict]:
        with self._conn() as conn:
            return conn.execute(LIST_SQL, {"n": limit}).fetchall()


def action_text(state: State) -> str:
    proposal = state.get("proposed_action") or {}
    if not proposal or proposal.get("action") == "none":
        return f"none ({proposal.get('reason', 'no proposal')})"
    text = f"{proposal['action']}({proposal['target']}): {proposal.get('reason', '')}"
    approval = state.get("approval")
    if approval:
        text += f" | {approval['decision']} by {approval['approver']} at {approval['at']}"
        if approval.get("comment"):
            text += f" ({approval['comment']})"
    result = state.get("action_result")
    if result:
        text += f" | result: {result['result']}"
    return text


def verification_text(state: State) -> str:
    v = state.get("verification")
    if v:
        return ("RECOVERED: " if v["recovered"] else "NOT RECOVERED: ") + v["summary"]
    result = state.get("action_result")
    if result and result.get("dry_run"):
        return f"not verified: dry run, nothing was changed ({result['result']})"
    if result and not result.get("done"):
        return f"not verified: the action did not complete ({result['result']})"
    approval = state.get("approval")
    if approval and approval["decision"] != "approved":
        return "not verified: the action was rejected"
    return "not verified: no action taken"


def timeline(state: State) -> list[dict]:
    events = [{"at": state.get("started_at", ""), "event": f"alert received: {state.get('alert')}"}]
    for r in state.get("tool_history") or []:
        args = ", ".join(f"{k}={v}" for k, v in r.get("args", {}).items())
        line = f"{r['phase']}: {r['tool']}({args}) -> {r['outcome']}"
        if r.get("hypothesis"):
            line += f" [checking: {r['hypothesis']}]"
        events.append({"at": r.get("at", ""), "event": line})
    if state.get("stop_reason"):
        events.append({"at": "", "event": f"investigation ended: {state['stop_reason']}"})
    if state.get("approval"):
        a = state["approval"]
        note = f" ({a['comment']})" if a.get("comment") else ""
        events.append({"at": a["at"], "event": f"action {a['decision']} by {a['approver']}{note}"})
    if state.get("verification"):
        v = state["verification"]
        events.append({"at": v["at"], "event": f"verification: {verification_text(state)}"})
    return events


def follow_ups(state: State) -> list[str]:
    finding = state.get("finding") or {}
    cause = str(finding.get("likely_cause", "")).upper()
    items = []
    if cause.startswith("INCONCLUSIVE"):
        items.append("Investigate manually: the agent could not find a cause.")
    v = state.get("verification")
    if v and not v["recovered"]:
        items.append(f"The fix did not restore {v['service']}: check it by hand "
                     f"({'; '.join(v['remaining_problems'])}).")
    approval = state.get("approval")
    if approval and approval["decision"] != "approved":
        items.append("The proposed action was rejected: decide on a fix by hand.")
    result = state.get("action_result")
    if result and result.get("dry_run"):
        items.append("Dry run: nothing was changed. Apply the fix by hand if it is still wanted.")
    elif result and not result.get("done"):
        items.append(f"The action did not complete ({result['result']}): fix by hand.")
    proposal = state.get("proposed_action") or {}
    if proposal.get("action") == "none" and not cause.startswith(("INCONCLUSIVE", "NO PROBLEM")):
        items.append("A cause was found but no automatic fix fits: plan a fix.")
    for h in state.get("hypotheses") or []:
        if h["status"] == "open":
            items.append(f"Unchecked hypothesis: {h['text']}")
    if v and v["recovered"]:
        items.append("Find out why the change caused the problem before re-applying it."
                     if proposal.get("action") == "rollback_change" else
                     "Watch the service: a restart hides the cause, it does not remove it.")
    return items


def _bullets(lines: list[str], empty: str) -> list[str]:
    return [f"- {line}" for line in lines] or [f"- {empty}"]


def build_report(state: State) -> tuple[dict, str]:
    """(row for the database, Markdown text)."""
    finding = state.get("finding") or {}
    title = f"{state.get('alert', '')} -> {finding.get('likely_cause', '')}"[:200]
    usage = state.get("usage") or {}
    row = {
        "run_id": state.get("run_id"),
        "thread_id": state.get("thread_id"),
        "alert": state.get("alert", ""),
        "title": title,
        "likely_cause": finding.get("likely_cause", ""),
        "service": finding.get("service"),
        "confidence": finding.get("confidence"),
        "evidence": finding.get("evidence", []),
        "timeline": timeline(state),
        "action": action_text(state),
        "approver": (state.get("approval") or {}).get("approver"),
        "verification": verification_text(state),
        "follow_ups": follow_ups(state),
        "stop_reason": state.get("stop_reason"),
        "tokens": state.get("tokens", 0),
        "cost_usd": usage.get("cost_usd"),
    }
    c = state.get("counters") or {}
    cost = (f" | cost ${usage['cost_usd']:.4f} ({usage.get('input', 0)} input, "
            f"{usage.get('cached', 0)} cached, {usage.get('output', 0)} output tokens)"
            if usage else "")
    md = [
        f"# {title}",
        "",
        f"- **Alert:** {row['alert']}",
        f"- **Likely cause:** {row['likely_cause']}",
        f"- **Service:** {row['service']}",
        f"- **Confidence:** {row['confidence']}",
        f"- **Action:** {row['action']}",
        f"- **Verification:** {row['verification']}",
        (f"- **Run:** {row['run_id']} (thread {row['thread_id']}) | tokens {row['tokens']} | "
         f"LLM steps {state.get('steps', 0)}{cost}"),
        f"- **Investigation ended:** {row['stop_reason'] or 'n/a'}",
        f"- **Counters:** {json.dumps({k: v for k, v in c.items() if v})}",
        "",
        "## Evidence",
        *_bullets(row["evidence"], "(none)"),
        "",
        "## Hypotheses",
        *_bullets([f"[{h['status']}] {h['text']}" + (f" ({'; '.join(h['evidence'])})"
                                                     if h["evidence"] else "")
                   for h in state.get("hypotheses") or []], "(none recorded)"),
        "",
        "## Timeline (UTC)",
        *_bullets([f"{e['at']} {e['event']}".strip() for e in row["timeline"]], "(empty)"),
        "",
        "## Follow-ups",
        *_bullets(row["follow_ups"], "none"),
        "",
    ]
    return row, "\n".join(md)


def write_report(state: State, report_dir: Path, store) -> dict:
    row, markdown = build_report(state)
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = report_dir / f"{stamp}-{state.get('run_id') or 'run'}.md"
    path.write_text(markdown)
    row["markdown_path"] = str(path)
    row["markdown"] = markdown
    db_id, db_error = None, None
    if store is not None:
        try:
            db_id = store.save(row)
        except Exception as e:  # noqa: BLE001 - the Markdown report still exists
            db_error = str(e)[:200]
    return {"path": str(path), "db_id": db_id, "db_error": db_error, "title": row["title"]}
