"""Approval requests: the agent asks, a person answers (web page or CLI).

A run that reaches the approval step with --approval web stores a request here and
polls until someone decides on the web page (agent/web.py). Each request has a
random token that the page's form must send back, so another site cannot post a
decision blindly. Decisions are final: only a pending request can be decided.
"""
import asyncio
import secrets
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from psycopg.rows import dict_row

from agent.report import DB_URL

STATUSES = ("pending", "approved", "rejected", "expired")

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS approvals (
    id            BIGSERIAL PRIMARY KEY,
    interrupt_id  TEXT NOT NULL UNIQUE,
    thread_id     TEXT NOT NULL,
    run_id        TEXT,
    alert         TEXT NOT NULL,
    request       JSONB NOT NULL,
    token         TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'pending',
    approver      TEXT,
    comment       TEXT,
    requested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at    TIMESTAMPTZ
)"""

INSERT_SQL = """
INSERT INTO approvals (interrupt_id, thread_id, run_id, alert, request, token)
VALUES (%(interrupt_id)s, %(thread_id)s, %(run_id)s, %(alert)s, %(request)s, %(token)s)
ON CONFLICT (interrupt_id) DO NOTHING"""

DECIDE_SQL = """
UPDATE approvals SET status = %(status)s, approver = %(approver)s, comment = %(comment)s,
                     decided_at = now()
WHERE id = %(id)s AND status = 'pending' AND token = %(token)s
RETURNING *"""

EXPIRE_SQL = """
UPDATE approvals SET status = 'expired', approver = %(approver)s, decided_at = now()
WHERE id = %(id)s AND status = 'pending'
RETURNING *"""


def _now() -> datetime:
    return datetime.now(UTC)


def _clean(text: str | None, limit: int) -> str | None:
    text = " ".join(str(text or "").split())[:limit]
    return text or None


class PostgresApprovals:
    """The approvals table in the project's Postgres."""

    def __init__(self, url: str = DB_URL):
        self.url = url
        self._ready = False

    def _conn(self):
        import psycopg

        conn = psycopg.connect(self.url, row_factory=dict_row)
        if not self._ready:
            conn.execute(CREATE_SQL)
            conn.commit()
            self._ready = True
        return conn

    def create(self, interrupt_id: str, thread_id: str, run_id: str | None, alert: str,
               request: dict) -> dict:
        """Store a request (once per interrupt: a resumed run gets the same row back)."""
        from psycopg.types.json import Jsonb

        with self._conn() as conn:
            conn.execute(INSERT_SQL, {"interrupt_id": interrupt_id, "thread_id": thread_id,
                                      "run_id": run_id, "alert": alert, "request": Jsonb(request),
                                      "token": secrets.token_urlsafe(16)})
            return conn.execute("SELECT * FROM approvals WHERE interrupt_id = %(i)s",
                                {"i": interrupt_id}).fetchone()

    def get(self, approval_id: int) -> dict | None:
        with self._conn() as conn:
            return conn.execute("SELECT * FROM approvals WHERE id = %(id)s",
                                {"id": approval_id}).fetchone()

    def decide(self, approval_id: int, approved: bool, approver: str, comment: str | None,
               token: str) -> dict | None:
        """Record the decision; None if the request is not pending or the token is wrong."""
        with self._conn() as conn:
            return conn.execute(DECIDE_SQL, {
                "id": approval_id, "status": "approved" if approved else "rejected",
                "approver": _clean(approver, 100) or "unknown", "comment": _clean(comment, 500),
                "token": token}).fetchone()

    def expire(self, approval_id: int, note: str) -> dict | None:
        with self._conn() as conn:
            return conn.execute(EXPIRE_SQL, {"id": approval_id, "approver": note}).fetchone()

    def list(self, status: str | None = None, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            return conn.execute(
                "SELECT * FROM approvals WHERE (%(s)s::text IS NULL OR status = %(s)s) "
                "ORDER BY requested_at DESC LIMIT %(n)s", {"s": status, "n": limit}).fetchall()


class MemoryApprovals:
    """The same interface in memory (tests, and runs with --checkpointer memory)."""

    def __init__(self):
        self.rows: dict[int, dict] = {}

    def create(self, interrupt_id, thread_id, run_id, alert, request) -> dict:
        for row in self.rows.values():
            if row["interrupt_id"] == interrupt_id:
                return dict(row)
        row_id = len(self.rows) + 1
        self.rows[row_id] = {
            "id": row_id, "interrupt_id": interrupt_id, "thread_id": thread_id, "run_id": run_id,
            "alert": alert, "request": request, "token": secrets.token_urlsafe(16),
            "status": "pending", "approver": None, "comment": None, "requested_at": _now(),
            "decided_at": None}
        return dict(self.rows[row_id])

    def get(self, approval_id) -> dict | None:
        row = self.rows.get(int(approval_id))
        return dict(row) if row else None

    def decide(self, approval_id, approved, approver, comment, token) -> dict | None:
        row = self.rows.get(int(approval_id))
        if not row or row["status"] != "pending" or not secrets.compare_digest(row["token"], token):
            return None
        row |= {"status": "approved" if approved else "rejected",
                "approver": _clean(approver, 100) or "unknown", "comment": _clean(comment, 500),
                "decided_at": _now()}
        return dict(row)

    def expire(self, approval_id, note) -> dict | None:
        row = self.rows.get(int(approval_id))
        if not row or row["status"] != "pending":
            return None
        row |= {"status": "expired", "approver": note, "decided_at": _now()}
        return dict(row)

    def list(self, status=None, limit=50) -> list[dict]:
        rows = [dict(r) for r in self.rows.values() if status in (None, r["status"])]
        return sorted(rows, key=lambda r: r["requested_at"], reverse=True)[:limit]


def as_answer(row: dict) -> dict:
    """A decided row as the approval node's resume value."""
    at = row.get("decided_at") or _now()
    return {"decision": "approve" if row["status"] == "approved" else "reject",
            "approver": row.get("approver") or "unknown",
            "comment": row.get("comment") or ("no decision in time: treated as rejected"
                                              if row["status"] == "expired" else None),
            "at": at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}


async def wait_for_decision(store, approval_id: int, timeout_s: float, poll_s: float = 2.0,
                            sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> dict:
    """Poll until the request is decided; past `timeout_s` it expires (= rejected)."""
    waited = 0.0
    while True:
        row = store.get(approval_id)
        if row and row["status"] != "pending":
            return row
        if waited >= timeout_s:
            expired = store.expire(approval_id, f"nobody (no answer in {timeout_s / 60:g} min)")
            return expired or store.get(approval_id)  # decided at the last moment
        await sleep(poll_s)
        waited += poll_s
