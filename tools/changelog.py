"""Change log: what changed in the system, and when."""
import json
import logging
import os
import sys
from datetime import UTC, datetime, timedelta

import psycopg
from psycopg.rows import dict_row

DB_URL = os.getenv("DATABASE_URL", "postgresql://sre:sre@localhost:5433/sre")

log = logging.getLogger(__name__)

# The agent-facing query. It deliberately does NOT select hidden_ref.
RECENT_SQL = """
    SELECT id, changed_at, service, kind, description, changed_by
    FROM changes
    WHERE changed_at >= %(since)s
      AND (%(service)s::text IS NULL OR service = %(service)s)
    ORDER BY changed_at DESC
    LIMIT 20
"""

INSERT_SQL = """
    INSERT INTO changes (changed_at, service, kind, description, changed_by, hidden_ref)
    VALUES (COALESCE(%(changed_at)s::timestamptz, now()),
            %(service)s, %(kind)s, %(description)s, %(changed_by)s, %(hidden_ref)s)
    RETURNING id
"""


def _connect() -> psycopg.Connection:
    return psycopg.connect(DB_URL, row_factory=dict_row)


def record_change(
    service: str,
    kind: str,
    description: str,
    changed_by: str,
    hidden_ref: str | None = None,
    changed_at: datetime | None = None,
) -> int:
    """Used by the scenario runner and the fix tools. Not an agent tool."""
    params = {
        "changed_at": changed_at, "service": service, "kind": kind,
        "description": description, "changed_by": changed_by, "hidden_ref": hidden_ref,
    }
    with _connect() as conn:
        return conn.execute(INSERT_SQL, params).fetchone()["id"]


def get_recent_changes(minutes: int = 120, service: str | None = None) -> dict:
    """Agent tool: recent changes, newest first, without any private fields."""
    since = datetime.now(UTC) - timedelta(minutes=minutes)
    with _connect() as conn:
        rows = conn.execute(RECENT_SQL, {"since": since, "service": service}).fetchall()
    changes = [
        {**r, "changed_at": r["changed_at"].astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
        for r in rows
    ]
    return {"window": f"last {minutes} min", "count": len(changes), "changes": changes}


if __name__ == "__main__":
    # Record:  python -m tools.changelog add <service> <kind> "<description>" <who>
    # List:    python -m tools.changelog
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    if len(sys.argv) == 6 and sys.argv[1] == "add":
        _, _, svc, kind, desc, who = sys.argv
        log.info("Recorded change %s", record_change(svc, kind, desc, who))
    else:
        log.info("%s", json.dumps(get_recent_changes(), indent=2))