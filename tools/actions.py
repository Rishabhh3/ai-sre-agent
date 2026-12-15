"""Action tools: they CHANGE the system. Only the graph's apply_fix node calls them,
after a person approved. Their results never name the private part of a change."""
import logging
import subprocess
from datetime import UTC, datetime

from tools import changelog, flags
from tools.config import HIDDEN
from tools.service_health import resolve_service

log = logging.getLogger(__name__)
ACTOR = "ai-sre-agent"
RESTART_TIMEOUT_S = 60
ROLLBACK_VARIANT = "off"  # every demo fault's "not active" variant

LOOKUP_SQL = "SELECT id, service, kind, description, hidden_ref FROM changes WHERE id = %(id)s"


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _docker_restart(name: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "restart", name], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=RESTART_TIMEOUT_S, check=False)


def restart_service(service: str | None) -> dict:
    name, error = resolve_service(service)
    if error:
        return error
    if name in HIDDEN:  # resolve_service already hides these; belt and braces
        return {"error": "Unknown service."}
    started = _now()
    out = _docker_restart(name)
    if out.returncode != 0:
        return {"service": name, "result": "restart failed", "detail": out.stderr.strip()[-200:]}
    change_id = changelog.record_change(name, "restart", "restarted to recover from an incident",
                                        ACTOR)
    log.info("restart_service %s (change %s)", name, change_id)
    return {"service": name, "result": "restarted", "at": started, "recorded_as_change": change_id}


def rollback_change(change_id) -> dict:
    """Undo a recorded change. A deploy's rollback also replaces the service's containers."""
    try:
        change_id = int(str(change_id).strip())
    except (TypeError, ValueError):
        return {"error": f"change_id must be a number, got {change_id!r}"}
    with changelog._connect() as conn:
        row = conn.execute(LOOKUP_SQL, {"id": change_id}).fetchone()
    if row is None:
        return {"error": f"no change with id {change_id}"}
    base = {"change_id": change_id, "service": row["service"], "description": row["description"]}
    if not row["hidden_ref"]:
        return base | {"result": "cannot be rolled back automatically: no rollback is recorded "
                                 "for this change"}
    at = _now()
    try:
        flags.set_flag(row["hidden_ref"], ROLLBACK_VARIANT)
    except Exception as e:  # noqa: BLE001 - the reason stays in our log, not in the result
        log.error("rollback of change %s failed: %s", change_id, e)
        return base | {"result": "rollback failed"}
    rollback_id = changelog.record_change(row["service"], "rollback",
                                          f"rolled back change {change_id}: {row['description']}",
                                          ACTOR)
    log.info("rollback_change %s done (recorded as change %s)", change_id, rollback_id)
    done = base | {"result": "rolled back", "at": at, "recorded_as_change": rollback_id}
    if row["kind"] == "deploy" and row["service"] not in HIDDEN:
        # Rolling back a deploy puts the previous version on fresh containers, so state the
        # bad version built up in memory goes with it.
        out = _docker_restart(row["service"])
        done["containers_replaced"] = out.returncode == 0
        if out.returncode != 0:
            log.error("rollback of change %s: restart failed: %s", change_id, out.stderr.strip())
    return done
