"""Action tools: they CHANGE the system. Only the graph's apply_fix node calls them,
after a person approved. Approval does not widen their reach: a container outside the demo's
Compose project is refused here, when the action runs. Their results never name the private
part of a change.

    restart_service  restart one container
    rollback_change  undo a recorded change (for a fault change: turn its hidden switch off)
    scale_service    raise one container's memory/CPU limits in place (docker update)
    clear_disk       delete old temp files inside one container

Every action is recorded in the change log. Service actions have a cooldown: the
agent may not act on the same service again within ACTION_COOLDOWN_MIN minutes, so a
fix that does not help cannot be repeated in a loop.
"""
import logging
import os
import subprocess
from datetime import UTC, datetime, timedelta

from tools import changelog, flags
from tools.config import HIDDEN
from tools.service_health import resolve_service
from tools.shop_containers import DockerUnavailable

log = logging.getLogger(__name__)
ACTOR = "ai-sre-agent"
RESTART_TIMEOUT_S = 60
DOCKER_TIMEOUT_S = 30
ROLLBACK_VARIANT = "off"  # every demo fault's "not active" variant
COOLDOWN_MIN = int(os.getenv("ACTION_COOLDOWN_MIN", "30"))
MAX_SCALE_FACTOR = 2.0
MAX_MEMORY_MB = int(os.getenv("SCALE_MAX_MEMORY_MB", "4096"))
MAX_CPUS = float(os.getenv("SCALE_MAX_CPUS", "4"))
CLEAR_DIRS = ("/tmp", "/var/tmp")
CLEAR_MIN_AGE_MIN = 10   # files younger than this may still be in use
MIB = 1024 * 1024

LOOKUP_SQL = "SELECT id, service, kind, description, hidden_ref FROM changes WHERE id = %(id)s"
RECENT_ACTIONS_SQL = """
    SELECT id, changed_at, kind FROM changes
    WHERE service = %(service)s AND changed_by = %(actor)s AND kind = ANY(%(kinds)s)
      AND changed_at >= %(since)s
    ORDER BY changed_at DESC LIMIT 1"""
SERVICE_ACTION_KINDS = ["restart", "scale", "clear_disk"]


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _docker(argv: list[str], timeout: int = DOCKER_TIMEOUT_S) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *argv], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=timeout, check=False)


def _target(service: str | None) -> tuple[str | None, dict | None]:
    """The container to act on, or an error result (outside the shop, hidden, or cooling down)."""
    name, error = resolve_service(service)
    if error:
        return None, error
    if name in HIDDEN:  # resolve_service already hides these; belt and braces
        return None, {"error": "Unknown service."}
    recent = last_agent_action(name)
    if recent:
        return None, {"service": name, "result": (
            f"refused: the agent already acted on {name} at {recent} (cooldown "
            f"{COOLDOWN_MIN} min). Ask a person to decide what to do next")}
    return name, None


def last_agent_action(service: str, minutes: int | None = None) -> str | None:
    """When the agent last restarted/scaled/cleared `service` within the cooldown, or None."""
    minutes = COOLDOWN_MIN if minutes is None else minutes
    if minutes <= 0:
        return None
    params = {"service": service, "actor": ACTOR, "kinds": SERVICE_ACTION_KINDS,
              "since": datetime.now(UTC) - timedelta(minutes=minutes)}
    with changelog._connect() as conn:
        row = conn.execute(RECENT_ACTIONS_SQL, params).fetchone()
    if not row:
        return None
    return row["changed_at"].astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def restart_service(service: str | None) -> dict:
    name, error = _target(service)
    if error:
        return error
    started = _now()
    out = _docker(["restart", name], timeout=RESTART_TIMEOUT_S)
    if out.returncode != 0:
        return {"service": name, "result": "restart failed", "detail": out.stderr.strip()[-200:]}
    change_id = changelog.record_change(name, "restart", "restarted to recover from an incident",
                                        ACTOR)
    log.info("restart_service %s (change %s)", name, change_id)
    return {"service": name, "result": "restarted", "at": started, "recorded_as_change": change_id}


def _replace_containers(service: str) -> tuple[bool, str]:
    """Restart the service a deploy was rolled back for: (done, why not). The change log is
    free text, so its service name is checked against the shop like any other."""
    try:
        name, error = resolve_service(service)
    except DockerUnavailable as e:
        return False, str(e)
    if error:
        return False, error["error"]
    out = _docker(["restart", name], timeout=RESTART_TIMEOUT_S)
    return out.returncode == 0, "" if out.returncode == 0 else out.stderr.strip()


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
        done["containers_replaced"], problem = _replace_containers(row["service"])
        if problem:
            log.error("rollback of change %s: restart failed: %s", change_id, problem)
    return done


# ---------- scale_service ----------

def _limits(name: str) -> dict:
    out = _docker(["inspect", name, "--format",
                   "{{.HostConfig.Memory}} {{.HostConfig.MemorySwap}} {{.HostConfig.NanoCpus}}"])
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip()[-200:])
    memory, swap, nano = (int(v) for v in out.stdout.split())
    return {"memory": memory, "swap": swap, "cpus": nano / 1e9}


def _mib(n: int) -> str:
    return f"{n / MIB:.0f} MiB"


def plan_scale(limits: dict, factor: float) -> tuple[list[str], list[str]]:
    """(docker update flags, human-readable changes); both empty if nothing can grow."""
    flags_, changes = [], []
    memory, swap, cpus = limits["memory"], limits["swap"], limits["cpus"]
    if memory > 0:
        new_memory = min(int(memory * factor), MAX_MEMORY_MB * MIB)
        if new_memory > memory:
            flags_ += ["--memory", str(new_memory)]
            if swap > 0:  # keep the same swap headroom; docker refuses memory above memory-swap
                flags_ += ["--memory-swap", str(max(new_memory, int(swap * new_memory / memory)))]
            changes.append(f"memory {_mib(memory)} -> {_mib(new_memory)}")
    if cpus > 0:
        new_cpus = round(min(cpus * factor, MAX_CPUS), 2)
        if new_cpus > cpus:
            flags_ += ["--cpus", f"{new_cpus:g}"]
            changes.append(f"cpus {cpus:g} -> {new_cpus:g}")
    return flags_, changes


def scale_service(service: str | None, factor: float = MAX_SCALE_FACTOR) -> dict:
    """Raise the container's memory and CPU limits by `factor` (at most 2x), live.

    The demo's containers have fixed names, so there are no replicas to add: this is
    vertical scaling. It lasts until the container is recreated from its compose file.
    """
    try:
        factor = float(factor)
    except (TypeError, ValueError):
        return {"error": f"factor must be a number, got {factor!r}"}
    if not 1.0 < factor <= MAX_SCALE_FACTOR:
        return {"error": f"factor must be above 1 and at most {MAX_SCALE_FACTOR:g}"}
    name, error = _target(service)
    if error:
        return error
    try:
        limits = _limits(name)
    except Exception as e:  # noqa: BLE001 - reported, nothing changed
        return {"service": name, "result": "scale failed", "detail": str(e)[:200]}
    update_flags, changes = plan_scale(limits, factor)
    if not update_flags:
        return {"service": name, "result": ("nothing to scale: the container has no memory or "
                                            "CPU limit, or its limits are at the maximum")}
    at = _now()
    out = _docker(["update", *update_flags, name])
    if out.returncode != 0:
        return {"service": name, "result": "scale failed", "detail": out.stderr.strip()[-200:]}
    what = "; ".join(changes)
    change_id = changelog.record_change(name, "scale", f"scaled up: {what}", ACTOR)
    log.info("scale_service %s: %s (change %s)", name, what, change_id)
    return {"service": name, "result": "scaled", "at": at, "changes": changes,
            "note": "lasts until the container is recreated", "recorded_as_change": change_id}


# ---------- clear_disk ----------

def _du_kb(name: str) -> dict[str, int] | None:
    """KB used in each existing CLEAR_DIRS folder; None if the image has no du."""
    out = _docker(["exec", name, "du", "-sk", *CLEAR_DIRS])
    sizes = {}
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1] in CLEAR_DIRS:
            sizes[parts[1]] = int(parts[0])
    return sizes if sizes or out.returncode == 0 else None


def clear_disk(service: str | None) -> dict:
    """Delete regular files older than CLEAR_MIN_AGE_MIN minutes from the container's
    temp folders (/tmp, /var/tmp). Nothing else is touched."""
    name, error = _target(service)
    if error:
        return error
    before = _du_kb(name)
    if not before:
        return {"service": name, "result": ("cannot clear disk: the container image has no "
                                             "shell tools (du/find) or no temp folders")}
    dirs = sorted(before)
    at = _now()
    out = _docker(["exec", name, "find", *dirs, "-xdev", "-type", "f",
                   "-mmin", f"+{CLEAR_MIN_AGE_MIN}", "-delete"], timeout=120)
    if out.returncode != 0 and "not found" in (out.stderr or "").lower():
        return {"service": name, "result": "cannot clear disk: the container image has no find"}
    after = _du_kb(name) or {}
    freed_kb = max(0, sum(before.values()) - sum(after.values()))
    what = (f"deleted temp files older than {CLEAR_MIN_AGE_MIN} min in {', '.join(dirs)}: "
            f"freed {freed_kb / 1024:.1f} MiB")
    change_id = changelog.record_change(name, "clear_disk", what, ACTOR)
    log.info("clear_disk %s: %s (change %s)", name, what, change_id)
    result = {"service": name, "result": "cleared", "at": at, "freed_mb": round(freed_kb / 1024, 1),
              "folders": dirs, "recorded_as_change": change_id}
    if out.returncode != 0:
        result["note"] = "some files could not be deleted: " + out.stderr.strip()[-150:]
    return result
