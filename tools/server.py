"""MCP server: the single front door for all agent tools."""
import json
import logging
import sys
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from pydantic import BeforeValidator

from tools import actions as _actions
from tools.changelog import get_recent_changes as _get_recent_changes
from tools.metrics import Metric
from tools.metrics import query_metrics as _query_metrics
from tools.safe_command import Command as SafeCommand
from tools.safe_command import run_safe_command as _run_safe_command
from tools.scrub import redact_flag_names, scrub
from tools.service_health import get_service_health as _get_service_health
from tools.traces import get_traces as _get_traces

# Logs must go to stderr. stdout is reserved for MCP messages.
logging.basicConfig(stream=sys.stderr, level=logging.INFO)
log = logging.getLogger(__name__)

mcp = MCPServer("ai-sre-tools")


def _blank_to_none(value: Any) -> Any:
    """LLMs and forms often send "" for an argument they mean to leave out."""
    return None if isinstance(value, str) and not value.strip() else value


# Optional in the schema (not required, default null) and "" / "  " count as left out.
# The check runs before type validation, so an enum like Metric still shows its choices.
Blank = BeforeValidator(_blank_to_none)
OptionalMetric = Annotated[Metric | None, Blank]
OptionalMinutes = Annotated[int | None, Blank]
OptionalInt = Annotated[int | None, Blank]
OptionalTraceKind = Annotated[Literal["errors", "slow"] | None, Blank]
OptionalStr = Annotated[str | None, Blank]


def _out(result) -> str:
    """Scrub, then turn into compact JSON for the LLM (no indentation: fewer tokens).

    Final guard: if a flag name survived scrub(), redact it here and warn on stderr
    (never seen by the agent), so the leak gets fixed at its source.
    """
    text, leaked = redact_flag_names(json.dumps(scrub(result), default=str, ensure_ascii=False, separators=(",", ":")))
    if leaked:
        log.warning("anti-cheat guard redacted flag name(s) that got past scrub(): %s", leaked)
    return text


@mcp.tool()
def get_service_health() -> str:
    """Call this FIRST in every investigation.
    Lists services that look unusual vs their own baseline (restarts, crash
    clues, CPU or memory well above normal) with the reasons and every number
    next to its baseline value. CPU counts only when it is over 1.5x baseline AND
    high in absolute terms (over 25% of one core, or half the container's CPU limit).
    Normal services are listed by name only.
    Restarts and crashes are the strongest clues."""
    return _out(_get_service_health())


@mcp.tool()
def get_recent_changes(since_minutes: int = 120) -> str:
    """List deploys and config changes in the last `since_minutes` minutes (UTC times).
    A change shortly before the problem started is a strong suspect, but some
    changes are unrelated. Check the timing against the symptoms."""
    return _out(_get_recent_changes(since_minutes))


@mcp.tool()
def query_metrics(
    service: OptionalStr = None, metric: OptionalMetric = None, minutes: OptionalMinutes = 30
) -> str:
    """Metrics judged against each service's healthy baseline, over the last `minutes`
    (default 30).
    OVERVIEW (leave service out): every service at once, but only the metrics that are
    abnormal now or were abnormal earlier in the window, one line each; normal services are
    listed by name. Use this to find which services are affected, instead of checking
    services one by one.
    ONE SERVICE (service given): all five numbers for that service, to confirm a symptom or
    find when it started.
    metric: latency_p95 (server p95, ms), error_rate (% of requests),
    request_rate (req/s), cpu (% of one core) or memory (% of memory limit).
    Leave it out to get all five.
    Each metric gives now / min / max, trend, normal range, a verdict
    (normal, ABOVE NORMAL or BELOW NORMAL with a ratio), when it first went
    abnormal (UTC) and any data gaps. If an earlier, separate episode
    came first, current_since says when the one seen now began. Latency and errors are not judged for
    services under 0.1 req/s: too few requests to mean anything."""
    return _out(_query_metrics(service, metric, 30 if minutes is None else minutes))


@mcp.tool()
def get_traces(
    service: str,
    kind: OptionalTraceKind = "errors",
    minutes: OptionalInt = 15,
    limit: OptionalInt = 20,
) -> str:
    """Look inside requests involving ONE service, from distributed traces
    (last `minutes`, default 15).
    kind="errors" (default): failed requests grouped by where the error started
    (the deepest failing service + operation), each with the typical call path
    (e.g. frontend → checkout → payment), an example error message and the first and
    last error time (UTC). error_rate_in_recent_sample is the share of the most recent
    traces that failed; failed_traces_examined says whether `limit` cut the list short.
    kind="slow": the slowest requests through the service grouped by operation. Each
    operation's recent p95 is judged against its healthy p95 (the slowest requests are
    always above average, so "within normal range" means no real slowdown), with how
    the time splits across services.
    Use it after get_service_health or query_metrics points at a service, to see
    WHERE requests fail or spend their time. Known background traffic is excluded."""
    return _out(_get_traces(
        service, kind or "errors",
        15 if minutes is None else minutes, 20 if limit is None else limit,
    ))


@mcp.tool()
def run_safe_command(command: SafeCommand, container: OptionalStr = None) -> str:
    """Run one read-only diagnostic command from a fixed menu (no shell).
    command:
      list_containers: every shop container with its status and uptime (no container needed)
      disk_usage: df -h inside the container
      container_config: image, command, restart policy and env vars (secrets redacted)
      network_settings: tc qdisc show inside the container (added delay / packet loss rules)
      recent_output: the container's last 50 output lines (UTC timestamps)
    container: a service name from get_service_health or list_containers.
    Minimal images may lack df or tc; the result then says so. Output is cut to about
    60 lines / 3000 characters, with a note when cut."""
    return _out(_run_safe_command(command, container))


# ---------- action tools: they CHANGE the system ----------
# Only the agent's apply_fix node calls these, after a person approved.
# The investigating LLM is never given them (agent/tools.py READ_ONLY).

@mcp.tool()
def restart_service(service: str) -> str:
    """ACTION (changes the system; needs human approval): restart one service's container."""
    log.info("ACTION restart_service(%s)", service)
    return _out(_actions.restart_service(service))


@mcp.tool()
def rollback_change(change_id: int) -> str:
    """ACTION (changes the system; needs human approval): undo a change from get_recent_changes,
    by its id."""
    log.info("ACTION rollback_change(%s)", change_id)
    return _out(_actions.rollback_change(change_id))


@mcp.tool()
def scale_service(service: str, factor: float = 2.0) -> str:
    """ACTION (changes the system; needs human approval): raise one service's memory and CPU
    limits by `factor` (above 1, at most 2), without a restart."""
    log.info("ACTION scale_service(%s, %s)", service, factor)
    return _out(_actions.scale_service(service, factor))


@mcp.tool()
def clear_disk(service: str) -> str:
    """ACTION (changes the system; needs human approval): delete old temp files (/tmp, /var/tmp)
    inside one service's container."""
    log.info("ACTION clear_disk(%s)", service)
    return _out(_actions.clear_disk(service))


if __name__ == "__main__":
    mcp.run()