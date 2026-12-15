"""MCP server: the single front door for all agent tools."""
import json
import logging
import sys

from mcp.server import MCPServer

from tools.changelog import get_recent_changes as _get_recent_changes
from tools.metrics import Metric
from tools.metrics import query_metrics as _query_metrics
from tools.scrub import scrub
from tools.service_health import get_service_health as _get_service_health

# Logs must go to stderr. stdout is reserved for MCP messages.
logging.basicConfig(stream=sys.stderr, level=logging.INFO)

mcp = MCPServer("ai-sre-tools")


def _out(result) -> str:
    """Scrub, then turn into compact text for the LLM."""
    return json.dumps(scrub(result), default=str, indent=1)


@mcp.tool()
def get_service_health() -> str:
    """Call this FIRST in every investigation.
    Lists services that look unusual vs their own baseline (restarts, crash
    clues, CPU or memory well above normal) with the reasons and every number
    next to its baseline value. Normal services are listed by name only.
    Restarts and crashes are the strongest clues."""
    return _out(_get_service_health())


@mcp.tool()
def get_recent_changes(since_minutes: int = 120) -> str:
    """List deploys and config changes in the last `since_minutes` minutes (UTC times).
    A change shortly before the problem started is a strong suspect, but some
    changes are unrelated. Check the timing against the symptoms."""
    return _out(_get_recent_changes(since_minutes))


@mcp.tool()
def query_metrics(service: str, metric: Metric | None = None, minutes: int = 30) -> str:
    """Check ONE service's numbers over the last `minutes` (default 30), each judged
    against that service's healthy baseline. Use it to confirm a symptom or find
    when it started, e.g. after get_service_health points at a service.
    metric: latency_p95 (server p95, ms), error_rate (% of requests),
    request_rate (req/s), cpu (% of one core) or memory (% of memory limit).
    Leave it out to get all five.
    Each metric gives now / min / max, trend, normal range, a verdict
    (normal, ABOVE NORMAL or BELOW NORMAL with a ratio), when it first went
    abnormal (UTC) and any data gaps. Latency and errors are not judged for
    services under 0.1 req/s: too few requests to mean anything."""
    return _out(_query_metrics(service, metric, minutes))


if __name__ == "__main__":
    mcp.run()