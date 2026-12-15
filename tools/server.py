"""MCP server: the single front door for all agent tools."""
import json
import logging
import sys

from mcp.server import MCPServer

from tools.changelog import get_recent_changes as _get_recent_changes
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
    Shows every service: running or not, recent restarts and crash clues,
    and CPU / memory compared with normal (baseline). Only unusual
    services are highlighted. Restarts and crashes are the strongest clues."""
    return _out(_get_service_health())


@mcp.tool()
def get_recent_changes(since_minutes: int = 120) -> str:
    """List deploys and config changes in the last `since_minutes` minutes (UTC times).
    A change shortly before the problem started is a strong suspect, but some
    changes are unrelated. Check the timing against the symptoms."""
    return _out(_get_recent_changes(since_minutes))


if __name__ == "__main__":
    mcp.run()