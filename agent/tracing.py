"""Langfuse tracing: replay every step of a run and see why the agent did it.

Each graph node is a span; each LLM call is a generation with its full prompt, the
reply, the model's reasoning (when the model returns it) and token counts; each tool
call shows its arguments, including the hypothesis it checks, and its result. A run's
traces share one Langfuse session: the thread id. A run that pauses for approval and
resumes later adds a second trace to the same session.

Off unless LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set; AGENT_TRACING=off
turns it off even then. LANGFUSE_BASE_URL is the Langfuse server
(default https://cloud.langfuse.com). A failing Langfuse never stops a run.

Traces are for people only: the agent never reads them. As everywhere else, flag
names are redacted from everything sent.
"""
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from tools.scrub import redact_flag_names

log = logging.getLogger(__name__)
TRACE_NAME = "incident"


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    if str(env.get("AGENT_TRACING", "on")).strip().lower() in ("off", "0", "false", "no"):
        return False
    return bool(env.get("LANGFUSE_PUBLIC_KEY", "").strip() and
                env.get("LANGFUSE_SECRET_KEY", "").strip())


def mask(*, data: Any, **_: Any) -> Any:
    """Redact flag names from anything sent to Langfuse (strings, dicts, lists)."""
    if isinstance(data, str):
        return redact_flag_names(data)[0]
    if isinstance(data, dict):
        return {k: mask(data=v) for k, v in data.items()}
    if isinstance(data, list | tuple):
        return [mask(data=v) for v in data]
    return data


@dataclass
class Tracing:
    enabled: bool = False
    config: dict = field(default_factory=dict)   # merge into the graph's run config
    handler: Any = None
    client: Any = None

    def trace_url(self) -> str | None:
        trace_id = getattr(self.handler, "last_trace_id", None)
        if not (self.enabled and trace_id):
            return None
        try:
            return self.client.get_trace_url(trace_id=trace_id)
        except Exception as e:  # noqa: BLE001 - tracing must never break a run
            log.warning("could not build the Langfuse trace URL: %s", e)
            return None

    def flush(self) -> None:
        if not self.enabled:
            return
        try:
            self.client.flush()
        except Exception as e:  # noqa: BLE001
            log.warning("could not send traces to Langfuse: %s", e)


def run_metadata(thread_id: str, run_id: str, model: str, extra_tags=()) -> dict:
    return {
        "langfuse_session_id": thread_id,
        "langfuse_trace_name": TRACE_NAME,
        "langfuse_tags": ["ai-sre", model, *extra_tags],
        "run_id": run_id,
        "model": model,
    }


def start(thread_id: str, run_id: str, model: str, extra_tags=(), env=None) -> Tracing:
    """Tracing for one run (disabled if Langfuse is not configured or fails to start)."""
    if not enabled(env):
        return Tracing()
    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        client = Langfuse(mask=mask)
        handler = CallbackHandler()
    except Exception as e:  # noqa: BLE001
        log.warning("Langfuse tracing is off: %s", e)
        return Tracing()
    return Tracing(True, {"callbacks": [handler],
                          "metadata": run_metadata(thread_id, run_id, model, extra_tags)},
                   handler, client)
