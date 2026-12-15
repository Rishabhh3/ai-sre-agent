"""Known noise: telemetry that exists in the healthy shop and is never a symptom.

One list for every tool that reads traces or logs (get_traces now, search_logs when
it exists). Labels are what the agent sees, so they never mention the flag system.
"""
import re

# Traces made only by tooling or demo plumbing, never by a shop request.
TRACE_NOISE: dict[str, re.Pattern] = {
    "our own Jaeger/Grafana queries": re.compile(r"router (jaeger|grafana) egress", re.IGNORECASE),
    "browser event streams": re.compile(r"router (flagservice|flagd-ui) egress", re.IGNORECASE),
    "load-generator calls to the absent agent:8010": re.compile(r"agent:8010"),
    "container health checks": re.compile(r"grpc\.health\.v1\.Health/Check"),
}


def trace_noise_label(texts: list[str]) -> str | None:
    """The noise label matching any of a trace's span names / URLs, or None."""
    for label, pattern in TRACE_NOISE.items():
        if any(pattern.search(t) for t in texts):
            return label
    return None
