"""Record what 'normal' looks like, so tools can compare against it."""
import json
import logging
import math
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import httpx

from tools.config import PROJECT
from tools.prometheus import instant_query
from tools.shop_containers import DockerUnavailable, shop_containers

BASELINE_FILE = Path("baseline/baseline.json")
SERVER = 'span_kind="SPAN_KIND_SERVER", span_name!~".*(flagservice|flagd|grafana|jaeger).*"'

SELF_TIME_MIN_TRACES = 10  # an operation needs this many traces for a self-time p95

log = logging.getLogger(__name__)


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _one(query: str, at: float | None = None) -> float:
    return next(iter(instant_query(query, at=at).values()), 0.0)


def _queries(w: str) -> dict[str, tuple[str, str]]:
    cpu = "100 * rate(container_cpu_usage_nanoseconds_total[2m]) / 1e9"
    calls = f"traces_span_metrics_calls_total{{{SERVER}}}"
    errors = f'traces_span_metrics_calls_total{{{SERVER}, status_code="STATUS_CODE_ERROR"}}'
    buckets = f"traces_span_metrics_duration_milliseconds_bucket{{{SERVER}}}"
    # 5-minute values, sampled each minute: their min/max is the normal range
    req_5m = f"sum by (service_name)(rate({calls}[5m]))"
    p95_5m = f"histogram_quantile(0.95, sum by (service_name, le)(rate({buckets}[5m])))"
    err_5m = f"100 * sum by (service_name)(rate({errors}[5m])) / {req_5m}"
    return {
        "cpu_pct_avg": ("container_name", f"max by (container_name)(avg_over_time(({cpu})[{w}:1m]))"),
        "cpu_pct_min": ("container_name", f"max by (container_name)(min_over_time(({cpu})[{w}:1m]))"),
        "cpu_pct_max": ("container_name", f"max by (container_name)(max_over_time(({cpu})[{w}:1m]))"),
        "mem_pct_avg": ("container_name", f"max by (container_name)(avg_over_time(container_memory_percent_ratio[{w}]))"),
        "mem_pct_min": ("container_name", f"max by (container_name)(min_over_time(container_memory_percent_ratio[{w}]))"),
        "mem_pct_max": ("container_name", f"max by (container_name)(max_over_time(container_memory_percent_ratio[{w}]))"),
        "req_per_s": ("service_name", f"sum by (service_name)(rate({calls}[{w}]))"),
        "error_pct": ("service_name", f"100 * sum by (service_name)(rate({errors}[{w}])) / sum by (service_name)(rate({calls}[{w}]))"),
        "p95_ms": ("service_name", f"histogram_quantile(0.95, sum by (service_name, le)(rate({buckets}[{w}])))"),
        "req_per_s_min": ("service_name", f"min_over_time(({req_5m})[{w}:1m])"),
        "req_per_s_max": ("service_name", f"max_over_time(({req_5m})[{w}:1m])"),
        "error_pct_max": ("service_name", f"max_over_time(({err_5m})[{w}:1m])"),
        "p95_ms_min": ("service_name", f"min_over_time(({p95_5m})[{w}:1m])"),
        "p95_ms_max": ("service_name", f"max_over_time(({p95_5m})[{w}:1m])"),
    }


def _health_problems(
    w: str, window_minutes: int, shop: set[str], at: float | None = None
) -> list[str]:
    problems = []
    restarts = instant_query(
        f"max by (container_name)(resets(container_uptime_seconds[{w}]))", at=at
    )
    restarted = sorted(n for n, v in restarts.items() if v > 0 and n in shop)
    if restarted:
        problems.append(f"restarts in window: {', '.join(restarted)}")

    # Data-gap check: is the whole window as dense as the last 5 minutes?
    metric = 'container_memory_percent_ratio{container_name="frontend"}'
    full = _one(f"count_over_time({metric}[{w}])", at)
    recent = _one(f"count_over_time({metric}[5m])", at)
    expected = recent * window_minutes / 5
    if expected == 0 or full / expected < 0.8:
        problems.append("data gap in window (laptop asleep or telemetry stopped?)")
    return problems


def capture_self_time(services: list[str], start_ns: int, end_ns: int) -> dict:
    """p95 self-time of each service inside each entry operation, from Jaeger traces.

    {service: {operation: {"traces": n, "self_ms_p95": {service: ms}}}}. A service
    missing from a trace counts as 0 ms there, the same way get_traces averages.
    Jaeger keeps traces only for a while, so this works for recent windows only.
    """
    from tools import traces as tr  # tools.traces imports this module

    out: dict[str, dict] = {}
    for service in services:
        try:
            raw = tr._fetch(service, start_ns, end_ns)
        except httpx.HTTPError as e:
            log.warning("self-time baseline skipped for %s: %s", service, e)
            continue
        sample = tr.Sample()
        tr._collect(raw, service, start_ns, end_ns, sample)
        per_op: dict[str, list[dict[str, float]]] = defaultdict(list)
        for spans in sample.traces.values():
            entry = tr.entry_span(spans, service)
            if entry:
                per_op[entry.name].append(tr.time_by_service(spans, entry))
        ops = {}
        for op, rows in sorted(per_op.items()):
            if len(rows) < SELF_TIME_MIN_TRACES:
                continue
            names = sorted({name for row in rows for name in row})
            ops[op] = {"traces": len(rows), "self_ms_p95": {
                name: round(p95([row.get(name, 0.0) for row in rows]), 1) for name in names
            }}
        if ops:
            out[service] = ops
    return out


def capture_baseline(
    window_minutes: int = 20, force: bool = False, at: datetime | None = None
) -> dict:
    """Measure the `window_minutes` ending now, or ending at `at` (a past healthy window)."""
    w = f"{window_minutes}m"
    ts = at.timestamp() if at else None
    # Prometheus has every container on this machine; keep only the shop's. Not even --force
    # skips this: without the list, other people's containers would end up in the baseline.
    try:
        shop = set(shop_containers())
    except DockerUnavailable as e:
        raise SystemExit(f"Not saving baseline: {e}") from None
    if not shop:
        raise SystemExit(f"Not saving baseline: no containers in Compose project '{PROJECT}' "
                         "(setting OTEL_DEMO_PROJECT)")
    problems = _health_problems(w, window_minutes, shop, ts)
    if problems and not force:
        raise SystemExit("Not saving baseline: " + "; ".join(problems))

    services: dict[str, dict] = {}
    for field, (label, query) in _queries(w).items():
        for name, value in instant_query(query, label=label, at=ts).items():
            if name in shop and math.isfinite(value):
                services.setdefault(name, {})[field] = round(value, 2)
    for row in services.values():
        if "req_per_s" in row:
            row.setdefault("error_pct", 0.0)  # no error series means zero errors
            row.setdefault("error_pct_max", 0.0)

    end = at or datetime.now(UTC)
    end_ns = int(end.timestamp()) * 10**9
    traced = [name for name, row in services.items() if "req_per_s" in row]
    self_time = capture_self_time(traced, end_ns - window_minutes * 60 * 10**9, end_ns)
    if traced and not self_time:
        log.warning("no traces in Jaeger for this window: self-time baseline not recorded")

    return {
        "captured_at": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_minutes": window_minutes,
        "warnings": problems,
        "services": dict(sorted(services.items())),
        "self_time": self_time,
    }


def save_baseline(baseline: dict) -> None:
    BASELINE_FILE.parent.mkdir(exist_ok=True)
    BASELINE_FILE.write_text(json.dumps(baseline, indent=2))


def load_baseline() -> dict:
    return json.loads(BASELINE_FILE.read_text())


def parse_cli(argv: list[str]) -> dict:
    """--minutes N (window length, default 20), --at TIME (window end, default now), --force."""
    args: dict = {"window_minutes": 20, "force": "--force" in argv, "at": None}
    if "--minutes" in argv:
        args["window_minutes"] = int(argv[argv.index("--minutes") + 1])
    if "--at" in argv:
        # --at 2026-12-15T09:26:17Z re-measures the healthy window that ended then
        args["at"] = datetime.fromisoformat(argv[argv.index("--at") + 1])
    return args


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    result = capture_baseline(**parse_cli(sys.argv))
    save_baseline(result)
