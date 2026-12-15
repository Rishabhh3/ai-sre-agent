"""Record what 'normal' looks like, so tools can compare against it."""
import json
import logging
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

from tools.config import HIDDEN
from tools.prometheus import instant_query

BASELINE_FILE = Path("baseline/baseline.json")
SERVER = 'span_kind="SPAN_KIND_SERVER", span_name!~".*(flagservice|flagd|grafana|jaeger).*"'

log = logging.getLogger(__name__)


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


def _health_problems(w: str, window_minutes: int, at: float | None = None) -> list[str]:
    problems = []
    restarts = instant_query(
        f"max by (container_name)(resets(container_uptime_seconds[{w}]))", at=at
    )
    restarted = sorted(n for n, v in restarts.items() if v > 0 and n not in HIDDEN)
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


def capture_baseline(
    window_minutes: int = 20, force: bool = False, at: datetime | None = None
) -> dict:
    """Measure the `window_minutes` ending now, or ending at `at` (a past healthy window)."""
    w = f"{window_minutes}m"
    ts = at.timestamp() if at else None
    problems = _health_problems(w, window_minutes, ts)
    if problems and not force:
        raise SystemExit("Not saving baseline: " + "; ".join(problems))

    services: dict[str, dict] = {}
    for field, (label, query) in _queries(w).items():
        for name, value in instant_query(query, label=label, at=ts).items():
            if name not in HIDDEN and math.isfinite(value):
                services.setdefault(name, {})[field] = round(value, 2)
    for row in services.values():
        if "req_per_s" in row:
            row.setdefault("error_pct", 0.0)  # no error series means zero errors
            row.setdefault("error_pct_max", 0.0)

    return {
        "captured_at": (at or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_minutes": window_minutes,
        "warnings": problems,
        "services": dict(sorted(services.items())),
    }


def save_baseline(baseline: dict) -> None:
    BASELINE_FILE.parent.mkdir(exist_ok=True)
    BASELINE_FILE.write_text(json.dumps(baseline, indent=2))


def load_baseline() -> dict:
    return json.loads(BASELINE_FILE.read_text())


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    # --at 2026-12-15T09:26:17Z re-measures the healthy window that ended then
    at = None
    if "--at" in sys.argv:
        at = datetime.fromisoformat(sys.argv[sys.argv.index("--at") + 1])
    result = capture_baseline(force="--force" in sys.argv, at=at)
    save_baseline(result)
    log.info("Saved %d services to %s", len(result["services"]), BASELINE_FILE)