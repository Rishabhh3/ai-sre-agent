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


def _one(query: str) -> float:
    return next(iter(instant_query(query).values()), 0.0)


def _queries(w: str) -> dict[str, tuple[str, str]]:
    cpu = "100 * rate(container_cpu_usage_nanoseconds_total[2m]) / 1e9"
    calls = f"traces_span_metrics_calls_total{{{SERVER}}}"
    errors = f'traces_span_metrics_calls_total{{{SERVER}, status_code="STATUS_CODE_ERROR"}}'
    buckets = f"traces_span_metrics_duration_milliseconds_bucket{{{SERVER}}}"
    return {
        "cpu_pct_avg": ("container_name", f"max by (container_name)(avg_over_time(({cpu})[{w}:1m]))"),
        "cpu_pct_max": ("container_name", f"max by (container_name)(max_over_time(({cpu})[{w}:1m]))"),
        "mem_pct_avg": ("container_name", f"max by (container_name)(avg_over_time(container_memory_percent_ratio[{w}]))"),
        "mem_pct_max": ("container_name", f"max by (container_name)(max_over_time(container_memory_percent_ratio[{w}]))"),
        "req_per_s": ("service_name", f"sum by (service_name)(rate({calls}[{w}]))"),
        "error_pct": ("service_name", f"100 * sum by (service_name)(rate({errors}[{w}])) / sum by (service_name)(rate({calls}[{w}]))"),
        "p95_ms": ("service_name", f"histogram_quantile(0.95, sum by (service_name, le)(rate({buckets}[{w}])))"),
    }


def _health_problems(w: str, window_minutes: int) -> list[str]:
    problems = []
    restarts = instant_query(f"max by (container_name)(resets(container_uptime_seconds[{w}]))")
    restarted = sorted(n for n, v in restarts.items() if v > 0 and n not in HIDDEN)
    if restarted:
        problems.append(f"restarts in window: {', '.join(restarted)}")

    # Data-gap check: is the whole window as dense as the last 5 minutes?
    metric = 'container_memory_percent_ratio{container_name="frontend"}'
    full = _one(f"count_over_time({metric}[{w}])")
    recent = _one(f"count_over_time({metric}[5m])")
    expected = recent * window_minutes / 5
    if expected == 0 or full / expected < 0.8:
        problems.append("data gap in window (laptop asleep or telemetry stopped?)")
    return problems


def capture_baseline(window_minutes: int = 20, force: bool = False) -> dict:
    w = f"{window_minutes}m"
    problems = _health_problems(w, window_minutes)
    if problems and not force:
        raise SystemExit("Not saving baseline: " + "; ".join(problems))

    services: dict[str, dict] = {}
    for field, (label, query) in _queries(w).items():
        for name, value in instant_query(query, label=label).items():
            if name not in HIDDEN and math.isfinite(value):
                services.setdefault(name, {})[field] = round(value, 2)
    for row in services.values():
        if "req_per_s" in row:
            row.setdefault("error_pct", 0.0)  # no error series means zero errors

    return {
        "captured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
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
    result = capture_baseline(force="--force" in sys.argv)
    save_baseline(result)
    log.info("Saved %d services to %s", len(result["services"]), BASELINE_FILE)