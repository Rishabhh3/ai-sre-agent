"""query_metrics: one service's key numbers over a window, judged against its baseline.

The agent only picks a service, a metric name and a window. Every PromQL query
is built here, and only a summary comes back (never raw series).
"""
import math
import time
from datetime import UTC, datetime
from statistics import fmean
from typing import Literal, get_args

from tools.baseline import SERVER, load_baseline
from tools.prometheus import range_query
from tools.service_health import (
    CPU_MIN_GAP,
    CPU_RATIO,
    MEM_MARGIN,
    container_cpu_limit,
    cpu_floor,
    cpu_in_words,
    cpu_is_high,
    resolve_service,
)

Metric = Literal["latency_p95", "error_rate", "request_rate", "cpu", "memory"]
METRICS: tuple[str, ...] = get_args(Metric)
SPAN_METRICS = ("latency_p95", "error_rate", "request_rate")

RATIO = 1.5           # abnormal only beyond ~1.5x baseline...
MIN_REQ_PER_S = 0.1   # ...and with enough traffic for span numbers to mean something
ERROR_MIN_GAP = 0.5   # error rate must also be 0.5 points above baseline
TREND_CHANGE = 0.2    # rising/falling: 2nd half of window differs from 1st by >20%...
TREND_FLOOR = {       # ...and by at least this much (ignores jitter on tiny numbers)
    "latency_p95": 5.0, "error_rate": 0.5, "request_rate": 0.05, "cpu": 0.5, "memory": 2.0,
}
UNITS = {
    "latency_p95": "ms (server p95)", "error_rate": "% of requests",
    "request_rate": "req/s", "cpu": "% of one core", "memory": "% of memory limit",
}
# baseline.json fields per metric: (typical, low end of normal, high end of normal)
BASELINE_FIELDS = {
    "latency_p95": ("p95_ms", "p95_ms_min", "p95_ms_max"),
    "error_rate": ("error_pct", None, "error_pct_max"),
    "request_rate": ("req_per_s", "req_per_s_min", "req_per_s_max"),
    "cpu": ("cpu_pct_avg", "cpu_pct_min", "cpu_pct_max"),
    "memory": ("mem_pct_avg", "mem_pct_min", "mem_pct_max"),
}


def _promql(metric: str, service: str) -> str:
    """Query for one series. `service` is already checked against the real service list."""
    spans = f'{SERVER}, service_name="{service}"'
    calls = f"sum(rate(traces_span_metrics_calls_total{{{spans}}}[5m]))"
    if metric == "latency_p95":
        buckets = f"traces_span_metrics_duration_milliseconds_bucket{{{spans}}}"
        return f"histogram_quantile(0.95, sum by (le)(rate({buckets}[5m])))"
    if metric == "error_rate":
        errors = f'traces_span_metrics_calls_total{{{spans}, status_code="STATUS_CODE_ERROR"}}'
        return f"100 * (sum(rate({errors}[5m])) or vector(0)) / {calls}"
    if metric == "request_rate":
        return calls
    if metric == "cpu":
        return f'max(100 * rate(container_cpu_usage_nanoseconds_total{{container_name="{service}"}}[2m]) / 1e9)'
    return f'max(container_memory_percent_ratio{{container_name="{service}"}})'


def _now() -> float:
    return time.time()


def _iso(t: int) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%MZ")


def _r(v: float) -> float:
    return float(f"{v:.3g}")


def _load() -> tuple[dict, str]:
    try:
        b = load_baseline()
    except FileNotFoundError:
        return {}, "none: no baseline file (run: python -m tools.baseline)"
    return b["services"], f"healthy window of {b['window_minutes']} min ending {b['captured_at']}"


def _range(metric: str, base: dict) -> tuple[float | None, float | None, float | None]:
    typical, lo, hi = (base.get(f) if f else None for f in BASELINE_FIELDS[metric])
    if metric == "error_rate" and typical is not None:
        lo = 0.0
    return typical, lo, hi


def _judge(metric: str, v: float, base: dict, req: float | None,
           cpu_limit: float | None = None) -> str | None:
    """'ABOVE', 'BELOW', 'LOW_TRAFFIC' or None (normal) for one point."""
    typical, lo, hi = _range(metric, base)
    if metric in ("latency_p95", "error_rate") and (req is None or req <= MIN_REQ_PER_S):
        return "LOW_TRAFFIC"
    if metric == "request_rate" and max(v, typical) <= MIN_REQ_PER_S:
        return "LOW_TRAFFIC"
    if metric == "cpu":  # same rule as get_service_health: 1.5x baseline AND high in absolute terms
        if cpu_is_high(v, typical, cpu_limit):
            return "ABOVE"
        if v < typical / CPU_RATIO and typical - v >= CPU_MIN_GAP:
            return "BELOW"
        return None
    if metric == "memory":  # same rule as get_service_health: clearly above its own max
        return "ABOVE" if hi is not None and v > hi + MEM_MARGIN else None
    if metric == "error_rate":
        return "ABOVE" if v > max(typical * RATIO, hi or 0) and v - typical >= ERROR_MIN_GAP else None
    # latency, request rate: beyond 1.5x baseline AND outside the healthy range
    if v > typical * RATIO and (hi is None or v > hi):
        return "ABOVE"
    if v < typical / RATIO and (lo is None or v < lo):
        return "BELOW"
    return None


def _verdict(kind: str | None, metric: str, v: float, base: dict, req: float | None,
             cpu_limit: float | None = None) -> str:
    typical, _, hi = _range(metric, base)
    if kind == "LOW_TRAFFIC":
        traffic = v if metric == "request_rate" else (req or 0.0)
        return f"not judged: low traffic ({_r(traffic)} req/s, needs > {MIN_REQ_PER_S})"
    if kind is None and metric == "cpu" and typical and v > typical * CPU_RATIO:
        return (f"normal: {v / typical:.1f}x baseline, but only {cpu_in_words(_r(v), cpu_limit)}; "
                f"CPU counts as high above {cpu_floor(cpu_limit):g}% of one core")
    if kind is None:
        return "normal"
    ref, name = (hi, "baseline max") if metric == "memory" else (typical, "baseline")
    if not ref:
        return f"{kind} NORMAL ({name} is 0)"
    return f"{kind} NORMAL ({v / ref:.1f}x {name})"


def _trend(metric: str, nums: list[float]) -> str:
    if len(nums) < 4:
        return "flat (too few points)"
    half = len(nums) // 2
    first, last = fmean(nums[:half]), fmean(nums[-half:])
    diff = last - first
    if abs(diff) < TREND_FLOOR[metric] or abs(diff) <= TREND_CHANGE * abs(first):
        return "flat"
    return "rising" if diff > 0 else "falling"


def _gaps(expected: list[int], have: set[int], step: int) -> list[str]:
    runs, start, prev = [], None, None
    for t in expected:
        if t not in have:
            start = t if start is None else start
            prev = t
        elif start is not None:
            runs.append((start, prev))
            start = None
    if start is not None:
        runs.append((start, prev))
    out = []
    for a, b in runs:
        text = _iso(a) if a == b else f"{_iso(a)} to {_iso(b)}"
        text += f" ({(b - a + step) // 60} min"
        if a == expected[0]:
            text += ", began before the window"
        if b == expected[-1]:
            text += ", still missing"
        out.append(text + ")")
    return out


def _summarise(metric, points, expected, step, minutes, base, req_at, cpu_limit=None) -> dict:
    out: dict = {"unit": UNITS[metric]}
    values = [(t, v) for t, v in points if math.isfinite(v)]
    gaps = _gaps(expected, {t for t, _ in points}, step)
    if not values:
        out["verdict"] = (
            "no data: no traced requests in window" if metric in SPAN_METRICS
            else "no data in window"
        )
        out["data_gaps"] = gaps
        return out

    nums = [v for _, v in values]
    last_t, now = values[-1]
    out.update(now=_r(now), min=_r(min(nums)), max=_r(max(nums)), trend=_trend(metric, nums))
    if metric == "cpu":
        out["now_in_words"] = cpu_in_words(_r(now), cpu_limit)
    if last_t != expected[-1]:
        out["now_at"] = _iso(last_t)  # latest value is older than the window end

    typical, lo, hi = _range(metric, base)
    if typical is None:
        out["verdict"] = "not judged: no baseline for this metric"
        out["data_gaps"] = gaps
        return out
    out["baseline"] = _r(typical)
    out["normal_range"] = [_r(lo if lo is not None else typical), _r(hi if hi is not None else typical)]

    judged = [(t, _judge(metric, v, base, req_at.get(t), cpu_limit)) for t, v in values]
    out["verdict"] = _verdict(judged[-1][1], metric, now, base, req_at.get(last_t), cpu_limit)
    abnormal = [t for t, kind in judged if kind in ("ABOVE", "BELOW")]
    if abnormal:
        first = _iso(abnormal[0])
        out["first_abnormal_at"] = (
            first + " (already abnormal at window start)" if abnormal[0] == expected[0] else first
        )
        out["abnormal_for"] = f"{min(len(abnormal) * step // 60, minutes)} of {minutes} min"
    out["data_gaps"] = gaps
    return out


def query_metrics(service: str, metric: str | None = None, minutes: int = 30) -> dict:
    """Summarise one metric (or all five) for one service over the last `minutes`.

    A blank `metric` ("" or spaces) means all five, the same as None.
    """
    service, problem = resolve_service(service)
    if problem:
        return problem
    metric = (metric or "").strip() or None
    if metric is not None and metric not in METRICS:
        return {"error": f"Unknown metric '{metric}'. Valid metrics: {', '.join(METRICS)}"}

    minutes = max(5, min(int(minutes), 1440))
    step = 60 if minutes <= 120 else math.ceil(minutes / 120) * 60  # at most ~120 points
    end = int(_now()) // 60 * 60
    start = end - minutes * 60
    expected = list(range(start, end + 1, step))

    baselines, baseline_note = _load()
    base = baselines.get(service, {})
    wanted = [metric] if metric else list(METRICS)
    fetch = set(wanted) | ({"request_rate"} if set(wanted) & set(SPAN_METRICS) else set())
    series = {m: range_query(_promql(m, service), start, end, step) for m in fetch}
    req_at = {t: v for t, v in series.get("request_rate", []) if math.isfinite(v)}
    cpu_limit = container_cpu_limit(service) if "cpu" in wanted else None

    return {
        "service": service,
        "window": f"{_iso(start)} to {_iso(end)} ({minutes} min, a point every {step // 60} min)",
        "baseline": baseline_note,
        "metrics": {
            m: _summarise(m, series[m], expected, step, minutes, base, req_at, cpu_limit)
            for m in wanted
        },
    }
