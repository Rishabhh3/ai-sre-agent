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
from tools.prometheus import range_query, range_query_by
from tools.service_health import (
    CPU_MIN_GAP,
    CPU_RATIO,
    container_cpu_limit,
    cpu_floor,
    cpu_in_words,
    cpu_is_high,
    cpu_limit_cores,
    mem_threshold,
    resolve_service,
    shop_services,
)
from tools.service_health import _docker as docker_json

Metric = Literal["latency_p95", "error_rate", "request_rate", "cpu", "memory"]
METRICS: tuple[str, ...] = get_args(Metric)
SPAN_METRICS = ("latency_p95", "error_rate", "request_rate")

RATIO = 1.5           # abnormal only beyond ~1.5x baseline...
MIN_REQ_PER_S = 0.1   # ...and with enough traffic for span numbers to mean something
# Error rates are judged on fewer requests: a low-traffic service whose calls all fail is a real
# problem. They need this much traffic (about 6 requests in the 5-minute rate window)...
MIN_ERR_REQ_PER_S = 0.02
MIN_FAILED = 3        # ...and an ABOVE verdict needs at least 3 failed requests in that window
RATE_WINDOW_S = 300   # the [5m] in the span-metric queries
ERROR_MIN_GAP = 0.5   # error rate must also be 0.5 points above baseline
LATENCY_MIN_GAP_MS = 10.0  # latency must also be 10 ms above baseline (3 -> 9 ms hurts nobody)
RECOVERED_S = 300     # normal for this long ends an abnormal stretch; shorter dips do not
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


def _promql(metric: str, service: str | None = None) -> str:
    """Query for one service's series, or (service=None) one series per service.

    `service` is already checked against the real service list."""
    if service is None:  # grouped: span metrics by service_name, container metrics by container_name
        spans, by_svc, by_ctr = SERVER, " by (service_name)", " by (container_name)"
        cpu_sel, mem_sel = "", ""
    else:
        spans, by_svc, by_ctr = f'{SERVER}, service_name="{service}"', "", ""
        cpu_sel = mem_sel = f'container_name="{service}"'
    calls = f"sum{by_svc}(rate(traces_span_metrics_calls_total{{{spans}}}[5m]))"
    if metric == "latency_p95":
        buckets = f"traces_span_metrics_duration_milliseconds_bucket{{{spans}}}"
        le = "le, service_name" if service is None else "le"
        return f"histogram_quantile(0.95, sum by ({le})(rate({buckets}[5m])))"
    if metric == "error_rate":
        errors = f'sum{by_svc}(rate(traces_span_metrics_calls_total{{{spans}, status_code="STATUS_CODE_ERROR"}}[5m]))'
        zero = "vector(0)" if service is not None else f"0 * {calls}"
        return f"100 * ({errors} or {zero}) / {calls}"
    if metric == "request_rate":
        return calls
    if metric == "cpu":
        return f"max{by_ctr}(100 * rate(container_cpu_usage_nanoseconds_total{{{cpu_sel}}}[2m]) / 1e9)"
    return f"max{by_ctr}(container_memory_percent_ratio{{{mem_sel}}})"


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


def _min_req(metric: str) -> float:
    """Traffic (req/s) below which a span metric is not judged."""
    return MIN_ERR_REQ_PER_S if metric == "error_rate" else MIN_REQ_PER_S


def _judge(metric: str, v: float, base: dict, req: float | None,
           cpu_limit: float | None = None) -> str | None:
    """'ABOVE', 'BELOW', 'LOW_TRAFFIC' or None (normal) for one point."""
    typical, lo, hi = _range(metric, base)
    if metric in ("latency_p95", "error_rate") and (req is None or req <= _min_req(metric)):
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
        return "ABOVE" if hi is not None and v > mem_threshold(hi) else None
    if metric == "error_rate":
        failed = v / 100 * (req or 0.0) * RATE_WINDOW_S
        return ("ABOVE" if v > max(typical * RATIO, hi or 0) and v - typical >= ERROR_MIN_GAP
                and failed >= MIN_FAILED else None)
    # latency, request rate: beyond 1.5x baseline AND outside the healthy range
    if v > typical * RATIO and (hi is None or v > hi):
        if metric == "latency_p95" and v - typical < LATENCY_MIN_GAP_MS:
            return None
        return "ABOVE"
    if v < typical / RATIO and (lo is None or v < lo):
        return "BELOW"
    return None


def _verdict(kind: str | None, metric: str, v: float, base: dict, req: float | None,
             cpu_limit: float | None = None) -> str:
    typical, _, hi = _range(metric, base)
    if kind == "LOW_TRAFFIC":
        traffic = v if metric == "request_rate" else (req or 0.0)
        return f"not judged: low traffic ({_r(traffic)} req/s, needs > {_min_req(metric)})"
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


def _current_since(judged: list[tuple[int, str | None]], step: int) -> int | None:
    """When the abnormality seen in the latest point began, or None if that point is not abnormal.

    Walks back from the end until the metric had recovered for RECOVERED_S. Shorter dips are
    part of the same problem (a service that keeps crashing looks normal between crashes).
    The opposite direction is not this problem. Points not judged (low traffic) and missing
    points say nothing either way."""
    kind = judged[-1][1]
    if kind not in ("ABOVE", "BELOW"):
        return None
    needed = max(2, math.ceil(RECOVERED_S / step))
    since, recovered = judged[-1][0], 0
    for t, k in reversed(judged):
        if k == kind:
            since, recovered = t, 0
        elif k != "LOW_TRAFFIC":
            recovered += 1
            if recovered >= needed:
                break
    return since


def _summarise(metric, points, expected, step, minutes, base, req_at, cpu_limit=None) -> dict:
    out: dict = {"unit": UNITS[metric]}
    values = [(t, v) for t, v in points if math.isfinite(v)]
    gaps = _gaps(expected, {t for t, _ in points}, step)
    if not values:
        out["verdict"] = (
            "no data: no traced requests in window" if metric in SPAN_METRICS
            else "no data in window"
        )
        if gaps:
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
        if gaps:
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
        since = _current_since(judged, step)
        if since is not None and since != abnormal[0]:
            out["current_since"] = f"{_iso(since)} (earlier abnormal points were a separate episode)"
        out["abnormal_for"] = f"{min(len(abnormal) * step // 60, minutes)} of {minutes} min"
        out["abnormal_points"] = len(abnormal)
    if gaps:
        out["data_gaps"] = gaps
    return out


def _window(minutes: int) -> tuple[int, int, int, list[int]]:
    minutes = max(5, min(int(minutes), 1440))
    step = 60 if minutes <= 120 else math.ceil(minutes / 120) * 60  # at most ~120 points
    end = int(_now()) // 60 * 60
    start = end - minutes * 60
    return minutes, step, start, list(range(start, end + 1, step))


def query_metrics(service: str | None = None, metric: str | None = None, minutes: int = 30) -> dict:
    """Summarise one metric (or all five) for one service over the last `minutes`.

    No service (None or blank): an overview of every service, listing only abnormal metrics.
    A blank `metric` ("" or spaces) means all five, the same as None.
    """
    metric = (metric or "").strip() or None
    if metric is not None and metric not in METRICS:
        return {"error": f"Unknown metric '{metric}'. Valid metrics: {', '.join(METRICS)}"}
    if not (service or "").strip():
        return overview(metric, minutes)
    service, problem = resolve_service(service)
    if problem:
        return problem

    minutes, step, start, expected = _window(minutes)
    end = expected[-1]
    baselines, baseline_note = _load()
    base = baselines.get(service, {})
    wanted = [metric] if metric else list(METRICS)
    fetch = set(wanted) | ({"request_rate"} if set(wanted) & set(SPAN_METRICS) else set())
    series = {m: range_query(_promql(m, service), start, end, step) for m in fetch}
    req_at = {t: v for t, v in series.get("request_rate", []) if math.isfinite(v)}
    cpu_limit = container_cpu_limit(service) if "cpu" in wanted else None

    metrics = {}
    for m in wanted:
        summary = _summarise(m, series[m], expected, step, minutes, base, req_at, cpu_limit)
        summary.pop("abnormal_points", None)
        metrics[m] = summary
    return {
        "service": service,
        "window": f"{_iso(start)} to {_iso(end)} ({minutes} min, a point every {step // 60} min)",
        "baseline": baseline_note,
        "metrics": metrics,
    }


# ---------- overview: every service at once, only what is abnormal ----------

OVERVIEW_MIN_POINTS = 3  # abnormal earlier in the window (normal now) needs this many points


def _cpu_limits(names: list[str]) -> dict[str, float | None]:
    try:
        return {i["Name"].lstrip("/"): cpu_limit_cores(i.get("HostConfig"))
                for i in docker_json("inspect", *names)}
    except Exception:  # noqa: BLE001 - limits only refine the CPU verdict
        return {}


def _overview_line(service: str, metric: str, out: dict, now_bad: bool) -> str:
    """One abnormal metric as one line, e.g.
    'checkout latency_p95: now 2450 ms (server p95), normal 220-363: ABOVE NORMAL (7.5x baseline),
    rising, abnormal since 14:23Z (25 of 30 min)'."""
    lo, hi = out.get("normal_range", ["?", "?"])
    text = f"{service} {metric}: now {out.get('now')} {out['unit']}, normal {lo:g}-{hi:g}: "
    since = str(out.get("first_abnormal_at", "")).replace("T", " ").split(" ", 1)[-1]
    if now_bad:
        text += out["verdict"]
        if out.get("trend") not in (None, "flat"):
            text += f", {out['trend']}"
        text += f"; abnormal for {out.get('abnormal_for')}, first at {since}"
        if "current_since" in out:
            current = out["current_since"].split(" ", 1)[0].split("T", 1)[1]
            text += f" (a separate episode); the current one began {current}"
        return text
    return text + f"normal now; was abnormal for {out.get('abnormal_for')}, first at {since}"


def overview(metric: str | None = None, minutes: int = 30) -> dict:
    """All services, five metrics each, judged against their own baselines, with one
    query per metric. Only abnormal metrics are listed in detail; normal services by name."""
    minutes, step, start, expected = _window(minutes)
    end = expected[-1]
    baselines, baseline_note = _load()
    names = shop_services()
    wanted = [metric] if metric else list(METRICS)
    fetch = set(wanted) | ({"request_rate"} if set(wanted) & set(SPAN_METRICS) else set())
    label = {m: "service_name" if m in SPAN_METRICS else "container_name" for m in fetch}
    series = {m: range_query_by(_promql(m), label[m], start, end, step) for m in fetch}
    limits = _cpu_limits(names) if "cpu" in wanted else {}

    abnormal, normal, no_baseline = [], [], []
    for name in names:
        base = baselines.get(name)
        if not base:
            no_baseline.append(name)
            continue
        req_at = {t: v for t, v in series.get("request_rate", {}).get(name, []) if math.isfinite(v)}
        found = []
        for m in wanted:
            points = series[m].get(name, [])
            if not points:
                continue  # no traced requests / no container data: nothing to judge
            out = _summarise(m, points, expected, step, minutes, base, req_at, limits.get(name))
            now_bad = out["verdict"].startswith(("ABOVE", "BELOW"))
            if not now_bad and out.get("abnormal_points", 0) < OVERVIEW_MIN_POINTS:
                continue
            found.append(_overview_line(name, m, out, now_bad))
            continue
        if found:
            abnormal += found
        else:
            normal.append(name)

    services = sorted({line.split(" ", 1)[0] for line in abnormal})
    summary = (f"{len(abnormal)} abnormal metric(s) in {len(services)} of {len(names)} services: "
               f"{', '.join(services)}" if abnormal
               else f"all {len(names) - len(no_baseline)} services with a baseline look normal")
    result = {
        "summary": summary,
        "window": f"{_iso(start)} to {_iso(end)} ({minutes} min)",
        "baseline": baseline_note,
        "abnormal": abnormal,
        "normal": normal,
    }
    if no_baseline:
        result["no_baseline"] = no_baseline
    return result
