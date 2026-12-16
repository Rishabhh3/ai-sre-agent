"""get_traces: summarise a service's failed or slowest traces from Jaeger.

Only summaries come back (error origins, call paths, time per service), never raw
spans, so span attributes and events (where flag data lives) never reach the agent.
"""
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import urlsplit

import httpx

from tools import service_health
from tools.baseline import load_baseline, p95
from tools.config import HIDDEN
from tools.noise import trace_noise_label
from tools.prometheus import instant_query
from tools.service_health import resolve_service

JAEGER_URL = os.getenv("JAEGER_URL", "http://localhost:8080/jaeger/ui/api/v3")
SAMPLE = 300          # most recent traces sampled per query (Jaeger answers in ~0.1 s)
SETTLE_S = 60         # window ends this long before now: newer traces may still be arriving
MESSAGE_CHARS = 150
SLOW_PERCENTILE = 0.9  # 'slow' also fetches traces slower than the sample's p90, window-wide
TAIL_RATIO = 1.5      # an operation is slower than normal when its recent p95 > 1.5x baseline p95
MIN_FOR_P95 = 10      # recent traces of an operation needed to estimate its p95
WITHIN = "within normal range"
# Flag-system calls inside ordinary traces (e.g. cart -> flagd ResolveBoolean): dropped,
# their time counts as the caller's own time.
HIDDEN_SPAN = re.compile(r"flagd|flagservice|feature_flag", re.IGNORECASE)
KINDS = {1: "SPAN_KIND_INTERNAL", 2: "SPAN_KIND_SERVER", 3: "SPAN_KIND_CLIENT",
         4: "SPAN_KIND_PRODUCER", 5: "SPAN_KIND_CONSUMER"}
ERROR_CODES = (2, "STATUS_CODE_ERROR")
CLIENT = 3
INFERRED = "inferred: callee span missing"
CALLEE_KEYS = ("peer.service", "server.address", "net.peer.name", "rpc.service")


@dataclass
class Span:
    id: str
    parent: str | None
    service: str
    name: str
    kind: int
    start: int  # unix ns
    end: int
    error: bool = False
    message: str = ""
    noise_text: list[str] = field(default_factory=list)  # name + URLs, for the noise check
    callee: dict[str, str] = field(default_factory=dict)  # who a client span called
    address: str = ""  # host[:port] it called

    @property
    def ms(self) -> float:
        return (self.end - self.start) / 1e6

    def is_flag_system(self) -> bool:
        """Spans of, or calls into, the flag system (by service, name or target)."""
        targets = [self.service, self.name, self.address, *self.callee.values(), *self.noise_text[1:]]
        return any(t.split(":")[0] in HIDDEN or HIDDEN_SPAN.search(t) for t in targets if t)


# ---------- Jaeger ----------

def _now() -> float:
    return time.time()


def _rfc3339(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fetch(service: str, start_ns: int, end_ns: int, *, errors: bool = False,
           min_ms: float | None = None) -> list[dict]:
    """Raw OTLP resourceSpans for up to SAMPLE traces. Jaeger's time filter is loose."""
    params = {
        "query.service_name": service,
        "query.start_time_min": _rfc3339(start_ns),
        "query.start_time_max": _rfc3339(end_ns),
        "query.search_depth": SAMPLE,
    }
    if errors:
        params["query.attributes"] = json.dumps({"error": "true"})
    if min_ms is not None:
        params["query.duration_min"] = f"{int(min_ms)}ms"
    resp = httpx.get(f"{JAEGER_URL}/traces", params=params, timeout=30)
    if resp.status_code == 404:  # Jaeger's way of saying "No traces found"
        return []
    resp.raise_for_status()
    return resp.json()["result"]["resourceSpans"]


def _attrs(items) -> dict:
    return {a["key"]: next(iter(a.get("value", {}).values()), None) for a in items or []}


def _message(span: dict) -> str:
    """Status message, else the first exception's message. Other events are never read."""
    text = (span.get("status") or {}).get("message") or ""
    if not text:
        for event in span.get("events") or []:
            if event.get("name") == "exception":
                text = str(_attrs(event.get("attributes")).get("exception.message") or "")
                break
    return " ".join(text.split())


def _parse(resource_spans: list[dict]) -> dict[str, list[Span]]:
    traces: dict[str, list[Span]] = defaultdict(list)
    for rs in resource_spans:
        service = _attrs((rs.get("resource") or {}).get("attributes")).get("service.name", "?")
        for scope in rs.get("scopeSpans") or []:
            for s in scope.get("spans") or []:
                attrs = _attrs(s.get("attributes"))
                urls = [str(attrs[k]) for k in ("url.full", "http.url") if attrs.get(k)]
                callee = {k: str(attrs[k]) for k in CALLEE_KEYS if attrs.get(k)}
                host = callee.get("server.address") or (urlsplit(urls[0]).hostname if urls else "")
                port = attrs.get("server.port") or (urlsplit(urls[0]).port if urls else None)
                traces[s["traceId"]].append(Span(
                    id=s["spanId"], parent=s.get("parentSpanId") or None, service=service,
                    name=s.get("name", ""), kind=int(s.get("kind") or 0),
                    start=int(s["startTimeUnixNano"]), end=int(s["endTimeUnixNano"]),
                    error=(s.get("status") or {}).get("code") in ERROR_CODES,
                    message=_message(s), noise_text=[s.get("name", ""), *urls],
                    callee=callee, address=f"{host}:{port}" if host and port else host or "",
                ))
    return traces


@dataclass
class Sample:
    traces: dict[str, list[Span]] = field(default_factory=dict)  # kept, filtered spans
    noise: Counter = field(default_factory=Counter)
    outside_window: int = 0
    seen: set[str] = field(default_factory=set)  # every trace id met, kept or not


STRAY_S = 600  # a span starting this long before the rest of its trace is a stray (a reused trace id)


def trace_start(spans: list[Span], service: str) -> int:
    """When the request reached `service` (its earliest own span), else the trace's earliest span.

    Not simply the earliest span: some traces carry a stray span from much earlier under the
    same trace id, which would date the whole request outside the window."""
    own = [s.start for s in spans if s.service == service]
    return min(own) if own else min(s.start for s in spans)


def drop_strays(spans: list[Span], service: str) -> list[Span]:
    """Leave out spans that start long before `service`'s part of the trace."""
    anchor = trace_start(spans, service)
    kept = [s for s in spans if s.start >= anchor - STRAY_S * 10**9]
    return kept or spans


def _collect(raw: list[dict], service: str, start_ns: int, end_ns: int, sample: Sample) -> int:
    """Filter by start time (Jaeger's filter is loose), drop noise traces and flag-system spans.

    Returns how many traces Jaeger sent; SAMPLE means it hit its cap and more may exist.
    """
    parsed = _parse(raw)
    for trace_id, spans in parsed.items():
        if trace_id in sample.seen:  # the same trace can come back from a second query
            continue
        sample.seen.add(trace_id)
        spans = drop_strays(spans, service)
        if not start_ns <= trace_start(spans, service) <= end_ns:
            sample.outside_window += 1
            continue
        label = trace_noise_label([t for s in spans for t in s.noise_text])
        if label:
            sample.noise[label] += 1
            continue
        kept = [s for s in spans if not s.is_flag_system()]
        if any(s.service == service for s in kept):
            sample.traces[trace_id] = kept
    return len(parsed)


# ---------- trace shape ----------

class Tree:
    def __init__(self, spans: list[Span]):
        self.by_id = {s.id: s for s in spans}
        self.children: dict[str, list[Span]] = defaultdict(list)
        for s in spans:
            if s.parent in self.by_id:
                self.children[s.parent].append(s)

    def parent(self, span: Span) -> Span | None:
        return self.by_id.get(span.parent) if span.parent else None

    def ancestors(self, span: Span) -> list[Span]:
        """Root first, span itself last."""
        chain, seen = [span], {span.id}
        while (p := self.parent(chain[-1])) and p.id not in seen:
            chain.append(p)
            seen.add(p.id)
        return chain[::-1]

    def subtree(self, span: Span) -> list[Span]:
        out, todo = [], [span]
        while todo:
            s = todo.pop()
            out.append(s)
            todo += self.children.get(s.id, [])
        return out

    def self_ms(self, span: Span) -> float:
        """The span's time minus the time covered by its children (overlaps counted once)."""
        covered, cursor = 0, span.start
        for c in sorted(self.children.get(span.id, []), key=lambda c: c.start):
            lo, hi = max(c.start, cursor), min(c.end, span.end)
            if hi > lo:
                covered += hi - lo
                cursor = hi
        return max(span.end - span.start - covered, 0) / 1e6


def _path(services: list[str]) -> str:
    out = [services[0]]
    for s in services[1:]:
        if s != out[-1]:
            out.append(s)
    return " → ".join(out)


def _short(text: str) -> str:
    return text if len(text) <= MESSAGE_CHARS else text[: MESSAGE_CHARS - 1] + "…"


@dataclass
class Origin:
    service: str
    operation: str
    start: int
    path: str
    message: str
    inferred: bool = False  # the failing call's callee sent no span; service guessed from the call
    address: str = ""


def _kebab(rpc_service: str) -> str:
    """oteldemo.ProductCatalogService -> product-catalog (the demo's naming)."""
    name = rpc_service.rsplit(".", 1)[-1].removesuffix("Service")
    return re.sub(r"(?<!^)(?=[A-Z])", "-", name).lower()


def _callee(span: Span, known: set[str]) -> str:
    """The service a client span called: a known service name if any hint gives one."""
    hints = span.callee
    candidates = [hints.get("peer.service"), hints.get("server.address"), hints.get("net.peer.name")]
    if hints.get("rpc.service"):
        candidates.append(_kebab(hints["rpc.service"]))
    for name in candidates:
        if name and name in known:
            return name
    # nothing matches a known service (e.g. an IP or a bad address): best raw hint
    return next((h for h in (*candidates, hints.get("rpc.service")) if h), "unknown service")


def error_origin(spans: list[Span], known: set[str] = frozenset()) -> Origin | None:
    """Where the failure started: the deepest error span, or None if nothing failed.

    A failing CLIENT span with no child means the callee's part is missing (it was
    never reached, or sent no span): the origin is then the called service, inferred.
    """
    tree = Tree(spans)
    failed = [(len(tree.ancestors(s)), -s.start, s) for s in spans if s.error]
    if not failed:
        return None
    span = max(failed, key=lambda t: t[:2])[2]
    chain = tree.ancestors(span)
    message = next((s.message for s in reversed(chain) if s.message), "")
    message = _short(message) if message else "(no message)"
    services = [s.service for s in chain]
    if span.kind == CLIENT and not tree.children.get(span.id):
        callee = _callee(span, known)
        return Origin(callee, span.name, span.start, _path([*services, callee]), message,
                      inferred=True, address=span.address)
    return Origin(span.service, span.name, span.start, _path(services), message)


def entry_span(spans: list[Span], service: str) -> Span | None:
    """The service's topmost span in the trace: where the request entered it."""
    tree = Tree(spans)
    own = [s for s in spans if s.service == service]
    return min(own, key=lambda s: (len(tree.ancestors(s)), s.start)) if own else None


def time_by_service(spans: list[Span], entry: Span) -> dict[str, float]:
    """Self-time per service inside the entry span's subtree, in ms."""
    tree = Tree(spans)
    out: dict[str, float] = defaultdict(float)
    for s in tree.subtree(entry):
        out[s.service] += tree.self_ms(s)
    return out


# ---------- baseline for one operation ----------

def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _baseline_op(service: str, span: Span) -> dict | None:
    """Average and p95 of this operation during the healthy baseline window (span metrics)."""
    try:
        b = load_baseline()
        at = datetime.fromisoformat(b["captured_at"]).timestamp()
        w = f"{b['window_minutes']}m"
        sel = (f'service_name="{_label(service)}", span_name="{_label(span.name)}", '
               f'span_kind="{KINDS.get(span.kind, "")}"')
        metric = "traces_span_metrics_duration_milliseconds"
        avg = instant_query(f"sum(rate({metric}_sum{{{sel}}}[{w}])) / sum(rate({metric}_count{{{sel}}}[{w}]))", at=at)
        p95 = instant_query(f"histogram_quantile(0.95, sum by (le)(rate({metric}_bucket{{{sel}}}[{w}])))", at=at)
    except (FileNotFoundError, KeyError, ValueError, httpx.HTTPError):
        return None
    values = {k: next(iter(v.values()), math.nan) for k, v in (("avg", avg), ("p95", p95))}
    if not all(math.isfinite(v) for v in values.values()):
        return None
    return {"baseline_avg_ms": round(values["avg"], 1), "baseline_p95_ms": round(values["p95"], 1)}


def _baseline_self_time(service: str, operation: str) -> dict[str, float]:
    """Baseline p95 self-time per service for this entry operation ({} if not recorded)."""
    try:
        recorded = load_baseline().get("self_time", {})
    except (FileNotFoundError, ValueError):
        return {}
    return recorded.get(service, {}).get(operation, {}).get("self_ms_p95", {})


def _tail_verdict(recent: list[float], base_p95: float | None) -> str:
    """Judge an operation's slow tail: its recent p95 against the baseline p95.

    The slowest traces always sit above the average, so they are compared with the
    baseline's own slow tail, not its average.
    """
    if base_p95 is None:
        return "not judged: no baseline for this operation"
    if len(recent) < MIN_FOR_P95:
        return (f"not judged: only {len(recent)} recent traces of this operation "
                f"(a p95 needs {MIN_FOR_P95})")
    now = p95(recent)
    if now <= base_p95 * TAIL_RATIO:
        return (f"{WITHIN}: recent p95 {now:.0f} ms vs baseline p95 {base_p95:.0f} ms. "
                "These slowest traces are the normal slow tail, not a slowdown")
    return (f"SLOWER THAN NORMAL: recent p95 {now:.0f} ms is {now / base_p95:.1f}x "
            f"the baseline p95 ({base_p95:.0f} ms)")


def _service_time(ms: float, work: float, base_ms: float | None) -> str:
    text = f"{ms:.1f} ms ({100 * ms / work:.0f}%)" if work else f"{ms:.1f} ms"
    if base_ms is not None:
        text += f", baseline p95 {base_ms:.1f} ms"
        if ms > base_ms * TAIL_RATIO and ms - base_ms >= 1.0:
            text += " (SLOWER THAN NORMAL)"
    return text


# ---------- the two views ----------

def _noise_note(sample: Sample) -> str:
    if not sample.noise:
        return "none"
    parts = ", ".join(f"{label}: {n}" for label, n in sample.noise.most_common())
    return f"{sum(sample.noise.values())} traces ({parts})"


def _pct(part: int, whole: int) -> str:
    pct = 100 * part / whole
    return f"{pct:.1f}%" if 0 < pct < 1 else f"{pct:.0f}%"


def _errors(service: str, start_ns: int, end_ns: int, minutes: int, limit: int) -> dict:
    known = set(service_health.shop_services())
    out: dict = {}
    sample = Sample()
    _collect(_fetch(service, start_ns, end_ns), service, start_ns, end_ns, sample)
    recent = list(sample.traces.values())
    failed_recent = sum(1 for spans in recent if any(s.error for s in spans))
    if recent:
        out["error_rate_in_recent_sample"] = (
            f"{failed_recent} of {len(recent)} ({_pct(failed_recent, len(recent))})")
        out["recent_sample_since"] = _rfc3339(min(trace_start(t, service) for t in recent))
    else:
        out["error_rate_in_recent_sample"] = f"no traces through {service} in the last {minutes} min"

    # the recent sample may cover only minutes of a busy service: also ask for failures window-wide
    sent = _collect(_fetch(service, start_ns, end_ns, errors=True), service, start_ns, end_ns, sample)
    capped = sent >= SAMPLE
    found = [(trace_start(spans, service), o) for spans in sample.traces.values()
             if (o := error_origin(spans, known))]
    found.sort(key=lambda f: f[0], reverse=True)
    examined = found[:limit]

    if not found:
        out["summary"] = f"no failed traces in the last {minutes} min"
        out["noise_excluded"] = _noise_note(sample)
        return out

    if len(found) > limit:
        scope = "limit reached, more exist"
    elif capped:
        scope = f"all found, but Jaeger returned its maximum of {SAMPLE} traces, so more may exist"
    else:
        scope = f"all failed traces in the last {minutes} min"
    out["failed_traces_examined"] = f"{len(examined)} ({scope})"

    # error times use every failure found, not just the examined ones, so the
    # first one is as early as the data allows
    def key(o: Origin) -> tuple[str, str, bool]:
        return o.service, o.operation, o.inferred

    times: dict[tuple[str, str, bool], list[int]] = defaultdict(list)
    for _, origin in found:
        times[key(origin)].append(origin.start)
    groups: dict[tuple[str, str, bool], list[Origin]] = defaultdict(list)
    for _, origin in examined:
        groups[key(origin)].append(origin)

    out["summary"] = f"{len(groups)} distinct error origin(s) in the failed traces examined"
    out["error_origins"] = []
    for k, items in sorted(groups.items(), key=lambda g: -len(g[1])):
        svc, op, inferred = k
        group = {
            "origin": f"{svc}: {op}" + (f" ({INFERRED})" if inferred else ""),
            "count_in_examined": len(items),
            "typical_path": Counter(o.path for o in items).most_common(1)[0][0],
            "example_error": items[0].message,
            "first_error_at": _rfc3339(min(times[k]))
                              + (" (or earlier: Jaeger's limit was reached)" if capped else ""),
            "last_error_at": _rfc3339(max(times[k])),
        }
        addresses = {o.address for o in items if o.address and o.address.split(":")[0] != svc}
        if inferred and addresses:  # e.g. a wrong host or an IP: where the call really went
            group["called_address"] = ", ".join(sorted(addresses))
        out["error_origins"].append(group)
    out["noise_excluded"] = _noise_note(sample)
    return out


def _slow(service: str, start_ns: int, end_ns: int, minutes: int, limit: int) -> dict:
    sample = Sample()
    _collect(_fetch(service, start_ns, end_ns), service, start_ns, end_ns, sample)
    entries = {t: entry_span(spans, service) for t, spans in sample.traces.items()}
    durations = sorted(e.ms for e in entries.values() if e)
    # the recent sample is unbiased: use it for each operation's current p95
    recent_by_op: dict[tuple[str, int], list[float]] = defaultdict(list)
    for e in entries.values():
        if e:
            recent_by_op[(e.name, e.kind)].append(e.ms)
    if durations:  # the sample is the most recent traces; also look window-wide for slow ones
        threshold = durations[min(len(durations) - 1, int(len(durations) * SLOW_PERCENTILE))]
        _collect(_fetch(service, start_ns, end_ns, min_ms=threshold), service, start_ns, end_ns, sample)
        entries = {t: entry_span(spans, service) for t, spans in sample.traces.items()}

    ranked = sorted(((e, t) for t, e in entries.items() if e), key=lambda x: -x[0].ms)[:limit]
    out: dict = {}
    if not ranked:
        out["summary"] = f"no traces through {service} in the last {minutes} min"
        out["noise_excluded"] = _noise_note(sample)
        return out

    out["summary"] = f"the {len(ranked)} slowest of {len(entries)} sampled traces through {service}"
    groups: dict[tuple[str, int], list] = defaultdict(list)
    for entry, trace_id in ranked:
        groups[(entry.name, entry.kind)].append((entry, sample.traces[trace_id]))
    operations = []
    self_time_recorded = False
    for (name, kind), items in sorted(groups.items(), key=lambda g: -len(g[1])):
        avg = sum(e.ms for e, _ in items) / len(items)
        totals: dict[str, float] = defaultdict(float)
        for entry, spans in items:
            for svc, ms in time_by_service(spans, entry).items():
                totals[svc] += ms / len(items)
        base_p95 = (_baseline_op(service, items[0][0]) or {}).get("baseline_p95_ms")
        recent = recent_by_op.get((name, kind), [])
        op = {"operation": name, "traces": len(items), "avg_ms": round(avg, 1),
              "max_ms": round(max(e.ms for e, _ in items), 1)}
        if len(recent) >= MIN_FOR_P95:
            op["recent_p95_ms"] = round(p95(recent), 1)
        if base_p95 is not None:
            op["baseline_p95_ms"] = base_p95
            over = sum(1 for e, _ in items if e.ms > base_p95)
            op["over_baseline_p95"] = f"{over} of these {len(items)} traces"
        op["verdict"] = _tail_verdict(recent, base_p95)
        base_self = _baseline_self_time(service, name)
        self_time_recorded = self_time_recorded or bool(base_self)
        work = sum(totals.values())
        op["time_by_service"] = {
            svc: _service_time(ms, work, base_self.get(svc) if base_self else None)
            for svc, ms in sorted(totals.items(), key=lambda kv: -kv[1])
        }
        operations.append(op)
    out["operations"] = operations
    if all(op["verdict"].startswith(WITHIN) for op in operations):
        out["summary"] += (f"; all {WITHIN}: no slower than the healthy baseline's slow tail "
                           "(its p95), so these are normal slow requests")
    out["note"] = (
        "each operation is judged by its recent p95 against the baseline p95 of the same "
        "operation (not the average: the slowest traces are always above average). "
        "time_by_service is self-time (a span's time minus its children's) per trace, "
        "with each service's share of all work; parallel calls add up, so it can exceed avg_ms"
        + ("" if self_time_recorded else
           "; no self-time baseline recorded for these operations, so per-service times "
           "are not judged")
    )
    out["noise_excluded"] = _noise_note(sample)
    return out


def get_traces(service: str, kind: str | None = "errors", minutes: int = 15, limit: int = 20) -> dict:
    """Failed ('errors') or slowest ('slow') traces involving one service, summarised."""
    service, problem = resolve_service(service)
    if problem:
        return problem
    kind = (kind or "").strip() or "errors"
    if kind not in ("errors", "slow"):
        return {"error": f"Unknown kind '{kind}'. Valid kinds: errors, slow"}
    minutes = max(1, min(int(minutes), 120))
    limit = max(1, min(int(limit), 50))
    end_ns = (int(_now() * 1000) - SETTLE_S * 1000) * 10**6  # spans of newer traces may still be in flight
    start_ns = end_ns - minutes * 60 * 10**9

    view = _errors if kind == "errors" else _slow
    return {
        "service": service,
        "kind": kind,
        "window": f"{_rfc3339(start_ns)} to {_rfc3339(end_ns)} "
                  f"({minutes} min, ending {SETTLE_S} s ago so traces are complete)",
        **view(service, start_ns, end_ns, minutes, limit),
    }
