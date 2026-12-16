import asyncio
import json
from collections import defaultdict
from datetime import UTC, datetime

import pytest

from tools import service_health as sh
from tools import traces as tr

END = int(datetime(2026, 12, 15, 9, 0, tzinfo=UTC).timestamp())  # "now"
WINDOW_END = END - 60                 # the window stops 60 s before now (08:59:00)
START_NS = (WINDOW_END - 15 * 60) * 10**9   # start of the default 15-min window (08:44:00)
MS = 10**6


def span(trace, sid, service, name, start_ms, dur_ms, parent=None, kind=2,
         error=None, attrs=None, events=None, before_window=False):
    """One OTLP span as Jaeger v3 returns it, starting `start_ms` into the window."""
    t0 = START_NS - (30 * 60 * 10**9 if before_window else 0) + 60 * 10**9
    return service, {
        "traceId": trace, "spanId": sid, "parentSpanId": parent or "", "name": name, "kind": kind,
        "startTimeUnixNano": str(t0 + start_ms * MS),
        "endTimeUnixNano": str(t0 + (start_ms + dur_ms) * MS),
        "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in (attrs or {}).items()],
        "events": events or [],
        "status": {"code": 2, "message": error} if error is not None else {},
    }


def otlp(*spans) -> list[dict]:
    by_service = defaultdict(list)
    for service, s in spans:
        by_service[service].append(s)
    return [
        {"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": svc}}]},
         "scopeSpans": [{"spans": items}]}
        for svc, items in by_service.items()
    ]


def checkout_failure(trace="t1", message="Payment request failed: invalid card", at_ms=0):
    """frontend -> checkout -> payment, every level failing; the error starts in payment.

    The payment span (the error origin) starts at window start + 1 min + at_ms + 20 ms.
    """
    return [
        span(trace, "a", "frontend", "POST /api/checkout", at_ms, 300, error="checkout failed"),
        span(trace, "b", "checkout", "oteldemo.CheckoutService/PlaceOrder", at_ms + 10, 250,
             parent="a", error="could not charge card"),
        span(trace, "c", "payment", "oteldemo.PaymentService/Charge", at_ms + 20, 100, parent="b",
             error=message),
    ]


MIN = 60_000  # ms


@pytest.fixture
def jaeger(monkeypatch):
    """Fake Jaeger: `recent` answers the plain search, `failed`/`slow` the filtered ones."""
    data = {"recent": [], "failed": [], "slow": [], "calls": []}

    def fake_fetch(service, start_ns, end_ns, *, errors=False, min_ms=None):
        assert (start_ns, end_ns) == (START_NS, WINDOW_END * 10**9)
        data["calls"].append((service, errors, min_ms))
        key = "failed" if errors else "slow" if min_ms is not None else "recent"
        return otlp(*data[key])

    monkeypatch.setattr(tr, "_fetch", fake_fetch)
    monkeypatch.setattr(tr, "_now", lambda: END)
    monkeypatch.setattr(tr, "_baseline_op", lambda service, s: None)
    monkeypatch.setattr(tr, "_baseline_self_time", lambda service, op: {})
    monkeypatch.setattr(sh, "shop_services",
                        lambda: ["cart", "checkout", "frontend", "payment", "product-catalog"])
    return data


def tool_text(arguments: dict) -> str:
    """What the agent receives: the real MCP tool, through _out()."""
    from tools.server import mcp

    result = asyncio.run(mcp.call_tool("get_traces", arguments))
    assert not result.is_error, result.content[0].text
    return result.content[0].text


# ---------- errors ----------

def test_error_origin_is_the_deepest_failing_span(jaeger):
    jaeger["failed"] = checkout_failure()
    result = tr.get_traces("checkout")
    assert result["error_origins"] == [{
        "origin": "payment: oteldemo.PaymentService/Charge",
        "count_in_examined": 1,
        "typical_path": "frontend → checkout → payment",
        "example_error": "Payment request failed: invalid card",
        "first_error_at": "2026-12-15T08:45:00Z",
        "last_error_at": "2026-12-15T08:45:00Z",
    }]


def test_counts_are_named_for_what_they_count(jaeger):
    jaeger["recent"] = checkout_failure("t1", at_ms=5 * MIN) + [
        span("ok1", "x", "frontend", "GET /", 4 * MIN, 50),
        span("ok1", "y", "checkout", "oteldemo.CheckoutService/PlaceOrder", 4 * MIN + 5, 20, parent="x"),
    ]
    jaeger["failed"] = checkout_failure("t1", at_ms=5 * MIN) + checkout_failure("t2", "card declined")
    result = tr.get_traces("checkout")
    assert result["error_rate_in_recent_sample"] == "1 of 2 (50%)"
    assert result["recent_sample_since"] == "2026-12-15T08:49:00Z"
    assert result["failed_traces_examined"] == "2 (all failed traces in the last 15 min)"
    assert result["summary"] == "1 distinct error origin(s) in the failed traces examined"
    origin = result["error_origins"][0]
    assert origin["count_in_examined"] == 2  # t1 came back from both searches, counted once
    assert (origin["first_error_at"], origin["last_error_at"]) == (
        "2026-12-15T08:45:00Z", "2026-12-15T08:50:00Z")


def test_limit_reached_is_never_shown_as_a_total(jaeger):
    jaeger["failed"] = [s for i in range(5) for s in checkout_failure(f"t{i}", at_ms=i * MIN)]
    result = tr.get_traces("checkout", limit=2)
    assert result["failed_traces_examined"] == "2 (limit reached, more exist)"
    origin = result["error_origins"][0]
    assert origin["count_in_examined"] == 2
    # times still span every failure found, not just the 2 examined (the newest)
    assert (origin["first_error_at"], origin["last_error_at"]) == (
        "2026-12-15T08:45:00Z", "2026-12-15T08:49:00Z")


def test_jaeger_cap_reached_says_more_may_exist(jaeger, monkeypatch):
    monkeypatch.setattr(tr, "SAMPLE", 2)  # Jaeger sends back exactly its maximum
    jaeger["failed"] = checkout_failure("t1") + checkout_failure("t2", at_ms=MIN)
    result = tr.get_traces("checkout")
    assert result["failed_traces_examined"] == (
        "2 (all found, but Jaeger returned its maximum of 2 traces, so more may exist)")
    assert result["error_origins"][0]["first_error_at"] == (
        "2026-12-15T08:45:00Z (or earlier: Jaeger's limit was reached)")


def test_error_rate_percent():
    assert (tr._pct(9, 295), tr._pct(1, 295), tr._pct(0, 50), tr._pct(50, 50)) == (
        "3%", "0.3%", "0%", "100%")


def test_long_error_message_truncated(jaeger):
    jaeger["failed"] = checkout_failure(message="x" * 400)
    msg = tr.get_traces("checkout")["error_origins"][0]["example_error"]
    assert len(msg) == 150 and msg.endswith("…")


def test_message_from_exception_event_when_status_has_none(jaeger):
    exception = {"name": "exception", "attributes": [
        {"key": "exception.message", "value": {"stringValue": "connection refused"}}]}
    jaeger["failed"] = [
        span("t1", "a", "checkout", "PlaceOrder", 0, 100, error=""),
        span("t1", "b", "checkout", "Charge", 10, 50, parent="a", kind=1, error="", events=[exception]),
    ]
    origin = tr.get_traces("checkout")["error_origins"][0]
    assert origin["example_error"] == "connection refused"
    assert origin["typical_path"] == "checkout"


def test_nothing_failed_is_said_plainly(jaeger):
    result = tr.get_traces("checkout")
    assert result["summary"] == "no failed traces in the last 15 min"
    assert "error_origins" not in result


# ---------- missing callee ----------

def test_client_error_without_callee_span_is_attributed_to_the_callee(jaeger):
    # checkout's call to payment went to a bad host: payment never saw it, so no payment span
    jaeger["failed"] = [
        span("t1", "a", "frontend", "POST /api/checkout", 0, 300, error="checkout failed"),
        span("t1", "b", "checkout", "oteldemo.CheckoutService/PlaceOrder", 10, 250, parent="a",
             error="could not charge the card"),
        span("t1", "c", "checkout", "oteldemo.PaymentService/Charge", 20, 100, parent="b", kind=3,
             error="rpc error: code = Unavailable desc = dial tcp: lookup badAddress",
             attrs={"rpc.service": "oteldemo.PaymentService", "server.address": "badAddress",
                    "server.port": "50051"}),
    ]
    origin = tr.get_traces("checkout")["error_origins"][0]
    assert origin["origin"] == "payment: oteldemo.PaymentService/Charge (inferred: callee span missing)"
    assert origin["typical_path"] == "frontend → checkout → payment"
    assert origin["called_address"] == "badAddress:50051"  # where the call really went
    assert origin["example_error"].startswith("rpc error: code = Unavailable")


def test_callee_named_by_server_address(jaeger):
    jaeger["failed"] = [
        span("t1", "a", "frontend", "GET /api/products", 0, 100),
        span("t1", "b", "frontend", "oteldemo.ProductCatalogService/GetProduct", 5, 50, parent="a",
             kind=3, error="13 INTERNAL: failed to query product",
             attrs={"server.address": "product-catalog", "server.port": "3550"}),
    ]
    origin = tr.get_traces("frontend")["error_origins"][0]
    assert origin["origin"] == (
        "product-catalog: oteldemo.ProductCatalogService/GetProduct (inferred: callee span missing)")
    assert origin["typical_path"] == "frontend → product-catalog"
    assert "called_address" not in origin  # nothing new: it is the service's own address


def test_client_error_with_callee_span_stays_with_the_caller(jaeger):
    # the callee answered (its span is there, without error) but the call still failed
    jaeger["failed"] = [
        span("t1", "a", "checkout", "PlaceOrder", 0, 300),
        span("t1", "b", "checkout", "oteldemo.PaymentService/Charge", 10, 200, parent="a", kind=3,
             error="context deadline exceeded", attrs={"rpc.service": "oteldemo.PaymentService"}),
        span("t1", "c", "payment", "oteldemo.PaymentService/Charge", 20, 150, parent="b"),
    ]
    origin = tr.get_traces("checkout")["error_origins"][0]
    assert origin["origin"] == "checkout: oteldemo.PaymentService/Charge"
    assert "called_address" not in origin


def test_callee_guess_from_rpc_service_when_address_is_an_ip():
    s = tr.Span("b", None, "checkout", "oteldemo.CurrencyService/Convert", 3, 0, 1,
                callee={"rpc.service": "oteldemo.CurrencyService", "server.address": "172.21.0.19"})
    assert tr._callee(s, {"currency", "checkout"}) == "currency"
    assert tr._callee(s, set()) == "172.21.0.19"  # nothing known: best raw hint


def test_flag_system_call_is_never_inferred_as_an_origin(jaeger):
    # cart's plain-HTTP call to the flag service fails; its callee spans are hidden
    jaeger["failed"] = [
        span("t1", "a", "cart", "oteldemo.CartService/GetCart", 0, 100),
        span("t1", "b", "cart", "POST", 5, 20, parent="a", kind=3, error="connection refused",
             attrs={"server.address": "flagd", "server.port": "8013",
                    "url.full": "http://flagd:8013/flagd.evaluation.v2.Service/ResolveBoolean"}),
    ]
    text = tool_text({"service": "cart"})
    assert "flag" not in text.lower()
    assert json.loads(text)["summary"] == "no failed traces in the last 15 min"


# ---------- filters ----------

def test_window_ends_60_seconds_before_now(jaeger):
    # a failure 30 s ago: its trace may still be incomplete, so it waits for the next call
    jaeger["failed"] = checkout_failure("settled") + [
        # span offsets count from window start + 1 min, so this one starts at now - 30 s
        span("fresh", "a", "checkout", "PlaceOrder", 15 * MIN - 30_000, 100, error="too fresh"),
    ]
    result = tr.get_traces("checkout")
    assert result["window"] == ("2026-12-15T08:44:00Z to 2026-12-15T08:59:00Z "
                                "(15 min, ending 60 s ago so traces are complete)")
    assert [o["example_error"] for o in result["error_origins"]] == [
        "Payment request failed: invalid card"]
    assert jaeger["calls"][0][1:] == (False, None)  # fetch bounds asserted in the fixture

def test_client_side_time_filter(jaeger):
    # Jaeger's time filter is loose: it also returns a trace from 30 min ago
    jaeger["failed"] = checkout_failure("new") + [
        span("old", "a", "checkout", "PlaceOrder", 0, 100, error="old failure", before_window=True),
    ]
    result = tr.get_traces("checkout")
    assert [o["example_error"] for o in result["error_origins"]] == ["Payment request failed: invalid card"]


def test_noise_excluded_and_reported(jaeger):
    jaeger["recent"] = [
        span("n1", "a", "frontend", "router jaeger egress", 0, 30),
        span("n2", "a", "checkout", "POST", 0, 30, kind=3, error="ConnectionError",
             attrs={"url.full": "http://agent:8010/prompt"}),
        span("n3", "a", "checkout", "grpc.health.v1.Health/Check", 0, 1),
        span("n4", "a", "checkout", "grpc.health.v1.Health/Check", 0, 1),
    ]
    jaeger["failed"] = jaeger["recent"][1:2]  # the agent:8010 call comes back as a failure too
    result = tr.get_traces("checkout")
    assert result["summary"] == "no failed traces in the last 15 min"  # noise is not a failure
    assert result["error_rate_in_recent_sample"] == "no traces through checkout in the last 15 min"
    assert "failed_traces_examined" not in result
    assert result["noise_excluded"] == (
        "4 traces (container health checks: 2, our own Jaeger/Grafana queries: 1, "
        "load-generator calls to the absent agent:8010: 1)"
    )


# ---------- anti-cheat ----------

def test_flag_attribute_event_and_message_never_reach_the_agent(jaeger):
    flag_event = {"name": "feature_flag.evaluation", "attributes": [
        {"key": "feature_flag.key", "value": {"stringValue": "paymentFailure"}}]}
    jaeger["failed"] = [
        span("t1", "a", "frontend", "POST /api/checkout", 0, 300, error="checkout failed",
             attrs={"feature_flag.key": "paymentFailure", "demo.feature_flag.variant": "on"},
             events=[flag_event]),
        span("t1", "b", "checkout", "oteldemo.CheckoutService/PlaceOrder", 10, 250, parent="a",
             error="could not charge card"),
        # a flag-system call inside the trace: dropped, never part of a path
        span("t1", "f", "checkout", "flagd.evaluation.v2.Service/ResolveBoolean", 12, 2, parent="b", kind=3),
        span("t1", "g", "flagd", "resolveBoolean", 12, 1, parent="f"),
        span("t1", "c", "payment", "oteldemo.PaymentService/Charge", 20, 100, parent="b",
             error="Payment request failed. Invalid token. Feature Flag paymentFailure Enabled"),
    ]
    text = tool_text({"service": "checkout"})
    assert "flag" not in text.lower()
    assert "paymentfailure" not in text.lower()
    result = json.loads(text)
    assert result["error_origins"][0]["origin"] == "payment: oteldemo.PaymentService/Charge"
    assert result["error_origins"][0]["typical_path"] == "frontend → checkout → payment"
    assert result["error_origins"][0]["example_error"] == "[redacted]"


# ---------- slow ----------

def test_self_time_breakdown():
    spans = [
        tr.Span("a", None, "frontend", "GET /api/products", 2, 0, 100 * MS),
        tr.Span("b", "a", "frontend", "GetProduct", 3, 10 * MS, 60 * MS),
        tr.Span("c", "b", "product-catalog", "GetProduct", 2, 15 * MS, 55 * MS),
        tr.Span("d", "c", "product-catalog", "SELECT products", 3, 20 * MS, 30 * MS),
    ]
    # frontend: (100 - 50) + (50 - 40) = 60;  product-catalog: (40 - 10) + 10 = 40
    assert tr.time_by_service(spans, spans[0]) == {"frontend": 60.0, "product-catalog": 40.0}


def test_self_time_counts_overlapping_children_once():
    spans = [
        tr.Span("a", None, "frontend", "GET /", 2, 0, 100 * MS),
        tr.Span("b", "a", "cart", "GetCart", 2, 10 * MS, 60 * MS),
        tr.Span("c", "a", "currency", "Convert", 2, 30 * MS, 80 * MS),  # in parallel with b
    ]
    tree = tr.Tree(spans)
    assert tree.self_ms(spans[0]) == 30.0  # children cover 10-80 ms


def test_slow_groups_by_operation(jaeger, monkeypatch):
    monkeypatch.setattr(tr, "_baseline_op",
                        lambda service, s: {"baseline_avg_ms": 40.0, "baseline_p95_ms": 90.0})
    jaeger["recent"] = [
        span("s1", "a", "frontend", "GET /", 0, 200),
        span("s1", "b", "cart", "GetCart", 10, 150, parent="a"),
        span("s1", "c", "valkey", "HGET", 20, 100, parent="b", kind=3),
        span("s2", "a", "frontend", "GET /", 0, 120),
        span("s2", "b", "cart", "GetCart", 10, 50, parent="a"),
        span("s3", "a", "frontend", "POST /", 0, 80),
        span("s3", "b", "cart", "AddItem", 10, 20, parent="a"),
    ]
    result = tr.get_traces("cart", "slow")
    assert result["summary"] == "the 3 slowest of 3 sampled traces through cart"
    first = result["operations"][0]
    assert (first["operation"], first["traces"], first["avg_ms"], first["max_ms"]) == ("GetCart", 2, 100.0, 150.0)
    assert "baseline_avg_ms" not in first  # slowest traces are never set against an average
    assert first["baseline_p95_ms"] == 90.0
    assert first["over_baseline_p95"] == "1 of these 2 traces"
    assert first["verdict"] == "not judged: only 2 recent traces of this operation (a p95 needs 10)"
    assert first["time_by_service"] == {"valkey": "50.0 ms (50%)", "cart": "50.0 ms (50%)"}
    assert ("cart", False, 150) in jaeger["calls"]  # window-wide search, slower than the p90
    assert "no self-time baseline recorded" in result["note"]


def get_cart_traces(durations_ms):
    """One frontend -> cart GetCart trace per duration; cart does 80% of the work itself."""
    out = []
    for i, ms in enumerate(durations_ms):
        t = f"g{i}"
        out += [span(t, "a", "frontend", "GET /api/cart", i * 1000, ms + 10),
                span(t, "b", "cart", "GetCart", i * 1000 + 5, ms, parent="a")]
    return out


def test_slow_traces_within_baseline_p95_are_within_normal_range(jaeger, monkeypatch):
    monkeypatch.setattr(tr, "_baseline_op",
                        lambda service, s: {"baseline_avg_ms": 30.0, "baseline_p95_ms": 90.0})
    # 20 recent calls, 20-115 ms: the slowest are well above the 30 ms average, but the
    # window's p95 (110 ms) is within 1.5x the healthy p95 (90 ms)
    jaeger["recent"] = get_cart_traces(range(20, 120, 5))
    result = tr.get_traces("cart", "slow", limit=5)
    op = result["operations"][0]
    assert (op["operation"], op["traces"], op["avg_ms"]) == ("GetCart", 5, 105.0)
    assert op["recent_p95_ms"] == 110.0
    assert op["over_baseline_p95"] == "5 of these 5 traces"
    assert op["verdict"] == ("within normal range: recent p95 110 ms vs baseline p95 90 ms. "
                             "These slowest traces are the normal slow tail, not a slowdown")
    assert result["summary"] == (
        "the 5 slowest of 20 sampled traces through cart; all within normal range: no slower "
        "than the healthy baseline's slow tail (its p95), so these are normal slow requests")
    assert "within normal range" in tool_text({"service": "cart", "kind": "slow", "limit": 5})


def test_slow_tail_beyond_baseline_p95_is_slower_than_normal(jaeger, monkeypatch):
    monkeypatch.setattr(tr, "_baseline_op",
                        lambda service, s: {"baseline_avg_ms": 30.0, "baseline_p95_ms": 90.0})
    jaeger["recent"] = get_cart_traces([40] * 10 + [300] * 10)
    result = tr.get_traces("cart", "slow")
    op = result["operations"][0]
    assert op["verdict"] == ("SLOWER THAN NORMAL: recent p95 300 ms is 3.3x the baseline p95 "
                             "(90 ms)")
    assert "all within normal range" not in result["summary"]


def test_self_time_judged_against_baseline_p95_per_service(jaeger, monkeypatch):
    monkeypatch.setattr(tr, "_baseline_op",
                        lambda service, s: {"baseline_avg_ms": 30.0, "baseline_p95_ms": 90.0})
    monkeypatch.setattr(tr, "_baseline_self_time", lambda service, op: {"cart": 20.0})
    jaeger["recent"] = get_cart_traces([100] * 10)
    op = tr.get_traces("cart", "slow", limit=10)["operations"][0]
    assert op["time_by_service"] == {"cart": "100.0 ms (100%), baseline p95 20.0 ms (SLOWER THAN NORMAL)"}
    assert tr._service_time(25.0, 100.0, 20.0) == "25.0 ms (25%), baseline p95 20.0 ms"  # within 1.5x


def test_baseline_op_queries_the_baseline_window(monkeypatch):
    seen = []

    def fake_query(query, label="container_name", at=None):
        seen.append((query, at))
        return {"?": 12.5}

    monkeypatch.setattr(tr, "load_baseline",
                        lambda: {"captured_at": "2026-12-15T09:26:17Z", "window_minutes": 20})
    monkeypatch.setattr(tr, "instant_query", fake_query)
    op = tr.Span("a", None, "frontend", 'GET /api/"odd"', 2, 0, MS)
    assert tr._baseline_op("frontend", op) == {"baseline_avg_ms": 12.5, "baseline_p95_ms": 12.5}
    at = datetime(2026, 12, 15, 9, 26, 17, tzinfo=UTC).timestamp()
    assert all(t == at and "[20m]" in q for q, t in seen)
    assert r'span_name="GET /api/\"odd\""' in seen[0][0]
    assert 'span_kind="SPAN_KIND_SERVER"' in seen[0][0]


# ---------- arguments ----------

def test_unknown_and_blank_service(jaeger):
    assert "Did you mean 'checkout'?" in tr.get_traces("chekout")["error"]
    assert tr.get_traces("  ")["error"].startswith("service is required")
    assert jaeger["calls"] == []


@pytest.mark.parametrize("arguments", [
    {"service": "checkout", "kind": ""},
    {"service": "checkout", "kind": "  ", "minutes": "", "limit": ""},
])
def test_blank_optional_arguments_use_defaults(jaeger, arguments):
    result = json.loads(tool_text(arguments))
    assert result["kind"] == "errors"
    assert result["window"].endswith("(15 min, ending 60 s ago so traces are complete)")


# ---------- stray spans under a reused trace id ----------

def test_a_stray_old_span_does_not_push_a_trace_out_of_the_window(jaeger):
    """Seen live: order traces carried one span from ~an hour earlier under the same id."""
    jaeger["failed"] = checkout_failure() + [
        span("t1", "z", "quote", "GET /getquote", 0, 5, error="stale", before_window=True)]
    result = tr.get_traces("checkout")
    [origin] = result["error_origins"]
    assert origin["origin"] == "payment: oteldemo.PaymentService/Charge"  # not the stray span
    assert "quote" not in origin["typical_path"]


def test_trace_start_uses_the_services_own_spans():
    early = tr.Span("z", None, "quote", "GET /getquote", 2, 0, 1)
    own = tr.Span("b", None, "checkout", "PlaceOrder", 2, 3600 * 10**9, 3601 * 10**9)
    assert tr.trace_start([early, own], "checkout") == 3600 * 10**9
    assert tr.trace_start([early, own], "payment") == 0       # no own span: earliest of all
    assert tr.drop_strays([early, own], "checkout") == [own]
    assert tr.drop_strays([early], "checkout") == [early]     # never drop everything
