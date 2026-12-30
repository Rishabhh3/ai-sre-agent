from datetime import UTC, datetime

import pytest

from tools import metrics as mt
from tools import service_health as sh

END = int(datetime(2026, 12, 15, 9, 0, tzinfo=UTC).timestamp())
START = END - 30 * 60
N = 31  # one point a minute, both ends included

BASELINE = {
    "captured_at": "2026-12-15T08:00:00Z",
    "window_minutes": 20,
    "services": {
        "recommendation": {
            "cpu_pct_avg": 1.5, "cpu_pct_min": 1.09, "cpu_pct_max": 1.96,
            "mem_pct_avg": 38.07, "mem_pct_min": 36.12, "mem_pct_max": 39.25,
            "req_per_s": 0.85, "req_per_s_min": 0.73, "req_per_s_max": 0.9,
            "p95_ms": 167.88, "p95_ms_min": 148.89, "p95_ms_max": 188.33,
            "error_pct": 0.0, "error_pct_max": 0.0,
        },
        "email": {
            "cpu_pct_avg": 1.18, "mem_pct_avg": 81.28, "mem_pct_max": 87.3,
            "req_per_s": 0.05, "req_per_s_min": 0.02, "req_per_s_max": 0.07,
            "p95_ms": 47.59, "p95_ms_min": 43.0, "p95_ms_max": 170.0,
            "error_pct": 0.0, "error_pct_max": 0.0,
        },
    },
}


def iso(i: int) -> str:
    """Time of point i in the window, as the tool prints it."""
    return datetime.fromtimestamp(START + i * 60, UTC).strftime("%Y-%m-%dT%H:%MZ")


def kind_of(promql: str) -> str:
    if "bucket" in promql:
        return "latency_p95"
    if "STATUS_CODE_ERROR" in promql:
        return "error_rate"
    if "calls_total" in promql:
        return "request_rate"
    return "cpu" if "cpu" in promql else "memory"


@pytest.fixture
def prom(monkeypatch):
    """Fake Prometheus: tests fill `data` with one value per minute (None = no sample)."""
    data: dict[str, list] = {}
    queries: list[str] = []

    def fake_range(promql, start, end, step):
        assert (start, end, step) == (START, END, 60)
        queries.append(promql)
        return [(START + i * 60, float(v)) for i, v in enumerate(data.get(kind_of(promql), []))
                if v is not None]

    def fake_range_by(promql, label, start, end, step):
        """Grouped query: tests fill data["by"][metric][service] with per-minute values."""
        assert (start, end, step) == (START, END, 60)
        assert ("service_name" in promql) == (label == "service_name")
        queries.append(promql)
        return {svc: [(START + i * 60, float(v)) for i, v in enumerate(vals) if v is not None]
                for svc, vals in data.get("by", {}).get(kind_of(promql), {}).items()}

    services = ["cart", "checkout", "email", "recommendation"]
    monkeypatch.setattr(mt, "range_query", fake_range)
    monkeypatch.setattr(mt, "range_query_by", fake_range_by)
    monkeypatch.setattr(mt, "_now", lambda: END + 25)
    monkeypatch.setattr(sh, "shop_services", lambda: services)
    monkeypatch.setattr(mt, "shop_services", lambda: services)
    monkeypatch.setattr(mt, "_cpu_limits", lambda names: {})
    monkeypatch.setattr(mt, "load_baseline", lambda: BASELINE)
    monkeypatch.setattr(mt, "container_cpu_limit", lambda name: data.get("cpu_limit"))
    data["queries"] = queries
    return data


def test_rising_trend(prom):
    prom["memory"] = [38 + i * 1.7 for i in range(N)]  # leak: 38% -> 89%
    m = mt.query_metrics("recommendation", "memory")["metrics"]["memory"]
    assert m["trend"] == "rising"
    assert m["now"] == 89.0
    assert m["normal_range"] == [36.1, 39.2]
    assert m["verdict"] == "ABOVE NORMAL (2.3x baseline max)"


def test_flat_when_noise_only(prom):
    prom["cpu"] = [1.4, 1.6] * 15 + [1.5]
    m = mt.query_metrics("recommendation", "cpu")["metrics"]["cpu"]
    assert m["trend"] == "flat"
    assert m["verdict"] == "normal"
    assert "first_abnormal_at" not in m


def test_onset_time(prom):
    prom["cpu"] = [1.5] * 20 + [40.0] * 11  # jumps at point 20
    m = mt.query_metrics("recommendation", "cpu")["metrics"]["cpu"]
    assert m["first_abnormal_at"] == iso(20)
    assert m["abnormal_for"] == "11 of 30 min"
    assert m["verdict"] == "ABOVE NORMAL (26.7x baseline)"
    assert m["now_in_words"] == "40% of one core (high)"
    assert m["baseline"] == 1.5 and m["normal_range"] == [1.09, 1.96]
    assert m["min"] == 1.5 and m["max"] == 40.0


def test_current_problem_is_dated_apart_from_an_earlier_blip(prom):
    prom["cpu"] = [1.5] * 3 + [40.0] * 2 + [1.5] * 20 + [60.0] * 6
    m = mt.query_metrics("recommendation", "cpu")["metrics"]["cpu"]
    assert m["first_abnormal_at"] == iso(3)
    assert m["current_since"] == iso(25) + " (earlier abnormal points were a separate episode)"
    assert m["abnormal_for"] == "8 of 30 min"


def test_unusually_low_values_do_not_date_a_high_one(prom):
    prom["request_rate"] = [0.85] * N
    prom["latency_p95"] = [50.0] * 5 + [165.0] * 6 + [50.0] * 14 + [900.0] * 6
    m = mt.query_metrics("recommendation", "latency_p95")["metrics"]["latency_p95"]
    assert m["first_abnormal_at"].startswith(iso(0))
    assert m["current_since"].startswith(iso(25))


def test_straight_from_low_to_high_is_two_episodes(prom):
    prom["request_rate"] = [0.85] * N
    prom["latency_p95"] = [165.0] * 20 + [50.0] * 3 + [900.0] * 8
    m = mt.query_metrics("recommendation", "latency_p95")["metrics"]["latency_p95"]
    assert m["first_abnormal_at"] == iso(20)
    assert m["current_since"].startswith(iso(23))


def test_short_dips_belong_to_the_same_problem(prom):
    # a crash loop: normal for 4 minutes after each restart, never recovered
    prom["memory"] = [38.0] * 9 + ([90.0] * 3 + [38.0] * 4) * 3 + [90.0]
    m = mt.query_metrics("recommendation", "memory")["metrics"]["memory"]
    assert m["first_abnormal_at"] == iso(9)
    assert "current_since" not in m


def test_missing_and_unjudged_points_are_not_a_recovery():
    points = [(0, "ABOVE")] + [(i * 60, "LOW_TRAFFIC") for i in range(1, 10)] + [(1800, "ABOVE")]
    assert mt._current_since(points, 60) == 0
    assert mt._current_since(points + [(1860, None)], 60) is None  # normal now


def test_low_cpu_at_twice_baseline_is_normal(prom):
    # checkout's real numbers: 7.5% of a core vs a 3.65% baseline is 2x, but tiny
    BASELINE["services"]["checkout"] = {"cpu_pct_avg": 3.65, "cpu_pct_min": 3.0, "cpu_pct_max": 4.51}
    try:
        prom["cpu"] = [3.6] * 15 + [7.5] * 16
        m = mt.query_metrics("checkout", "cpu")["metrics"]["cpu"]
    finally:
        del BASELINE["services"]["checkout"]
    assert m["now_in_words"] == "7.5% of one core (low)"
    assert m["verdict"] == ("normal: 2.1x baseline, but only 7.5% of one core (low); "
                            "CPU counts as high above 25% of one core")
    assert "first_abnormal_at" not in m


def test_cpu_floor_follows_the_container_limit(prom):
    prom["cpu_limit"] = 0.2  # 0.2 cores: high means above 10% of one core
    prom["cpu"] = [1.5] * 20 + [12.0] * 11
    m = mt.query_metrics("recommendation", "cpu")["metrics"]["cpu"]
    assert m["now_in_words"] == "12% of one core, 60% of its 0.2-core limit (high)"
    assert m["verdict"] == "ABOVE NORMAL (8.0x baseline)"


def test_data_gap(prom):
    values = [38.0] * N
    for i in range(10, 15):
        values[i] = None   # telemetry stopped for 5 minutes
    values[30] = None      # and the newest point is missing
    prom["memory"] = values
    m = mt.query_metrics("recommendation", "memory")["metrics"]["memory"]
    assert m["data_gaps"] == [
        f"{iso(10)} to {iso(14)} (5 min)",
        f"{iso(30)} (1 min, still missing)",
    ]
    assert m["now_at"] == iso(29)  # 'now' is the last value actually seen


def test_no_data_at_all(prom):
    m = mt.query_metrics("recommendation", "request_rate")["metrics"]["request_rate"]
    assert m["verdict"] == "no data: no traced requests in window"
    assert m["data_gaps"] == [f"{iso(0)} to {iso(30)} (31 min, began before the window, still missing)"]


def test_unknown_service(prom):
    result = mt.query_metrics("recomendation")
    assert set(result) == {"error"}
    assert "Did you mean 'recommendation'?" in result["error"]
    assert "Valid services: cart, checkout, email, recommendation" in result["error"]
    assert prom["queries"] == []  # nothing sent to Prometheus


def test_unknown_metric(prom):
    assert "Valid metrics: latency_p95, error_rate" in mt.query_metrics("cart", "p99")["error"]


def test_low_traffic_service_not_flagged(prom):
    prom["request_rate"] = [0.05] * N
    prom["latency_p95"] = [300.0] * N   # 6x baseline, but only ~3 requests a minute
    m = mt.query_metrics("email", "latency_p95")["metrics"]["latency_p95"]
    assert m["verdict"] == "not judged: low traffic (0.05 req/s, needs > 0.1)"
    assert "first_abnormal_at" not in m


def test_a_few_milliseconds_of_latency_is_not_abnormal(prom):
    # 3.5 ms -> 9.8 ms is 2.8x, but nobody notices 6 ms
    BASELINE["services"]["fastsvc"] = {"req_per_s": 0.4, "p95_ms": 3.5, "p95_ms_min": 2.0,
                                       "p95_ms_max": 5.5}
    try:
        assert mt._judge("latency_p95", 9.8, BASELINE["services"]["fastsvc"], 0.4) is None
        assert mt._judge("latency_p95", 14.0, BASELINE["services"]["fastsvc"], 0.4) == "ABOVE"
    finally:
        del BASELINE["services"]["fastsvc"]


def test_low_traffic_errors_judged_when_enough_fail(prom):
    # ~15 requests per 5 minutes, all failing: a real problem even at low traffic
    prom["request_rate"] = [0.05] * N
    prom["error_rate"] = [0.0] * 25 + [100.0] * 6
    m = mt.query_metrics("email", "error_rate")["metrics"]["error_rate"]
    assert m["verdict"].startswith("ABOVE NORMAL")
    # one failure in ~15 requests (6.7%) is under 3 failed requests: not flagged
    prom["error_rate"] = [0.0] * 25 + [6.7] * 6
    m = mt.query_metrics("email", "error_rate")["metrics"]["error_rate"]
    assert m["verdict"] == "normal"
    # almost no traffic: not judged at all
    prom["request_rate"] = [0.01] * N
    m = mt.query_metrics("email", "error_rate")["metrics"]["error_rate"]
    assert m["verdict"] == "not judged: low traffic (0.01 req/s, needs > 0.02)"


def test_same_latency_with_traffic_is_flagged(prom):
    prom["request_rate"] = [0.5] * N
    prom["latency_p95"] = [300.0] * N
    m = mt.query_metrics("email", "latency_p95")["metrics"]["latency_p95"]
    assert m["verdict"] == "ABOVE NORMAL (6.3x baseline)"
    assert m["first_abnormal_at"] == iso(0) + " (already abnormal at window start)"


def test_latency_inside_normal_range_not_flagged(prom):
    # 1.5x a typical 47.6 ms, but healthy email has been as slow as 170 ms
    prom["request_rate"] = [0.5] * N
    prom["latency_p95"] = [120.0] * N
    m = mt.query_metrics("email", "latency_p95")["metrics"]["latency_p95"]
    assert m["verdict"] == "normal"


def test_errors_against_zero_baseline(prom):
    prom["request_rate"] = [0.85] * N
    prom["error_rate"] = [0.0] * 25 + [12.0] * 6
    m = mt.query_metrics("recommendation", "error_rate")["metrics"]["error_rate"]
    assert m["verdict"] == "ABOVE NORMAL (baseline is 0)"
    assert m["first_abnormal_at"] == iso(25)


def test_request_rate_drop(prom):
    prom["request_rate"] = [0.85] * 20 + [0.2] * 11
    m = mt.query_metrics("recommendation", "request_rate")["metrics"]["request_rate"]
    assert m["trend"] == "falling"
    assert m["verdict"] == "BELOW NORMAL (0.2x baseline)"


def test_all_five_by_default(prom):
    prom.update(request_rate=[0.85] * N, latency_p95=[160.0] * N, error_rate=[0.0] * N,
                cpu=[1.5] * N, memory=[38.0] * N)
    result = mt.query_metrics("Recommendation ")  # name is normalised
    assert list(result["metrics"]) == list(mt.METRICS)
    assert all(m["verdict"] == "normal" for m in result["metrics"].values())
    assert result["baseline"] == "healthy window of 20 min ending 2026-12-15T08:00:00Z"
    assert "series" not in str(result) and "values" not in str(result)  # no raw series
    assert all('service_name="recommendation"' in q or 'container_name="recommendation"' in q
               for q in prom["queries"])


def test_no_baseline_file(prom, monkeypatch):
    def missing():
        raise FileNotFoundError

    monkeypatch.setattr(mt, "load_baseline", missing)
    prom["cpu"] = [9.0] * N
    result = mt.query_metrics("recommendation", "cpu")
    assert result["baseline"].startswith("none: no baseline file")
    assert result["metrics"]["cpu"]["verdict"] == "not judged: no baseline for this metric"


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_blank_metric_means_all_five(prom, blank):
    result = mt.query_metrics("recommendation", blank)
    assert list(result["metrics"]) == list(mt.METRICS)


def _healthy_by(**overrides) -> dict:
    """Grouped data: recommendation and email at baseline, with per-metric overrides."""
    by = {
        "latency_p95": {"recommendation": [168.0] * N, "email": [47.0] * N},
        "error_rate": {"recommendation": [0.0] * N, "email": [0.0] * N},
        "request_rate": {"recommendation": [0.85] * N, "email": [0.05] * N},
        "cpu": {"recommendation": [1.5] * N, "email": [1.2] * N},
        "memory": {"recommendation": [38.0] * N, "email": [81.0] * N},
    }
    for key, series in overrides.items():
        metric, svc = key.split("__")
        by[metric][svc] = series
    return by


@pytest.mark.parametrize("blank", [None, "", "   "])
def test_no_service_gives_an_overview(prom, blank):
    prom["by"] = _healthy_by(latency_p95__recommendation=[168.0] * 20 + [900.0] * 11)
    result = mt.query_metrics(blank)
    assert result["summary"].startswith("1 abnormal metric(s) in 1 of 4 services: recommendation")
    [line] = result["abnormal"]
    assert line.startswith("recommendation latency_p95: now 900.0 ms (server p95), normal 149-188: "
                           "ABOVE NORMAL (5.4x baseline)")
    assert f"first at {iso(20)[11:]}" in line
    assert result["normal"] == ["email"]
    assert result["no_baseline"] == ["cart", "checkout"]
    assert len(prom["queries"]) == 5  # one grouped query per metric, not one per service


def test_overview_all_normal(prom):
    prom["by"] = _healthy_by()
    result = mt.query_metrics(None)
    assert result["abnormal"] == []
    assert result["summary"] == "all 2 services with a baseline look normal"


def test_overview_keeps_recent_problems_but_not_blips(prom):
    spike = [168.0] * 10 + [900.0] * 5 + [168.0] * 16   # 5 min abnormal, normal again
    blip = [1.5] * 29 + [60.0] + [1.5]                   # one point
    prom["by"] = _healthy_by(latency_p95__recommendation=spike, cpu__email=blip)
    result = mt.query_metrics("")
    [line] = result["abnormal"]
    assert line.startswith("recommendation latency_p95: now 168.0")
    assert "normal now; was abnormal for 5 of 30 min" in line


def test_overview_one_metric(prom):
    prom["by"] = _healthy_by(cpu__email=[60.0] * N)
    result = mt.query_metrics(None, "cpu")
    assert [q for q in prom["queries"] if "calls_total" in q] == []  # cpu needs no request rate
    [line] = result["abnormal"]
    assert line.startswith("email cpu: now 60.0 % of one core") and "ABOVE NORMAL" in line


def test_grouped_promql_groups_by_service():
    assert "by (le, service_name)" in mt._promql("latency_p95")
    assert "sum by (service_name)" in mt._promql("error_rate")
    assert "0 * sum by (service_name)" in mt._promql("error_rate")  # no errors -> 0, not missing
    assert mt._promql("cpu").startswith("max by (container_name)")
    assert 'service_name="cart"' in mt._promql("latency_p95", "cart")


def _call_tool(arguments: dict) -> dict:
    """Call the real MCP tool in-process, so schema validation runs too."""
    import asyncio
    import json

    from tools.server import mcp

    result = asyncio.run(mcp.call_tool("query_metrics", arguments))
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)


def test_mcp_schema_keeps_metric_and_minutes_optional():
    import asyncio

    from tools.server import mcp

    tool = next(t for t in asyncio.run(mcp.list_tools()) if t.name == "query_metrics")
    schema = tool.input_schema
    assert "required" not in schema or schema["required"] == []  # service left out = overview
    assert schema["properties"]["service"]["default"] is None
    assert schema["properties"]["metric"]["default"] is None
    assert {"enum": list(mt.METRICS), "type": "string"} in schema["properties"]["metric"]["anyOf"]


@pytest.mark.parametrize("arguments", [
    {"service": "recommendation", "metric": ""},
    {"service": "recommendation", "metric": "  "},
    {"service": "recommendation", "metric": None, "minutes": ""},
])
def test_mcp_tool_accepts_blank_optional_arguments(prom, arguments):
    result = _call_tool(arguments)
    assert list(result["metrics"]) == list(mt.METRICS)
    assert result["window"].endswith("(30 min, a point every 1 min)")


def test_mcp_tool_without_service_gives_the_overview(prom):
    prom["by"] = _healthy_by()
    result = _call_tool({})
    assert result["summary"] == "all 2 services with a baseline look normal"


def test_overview_says_when_the_current_problem_began(prom):
    prom["by"] = {"cpu": {"recommendation": [1.5] * 3 + [40.0] * 2 + [1.5] * 20 + [60.0] * 6}}
    line = next(x for x in mt.query_metrics()["abnormal"] if x.startswith("recommendation cpu"))
    assert line.endswith(f"first at {iso(3)[11:]} (a separate episode); "
                         f"the current one began {iso(25)[11:]}")
