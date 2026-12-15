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

    monkeypatch.setattr(mt, "range_query", fake_range)
    monkeypatch.setattr(mt, "_now", lambda: END + 25)
    monkeypatch.setattr(sh, "shop_services", lambda: ["cart", "checkout", "email", "recommendation"])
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


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_service_is_a_clear_error(prom, blank):
    result = mt.query_metrics(blank)
    assert result == {"error": "service is required. Valid services: cart, checkout, email, recommendation"}
    assert prom["queries"] == []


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
    assert schema["required"] == ["service"]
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
