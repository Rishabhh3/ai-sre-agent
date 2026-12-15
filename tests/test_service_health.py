from tools import service_health as sh


def fake_docker(*args):
    if args[0] == "ps":
        return [{"Names": "cart"}, {"Names": "recommendation"}, {"Names": "flagd"}]
    if args[0] == "inspect":
        ok = {"Status": "running", "OOMKilled": False, "StartedAt": "2026-12-15T08:41:16.5Z"}
        return [
            {"Name": "/cart", "State": ok, "RestartCount": 0},
            {"Name": "/recommendation", "State": ok, "RestartCount": 2},
        ]


def fake_prom(query):
    if "resets" in query:
        return {"recommendation": 2.0}
    if "cpu" in query:
        return {"cart": 0.6, "recommendation": 6.5}
    return {"cart": 75.0, "recommendation": 40.0}


def fake_logs(name, minutes):
    return [
        "2026-12-15T08:39:00.000000000Z Picked up JAVA_TOOL_OPTIONS: -Xmx300m -XX:+ExitOnOutOfMemoryError",
        "2026-12-15T08:39:10.000000000Z ERROR feature_flag.key=recommendationCacheFailure",
        "2026-12-15T08:39:15.000000000Z Terminating due to java.lang.OutOfMemoryError: Java heap space",
        "2026-12-15T08:41:15.000000000Z Terminating due to java.lang.OutOfMemoryError: Java heap space",
    ]


def test_crash_loop_found_and_flags_hidden(monkeypatch):
    monkeypatch.setattr(sh, "_docker", fake_docker)
    monkeypatch.setattr(sh, "instant_query", fake_prom)
    monkeypatch.setattr(sh, "_container_logs", fake_logs)
    monkeypatch.setattr(sh, "_load_normal", lambda: {
        "cart": {"cpu_pct_avg": 0.7, "cpu_pct_max": 0.9, "mem_pct_max": 80.0},
        "recommendation": {"cpu_pct_avg": 1.5, "cpu_pct_max": 1.96, "mem_pct_max": 39.0},
    })

    result = sh.get_service_health()
    by_name = {s["service"]: s for s in result["services"]}

    assert "flagd" not in by_name
    assert result["unhealthy"] == ["recommendation"]
    clues = by_name["recommendation"]["crash_clues"]
    assert len(clues) == 1                      # repeats grouped into one clue
    assert "OutOfMemoryError" in clues[0]["message"]
    assert clues[0]["count"] == 2
    assert clues[0]["last_seen"] == "2026-12-15T08:41:15Z"
    assert not any("JAVA_TOOL_OPTIONS" in c["message"] for c in clues)
    assert not any("feature_flag" in c["message"] for c in clues)
    assert "crash_clues" not in by_name["cart"]  # 75% memory is normal for cart
    assert result["unusual"] == ["recommendation"]  # cpu 6.5 vs normal 1.5

def test_compare_rules():
    normal = {"cpu_pct_avg": 1.5, "cpu_pct_max": 1.96, "mem_pct_max": 99.3}
    # real leak numbers: CPU jump is flagged
    assert sh._compare({"cpu_pct_of_core": 6.5, "mem_pct_of_limit": 38.0}, normal) == [
        "cpu 4.3x normal (6.5% vs 1.5%)"
    ]
    # high memory that is normal for this service: not flagged
    assert sh._compare({"cpu_pct_of_core": 1.8, "mem_pct_of_limit": 99.0}, normal) == []
    # tiny numbers: 0.2% -> 0.6% is "3x" but not meaningful
    tiny = {"cpu_pct_avg": 0.2, "cpu_pct_max": 0.3, "mem_pct_max": 50.0}
    assert sh._compare({"cpu_pct_of_core": 0.6, "mem_pct_of_limit": 40.0}, tiny) == []
    # no baseline: no judgement
    assert sh._compare({"cpu_pct_of_core": 50.0, "mem_pct_of_limit": 90.0}, None) == []