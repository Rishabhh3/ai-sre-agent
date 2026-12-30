import subprocess

from tools import service_health as sh
from tools import shop_containers

OK = {"Status": "running", "OOMKilled": False, "StartedAt": "2026-12-15T08:41:16.5Z"}


def fake_docker(*args):
    if args[0] == "inspect":
        return [
            {"Name": "/cart", "State": OK, "RestartCount": 0},
            {"Name": "/checkout", "State": OK, "RestartCount": 0},
            {"Name": "/recommendation", "State": OK, "RestartCount": 2},
        ]


def fake_ps(argv, **kwargs):
    assert argv[:3] == ["docker", "ps", "-a"]
    names = ("cart", "checkout", "recommendation", "flagd")
    return subprocess.CompletedProcess(argv, 0, "".join(f"{n}\tUp 5 hours\n" for n in names), "")


def fake_prom(query):
    if "resets" in query:
        return {"recommendation": 2.0}
    if "cpu" in query:
        return {"cart": 0.6, "checkout": 7.5, "recommendation": 6.5}
    return {"cart": 75.0, "checkout": 91.0, "recommendation": 40.0}


def fake_logs(name, minutes):
    return [
        "2026-12-15T08:39:00.000000000Z Picked up JAVA_TOOL_OPTIONS: -Xmx300m -XX:+ExitOnOutOfMemoryError",
        "2026-12-15T08:39:10.000000000Z ERROR feature_flag.key=recommendationCacheFailure",
        "2026-12-15T08:39:15.000000000Z Terminating due to java.lang.OutOfMemoryError: Java heap space",
        "2026-12-15T08:41:15.000000000Z Terminating due to java.lang.OutOfMemoryError: Java heap space",
    ]


BASELINE = {
    "cart": {"cpu_pct_avg": 0.7, "cpu_pct_max": 0.9, "mem_pct_avg": 70.0, "mem_pct_max": 80.0},
    "checkout": {"cpu_pct_avg": 3.65, "cpu_pct_max": 4.51, "mem_pct_avg": 76.0, "mem_pct_max": 95.0},
    "recommendation": {"cpu_pct_avg": 1.5, "cpu_pct_max": 1.96, "mem_pct_avg": 35.0, "mem_pct_max": 39.0},
}


def run(monkeypatch, baseline=BASELINE, prom=fake_prom):
    monkeypatch.setattr(sh, "_docker", fake_docker)
    monkeypatch.setattr(shop_containers.subprocess, "run", fake_ps)
    monkeypatch.setattr(sh, "instant_query", prom)
    monkeypatch.setattr(sh, "_container_logs", fake_logs)
    monkeypatch.setattr(sh, "_load_normal", lambda: baseline)
    return sh.get_service_health()


def test_output_shape(monkeypatch):
    result = run(monkeypatch)
    assert set(result) == {"summary", "unusual", "normal", "suppressed_noise"}  # noise found here
    assert result["summary"] == "1 of 3 services looks unusual"
    assert result["normal"] == ["cart", "checkout"]  # names only, no numbers
    assert [u["service"] for u in result["unusual"]] == ["recommendation"]


def test_flag_system_hidden(monkeypatch):
    result = run(monkeypatch)
    assert "flagd" not in str(result)
    assert "feature_flag" not in str(result)


def test_crash_loop_details_with_baselines(monkeypatch):
    rec = run(monkeypatch)["unusual"][0]
    assert rec["reasons"] == [
        "restarted 2x in the last 15 min (baseline: 0)",
        "crash messages in recent logs (see crash_clues)",
    ]  # cpu 6.5% is 4.3x baseline but low in absolute terms: no reason
    assert "restarts_in_window" not in rec      # the first reason already says it
    assert rec["cpu_pct_of_core"] == {"now": 6.5, "now_in_words": "6.5% of one core (low)",
                                      "baseline_avg": 1.5, "baseline_max": 1.96}
    # memory 40% vs max 39%: shown for context, but not clearly above, so no reason
    assert rec["mem_pct_of_limit"] == {"now": 40.0, "baseline_avg": 35.0, "baseline_max": 39.0}

    clues = rec["crash_clues"]
    assert len(clues) == 1                      # repeats grouped into one clue
    assert "OutOfMemoryError" in clues[0]["message"]
    assert clues[0]["count"] == 2
    assert clues[0]["last_seen"] == "2026-12-15T08:41:15Z"


def test_noise_reported_separately(monkeypatch):
    result = run(monkeypatch)
    clues = result["unusual"][0]["crash_clues"]
    assert not any("JAVA_TOOL_OPTIONS" in c["message"] for c in clues)
    assert len(result["suppressed_noise"]) == 1
    noise = result["suppressed_noise"][0]
    assert noise["service"] == "recommendation"
    assert "JAVA_TOOL_OPTIONS" in noise["message"]


def test_checkout_high_memory_within_its_baseline_is_normal(monkeypatch):
    # 91% of limit looks scary, but checkout's own healthy max is 95%
    result = run(monkeypatch)
    assert "checkout" in result["normal"]
    assert "checkout" not in [u["service"] for u in result["unusual"]]


def test_all_normal_summary(monkeypatch):
    def calm(query):
        if "resets" in query:
            return {}
        return {"cart": 0.6, "checkout": 3.7, "recommendation": 1.4} if "cpu" in query else \
            {"cart": 75.0, "checkout": 91.0, "recommendation": 36.0}

    result = run(monkeypatch, prom=calm)
    assert result["summary"] == "All 3 services look normal compared with baseline"
    assert result["unusual"] == []
    assert result["normal"] == ["cart", "checkout", "recommendation"]
    assert "suppressed_noise" not in result     # left out when empty


def test_missing_baseline_is_said(monkeypatch):
    result = run(monkeypatch, baseline={})
    assert "no baseline file" in result["summary"]
    rec = result["unusual"][0]
    assert "cpu_pct_of_core" not in rec        # no number without its baseline
    assert "mem_pct_of_limit" not in rec


def test_low_cpu_at_twice_baseline_is_normal(monkeypatch):
    # checkout at 7.5% of one core vs a 3.65% baseline: 2x, but low in absolute terms
    result = run(monkeypatch)
    assert "checkout" in result["normal"]
    assert sh._compare({"cpu_pct_of_core": 7.5, "mem_pct_of_limit": 70.0}, BASELINE["checkout"]) == []
    assert sh.cpu_in_words(7.5, None) == "7.5% of one core (low)"


def test_cpu_limit_from_docker_inspect():
    assert sh.cpu_limit_cores({"NanoCpus": 500_000_000}) == 0.5
    assert sh.cpu_limit_cores({"NanoCpus": 0, "CpuQuota": 50_000, "CpuPeriod": 100_000}) == 0.5
    assert sh.cpu_limit_cores({"NanoCpus": 0, "CpuQuota": 0, "CpuPeriod": 0}) is None
    assert sh.cpu_limit_cores(None) is None
    assert sh.cpu_floor(None) == 25.0 and sh.cpu_floor(0.5) == 25.0 and sh.cpu_floor(2) == 100.0


def test_compare_rules():
    normal = {"cpu_pct_avg": 1.5, "cpu_pct_max": 1.96, "mem_pct_max": 99.3}
    # 4.3x baseline but only 6.5% of one core: not flagged
    assert sh._compare({"cpu_pct_of_core": 6.5, "mem_pct_of_limit": 38.0}, normal) == []
    # over 1.5x AND over 25% of one core: flagged
    assert sh._compare({"cpu_pct_of_core": 30.0, "mem_pct_of_limit": 38.0}, normal) == [
        "cpu 30% of one core (high) vs baseline avg 1.5% (20.0x)"
    ]
    # high but normal for this service (under 1.5x its own average): not flagged
    busy = {"cpu_pct_avg": 60.0, "mem_pct_max": 99.0}
    assert sh._compare({"cpu_pct_of_core": 80.0, "mem_pct_of_limit": 38.0}, busy) == []
    # with a CPU limit the floor is half the limit: 0.2 cores -> 10% of one core
    assert sh._compare({"cpu_pct_of_core": 12.0, "mem_pct_of_limit": 38.0}, normal, limit=0.2) == [
        "cpu 12% of one core, 60% of its 0.2-core limit (high) vs baseline avg 1.5% (8.0x)"
    ]
    # high memory that is normal for this service: not flagged
    assert sh._compare({"cpu_pct_of_core": 1.8, "mem_pct_of_limit": 99.0}, normal) == []
    # tiny numbers: 0.2% -> 0.6% is "3x" but not meaningful
    tiny = {"cpu_pct_avg": 0.2, "cpu_pct_max": 0.3, "mem_pct_max": 50.0}
    assert sh._compare({"cpu_pct_of_core": 0.6, "mem_pct_of_limit": 40.0}, tiny) == []
    # memory clearly above its own max is flagged, even if far from the limit
    assert sh._compare({"cpu_pct_of_core": 0.2, "mem_pct_of_limit": 65.0}, tiny) == [
        "memory 65.0% of limit vs baseline max 50.0%"
    ]
    # drift: 10 points over a 50% max is within the 25% relative margin
    assert sh._compare({"cpu_pct_of_core": 0.2, "mem_pct_of_limit": 60.0}, tiny) == []
    # small baselines still use the 5-point floor
    assert sh._compare({"cpu_pct_of_core": 0.2, "mem_pct_of_limit": 15.5}, {"mem_pct_max": 10.0}) == [
        "memory 15.5% of limit vs baseline max 10.0%"
    ]
    # no baseline: no judgement
    assert sh._compare({"cpu_pct_of_core": 50.0, "mem_pct_of_limit": 90.0}, None) == []


def test_numbers_left_out_when_below_the_baseline_max(monkeypatch):
    def quiet(promql, *a, **k):
        if "resets" in promql:
            return {"recommendation": 1.0}
        if "cpu" in promql:
            return {"cart": 0.5, "checkout": 2.0, "recommendation": 1.2}
        return {"cart": 30.0, "checkout": 70.0, "recommendation": 36.0}

    rec = run(monkeypatch, prom=quiet)["unusual"][0]
    assert rec["service"] == "recommendation"
    assert "cpu_pct_of_core" not in rec and "mem_pct_of_limit" not in rec
