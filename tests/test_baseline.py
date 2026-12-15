import pytest

from tools import baseline as bl


def make_fake_prom(restarts=None):
    def fake(query, label="container_name"):
        if "resets" in query:
            return restarts or {"cart": 0.0}
        if "count_over_time" in query:
            return {"?": 20.0} if "[20m]" in query else {"?": 5.0}
        if "STATUS_CODE_ERROR" in query:
            return {}
        if "bucket" in query:
            return {"cart": 5.1, "email": float("nan")}
        if "calls_total" in query:
            return {"cart": 1.4}
        if "cpu" in query:
            return {"cart": 0.7, "flagd": 1.0}
        return {"cart": 40.0}
    return fake


def test_baseline_values(monkeypatch):
    monkeypatch.setattr(bl, "instant_query", make_fake_prom())
    result = bl.capture_baseline()
    cart = result["services"]["cart"]
    assert cart["req_per_s"] == 1.4
    assert cart["error_pct"] == 0.0
    assert cart["p95_ms"] == 5.1
    assert "flagd" not in result["services"]
    assert "email" not in result["services"]  # NaN latency dropped
    assert result["warnings"] == []


def test_refuses_when_something_restarted(monkeypatch):
    monkeypatch.setattr(bl, "instant_query", make_fake_prom({"recommendation": 2.0}))
    with pytest.raises(SystemExit):
        bl.capture_baseline()