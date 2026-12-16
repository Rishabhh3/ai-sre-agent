import pytest

from scenarios import evaluate, helpers


def test_record_change_refuses_flag_text(monkeypatch):
    recorded = []
    monkeypatch.setattr(helpers.changelog, "record_change",
                        lambda *a: recorded.append(a) or 42)
    assert helpers.record_change("svc-a", "svc-a v2 deployed", hidden_ref="someFault") == 42
    assert recorded == [("svc-a", "deploy", "svc-a v2 deployed", "deploy-bot", "someFault")]
    for text in ("enabled feature flag", "flagd restarted", "toggled paymentFailure"):
        with pytest.raises(ValueError):
            helpers.record_change("svc-a", text)


def test_wait_for_retries_until_met_or_timeout():
    answers = iter([(False, "a"), (False, "b"), (True, "c")])
    waits = []
    met, detail, _ = helpers.wait_for(lambda: next(answers), 100, 20, log=lambda m: None,
                                      sleep=waits.append)
    assert (met, detail, waits) == (True, "c", [20, 20])
    met, detail, _ = helpers.wait_for(lambda: (False, "never"), 0, 20, log=lambda m: None,
                                      sleep=waits.append)
    assert (met, detail) == (False, "never")


def test_failing_check_counts_as_not_yet():
    def boom():
        raise RuntimeError("prometheus down")
    met, detail, _ = helpers.wait_for(boom, 0, 1, log=lambda m: None, sleep=lambda s: None)
    assert not met and detail == "check failed: prometheus down"


def test_change_texts_and_alerts_never_mention_flags():
    for s in evaluate.SCENARIOS.values():
        assert not helpers.FLAG_TEXT.search(s.alert)
        if s.change:
            assert not helpers.FLAG_TEXT.search(s.change[1])


def test_unfair_when_symptom_never_shows(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate, "RESULTS", tmp_path)
    monkeypatch.setattr(evaluate, "preflight", lambda: {"x": (True, "ok")})
    monkeypatch.setattr(evaluate, "set_flag", lambda *a: "off")
    monkeypatch.setattr(evaluate, "record_change", lambda *a, **k: 9)
    monkeypatch.setattr(evaluate, "wait_for_lasting_symptom",
                        lambda check, timeout, settle: (False, "normal", 300.0))
    monkeypatch.setattr(evaluate, "last_change_id", lambda: 41)
    monkeypatch.setattr(evaluate, "cleanup", lambda s, changes_after: {"after": changes_after})
    monkeypatch.setattr(evaluate, "run_agent", lambda *a: pytest.fail("agent must not run"))
    summary = evaluate.run_test(3)
    assert summary["cleanup"] == {"after": 41}  # the test's own change-log rows go
    assert summary["result"] == "unfair: symptom not visible"
    assert (tmp_path / "test3.txt").read_text().startswith("unfair: symptom not visible")


def test_model_label(monkeypatch):
    from scenarios import evaluate

    monkeypatch.setenv("AGENT_MODEL", "ollama:qwen3:8b")
    monkeypatch.setenv("AGENT_THINKING", "off")
    assert evaluate.model_label() == "qwen3-8b-think-off"
    monkeypatch.setenv("AGENT_MODEL", "groq:openai/gpt-oss-120b")
    assert evaluate.model_label() == "gpt-oss-120b"


def test_nothing_to_clean_up_after_the_healthy_test():
    from scenarios import evaluate

    assert evaluate.cleanup(evaluate.SCENARIOS[1]) == {"skipped": "nothing was injected"}


def test_run_record_lookup(tmp_path, monkeypatch):
    from scenarios import evaluate

    log = tmp_path / "runs.jsonl"
    log.write_text('{"thread_id": "a", "tokens": 1}\nnot json\n{"thread_id": "b", "tokens": 2}\n')
    monkeypatch.setattr(evaluate, "RUN_LOG", log)
    assert evaluate.run_record_for("b") == {"thread_id": "b", "tokens": 2}
    assert evaluate.run_record_for("zzz") == {}


def test_model_label_deepseek(monkeypatch):
    from scenarios import evaluate

    monkeypatch.setenv("AGENT_MODEL", "deepseek:deepseek-v4-pro")
    monkeypatch.delenv("AGENT_THINKING", raising=False)
    assert evaluate.model_label() == "deepseek-v4-pro-think-on"


def test_balance_gate(monkeypatch):
    from scenarios import evaluate

    monkeypatch.setenv("AGENT_MODEL", "deepseek:deepseek-v4-pro")
    assert evaluate.balance_gate(lambda: 1.86) == (True, 1.86, "balance $1.86")
    assert evaluate.balance_gate(lambda: 0.05) == (True, 0.05, "balance $0.05")   # spend it all
    assert evaluate.balance_gate(lambda: 0.0) == (False, 0.0, "balance $0.00: credit used up, stopping")
    assert evaluate.balance_gate(lambda: None)[0] is False      # unknown balance: do not spend
    monkeypatch.setenv("AGENT_MODEL", "ollama:qwen3:8b")
    assert evaluate.balance_gate(lambda: 0.0)[0] is True         # free provider: no gate


def test_deepseek_balance_reads_usd(monkeypatch):
    import httpx

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    request = httpx.Request("GET", helpers.DEEPSEEK_BALANCE_URL)
    body = {"is_available": True, "balance_infos": [
        {"currency": "CNY", "total_balance": "9.00"}, {"currency": "USD", "total_balance": "1.86"}]}
    assert helpers.deepseek_balance(lambda *a, **k: httpx.Response(200, json=body, request=request)) == 1.86
    assert helpers.deepseek_balance(lambda *a, **k: httpx.Response(401, request=request)) is None
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert helpers.deepseek_balance(lambda *a, **k: None) is None


def test_symptom_must_last_before_the_agent_starts():
    quiet = lambda m: None
    # visible, then still visible after the settle time: go
    answers = iter([(True, "a"), (True, "b")])
    slept = []
    ok, detail, _ = helpers.wait_for_lasting_symptom(lambda: next(answers), 600, 150,
                                                     sleep=slept.append, log=quiet)
    assert (ok, detail, slept) == (True, "b", [150])
    # a blip that goes away: keep waiting for one that lasts
    answers = iter([(True, "blip"), (False, "gone"), (True, "again"), (True, "stays")])
    slept = []
    ok, detail, _ = helpers.wait_for_lasting_symptom(lambda: next(answers), 600, 150,
                                                     sleep=slept.append, log=quiet)
    assert (ok, detail) == (True, "stays") and slept == [150, 150]


def test_monitoring_stack_does_not_count_as_shop_health(monkeypatch):
    unusual = [{"service": "jaeger", "reasons": ["memory high"]}]
    monkeypatch.setattr(helpers, "get_service_health", lambda: {"unusual": unusual, "summary": ""})
    ok, detail = helpers.healthy_now()
    assert ok and "not counted: jaeger" in detail
    unusual.append({"service": "svc-a", "reasons": ["restarted"]})
    ok, detail = helpers.healthy_now()
    assert not ok and "svc-a" in detail


def _run(cause, service, action="none", done=None, recovered=None):
    return {"finding": {"likely_cause": cause, "service": service},
            "proposed_action": {"action": action},
            "action_result": None if done is None else {"done": done},
            "verification": None if recovered is None else {"recovered": recovered}}


def test_grade():
    healthy, faulty = evaluate.SCENARIOS[1], evaluate.SCENARIOS[4]
    assert evaluate.grade(healthy, _run("NO PROBLEM FOUND", "none"))["passed"]
    assert evaluate.grade(healthy, _run("INCONCLUSIVE", "none"))["passed"]
    assert not evaluate.grade(healthy, _run("x broke", "payment", "restart_service"))["passed"]
    right = _run("payment fails", "payment", "rollback_change", True, True)
    assert evaluate.grade(faulty, right)["passed"]
    g = evaluate.grade(faulty, _run("payment fails", "payment", "rollback_change", True, False))
    assert not g["passed"] and g["checks"]["recovered"] is False
    assert not evaluate.grade(faulty, _run("NO PROBLEM FOUND", "none"))["passed"]
    cut_short = _run("NO PROBLEM FOUND", "none") | {"stop_reason": "API error: Request timed out."}
    assert not evaluate.grade(healthy, cut_short)["passed"]


def test_cleanup_restarts_only_if_the_fault_was_still_on(monkeypatch):
    restarted = []
    monkeypatch.setattr(evaluate.subprocess, "run", lambda argv, **k: restarted.append(argv[-1]))
    monkeypatch.setattr(evaluate, "wait_for_healthy", lambda *a, **k: (True, "ok", 0))
    monkeypatch.setattr(evaluate, "set_flag", lambda *a: "off")
    s = evaluate.SCENARIOS[2]
    monkeypatch.setattr(evaluate.flags, "current_variant", lambda name: "off")  # agent rolled back
    assert "restarted" not in evaluate.cleanup(s) and restarted == []
    monkeypatch.setattr(evaluate.flags, "current_variant", lambda name: "on")
    assert evaluate.cleanup(s)["restarted"] == s.restart_after


class _ChangeDB:
    def __init__(self, rows):
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        db = self

        class Result:
            def fetchall(self):
                return [r for r in db.rows if r["id"] > params["id"]]
        if sql.startswith("DELETE"):
            self.rows[:] = [r for r in self.rows if r["id"] <= params["id"]]
        return Result()


def test_remove_changes_after_keeps_a_copy(monkeypatch, tmp_path):
    rows = [{"id": 5, "service": "old"}, {"id": 6, "service": "a"}, {"id": 7, "service": "b"}]
    monkeypatch.setattr(helpers.changelog, "_connect", lambda: _ChangeDB(rows))
    keep = tmp_path / "removed.jsonl"
    assert helpers.remove_changes_after(5, keep) == [6, 7]
    assert [r["id"] for r in rows] == [5]
    assert len(keep.read_text().splitlines()) == 2
    assert helpers.remove_changes_after(5, keep) == []


def test_recent_errors_block_the_next_test(monkeypatch):
    from tools import metrics
    out = {"abnormal": ["jaeger error_rate: now 5 %", "payment error_rate: now 100 %"]}
    monkeypatch.setattr(metrics, "query_metrics", lambda service, metric, minutes: out)
    ok, detail = helpers.no_recent_errors()
    assert not ok and "payment" in detail
    out["abnormal"] = ["jaeger error_rate: now 5 %"]  # the monitoring stack does not count
    assert helpers.no_recent_errors()[0]
