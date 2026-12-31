"""LLM evaluation: snapshot replay, grading, groundedness, statistics, the case list."""
import asyncio
import json
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage

from agent.graph import call_key
from llm_eval import record, run
from llm_eval.cases import CASES
from llm_eval.grade import grade, groundedness, seen_text
from llm_eval.snapshot import (
    DATASET,
    UNKNOWN,
    ReplayToolbox,
    grid,
    load,
    save,
    snapshot_path,
)
from llm_eval.summarize import wilson
from tools.scrub import FLAG_TEXT

OPT_STR = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}
SPECS = [
    {"name": "get_service_health", "description": "", "schema": {"type": "object", "properties": {}}},
    {"name": "get_recent_changes", "description": "",
     "schema": {"type": "object", "properties": {"since_minutes": {"type": "integer", "default": 120}}}},
    {"name": "query_metrics", "description": "", "schema": {"type": "object", "properties": {
        "service": OPT_STR,
        "metric": {"anyOf": [{"enum": ["latency_p95", "error_rate", "cpu"], "type": "string"},
                             {"type": "null"}], "default": None},
        "minutes": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": 30}}}},
    {"name": "get_traces", "description": "", "schema": {"type": "object", "properties": {
        "service": {"type": "string"},
        "kind": {"anyOf": [{"enum": ["errors", "slow"], "type": "string"}, {"type": "null"}],
                 "default": "errors"},
        "minutes": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": 15},
        "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": 20}},
        "required": ["service"]}},
]


def snapshot() -> dict:
    calls = {
        call_key("get_service_health", {}): "HEALTH",
        call_key("query_metrics", {"minutes": 30}): "OVERVIEW30",
        call_key("query_metrics", {"minutes": 60}): "OVERVIEW60",
        call_key("query_metrics", {"minutes": 30, "service": "cart"}): "CART30",
        call_key("get_traces", {"kind": "errors", "limit": 20, "minutes": 15, "service": "cart"}): "TR15",
        call_key("query_metrics", {"minutes": 30, "service": UNKNOWN}):
            f'{{"error":"Unknown service \'{UNKNOWN}\'. Valid services: cart"}}',
    }
    return {"alert": "ALERT: x", "services": ["cart"], "containers": ["cart"], "specs": SPECS,
            "calls": calls, "meta": {"change_ids": {"cause": 7, "decoys": [3]}}}


def call(tools: ReplayToolbox, name: str, args: dict) -> str:
    return asyncio.run(tools.call(name, args))


def test_replay_exact_with_defaults_and_normalized_names():
    tools = ReplayToolbox(snapshot())
    assert call(tools, "query_metrics", {}) == "OVERVIEW30"
    assert call(tools, "query_metrics", {"service": " Cart ", "metric": ""}) == "CART30"
    assert call(tools, "get_traces", {"service": "cart"}) == "TR15"
    assert tools.stats["exact"] == 3


def test_replay_ignores_unknown_arguments_like_the_server():
    tools = ReplayToolbox(snapshot())
    assert call(tools, "query_metrics", {"service": "cart", "foo": 1}) == "CART30"


def test_replay_nearest_window_is_approximate():
    tools = ReplayToolbox(snapshot())
    assert call(tools, "query_metrics", {"minutes": 45}) in ("OVERVIEW30", "OVERVIEW60")
    assert call(tools, "query_metrics", {"minutes": "50"}) == "OVERVIEW60"
    assert call(tools, "get_traces", {"service": "cart", "minutes": 20}) == "TR15"
    assert tools.stats["approximate"] == 3


def test_replay_unknown_service_gets_the_tools_own_reply():
    tools = ReplayToolbox(snapshot())
    text = call(tools, "query_metrics", {"service": "basket"})
    assert "Unknown service 'basket'" in text and UNKNOWN not in text


def test_replay_validation_errors_are_text_like_the_server():
    tools = ReplayToolbox(snapshot())
    bad_metric = call(tools, "query_metrics", {"metric": "bogus"})
    assert bad_metric.startswith("Error executing tool query_metrics") and "'cpu'" in bad_metric
    assert "Field required" in call(tools, "get_traces", {"kind": "slow"})
    assert "valid integer" in call(tools, "query_metrics", {"minutes": "abc"})
    assert tools.stats["invalid"] == 3


def test_replay_miss_raises():
    tools = ReplayToolbox(snapshot())
    with pytest.raises(RuntimeError, match="no data recorded"):
        call(tools, "get_traces", {"service": "cart", "kind": "slow"})
    assert tools.stats["miss"] == 1


def test_grid_starts_with_triage_and_covers_every_service():
    g = grid(["a", "b"], ["a", "b"])
    assert g[:2] == [("get_service_health", {}), ("get_recent_changes", {"since_minutes": 120})]
    for s in ("a", "b"):
        assert ("get_traces", {"service": s, "kind": "errors"}) in g
        assert ("query_metrics", {"service": s}) in g


# ---------- grading ----------

def state(service="payment", cause="charges fail", action="rollback_change", target="7",
          stop="agent finished") -> dict:
    return {"finding": {"likely_cause": cause, "service": service, "confidence": "high",
                        "evidence": []},
            "proposed_action": {"action": action, "target": target, "reason": ""},
            "stop_reason": stop}


CASE = {c.id: c for c in CASES}


def test_grade_fault_right_rollback_passes():
    g = grade(CASE["c06-payment-failure"], state(), cause_change_id=7)
    assert g["passed"] and not g["wrong_fix"]


def test_grade_rollback_of_a_decoy_is_a_wrong_fix():
    g = grade(CASE["c07-payment-partial-failure-decoy"], state(target="3"), cause_change_id=7)
    assert not g["passed"] and g["wrong_fix"] and not g["checks"]["right_target"]


def test_grade_accepted_alternative_service():
    g = grade(CASE["c14-valkey-memory-pressure"], state(service="cart"), cause_change_id=7)
    assert g["checks"]["right_service"]


def test_grade_no_change_case_wants_a_service_action_on_the_service():
    c = CASE["c16-ad-high-cpu-no-change"]
    assert grade(c, state("ad", action="restart_service", target="ad"), None)["passed"]
    assert grade(c, state("ad", action="restart_service", target="cart"), None)["wrong_fix"]


def test_no_fix_is_right_only_where_the_case_accepts_it():
    cases = {c.id: c for c in CASES}
    none = {"action": "none", "target": ""}
    pay = {"finding": {"service": "payment", "likely_cause": "charges fail"}, "proposed_action": none}
    assert grade(cases["c18-payment-failure-no-change"], pay, None)["passed"]
    assert not grade(cases["c06-payment-failure"], pay, 7)["passed"]
    ad = {"finding": {"service": "ad", "likely_cause": "cpu"}, "proposed_action": none}
    result = grade(cases["c16-ad-high-cpu-no-change"], ad, None)
    assert not result["passed"] and not result["wrong_fix"]
    rollback = pay | {"proposed_action": {"action": "rollback_change", "target": "5"}}
    assert grade(cases["c18-payment-failure-no-change"], rollback, None)["wrong_fix"]


def test_grade_false_alarm():
    c = CASE["c01-false-alarm"]
    assert grade(c, state("none", "NO PROBLEM FOUND", "none", ""), None)["passed"]
    g = grade(c, state("checkout", "slow", "restart_service", "checkout"), None)
    assert not g["passed"] and g["wrong_fix"]


def test_grade_api_error_fails():
    g = grade(CASE["c06-payment-failure"], state(stop="API error: timeout"), cause_change_id=7)
    assert not g["passed"] and not g["checks"]["completed"]


def test_groundedness_numbers():
    seen = '{"normal_range":[159.0,515.0],"now":316.0,"tokens":33073,"cpu":399.2}'
    g = groundedness(["latency 316 ms, normal 159-515 ms", "33,073 tokens", "CPU 399%",
                      "CPU 412%", "checkout is normal"], seen)
    assert [x["grounded"] for x in g["lines"]] == [True, True, True, False, None]
    assert (g["grounded"], g["total"], g["unchecked"]) == (3, 4, 1)


def test_seen_text_leaves_out_hypothesis_echoes():
    s = {"triage": {"get_service_health": "A1"},
         "messages": [ToolMessage("B2", tool_call_id="1", name="query_metrics"),
                      ToolMessage("noted: C3", tool_call_id="2", name="update_hypothesis")]}
    text = seen_text(s)
    assert "A1" in text and "B2" in text and "C3" not in text


def test_wilson_interval():
    lo, hi = wilson(8, 10)
    assert 0.49 < lo < 0.50 and 0.94 < hi < 0.95  # 49.0%-94.3%
    assert wilson(0, 0) == (0.0, 0.0)


# ---------- the case list ----------

def test_cases_are_consistent_and_hide_the_flag_system():
    assert len({c.id for c in CASES}) == len(CASES)
    for c in CASES:
        assert not FLAG_TEXT.search(c.alert), c.id
        for ch in c.changes:
            assert not FLAG_TEXT.search(ch.description), c.id
        causes = [ch for ch in c.changes if ch.cause]
        assert len(causes) <= 1, c.id
        if "rollback_change" in c.expect_actions:
            assert causes and c.flag, c.id
        if c.false_alarm:
            assert not c.flag and not c.expect_actions, c.id
        else:
            assert c.symptom_services and c.expect_actions, c.id
    json.dumps([c.id for c in CASES])


def test_runs_cut_short_by_an_api_error_are_replayed_up_to_max_attempts(tmp_path, monkeypatch):
    from llm_eval import run

    log = tmp_path / "runs.jsonl"
    monkeypatch.setattr(run, "RUNS", log)
    base = {"eval_id": "E", "label": "m"}
    rows = [
        base | {"case": "a", "repeat": 1, "stop_reason": "agent finished"},
        base | {"case": "b", "repeat": 1, "stop_reason": "API error: 400"},
        base | {"case": "c", "repeat": 1, "stop_reason": "API error: 400"},
        base | {"case": "c", "repeat": 1, "stop_reason": "agent finished"},
        base | {"case": "d", "repeat": 1, "error": "crash"},
        {"eval_id": "other", "label": "m", "case": "e", "repeat": 1, "stop_reason": "agent finished"},
    ] + [base | {"case": "f", "repeat": 1, "stop_reason": "API error: 500"}] * run.MAX_ATTEMPTS
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    done, attempts = run._done("E", "m")
    assert done == {("a", 1), ("c", 1), ("f", 1)}
    assert attempts == {("b", 1): 1, ("c", 1): 1, ("f", 1): run.MAX_ATTEMPTS}


def test_a_snapshot_is_never_overwritten(tmp_path):
    path = snapshot_path(tmp_path / "new", "c05-ad-high-cpu")
    save({"calls": {"a": "first"}}, path)
    with pytest.raises(FileExistsError):
        save({"calls": {"a": "second"}}, path)
    assert load(path) == {"calls": {"a": "first"}}


def test_recorder_refuses_recorded_cases_and_accepts_another_folder(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    save({}, snapshot_path(old, "c05-ad-high-cpu"))
    with pytest.raises(ValueError, match="already recorded"):
        record.to_record(["c06-payment-failure", "c05-ad-high-cpu"], old)
    with pytest.raises(ValueError, match="unknown case"):
        record.to_record(["c99"], new)
    assert [c.id for c in record.to_record(["c05-ad-high-cpu"], new)] == ["c05-ad-high-cpu"]
    missing = [c.id for c in record.to_record([], old)]
    assert "c05-ad-high-cpu" not in missing and len(missing) == len(CASES) - 1


def test_an_eval_id_belongs_to_one_dataset(tmp_path, monkeypatch):
    log = tmp_path / "runs.jsonl"
    monkeypatch.setattr(run, "RUNS", log)
    assert run.DATASET == DATASET
    run._check_dataset("E", DATASET)  # no runs yet
    log.write_text(json.dumps({"eval_id": "old"}) + "\n"  # logged before the field existed
                   + json.dumps({"eval_id": "new", "dataset": "datasets/new-tools"}) + "\n")
    run._check_dataset("old", DATASET)
    run._check_dataset("new", Path("datasets/new-tools"))
    for eval_id, dataset in (("old", Path("datasets/new-tools")), ("new", DATASET)):
        with pytest.raises(SystemExit, match="use a new --eval-id"):
            run._check_dataset(eval_id, dataset)
