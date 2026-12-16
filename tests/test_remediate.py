"""propose_fix, approval, apply_fix, verify and report, with a fake LLM and fake tools."""
import asyncio
import json
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent import graph as g
from agent import remediate as r
from agent.report import build_report
from agent.state import Finding, ProposedAction
from tests.fakes import FakeLLM, FakeTools, ai_call, ai_text, no_sleep, settings

BLAMED = Finding(likely_cause="svc-b runs out of memory since its last deploy", service="svc-b",
                 confidence="high", evidence=["svc-b restarted 3x in the last 15 min"])
HEALTH = json.dumps({"summary": "1 of 3 services looks unusual", "normal": ["svc-a", "svc-c"],
                     "unusual": [{"service": "svc-b", "reasons": ["restarted 3x in the last 15 min (baseline: 0)"]}]})
ROLLBACK = ProposedAction(action="rollback_change", target="7", reason="deploy at 09:00 fits the onset")


def run(coro):
    return asyncio.run(coro)


def triaged_state(tools, finding=BLAMED, **extra):
    state = {"alert": "ALERT: svc-a errors are rising", "run_id": "r1"}
    state |= run(g.triage(state, tools.toolbox, settings()))
    return state | {"finding": finding.model_dump()} | extra


# ---------- propose_fix ----------

def test_no_fix_for_inconclusive_or_no_problem():
    tools = FakeTools()
    llm = FakeLLM()
    for cause in ("INCONCLUSIVE", "NO PROBLEM FOUND"):
        finding = Finding(likely_cause=cause, service="none", confidence="low", evidence=[])
        update = run(r.propose_fix(triaged_state(tools, finding), llm, settings()))
        assert update["proposed_action"]["action"] == "none"
        assert update["proposed_action"]["reason"] == f"no fix proposed: the finding is {cause}"
    assert llm.structured_seen == []  # the LLM is not asked


def test_no_fix_after_an_investigation_stopped_early():
    tools = FakeTools()
    llm = FakeLLM()
    state = triaged_state(tools, stop_reason="cost budget reached ($0.0011 of $0.001)")
    update = run(r.propose_fix(state, llm, settings()))
    assert update["proposed_action"]["action"] == "none"
    assert "stopped early (cost budget reached" in update["proposed_action"]["reason"]
    assert llm.structured_seen == []  # no more model calls either


def test_proposal_sees_finding_changes_and_services():
    tools = FakeTools({"get_service_health": HEALTH})
    llm = FakeLLM(structured=[ROLLBACK])
    update = run(r.propose_fix(triaged_state(tools), llm, settings()))
    assert update["proposed_action"] == {"action": "rollback_change", "target": "7",
                                         "reason": "deploy at 09:00 fits the onset"}
    schema, method, messages = llm.structured_seen[0]
    assert schema is ProposedAction and method == "json_schema"
    text = messages[-1].content
    assert "svc-b runs out of memory" in text and '"id": 7' in text
    assert "Known services: svc-a, svc-b, svc-c" in text


def test_proposal_naming_an_unknown_change_or_service_becomes_none():
    tools = FakeTools({"get_service_health": HEALTH})
    changes = [{"id": 7}]
    services = ["svc-a", "svc-b"]
    bad_change = ProposedAction(action="rollback_change", target="99", reason="x")
    assert r.validate_action(bad_change, changes, services)["action"] == "none"
    bad_service = ProposedAction(action="restart_service", target="db-9", reason="x")
    assert r.validate_action(bad_service, changes, services)["action"] == "none"
    ok = ProposedAction(action="restart_service", target=" SVC-B ", reason="x")
    assert r.validate_action(ok, changes, services)["target"] == "svc-b"
    assert r.validate_action(ProposedAction(action="rollback_change", target="#7", reason="x"),
                             changes, services)["target"] == "7"
    llm = FakeLLM(structured=[None, None, None])
    update = run(r.propose_fix(triaged_state(tools), llm, settings()))
    assert update["proposed_action"]["action"] == "none"
    assert update["counters"]["phase2_failures"] == 3


# ---------- approval / apply_fix through the real graph ----------

def build(tools, llm, **overrides):
    return g.build_graph(llm, tools.toolbox, settings(**overrides), checkpointer=InMemorySaver())


def blamed_run_llm(extra_replies=()):
    return FakeLLM(
        replies=[*extra_replies, ai_text("LIKELY CAUSE: svc-b out of memory")],
        structured=[BLAMED, ROLLBACK],
    )


def test_graph_pauses_for_approval_then_applies_the_fix():
    tools = FakeTools({
        "get_service_health": HEALTH,
        "rollback_change": json.dumps({"change_id": 7, "result": "rolled back",
                                       "at": "2026-12-15T09:30:00Z"}),
        "query_metrics": json.dumps({"metrics": {"error_rate": {"verdict": "normal"}}}),
    })
    graph = build(tools, blamed_run_llm())
    config = {"configurable": {"thread_id": "t1"}}
    run(graph.ainvoke({"alert": "ALERT: svc-a errors are rising", "run_id": "r1"}, config))

    snapshot = run(graph.aget_state(config))
    assert snapshot.next == ("approval",)
    request = snapshot.tasks[0].interrupts[0].value
    assert request["proposed_action"]["action"] == "rollback_change"
    assert request["finding"]["service"] == "svc-b"
    assert not any(name in ("rollback_change", "restart_service") for name, _ in tools.calls)

    final = run(graph.ainvoke(Command(resume={"decision": "approve", "approver": "auto-approved (test)",
                                              "at": "2026-12-15T09:29:59Z"}), config))
    assert final["approval"] == {"decision": "approved", "approver": "auto-approved (test)",
                                 "at": "2026-12-15T09:29:59Z"}
    assert ("rollback_change", {"change_id": 7}) in tools.calls
    assert final["action_result"]["done"] is True
    assert final["verification"]["recovered"] is True   # svc-b restarts were before the fix
    assert final["report"]["path"].endswith(".md")
    phases = [rec["phase"] for rec in final["tool_history"]]
    assert phases.index("apply_fix") > phases.index("triage")
    assert "auto-approved (test)" in Path(final["report"]["path"]).read_text()


def test_rejected_action_is_not_applied():
    tools = FakeTools({"get_service_health": HEALTH})
    graph = build(tools, blamed_run_llm())
    config = {"configurable": {"thread_id": "t2"}}
    run(graph.ainvoke({"alert": "ALERT", "run_id": "r2"}, config))
    final = run(graph.ainvoke(Command(resume={"decision": "reject", "approver": "alice"}), config))
    assert final["approval"]["decision"] == "rejected" and final["approval"]["approver"] == "alice"
    assert "action_result" not in final and "verification" not in final
    assert not any(name in ("rollback_change", "restart_service") for name, _ in tools.calls)
    assert "rejected" in Path(final["report"]["path"]).read_text()


def test_investigation_cannot_reach_action_tools_even_if_it_asks():
    tools = FakeTools({"get_service_health": HEALTH})
    llm = blamed_run_llm([ai_call("restart_service", "restart fixes it", service="svc-b"),
                          ai_call("rollback_change", "undo it", "c2", change_id=7)])
    graph = build(tools, llm)
    config = {"configurable": {"thread_id": "t3"}}
    state = run(graph.ainvoke({"alert": "ALERT", "run_id": "r3"}, config))
    assert state["counters"]["action_calls_refused"] == 2
    assert not any(name in ("rollback_change", "restart_service") for name, _ in tools.calls)
    for spec_list in llm.bound:   # never even offered
        assert {s["function"]["name"] for s in spec_list}.isdisjoint({"restart_service", "rollback_change"})


def test_no_fix_goes_straight_to_report():
    tools = FakeTools()
    no_problem = Finding(likely_cause="NO PROBLEM FOUND", service="none", confidence="high",
                         evidence=["all normal"])
    graph = build(tools, FakeLLM([ai_text("NO PROBLEM FOUND")], [no_problem]))
    config = {"configurable": {"thread_id": "t4"}}
    final = run(graph.ainvoke({"alert": "ALERT", "run_id": "r4"}, config))
    assert run(graph.aget_state(config)).next == ()
    assert final["proposed_action"]["action"] == "none"
    assert "approval" not in final
    assert final["report"]["path"]


def test_failed_action_skips_verify():
    tools = FakeTools({"rollback_change": json.dumps({"result": "rollback failed"})})
    state = triaged_state(tools, proposed_action={"action": "rollback_change", "target": "7", "reason": "x"})
    update = run(r.apply_fix(state, tools.toolbox))
    assert update["action_result"]["done"] is False
    assert r.after_apply(state | update) == "report"


def test_scale_and_clear_disk_are_service_actions():
    changes, services = [{"id": 7}], ["svc-a", "svc-b"]
    for action in ("scale_service", "clear_disk"):
        ok = r.validate_action(ProposedAction(action=action, target=" SVC-B ", reason="x"),
                               changes, services)
        assert (ok["action"], ok["target"]) == (action, "svc-b")
        bad = r.validate_action(ProposedAction(action=action, target="db-9", reason="x"),
                                changes, services)
        assert bad["action"] == "none"
    for action, answer in (("scale_service", "scaled"), ("clear_disk", "cleared")):
        tools = FakeTools()
        state = triaged_state(tools, proposed_action={"action": action, "target": "svc-b",
                                                      "reason": "x"})
        update = run(r.apply_fix(state, tools.toolbox, settings()))
        assert tools.calls[-1] == (action, {"service": "svc-b"})
        assert update["action_result"]["done"] is True and update["action_result"]["result"] == answer
        assert r.after_apply(state | update) == "verify"


def test_dry_run_calls_no_action_tool():
    tools = FakeTools()
    state = triaged_state(tools, proposed_action={"action": "rollback_change", "target": "7",
                                                  "reason": "x"})
    update = run(r.apply_fix(state, tools.toolbox, settings(dry_run=True)))
    assert not any(name in ("rollback_change", "restart_service") for name, _ in tools.calls)
    assert update["action_result"] == {
        "action": "rollback_change", "target": "7", "at": update["action_result"]["at"],
        "done": False, "dry_run": True, "result": "dry run: would have called rollback_change(change_id=7)"}
    assert r.after_apply(state | update) == "report"
    row, _ = build_report(state | update | {"approval": {"decision": "approved", "approver": "me",
                                                         "at": "t"}})
    assert "dry run: would have called rollback_change(change_id=7)" in row["verification"]


def test_approval_keeps_a_comment():
    tools = FakeTools({"get_service_health": HEALTH})
    graph = build(tools, blamed_run_llm())
    config = {"configurable": {"thread_id": "t-comment"}}
    run(graph.ainvoke({"alert": "ALERT: x", "run_id": "r1"}, config))
    request = run(graph.aget_state(config)).tasks[0].interrupts[0].value
    assert request["alert"] == "ALERT: x" and request["proposed_action"]["action"] == "rollback_change"
    final = run(graph.ainvoke(Command(resume={"decision": "reject", "approver": "ana",
                                               "comment": "wait for the release owner"}), config))
    assert final["approval"]["comment"] == "wait for the release owner"
    assert ("rollback_change", {"change_id": 7}) not in tools.calls


# ---------- verify ----------

def test_judge_recovery_rules():
    fix = "2026-12-15T09:30:00Z"
    old_restart = {"unusual": [{"service": "svc-b", "started_at": "2026-12-15T09:29:00Z",
                                "reasons": ["restarted 3x in the last 15 min (baseline: 0)",
                                            "crash messages in recent logs (see crash_clues)"]}]}
    assert r.judge_recovery("svc-b", fix, old_restart, {}, {}) == []
    new_restart = {"unusual": [{"service": "svc-b", "started_at": "2026-12-15T09:33:00Z",
                                "reasons": ["restarted 4x in the last 15 min (baseline: 0)"]}]}
    assert r.judge_recovery("svc-b", fix, new_restart, {}, {}) == [
        "health: restarted 4x in the last 15 min (baseline: 0)"]
    memory = {"unusual": [{"service": "svc-b", "reasons": ["memory 90% of limit vs baseline max 40%"]}]}
    assert r.judge_recovery("svc-b", fix, memory, {}, {}) == [
        "health: memory 90% of limit vs baseline max 40%"]
    metrics = {"metrics": {"error_rate": {"verdict": "ABOVE NORMAL (9.0x baseline)"},
                           "latency_p95": {"verdict": "normal"}}}
    assert r.judge_recovery("svc-b", fix, {}, metrics, {}) == ["error_rate: ABOVE NORMAL (9.0x baseline)"]
    traces = {"error_origins": [
        {"origin": "svc-b: Charge", "last_error_at": "2026-12-15T09:29:50Z"},   # before the fix
        {"origin": "svc-c: Get", "last_error_at": "2026-12-15T09:35:00Z"}]}     # another service
    assert r.judge_recovery("svc-b", fix, {}, {}, traces) == []
    traces["error_origins"][0]["last_error_at"] = "2026-12-15T09:34:00Z"
    assert r.judge_recovery("svc-b", fix, {}, {}, traces) == [
        "traces: errors still start in svc-b (last at 2026-12-15T09:34:00Z)"]


def test_verify_polls_until_recovered():
    answers = iter([json.dumps({"metrics": {"error_rate": {"verdict": "ABOVE NORMAL (5.0x baseline)"}}}),
                    json.dumps({"metrics": {"error_rate": {"verdict": "ABOVE NORMAL (2.0x baseline)"}}}),
                    json.dumps({"metrics": {"error_rate": {"verdict": "normal"}}})])
    tools = FakeTools({"query_metrics": lambda args: next(answers)})
    state = triaged_state(tools, action_result={"at": "2026-12-15T09:30:00Z", "done": True})
    update = run(r.verify(state, tools.toolbox, settings(verify_interval_s=30, verify_timeout_s=300)))
    v = update["verification"]
    assert (v["recovered"], v["checks"], v["waited_s"]) == (True, 3, 60)
    assert no_sleep.waits == [30, 30]
    assert ("query_metrics", {"service": "svc-b", "minutes": 5}) in tools.calls
    assert ("get_traces", {"service": "svc-b", "kind": "errors", "minutes": 5}) in tools.calls
    assert [h["phase"] for h in update["tool_history"]].count("verify") == 9


def test_verify_gives_up_after_the_timeout():
    tools = FakeTools({"query_metrics": json.dumps(
        {"metrics": {"latency_p95": {"verdict": "ABOVE NORMAL (3.0x baseline)"}}})})
    state = triaged_state(tools, action_result={"at": "2026-12-15T09:30:00Z", "done": True})
    v = run(r.verify(state, tools.toolbox, settings(verify_interval_s=30, verify_timeout_s=300)))["verification"]
    assert (v["recovered"], v["checks"], v["waited_s"]) == (False, 11, 300)
    assert v["summary"] == "svc-b still not normal after 300 s: latency_p95: ABOVE NORMAL (3.0x baseline)"


# ---------- report ----------

class FakeStore:
    def __init__(self):
        self.rows = []

    def save(self, row):
        self.rows.append(row)
        return len(self.rows)


def test_report_row_and_markdown():
    tools = FakeTools()
    state = triaged_state(
        tools,
        hypotheses=[{"text": "svc-b leaks memory", "status": "confirmed", "evidence": ["mem 90%"]},
                    {"text": "svc-c is slow", "status": "open", "evidence": []}],
        proposed_action={"action": "rollback_change", "target": "7", "reason": "deploy fits"},
        approval={"decision": "approved", "approver": "auto-approved (test)", "at": "2026-12-15T09:29:59Z"},
        action_result={"action": "rollback_change", "target": "7", "at": "2026-12-15T09:30:00Z",
                       "done": True, "result": "rolled back"},
        verification={"recovered": True, "service": "svc-b", "checks": 2, "waited_s": 30,
                      "at": "2026-12-15T09:31:00Z", "summary": "svc-b looks normal again after 30 s",
                      "remaining_problems": []},
    )
    store = FakeStore()
    s = settings(report_store=store)
    report = g.write_report(state, s.report_dir, s.report_store)
    row = store.rows[0]
    assert report["db_id"] == 1 and row["markdown_path"] == report["path"]
    assert row["likely_cause"] == BLAMED.likely_cause and row["confidence"] == "high"
    assert row["evidence"] == BLAMED.evidence
    assert row["approver"] == "auto-approved (test)"
    assert row["action"].startswith("rollback_change(7): deploy fits | approved by auto-approved (test)")
    assert row["verification"] == "RECOVERED: svc-b looks normal again after 30 s"
    assert "Unchecked hypothesis: svc-c is slow" in row["follow_ups"]
    events = [e["event"] for e in row["timeline"]]
    assert events[0] == "alert received: ALERT: svc-a errors are rising"
    assert any(e.startswith("triage: get_service_health()") for e in events)
    md = Path(report["path"]).read_text()
    assert "## Timeline (UTC)" in md and "[confirmed] svc-b leaks memory (mem 90%)" in md


def test_report_survives_a_database_error():
    class Broken:
        def save(self, row):
            raise RuntimeError("db down")

    state = triaged_state(FakeTools())
    report = g.write_report(state, settings().report_dir, Broken())
    assert report["db_id"] is None and report["db_error"] == "db down"
    assert Path(report["path"]).read_text().startswith("# ALERT")


def test_report_for_no_fix_says_why():
    no_problem = Finding(likely_cause="NO PROBLEM FOUND", service="none", confidence="high", evidence=[])
    state = triaged_state(FakeTools(), no_problem,
                          proposed_action={"action": "none", "target": "",
                                           "reason": "no fix proposed: the finding is NO PROBLEM FOUND"})
    row, _ = build_report(state)
    assert row["action"] == "none (no fix proposed: the finding is NO PROBLEM FOUND)"
    assert row["verification"] == "not verified: no action taken"
