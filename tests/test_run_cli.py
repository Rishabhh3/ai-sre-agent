import argparse
import asyncio
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agent import graph as g
from agent import run as cli
from agent.state import Finding, ProposedAction
from tests.fakes import FakeLLM, FakeTools, ai_text, settings

REQUEST = {"finding": {"likely_cause": "svc-b broke after a deploy", "service": "svc-b",
                       "confidence": "high", "evidence": ["errors start in svc-b"]},
           "proposed_action": {"action": "rollback_change", "target": "7", "reason": "fits"}}


def args(**kw):
    return argparse.Namespace(**({"auto_approve": False, "approver": None} | kw))


def test_auto_approve_is_recorded_as_a_test(capsys):
    answer = cli.ask_approval(REQUEST, args(auto_approve=True), prompt=lambda q: pytest.fail("asked"))
    assert answer["decision"] == "approve" and answer["approver"] == "auto-approved (test)"
    out = capsys.readouterr().out
    assert "errors start in svc-b" in out and "rollback_change(7)" in out


def test_manual_approval_records_who():
    yes = cli.ask_approval(REQUEST, args(approver="alice"), prompt=lambda q: "y")
    assert (yes["decision"], yes["approver"]) == ("approve", "alice")
    no = cli.ask_approval(REQUEST, args(approver="alice"), prompt=lambda q: "")
    assert no["decision"] == "reject"


def test_alert_or_thread_id_required():
    with pytest.raises(SystemExit):
        cli.parse_args([])
    assert cli.parse_args(["--thread-id", "t1"]).alert is None


def test_drive_answers_the_interrupt_and_finishes():
    health = json.dumps({"normal": ["svc-a"], "unusual": [{"service": "svc-b", "reasons": ["x"]}]})
    tools = FakeTools({"get_service_health": health,
                       "rollback_change": json.dumps({"result": "rolled back", "at": "2026-12-15T09:30:00Z"})})
    llm = FakeLLM([ai_text("done")], [
        Finding(likely_cause="svc-b broke", service="svc-b", confidence="high", evidence=["e"]),
        ProposedAction(action="rollback_change", target="7", reason="fits")])
    graph = g.build_graph(llm, tools.toolbox, settings(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t1"}}
    state = asyncio.run(cli.drive(graph, config, {"alert": "ALERT", "run_id": "r1"},
                                  args(auto_approve=True)))
    assert state["approval"]["approver"] == "auto-approved (test)"
    assert state["action_result"]["done"] and state["report"]["path"]
