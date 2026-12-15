"""Child process for the kill-and-resume test (tests/test_checkpoint_resume.py).

Runs the real graph with the Postgres checkpointer, a fake LLM and fake tools,
until it waits at the approval prompt; the test then kills it.

    python -u -m tests.checkpoint_child <thread_id>
"""
import argparse
import asyncio
import json
import sys

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from agent import run as cli
from agent.graph import build_graph
from agent.report import DB_URL
from agent.state import Finding, ProposedAction
from tests.fakes import FakeLLM, FakeTools, ai_text, settings

HEALTH = json.dumps({"normal": ["svc-a"], "unusual": [{"service": "svc-b", "reasons": [
    "restarted 2x in the last 15 min (baseline: 0)"]}]})


def fake_tools() -> FakeTools:
    return FakeTools({"get_service_health": HEALTH,
                      "rollback_change": json.dumps({"result": "rolled back",
                                                     "at": "2026-12-15T09:30:00Z"})})


def investigating_llm() -> FakeLLM:
    return FakeLLM([ai_text("LIKELY CAUSE: svc-b broke after change 7")], [
        Finding(likely_cause="svc-b broke after change 7", service="svc-b", confidence="high",
                evidence=["errors start in svc-b"]),
        ProposedAction(action="rollback_change", target="7", reason="change 7 fits the onset")])


async def main(thread_id: str) -> None:
    async with AsyncPostgresSaver.from_conn_string(DB_URL) as saver:
        await saver.setup()
        graph = build_graph(investigating_llm(), fake_tools().toolbox, settings(), checkpointer=saver)
        config = {"configurable": {"thread_id": thread_id}}
        args = argparse.Namespace(auto_approve=False, approver="tester", alert="ALERT: svc-a errors")
        # blocks at the approval prompt (stdin stays open and empty)
        await cli.drive(graph, config, {"alert": args.alert, "run_id": thread_id}, args)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
