"""M3: a run killed while waiting for approval resumes at the approval step.

Uses the project's real Postgres (port 5433); skipped when it is not running.
"""
import argparse
import asyncio
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import psycopg
import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from agent import run as cli
from agent.graph import build_graph
from agent.report import DB_URL
from tests.checkpoint_child import fake_tools
from tests.fakes import FakeLLM, settings

ROOT = Path(__file__).resolve().parents[1]


def postgres_up() -> bool:
    try:
        psycopg.connect(DB_URL, connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


pytestmark = pytest.mark.skipif(not postgres_up(), reason="project Postgres (port 5433) not running")


def start_child_until_approval(thread_id: str) -> subprocess.Popen:
    child = subprocess.Popen(
        [sys.executable, "-u", "-m", "tests.checkpoint_child", thread_id],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=os.environ | {"PYTHONPATH": str(ROOT)},
    )
    deadline = time.monotonic() + 60
    seen = []
    for line in child.stdout:
        seen.append(line)
        if "APPROVAL NEEDED" in line:
            return child
        if time.monotonic() > deadline:
            break
    child.kill()
    pytest.fail("child never reached the approval step:\n" + "".join(seen))


def test_killed_run_resumes_at_the_approval_step(capsys):
    thread_id = f"test-resume-{uuid.uuid4().hex[:8]}"
    child = start_child_until_approval(thread_id)
    time.sleep(0.5)                       # now blocked in input()
    child.send_signal(signal.SIGKILL)     # no clean shutdown
    child.wait(timeout=10)
    assert child.returncode == -signal.SIGKILL

    async def resume():
        async with AsyncPostgresSaver.from_conn_string(DB_URL) as saver:
            tools = fake_tools()
            llm = FakeLLM()               # no replies: investigating again would fail
            graph = build_graph(llm, tools.toolbox, settings(), checkpointer=saver)
            config = {"configurable": {"thread_id": thread_id}}
            snapshot = await graph.aget_state(config)
            assert snapshot.next == ("approval",)
            args = argparse.Namespace(auto_approve=True, approver=None, alert=None)
            payload = await cli.first_payload(graph, config, args, "ignored")
            state = await cli.drive(graph, config, payload, args)
            await saver.adelete_thread(thread_id)
            return state, tools, llm

    state, tools, llm = asyncio.run(resume())
    out = capsys.readouterr().out
    assert f"=== RESUMING thread {thread_id} at: approval ===" in out
    assert llm.seen == [] and llm.structured_seen == []          # nothing before approval re-ran
    assert ("get_recent_changes", {"since_minutes": 120}) not in tools.calls  # triage did not re-run
    assert ("rollback_change", {"change_id": 7}) in tools.calls
    assert state["approval"]["approver"] == "auto-approved (test)"
    assert state["finding"]["service"] == "svc-b"                 # restored from the checkpoint
    assert state["verification"]["recovered"] is True
