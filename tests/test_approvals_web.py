"""Approval requests, the approval/report web page, and web approval in a real graph run."""
import argparse
import asyncio
import json

import psycopg
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from starlette.testclient import TestClient

from agent import graph as g
from agent import run as cli
from agent.approvals import (
    MemoryApprovals,
    PostgresApprovals,
    as_answer,
    wait_for_decision,
)
from agent.report import DB_URL, PostgresReports
from agent.state import Finding, ProposedAction
from agent.web import make_app, markdown_html
from tests.fakes import FakeLLM, FakeTools, ai_text, settings

REQUEST = {"alert": "ALERT: <script>alert(1)</script> errors",
           "finding": {"likely_cause": "svc-b broke after a deploy", "service": "svc-b",
                       "confidence": "high", "evidence": ["errors start in svc-b"]},
           "proposed_action": {"action": "rollback_change", "target": "7", "reason": "fits"}}


def new_request(store, interrupt_id="i1"):
    return store.create(interrupt_id, "thread-1", "run-1", REQUEST["alert"], REQUEST)


# ---------- the store ----------

def test_one_request_per_interrupt_and_decisions_are_final():
    store = MemoryApprovals()
    row = new_request(store)
    assert new_request(store)["id"] == row["id"]            # a resumed run gets the same row
    assert store.decide(row["id"], True, "ana", None, "wrong-token") is None
    decided = store.decide(row["id"], False, "  ana  ", " not now ", row["token"])
    assert (decided["status"], decided["approver"], decided["comment"]) == ("rejected", "ana", "not now")
    assert store.decide(row["id"], True, "bob", None, row["token"]) is None
    assert store.expire(row["id"], "nobody") is None
    assert as_answer(store.get(row["id"]))["decision"] == "reject"


def test_wait_returns_the_decision_or_expires():
    store = MemoryApprovals()
    row = new_request(store)

    async def decide_on_first_poll(seconds):
        store.decide(row["id"], True, "ana", "go", row["token"])
    decided = asyncio.run(wait_for_decision(store, row["id"], 60, 2, decide_on_first_poll))
    assert as_answer(decided) | {"at": "x"} == {"decision": "approve", "approver": "ana",
                                                "comment": "go", "at": "x"}

    other = new_request(store, "i2")
    waits = []

    async def nobody(seconds):
        waits.append(seconds)
    expired = asyncio.run(wait_for_decision(store, other["id"], 6, 2, nobody))
    assert expired["status"] == "expired" and waits == [2, 2, 2]
    answer = as_answer(expired)
    assert answer["decision"] == "reject" and answer["approver"] == "nobody (no answer in 0.1 min)"
    assert answer["comment"] == "no decision in time: treated as rejected"


# ---------- the web page ----------

class FakeReports:
    def __init__(self):
        self.rows = {3: {"id": 3, "title": "ALERT x -> svc-b broke", "created_at": None,
                         "verification": "RECOVERED: ok",
                         "markdown": "# ALERT x\n\n- **Service:** svc-b\n- <b>raw</b>\n\n## Evidence\n- e1"}}

    def list(self, limit):
        return list(self.rows.values())

    def get(self, report_id):
        return self.rows.get(report_id)


@pytest.fixture
def web():
    store = MemoryApprovals()
    return store, TestClient(make_app(store, FakeReports()))


def test_index_lists_pending_requests_escaped(web):
    store, client = web
    new_request(store)
    page = client.get("/")
    assert page.status_code == 200 and "Waiting for approval (1)" in page.text
    assert "<script>alert(1)</script>" not in page.text and "&lt;script&gt;" in page.text
    assert "rollback_change(change_id=7)" in page.text and "ALERT x -&gt; svc-b broke" in page.text
    assert page.headers["x-frame-options"] == "DENY"


def test_approve_through_the_form(web):
    store, client = web
    row = new_request(store)
    detail = client.get(f"/approvals/{row['id']}")
    assert f'name="token" value="{row["token"]}"' in detail.text and "errors start in svc-b" in detail.text
    stale = client.post(f"/approvals/{row['id']}", data={"decision": "approve", "approver": "ana",
                                                         "token": "forged"})
    assert "Not recorded" in stale.text and store.get(row["id"])["status"] == "pending"
    nameless = client.post(f"/approvals/{row['id']}", data={"decision": "approve", "approver": " ",
                                                            "token": row["token"]})
    assert "give your name" in nameless.text and store.get(row["id"])["status"] == "pending"
    done = client.post(f"/approvals/{row['id']}", data={"decision": "approve", "approver": "ana",
                                                        "comment": "ok", "token": row["token"]},
                       follow_redirects=False)
    assert done.status_code == 303 and store.get(row["id"])["status"] == "approved"
    again = client.get(f"/approvals/{row['id']}")
    assert "Decided by <b>ana</b>" in again.text and 'name="token"' not in again.text


def test_reports_render_as_markdown(web):
    _, client = web
    page = client.get("/reports/3")
    assert "<h1>ALERT x</h1>" in page.text and "<strong>Service:</strong> svc-b" in page.text
    assert "<b>raw</b>" not in page.text
    raw = client.get("/reports/3.md")
    assert raw.headers["content-type"].startswith("text/markdown") and raw.text.startswith("# ALERT x")
    assert "No such report" in client.get("/reports/99").text


def test_markdown_html_lists_and_headings():
    assert markdown_html("## A\n- x\n- y\ntext") == "<h2>A</h2>\n<ul>\n<li>x</li>\n<li>y</li>\n</ul>\n<p>text</p>"


# ---------- web approval in a real graph run ----------

def test_run_waits_for_the_web_decision():
    health = json.dumps({"normal": ["svc-a"], "unusual": [{"service": "svc-b", "reasons": ["x"]}]})
    tools = FakeTools({"get_service_health": health,
                       "rollback_change": json.dumps({"result": "rolled back", "at": "2026-12-15T09:30:00Z"})})
    llm = FakeLLM([ai_text("done")], [
        Finding(likely_cause="svc-b broke", service="svc-b", confidence="high", evidence=["e"]),
        ProposedAction(action="rollback_change", target="7", reason="fits")])
    graph = g.build_graph(llm, tools.toolbox, settings(), checkpointer=InMemorySaver())
    store = MemoryApprovals()

    async def person_approves(seconds):  # what the web page does while the run polls
        row = store.list("pending")[0]
        store.decide(row["id"], True, "ana", "looks right", row["token"])
    ctx = cli.RunContext(thread_id="t1", run_id="r1", approvals=store, sleep=person_approves)
    args = argparse.Namespace(approval="web", auto_approve=False, approver=None)
    config = {"configurable": {"thread_id": "t1"}}
    state = asyncio.run(cli.drive(graph, config, {"alert": "ALERT", "run_id": "r1",
                                                  "thread_id": "t1"}, args, ctx))
    assert state["approval"]["approver"] == "ana" and state["approval"]["comment"] == "looks right"
    assert state["action_result"]["done"]
    assert store.list()[0]["thread_id"] == "t1"


# ---------- the real tables (skipped without the project Postgres) ----------

def postgres_up() -> bool:
    try:
        psycopg.connect(DB_URL, connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


@pytest.mark.skipif(not postgres_up(), reason="project Postgres (port 5433) not running")
def test_postgres_approvals_and_reports_round_trip():
    import uuid
    approvals, reports = PostgresApprovals(), PostgresReports()
    interrupt_id = f"test-{uuid.uuid4().hex}"
    report_id = None
    try:
        row = approvals.create(interrupt_id, "t-test", "r-test", "ALERT: test", REQUEST)
        assert approvals.create(interrupt_id, "t-test", "r-test", "ALERT: test", REQUEST)["id"] == row["id"]
        assert row["request"]["proposed_action"]["target"] == "7"
        assert approvals.decide(row["id"], True, "ana", None, "bad") is None
        assert approvals.decide(row["id"], True, "ana", "ok", row["token"])["status"] == "approved"
        report_id = reports.save({
            "run_id": "r-test", "thread_id": "t-test", "alert": "ALERT: test", "title": "test report",
            "likely_cause": "x", "service": "svc", "confidence": "low", "evidence": ["e"],
            "timeline": [], "action": "none", "approver": None, "verification": "n/a",
            "follow_ups": [], "stop_reason": "agent finished", "tokens": 5, "cost_usd": 0.0012,
            "markdown": "# test report", "markdown_path": "/dev/null"})
        stored = reports.get(report_id)
        assert stored["markdown"] == "# test report" and float(stored["cost_usd"]) == 0.0012
        assert any(r["id"] == report_id for r in reports.list(5))
    finally:
        with psycopg.connect(DB_URL) as conn:
            conn.execute("DELETE FROM approvals WHERE interrupt_id = %s", (interrupt_id,))
            if report_id:
                conn.execute("DELETE FROM reports WHERE id = %s", (report_id,))
