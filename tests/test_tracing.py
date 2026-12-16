"""Langfuse tracing: off without keys, flag names masked, and graph nodes traced
(spans go to an in-memory exporter: nothing leaves the machine)."""
import asyncio

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agent import graph as g
from agent import tracing
from tests.fakes import FakeLLM, FakeTools, ai_text, settings

KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test", "LANGFUSE_SECRET_KEY": "sk-lf-test"}


def test_enabled_only_with_both_keys_and_not_switched_off():
    assert not tracing.enabled({})
    assert not tracing.enabled({"LANGFUSE_PUBLIC_KEY": "pk"})
    assert tracing.enabled(KEYS)
    assert not tracing.enabled(KEYS | {"AGENT_TRACING": "off"})
    off = tracing.start("t1", "r1", "m", env={})
    assert not off.enabled and off.config == {} and off.trace_url() is None
    off.flush()  # no-op


def test_mask_redacts_flag_names_everywhere():
    data = {"a": "paymentFailure is on", "b": ["x adHighCpu"], "c": 3}
    masked = tracing.mask(data=data)
    assert "paymentFailure" not in str(masked) and "adHighCpu" not in str(masked)
    assert masked["c"] == 3


def test_run_metadata_groups_a_run_in_one_session():
    meta = tracing.run_metadata("thread-9", "run-1", "deepseek:deepseek-v4-pro")
    assert meta["langfuse_session_id"] == "thread-9" and meta["langfuse_trace_name"] == "incident"
    assert meta["langfuse_tags"] == ["ai-sre", "deepseek:deepseek-v4-pro"]


@pytest.fixture
def exported(monkeypatch):
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    for k, v in KEYS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:9")
    real = Langfuse

    def local_client(**kw):
        return real(**kw, span_exporter=exporter)
    monkeypatch.setattr("langfuse.Langfuse", local_client)
    return exporter


def test_graph_nodes_are_traced_and_masked(exported):
    trace = tracing.start("thread-7", "r7", "fake:model")
    assert trace.enabled
    tools = FakeTools()
    graph = g.build_graph(FakeLLM([ai_text("NO PROBLEM FOUND")], [None, None, None]),
                          tools.toolbox, settings(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "thread-7"}, **trace.config}
    asyncio.run(graph.ainvoke({"alert": "ALERT: paymentFailure suspected", "run_id": "r7"}, config))
    trace.flush()
    spans = exported.get_finished_spans()
    names = {s.name for s in spans}
    assert {"triage", "investigate", "conclude", "report"} <= names
    text = " ".join(str(dict(s.attributes or {})) for s in spans)
    assert "thread-7" in text                      # session id
    assert "paymentFailure" not in text            # masked before export
    assert trace.handler.last_trace_id


class _Client:
    def __init__(self, fail=False):
        self.scores, self.fail = [], fail

    def get_trace_url(self, trace_id):
        return f"https://lf.example/project/p1/traces/{trace_id}"

    def create_score(self, **kw):
        if self.fail:
            raise RuntimeError("langfuse down")
        self.scores.append(kw)


class _Handler:
    last_trace_id = "abc123"


def test_session_url_and_cost_score():
    client = _Client()
    t = tracing.Tracing(True, {}, _Handler(), client)
    assert t.session_url("week2 t4/x") == "https://lf.example/project/p1/sessions/week2%20t4%2Fx"
    t.score_run("th-1", {"cost_usd": 0.0114, "llm_calls": 7, "input": 10, "cached": 20, "output": 5},
                "agent finished")
    cost, stop = client.scores
    assert cost["name"] == "cost_usd" and cost["value"] == 0.0114 and cost["session_id"] == "th-1"
    assert "7 LLM calls" in cost["comment"]
    assert stop == {"name": "stop_reason", "value": "agent finished", "session_id": "th-1",
                    "data_type": "CATEGORICAL"}


def test_scoring_never_breaks_a_run():
    tracing.Tracing(True, {}, _Handler(), _Client(fail=True)).score_run("th", {}, None)
    assert tracing.Tracing().session_url("th") is None  # tracing off
