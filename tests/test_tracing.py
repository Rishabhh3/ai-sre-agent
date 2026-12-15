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
