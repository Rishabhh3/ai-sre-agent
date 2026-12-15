import asyncio

import pytest

from agent import llm as L
from agent.tools import Toolbox, as_text
from tests.fakes import FakeTools, ai_text, rate_limited, rejected

SCHEMAS = FakeTools().toolbox.schemas(["query_metrics", "get_traces", "get_recent_changes",
                                        "update_hypothesis"])


def test_rescue_needs_the_json_to_end_the_reasoning():
    quoted = ai_text("", reasoning='Earlier result was {"service": "svc-a", "kind": "slow", '
                                   '"minutes": 30} so the slowness is not new.')
    assert L.rescue_from_reasoning(quoted, SCHEMAS) is None


def test_rescue_refuses_ambiguous_arguments():
    # {"service": ...} fits both query_metrics and get_traces
    msg = ai_text("", reasoning='Check svc-a.{"service": "svc-a"}')
    assert L.rescue_from_reasoning(msg, SCHEMAS) is None


def test_rescue_with_explicit_name():
    msg = ai_text("", reasoning='Look at changes.{"name": "get_recent_changes", "arguments": '
                                '{"since_minutes": 600}}')
    call = L.rescue_from_reasoning(msg, SCHEMAS)
    assert (call["name"], call["args"]["since_minutes"]) == ("get_recent_changes", 600)
    assert call["args"]["hypothesis"] == "Look at changes."


def test_rescue_from_rejection_needs_a_known_tool():
    assert L.rescue_from_rejection(rejected("<tool_call><function=x></function>"), SCHEMAS) is None
    call = L.rescue_from_rejection(
        rejected('{"name": "get_traces", "arguments": {"service": "svc-a", "kind": "slow"}}'), SCHEMAS)
    assert call["name"] == "get_traces" and call["args"]["hypothesis"] == "(not stated)"


def test_retry_after_parsing():
    assert L.retry_after(rate_limited("6.197142857s")) == pytest.approx(6.197142857)
    assert L.retry_after(rate_limited("1m2.5s")) == 62.5
    assert L.retry_after(rate_limited("soon")) == 10.0


def test_call_llm_caps_the_wait():
    waits = []

    async def sleep(s):
        waits.append(s)

    replies = [rate_limited("10m0s"), "ok"]

    async def call():
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    assert asyncio.run(L.call_llm(call, lambda w: None, sleep)) == "ok"
    assert waits == [90.0]


def test_model_name_accepts_groq_prefix(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "groq:openai/gpt-oss-120b")
    assert L.model_name() == "openai/gpt-oss-120b"
    monkeypatch.delenv("AGENT_MODEL")
    assert L.model_name() == "openai/gpt-oss-120b"
    assert L.structured_method("openai/gpt-oss-120b") == "json_schema"
    assert L.structured_method("qwen/qwen3.8-27b") == "function_calling"


def test_make_model_turns_off_groq_retries(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    monkeypatch.delenv("AGENT_REASONING_EFFORT", raising=False)
    model = L.make_model()
    assert (model.model_name, model.reasoning_effort, model.max_retries) == (
        "openai/gpt-oss-120b", "medium", 0)


def test_toolbox_normalize_and_text():
    box: Toolbox = FakeTools().toolbox
    assert box.normalize("get_traces", {"service": " svc-a ", "kind": ""}) == {
        "kind": "errors", "limit": 20, "minutes": 15, "service": "svc-a"}
    assert as_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "a\nb"
    assert box.read_only() == ["get_service_health", "get_recent_changes", "query_metrics",
                               "get_traces", "run_safe_command"]
    assert box.actions() == ["restart_service", "rollback_change"]


# ---------- providers: Groq or a local Ollama model ----------

def test_ollama_model_string(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "ollama:qwen3:8b")
    assert (L.provider(), L.model_name(), L.model_id()) == ("ollama", "qwen3:8b", "ollama:qwen3:8b")
    assert L.structured_method() == "json_schema"


def test_groq_model_id_gets_its_prefix(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "openai/gpt-oss-120b")
    assert L.model_id() == "groq:openai/gpt-oss-120b"
    assert L.num_ctx() is None


def test_make_model_for_ollama_sets_context_and_thinking(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "ollama:qwen3:8b")
    for var in ("AGENT_NUM_CTX", "AGENT_THINKING", "AGENT_NUM_PREDICT"):
        monkeypatch.delenv(var, raising=False)
    model = L.make_model()
    assert type(model).__name__ == "ChatOllama"
    assert (model.model, model.num_ctx, model.reasoning, model.temperature) == ("qwen3:8b", 16384, True, 0)
    assert L.model_options() == {"thinking": True, "num_ctx": 16384, "num_predict": 8192}

    monkeypatch.setenv("AGENT_NUM_CTX", "8192")
    monkeypatch.setenv("AGENT_THINKING", "off")
    model = L.make_model()
    assert (model.num_ctx, model.reasoning) == (8192, False)


def test_bad_thinking_value_is_refused(monkeypatch):
    monkeypatch.setenv("AGENT_THINKING", "maybe")
    with pytest.raises(ValueError, match="AGENT_THINKING"):
        L.thinking_on()


def test_ollama_errors():
    from ollama import ResponseError

    broken = ResponseError('error parsing tool call: raw=\'{"name": "get_traces", '
                           '"arguments": {"service": "svc-a"}}\'', 500)
    assert isinstance(broken, L.API_ERRORS)
    assert L.is_bad_request(broken) and L.is_tool_use_failure(broken)
    specs = FakeTools().toolbox.schemas(["get_traces", "query_metrics"])
    call = L.rescue_from_rejection(broken, specs)
    assert (call["name"], call["args"]["service"]) == ("get_traces", "svc-a")
    assert not L.is_bad_request(ResponseError("model runner has unexpectedly stopped", 500))


def test_near_context_limit():
    from langchain_core.messages import AIMessage

    msg = AIMessage(content="", usage_metadata={"input_tokens": 15000, "output_tokens": 5,
                                                "total_tokens": 15005})
    assert L.near_context_limit(msg, 16384)
    assert not L.near_context_limit(msg, 32768)
    assert not L.near_context_limit(msg, None)
