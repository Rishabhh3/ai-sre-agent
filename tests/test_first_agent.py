import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import first_agent as fa

GOOD = fa.Finding(likely_cause="NO PROBLEM FOUND", service="none", confidence="high",
                  evidence=["checkout latency_p95 now 310 ms vs baseline 327 ms"])


class FakeStructured:
    """Stands in for model.with_structured_output(Finding, include_raw=True)."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.prompts = []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        raw = AIMessage(content="", usage_metadata={"input_tokens": 90, "output_tokens": 10,
                                                    "total_tokens": 100})
        return {"raw": raw, "parsed": outcome, "parsing_error": None if outcome else "no tool call"}


class FakeModel:
    def __init__(self, outcomes):
        self.structured = FakeStructured(outcomes)

    def with_structured_output(self, schema, include_raw=False):
        assert schema is fa.Finding and include_raw
        return self.structured


def history(final_text=""):
    return [
        HumanMessage("ALERT: checkout latency is high"),
        AIMessage(content="", tool_calls=[{"name": "get_service_health", "args": {}, "id": "c1"}],
                  usage_metadata={"input_tokens": 50, "output_tokens": 5, "total_tokens": 55}),
        ToolMessage(content='{"summary": "0 of 22 services look unusual"}', name="get_service_health",
                    tool_call_id="c1"),
        AIMessage(content=final_text, response_metadata={"finish_reason": "stop"},
                  additional_kwargs={"reasoning_content": "All healthy."},
                  usage_metadata={"input_tokens": 70, "output_tokens": 0, "total_tokens": 70}),
    ]


def test_conclude_uses_full_history_and_drops_trailing_empty_message():
    model = FakeModel([GOOD])
    finding, replies = asyncio.run(fa.conclude(model, history(final_text="")))
    assert finding == GOOD and len(replies) == 1
    prompt = model.structured.prompts[0]
    assert prompt[0].content == fa.SYSTEM_PROMPT
    assert [m.type for m in prompt[1:]] == ["human", "ai", "tool", "human"]  # empty AI turn dropped
    assert prompt[-1].content == ("Investigation finished. Submit your Finding now based only "
                                  "on the tool results above.")


def test_conclude_keeps_a_real_final_answer():
    model = FakeModel([GOOD])
    asyncio.run(fa.conclude(model, history(final_text="LIKELY CAUSE: NO PROBLEM FOUND")))
    assert [m.type for m in model.structured.prompts[0][1:]] == ["human", "ai", "tool", "ai", "human"]


def test_conclude_retries_after_error_and_empty_reply():
    model = FakeModel([RuntimeError("400 Tool choice is required"), None, GOOD])
    finding, replies = asyncio.run(fa.conclude(model, history()))
    assert finding == GOOD
    assert len(model.structured.prompts) == 3
    assert len(replies) == 2  # the failed call produced no reply


def test_conclude_falls_back_to_inconclusive_after_three_failures():
    blank = fa.Finding(likely_cause=" ", service="none", confidence="low", evidence=[])
    model = FakeModel([RuntimeError("400"), None, blank])
    finding, _ = asyncio.run(fa.conclude(model, history()))
    assert finding.likely_cause == "INCONCLUSIVE"
    assert finding.confidence == "low"
    assert finding.evidence == ["agent failed to produce a conclusion"]
    assert len(model.structured.prompts) == 3


def test_counts_exclude_finding_step_and_include_conclude_tokens():
    msgs = history() + [ToolMessage(content="ok", name="Finding", tool_call_id="f1")]
    assert fa.count_tool_calls(msgs) == 1
    replies = [AIMessage(content="", usage_metadata={"input_tokens": 90, "output_tokens": 10,
                                                     "total_tokens": 100})]
    assert fa.count_tokens(msgs) == 125
    assert fa.count_tokens(msgs + replies) == 225


def test_empty_last_message_is_printed(capsys):
    fa.show_empty_last_message(history(final_text=""))
    out = capsys.readouterr().out
    assert "content: ''" in out
    assert "reasoning_content: 'All healthy.'" in out
    assert "finish_reason: 'stop'" in out


def test_non_empty_last_message_prints_nothing(capsys):
    fa.show_empty_last_message(history(final_text="LIKELY CAUSE: NO PROBLEM FOUND"))
    assert capsys.readouterr().out == ""


def test_model_from_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    monkeypatch.delenv("AGENT_REASONING_EFFORT", raising=False)
    default = fa.make_model()
    assert (default.model_name, default.reasoning_effort) == ("openai/gpt-oss-120b", "medium")

    monkeypatch.setenv("AGENT_MODEL", "qwen/qwen3.8-27b")
    monkeypatch.setenv("AGENT_REASONING_EFFORT", "none")
    qwen = fa.make_model()
    assert (qwen.model_name, qwen.reasoning_effort) == ("qwen/qwen3.8-27b", "none")

    monkeypatch.setenv("AGENT_MODEL", "some/other-model")
    monkeypatch.delenv("AGENT_REASONING_EFFORT")
    assert fa.make_model().reasoning_effort is None  # not sent to models that don't take it


def test_invalid_reasoning_effort_is_refused():
    with pytest.raises(ValueError, match="not valid for openai/gpt-oss-120b"):
        fa.reasoning_effort("openai/gpt-oss-120b", "none")


def test_api_error_in_phase_1_keeps_history_so_far(monkeypatch, capsys):
    import groq
    import httpx

    first = history()[:3]

    class Agent:
        async def astream(self, *args, **kwargs):
            yield {"messages": first}
            request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            raise groq.BadRequestError(
                "tool call validation failed: attempted to call tool 'query_service_health'",
                response=httpx.Response(400, request=request), body=None)

    monkeypatch.setattr(fa, "create_agent", lambda *a, **k: Agent())
    msgs = asyncio.run(fa.investigate(object(), [], "ALERT"))
    assert msgs == first
    assert "PHASE 1 STOPPED BY AN API ERROR" in capsys.readouterr().out


class ScriptedAgent:
    """Fake create_agent result: each astream run appends the next scripted replies."""

    def __init__(self, runs):
        self.runs = list(runs)
        self.inputs, self.limits = [], []

    async def astream(self, state, config, stream_mode):
        assert stream_mode == "values"
        msgs = list(state["messages"])
        self.inputs.append(msgs)
        self.limits.append(config["recursion_limit"])
        yield {"messages": msgs}
        for reply in self.runs.pop(0):
            msgs = [*msgs, reply]
            yield {"messages": msgs}


def tool_round(i):
    return [AIMessage(content="", tool_calls=[{"name": "get_recent_changes", "args": {}, "id": f"c{i}"}]),
            ToolMessage(content="[]", name="get_recent_changes", tool_call_id=f"c{i}")]


EMPTY = AIMessage(content="", additional_kwargs={"reasoning_content": 'Next: {"since_minutes": 120}'},
                  response_metadata={"finish_reason": "stop"})


def test_empty_answer_is_nudged_and_the_run_resumes(monkeypatch, capsys):
    agent = ScriptedAgent([[*tool_round(1), EMPTY], [*tool_round(2), AIMessage("LIKELY CAUSE: x")]])
    monkeypatch.setattr(fa, "create_agent", lambda *a, **k: agent)
    msgs = asyncio.run(fa.investigate(object(), [], "ALERT"))
    # the empty answer was replaced by the nudge, and the second run started from there
    assert [m.type for m in agent.inputs[1]] == ["human", "ai", "tool", "human"]
    assert agent.inputs[1][-1].content == ("Continue the investigation: call your next tool, "
                                           "or say DONE if the evidence is clear.")
    assert msgs[-1].content == "LIKELY CAUSE: x"
    assert fa.count_tool_calls(msgs) == 2
    # run 1 used 4 steps (start + 3), so run 2 may use the remaining 16
    assert agent.limits == [20, 16]
    out = capsys.readouterr().out
    assert "reasoning_content: 'Next: {\"since_minutes\": 120}'" in out
    assert "NUDGE 1/2" in out


def test_at_most_two_nudges(monkeypatch):
    agent = ScriptedAgent([[EMPTY], [EMPTY], [EMPTY], [AIMessage("never reached")]])
    monkeypatch.setattr(fa, "create_agent", lambda *a, **k: agent)
    msgs = asyncio.run(fa.investigate(object(), [], "ALERT"))
    assert len(agent.inputs) == 3
    assert fa.is_empty(msgs[-1])  # phase 2 deals with it
    assert [m.content for m in msgs if m.type == "human"] == ["ALERT", fa.NUDGE, fa.NUDGE]


def test_no_nudge_without_room_in_the_step_limit(monkeypatch):
    rounds = [m for i in range(8) for m in tool_round(i)]  # 16 steps + start = 17 used
    agent = ScriptedAgent([[*rounds, EMPTY]])
    monkeypatch.setattr(fa, "create_agent", lambda *a, **k: agent)
    asyncio.run(fa.investigate(object(), [], "ALERT"))
    assert len(agent.inputs) == 1  # 2 steps left: not enough for another tool call


def test_answer_with_content_is_not_nudged(monkeypatch):
    agent = ScriptedAgent([[*tool_round(1), AIMessage("DONE")]])
    monkeypatch.setattr(fa, "create_agent", lambda *a, **k: agent)
    asyncio.run(fa.investigate(object(), [], "ALERT"))
    assert len(agent.inputs) == 1
