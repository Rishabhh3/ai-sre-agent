"""Investigation graph: every node with a fake LLM and fake tools."""
import asyncio
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent import graph as g
from agent import prompts
from agent.state import Finding
from tests.fakes import (
    FakeLLM,
    FakeTools,
    ai_call,
    ai_text,
    no_sleep,
    rate_limited,
    rejected,
    settings,
)

NO_PROBLEM = Finding(likely_cause="NO PROBLEM FOUND", service="none", confidence="high",
                     evidence=["error_rate verdict normal"])


def run(coro):
    return asyncio.run(coro)


def triaged(tools: FakeTools, alert: str = "ALERT: svc-a latency is high", **extra) -> dict:
    """State right after triage (built by the real triage node)."""
    state = {"alert": alert, "run_id": "r1"}
    state |= run(g.triage(state, tools.toolbox, settings()))
    return state | extra


def apply(state: dict, update: dict) -> dict:
    """Merge a node's update the way the graph does (messages append)."""
    merged = state | {k: v for k, v in update.items() if k != "messages"}
    merged["messages"] = list(state.get("messages", [])) + list(update.get("messages", []))
    return merged


# ---------- triage ----------

def test_triage_calls_health_and_changes_without_the_llm():
    tools = FakeTools()
    state = triaged(tools)
    assert tools.calls == [("get_service_health", {}), ("get_recent_changes", {"since_minutes": 120})]
    system, first = state["messages"]
    assert isinstance(system, SystemMessage) and "at most 12" in system.content
    assert first.content.startswith("ALERT: svc-a latency is high")
    assert "All 3 services look normal" in first.content and "svc-b v2 deployed" in first.content
    assert [r["phase"] for r in state["tool_history"]] == ["triage", "triage"]
    assert set(state["triage"]) == {"get_service_health", "get_recent_changes"}
    assert state["counters"]["nudges"] == 0


def test_triage_survives_a_broken_tool():
    tools = FakeTools({"get_recent_changes": RuntimeError("db down")})
    state = triaged(tools)
    assert state["triage"]["get_recent_changes"] == "error: db down"
    assert state["tool_history"][1]["outcome"] == "error: db down"


# ---------- investigate ----------

def test_investigate_offers_read_only_tools_with_required_hypothesis():
    tools = FakeTools()
    llm = FakeLLM([ai_call("query_metrics", service="svc-a")])
    update = run(g.investigate(triaged(tools), llm, tools.toolbox, settings()))
    offered = {spec["function"]["name"]: spec["function"]["parameters"] for spec in llm.bound[0]}
    assert set(offered) == {"get_service_health", "get_recent_changes", "query_metrics",
                            "get_traces", "run_safe_command", "update_hypothesis"}
    assert "restart_service" not in offered and "rollback_change" not in offered
    assert offered["query_metrics"]["required"] == ["hypothesis", "service"]
    assert update["messages"][0].tool_calls[0]["name"] == "query_metrics"
    assert update["tokens"] == 100 and update["steps"] == 1
    assert g.after_investigate(apply(triaged(tools), update)) == "act"


def test_investigate_answer_ends_the_investigation():
    tools = FakeTools()
    llm = FakeLLM([ai_text("LIKELY CAUSE: NO PROBLEM FOUND")])
    state = apply(triaged(tools), run(g.investigate(triaged(tools), llm, tools.toolbox, settings())))
    assert state["stop_reason"] == "agent finished"
    assert g.after_investigate(state) == "conclude"


def test_tool_call_written_in_reasoning_is_rescued():
    tools = FakeTools()
    empty = ai_text("", reasoning='Latency is up; check where time goes. Use get_traces slow.'
                               '{"service": "svc-a", "kind": "slow", "minutes": 30}')
    update = run(g.investigate(triaged(tools), FakeLLM([empty]), tools.toolbox, settings()))
    call = update["messages"][0].tool_calls[0]
    assert call["name"] == "get_traces"   # only get_traces takes kind + minutes + service
    assert call["args"]["kind"] == "slow"
    assert call["args"]["hypothesis"] == "Latency is up; check where time goes. Use get_traces slow."
    assert update["counters"]["empty_endings"] == 1 and update["counters"]["rescued_calls"] == 1


def test_empty_answer_gets_two_nudges_then_stops():
    tools = FakeTools()
    state = triaged(tools)
    llm = FakeLLM([ai_text("", reasoning="Need more data."), ai_text(""), ai_text("")])
    for expected_nudges in (1, 2):
        update = run(g.investigate(state, llm, tools.toolbox, settings()))
        assert update["messages"] == [HumanMessage(prompts.NUDGE)]
        state = apply(state, update)
        assert state["counters"]["nudges"] == expected_nudges
        assert g.after_investigate(state) == "investigate"
    update = run(g.investigate(state, llm, tools.toolbox, settings()))
    assert update["stop_reason"] == "empty answer after 2 nudges"
    assert "messages" not in update  # the empty reply is not kept
    assert update["counters"]["empty_endings"] == 3


def test_rate_limit_waits_as_asked_and_retries():
    tools = FakeTools()
    llm = FakeLLM([rate_limited("6.2s"), rate_limited("1m2s"), ai_text("DONE")])
    update = run(g.investigate(triaged(tools), llm, tools.toolbox, settings()))
    assert update["counters"]["retries_429"] == 2
    assert no_sleep.waits == [6.7, 62.5]
    assert update["stop_reason"] == "agent finished"


def _timeout():
    import httpx
    import openai
    return openai.APITimeoutError(request=httpx.Request("POST", "https://api.example/chat"))


def test_timeout_is_retried():
    tools = FakeTools()
    llm = FakeLLM([_timeout(), _timeout(), ai_text("DONE")])
    update = run(g.investigate(triaged(tools), llm, tools.toolbox, settings()))
    assert update["counters"]["retries_transient"] == 2
    assert no_sleep.waits == [5.0, 15.0]
    assert update["stop_reason"] == "agent finished"


def test_timeouts_that_never_clear_stop_the_investigation():
    tools = FakeTools()
    llm = FakeLLM([_timeout()] * 4)
    update = run(g.investigate(triaged(tools), llm, tools.toolbox, settings()))
    assert update["counters"]["retries_transient"] == 3
    assert update["stop_reason"] == "API error: Request timed out."


def test_rate_limit_that_never_clears_stops_the_investigation():
    tools = FakeTools()
    llm = FakeLLM([rate_limited()] * 7)
    update = run(g.investigate(triaged(tools), llm, tools.toolbox, settings()))
    assert update["counters"]["retries_429"] == 6
    assert update["stop_reason"].startswith("API error: Rate limit reached")


def test_rejected_reply_with_a_valid_call_is_rescued():
    tools = FakeTools()
    error = rejected('{"name": "query_metrics", "arguments": {"service": "svc-a"}}')
    update = run(g.investigate(triaged(tools), FakeLLM([error]), tools.toolbox, settings()))
    call = update["messages"][0].tool_calls[0]
    assert (call["name"], call["args"]["service"]) == ("query_metrics", "svc-a")
    assert update["counters"]["rescued_calls"] == 1 and update["counters"]["invalid_tool_calls"] == 1


def test_rejected_reply_naming_a_missing_tool_is_corrected_then_stops():
    tools = FakeTools()
    state = triaged(tools)
    bad = rejected('{"name": "query_everything", "arguments": {}}',
                   "attempted to call tool 'query_everything' which was not in request.tools")
    llm = FakeLLM([bad] * 4)
    for _ in range(3):
        update = run(g.investigate(state, llm, tools.toolbox, settings()))
        assert update["messages"][0].content.startswith("Your last reply was rejected by the API")
        state = apply(state, update)
    update = run(g.investigate(state, llm, tools.toolbox, settings()))
    assert update["stop_reason"].startswith("API error")


def test_action_tool_in_a_rejected_reply_is_not_rescued():
    tools = FakeTools()
    error = rejected('{"name": "restart_service", "arguments": {"service": "svc-a"}}')
    update = run(g.investigate(triaged(tools), FakeLLM([error]), tools.toolbox, settings()))
    assert not update["messages"][0].tool_calls if isinstance(update["messages"][0], AIMessage) else True
    assert update["counters"]["rescued_calls"] == 0


def test_token_budget_stops_before_calling_the_llm():
    tools = FakeTools()
    llm = FakeLLM([])
    update = run(g.investigate(triaged(tools, tokens=5000), llm, tools.toolbox,
                               settings(token_budget=5000)))
    assert update == {"stop_reason": "token budget reached (5000 of 5000)"}
    assert llm.seen == []


# ---------- act ----------

def test_act_runs_the_call_without_the_hypothesis_and_records_it():
    tools = FakeTools()
    state = apply(triaged(tools), {"messages": [ai_call("query_metrics", "svc-a errors are up",
                                                       service="svc-a", metric="error_rate")]})
    update = run(g.act(state, tools.toolbox, settings()))
    assert tools.calls[-1] == ("query_metrics", {"service": "svc-a", "metric": "error_rate"})
    reply = update["messages"][0]
    assert isinstance(reply, ToolMessage) and reply.tool_call_id == "c1" and "verdict" in reply.content
    record = update["tool_history"][-1]
    assert record["args"] == {"metric": "error_rate", "minutes": 30, "service": "svc-a"}
    assert (record["hypothesis"], record["phase"], record["outcome"]) == (
        "svc-a errors are up", "investigate", "ok")
    assert update["hypotheses"] == [{"text": "svc-a errors are up", "status": "open", "evidence": []}]
    assert g.after_act(apply(state, update)) == "investigate"


def test_call_without_hypothesis_is_refused_and_not_run():
    tools = FakeTools()
    state = apply(triaged(tools), {"messages": [ai_call("query_metrics", None, service="svc-a")]})
    update = run(g.act(state, tools.toolbox, settings()))
    assert len(tools.calls) == 2  # only triage's
    assert update["messages"][0].content.startswith("Refused: state the guess")
    assert update["counters"]["missing_hypothesis"] == 1


def test_repeat_of_a_triage_call_returns_the_earlier_result():
    tools = FakeTools()
    # get_recent_changes() with no args is the same call triage made (default 120 min)
    state = triaged(tools)
    state = apply(state, {"messages": [ai_call("get_recent_changes")]})
    update = run(g.act(state, tools.toolbox, settings()))
    reply = update["messages"][0].content
    assert reply.startswith("Already called with these arguments, so it was not run again")
    assert state["triage"]["get_recent_changes"] in reply
    assert update["counters"]["repeats_refused"] == 1
    assert update["tool_history"][-1]["outcome"].startswith("refused: repeat")
    assert len(tools.calls) == 2  # not run again


def test_repeat_of_an_older_call_returns_its_result_even_after_it_left_the_context():
    tools = FakeTools()
    state = apply(triaged(tools), {"messages": [ai_call("query_metrics", service="svc-a")]})
    state = apply(state, run(g.act(state, tools.toolbox, settings())))
    first = state["messages"][-1].content
    state = apply(state, {"messages": [ai_call("query_metrics", "again", "c2", service="svc-a")]})
    update = run(g.act(state, tools.toolbox, settings()))
    assert first in update["messages"][0].content
    assert len(tools.calls) == 3


def test_repeats_spread_between_new_calls_do_not_stop_the_investigation():
    tools = FakeTools()
    state = triaged(tools)
    for i, service in enumerate(("svc-a", "svc-b", "svc-c")):
        repeat = ai_call("get_recent_changes", "again", f"r{i}")
        new = ai_call("query_metrics", "new", f"n{i}", service=service)
        both = repeat.model_copy(update={"tool_calls": repeat.tool_calls + new.tool_calls})
        state = apply(state, {"messages": [both]})
        state = apply(state, run(g.act(state, tools.toolbox, settings(max_repeats=3))))
    assert state["counters"]["repeats_refused"] == 3
    assert not state.get("stop_reason")
    assert state["idle_rounds"] == 0


def test_repeat_with_blank_arguments_is_still_a_repeat():
    tools = FakeTools()
    state = apply(triaged(tools), {"messages": [ai_call("query_metrics", service="svc-a")]})
    state = apply(state, run(g.act(state, tools.toolbox, settings())))
    state = apply(state, {"messages": [ai_call("query_metrics", "again", "c2", service=" svc-a ",
                                               metric="", minutes=30)]})
    update = run(g.act(state, tools.toolbox, settings()))
    assert update["counters"]["repeats_refused"] == 1
    assert len(tools.calls) == 3


def test_action_tools_are_refused_during_investigation():
    tools = FakeTools()  # the toolbox HAS the action tools
    state = apply(triaged(tools), {"messages": [ai_call("restart_service", service="svc-a"),
                                                ]})
    update = run(g.act(state, tools.toolbox, settings()))
    assert ("restart_service", {"service": "svc-a"}) not in tools.calls
    assert update["messages"][0].content.startswith("Refused: not available while investigating")
    assert update["counters"]["action_calls_refused"] == 1


def test_tool_call_limit():
    tools = FakeTools()
    state = triaged(tools)
    for i in range(12):
        state = apply(state, {"messages": [ai_call("query_metrics", f"guess {i}", f"c{i}",
                                                   service=f"svc-{i}")]})
        state = apply(state, run(g.act(state, tools.toolbox, settings())))
    assert not state.get("stop_reason")  # the last allowed call still gets a step to conclude from
    assert g.after_act(state) == "investigate"
    state = apply(state, {"messages": [ai_call("get_traces", "one more", "c99", service="svc-a")]})
    update = run(g.act(state, tools.toolbox, settings()))
    assert update["messages"][0].content.startswith("Refused: tool-call limit (12) reached")
    assert update["stop_reason"] == "tool-call limit reached (12)"
    assert g.after_act(apply(state, update)) == "conclude"
    assert len(tools.calls) == 2 + 12


def test_agent_can_conclude_after_its_last_allowed_call():
    tools = FakeTools()
    s = settings(max_tool_calls=1)
    llm = FakeLLM([ai_call("query_metrics", "guess", "c1", service="svc-a"),
                   ai_text("LIKELY CAUSE: svc-a is broken")])
    state = triaged(tools)
    state = apply(state, run(g.investigate(state, llm, tools.toolbox, s)))
    state = apply(state, run(g.act(state, tools.toolbox, s)))
    state = apply(state, run(g.investigate(state, llm, tools.toolbox, s)))
    assert state["stop_reason"] == "agent finished"
    assert "last step" not in str(llm.seen[0][-1].content)
    assert "last step: all 1 tool calls are used" in llm.seen[1][-1].content
    # the notice is for that step only, it is not kept in the history
    assert not any("last step" in str(m.content) for m in state["messages"])


def test_noting_a_hypothesis_after_the_last_call_does_not_end_the_run():
    tools = FakeTools()
    s = settings(max_tool_calls=1)
    state = triaged(tools)
    state = apply(state, {"messages": [ai_call("query_metrics", "guess", "c1", service="svc-a")]})
    state = apply(state, run(g.act(state, tools.toolbox, s)))
    state = apply(state, {"messages": [ai_call("update_hypothesis", None, "c2", text="guess",
                                               status="confirmed", evidence="errors")]})
    assert not run(g.act(state, tools.toolbox, s)).get("stop_reason")


def test_last_step_is_announced_before_the_token_budget_runs_out():
    tools = FakeTools()
    s = settings(token_budget=5000)
    state = triaged(tools)
    state = apply(state, {"messages": [ai_call("query_metrics", "guess", "c1", service="svc-a")]})
    # the last step used 100 tokens
    assert g.last_step_reason(state | {"tokens": 4899}, s) is None
    assert "token budget" in g.last_step_reason(state | {"tokens": 4900}, s)
    # the hard stop is unchanged
    assert g.limit_reached({"tokens": 5000}, s) == "token budget reached (5000 of 5000)"


def test_update_hypothesis_is_free_and_tracks_status_and_evidence():
    tools = FakeTools()
    state = apply(triaged(tools), {"messages": [ai_call("query_metrics", "svc-a is slow", service="svc-a")]})
    state = apply(state, run(g.act(state, tools.toolbox, settings())))
    state = apply(state, {"messages": [ai_call("update_hypothesis", None, "u1", text="SVC-A is slow",
                                               status="rejected", evidence="latency verdict normal")]})
    update = run(g.act(state, tools.toolbox, settings()))
    assert update["hypotheses"] == [{"text": "svc-a is slow", "status": "rejected",
                                     "evidence": ["latency verdict normal"]}]
    assert update["messages"][0].content == "noted: [rejected] svc-a is slow"
    assert len(tools.calls) == 3


def test_tool_error_is_reported_to_the_llm():
    tools = FakeTools({"get_traces": RuntimeError("jaeger unreachable")})
    state = apply(triaged(tools), {"messages": [ai_call("get_traces", service="svc-a")]})
    update = run(g.act(state, tools.toolbox, settings()))
    assert update["messages"][0].content == "error: jaeger unreachable"
    assert update["tool_history"][-1]["outcome"] == "error: jaeger unreachable"


# ---------- conclude ----------

def test_conclude_uses_json_schema_with_history_and_hypotheses():
    tools = FakeTools()
    state = triaged(tools, hypotheses=[{"text": "svc-a is slow", "status": "rejected",
                                        "evidence": ["p95 normal"]}])
    llm = FakeLLM(structured=[NO_PROBLEM])
    update = run(g.conclude(state, llm, settings()))
    assert update["finding"] == NO_PROBLEM.model_dump()
    schema, method, messages = llm.structured_seen[0]
    assert (schema, method) == (Finding, "json_schema")
    assert messages[0] == state["messages"][0]           # the system prompt
    assert messages[1].content.startswith("ALERT: svc-a latency is high")
    assert "[rejected] svc-a is slow (evidence: p95 normal)" in messages[-1].content
    assert update["tokens"] == 50


def test_conclude_retries_then_falls_back_to_inconclusive():
    tools = FakeTools()
    llm = FakeLLM(structured=[rejected("{}", "tool call validation failed"), None,
                              Finding(likely_cause=" ", service="none", confidence="low", evidence=[])])
    update = run(g.conclude(triaged(tools), llm, settings()))
    assert update["finding"]["likely_cause"] == "INCONCLUSIVE"
    assert update["finding"]["evidence"] == ["agent failed to produce a conclusion"]
    assert update["counters"]["phase2_failures"] == 3


def test_conclude_survives_rate_limits():
    tools = FakeTools()
    llm = FakeLLM(structured=[rate_limited(), NO_PROBLEM])
    update = run(g.conclude(triaged(tools), llm, settings()))
    assert update["finding"]["likely_cause"] == "NO PROBLEM FOUND"
    assert update["counters"]["retries_429"] == 1 and update["counters"]["phase2_failures"] == 0


# ---------- whole graph ----------

def test_graph_end_to_end_with_fakes():
    tools = FakeTools()
    llm = FakeLLM(
        replies=[ai_call("query_metrics", "svc-a latency is really up", service="svc-a"),
                 ai_text("", reasoning="nothing"),           # empty: nudged
                 ai_text("LIKELY CAUSE: NO PROBLEM FOUND")],
        structured=[NO_PROBLEM],
    )
    graph = g.build_graph(llm, tools.toolbox, settings(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t1"}}
    final = run(graph.ainvoke({"alert": "ALERT: svc-a latency is high", "run_id": "r1"}, config))
    assert final["finding"]["likely_cause"] == "NO PROBLEM FOUND"
    assert final["counters"]["nudges"] == 1 and final["counters"]["empty_endings"] == 1
    assert [r["tool"] for r in final["tool_history"]] == [
        "get_service_health", "get_recent_changes", "query_metrics"]
    assert final["stop_reason"] == "agent finished"
    assert final["tokens"] == 300 + 50
    assert json.dumps(final["finding"])  # plain data, storable by a checkpointer


def test_conclude_sends_the_history_as_text_without_tool_calls():
    tools = FakeTools()
    state = triaged(tools)
    state = apply(state, {"messages": [ai_call("query_metrics", "svc-a is slow", service="svc-a")]})
    state = apply(state, run(g.act(state, tools.toolbox, settings())))
    llm = FakeLLM(structured=[NO_PROBLEM])
    run(g.conclude(state, llm, settings()))
    messages = llm.structured_seen[0][2]
    assert [type(m).__name__ for m in messages] == ["SystemMessage", "HumanMessage", "HumanMessage"]
    body = messages[1].content
    assert '[call] query_metrics({"service": "svc-a"})  checking: svc-a is slow' in body
    assert "[result of query_metrics]" in body and "verdict" in body


def test_daily_limit_is_not_retried():
    tools = FakeTools()
    daily = rate_limited("7m12s")
    daily.message = "Rate limit reached on tokens per day (TPD): Limit 200000"
    daily.args = (daily.message,)
    llm = FakeLLM([daily, ai_text("never reached")])
    update = run(g.investigate(triaged(tools), llm, tools.toolbox, settings()))
    assert update["stop_reason"].startswith("API error: Rate limit reached on tokens per day")
    assert update["counters"]["retries_429"] == 0 and no_sleep.waits == []
    llm2 = FakeLLM(structured=[daily, NO_PROBLEM])
    out = run(g.conclude(triaged(tools), llm2, settings()))
    assert out["finding"]["likely_cause"] == "INCONCLUSIVE"   # stopped, did not burn retries
    assert out["counters"]["phase2_failures"] == 1 and len(llm2.structured) == 1


# ---------- context window, local-model errors, service names ----------

def test_investigate_sends_only_recent_rounds():
    tools = FakeTools()
    state = triaged(tools)
    s = settings()
    s.keep_rounds = 2
    llm = FakeLLM([ai_call("query_metrics", service=f"svc-{i}", call_id=f"c{i}") for i in range(4)]
                  + [ai_text("LIKELY CAUSE: NO PROBLEM FOUND")])
    for _ in range(4):
        state = apply(state, run(g.investigate(state, llm, tools.toolbox, s)))
        state = apply(state, run(g.act(state, tools.toolbox, s)))
    run(g.investigate(state, llm, tools.toolbox, s))
    last = llm.seen[-1]
    assert len(state["messages"]) == 2 + 4 * 2           # the state keeps everything
    assert len(last) == 2 + 1 + 2 * 2                    # head + summary + 2 rounds
    assert "4 of 12 tool calls used" in last[2].content
    assert '"service": "svc-0"' in last[2].content       # older call, digested


def test_context_near_limit_is_counted():
    tools = FakeTools()
    state = triaged(tools)
    s = settings()
    s.context_limit = 100
    update = run(g.investigate(state, FakeLLM([ai_call("get_traces", service="svc-a")]), tools.toolbox, s))
    assert update["counters"]["context_near_limit"] == 1  # 90 input tokens of 100


def test_local_model_down_stops_the_investigation():
    from ollama import ResponseError

    tools = FakeTools()
    state = triaged(tools)
    llm = FakeLLM([ResponseError("model runner has unexpectedly stopped", 500)])
    update = run(g.investigate(state, llm, tools.toolbox, settings()))
    assert update["stop_reason"].startswith("API error: model runner has unexpectedly stopped")


def test_finding_service_name_is_normalised():
    health = json.dumps({"unusual": [{"service": "svc-a"}], "normal": ["svc-b"]})
    tools = FakeTools({"get_service_health": health})
    state = triaged(tools)
    found = Finding(likely_cause="svc-a is failing", service="Service SVC-A", confidence="high",
                    evidence=["errors start in svc-a"])
    update = run(g.conclude(state, FakeLLM(structured=[found]), settings()))
    assert update["finding"]["service"] == "svc-a"


# ---------- safety limits ----------

def test_step_limit_stops_before_calling_the_llm():
    tools = FakeTools()
    llm = FakeLLM([])
    update = run(g.investigate(triaged(tools, steps=5), llm, tools.toolbox,
                               settings(max_llm_steps=5)))
    assert update == {"stop_reason": "step limit reached (5 of 5 LLM steps)"}
    assert llm.seen == []


def test_cost_budget_stops_before_calling_the_llm():
    tools = FakeTools()
    llm = FakeLLM([])
    state = triaged(tools, usage={"cost_usd": 0.3})
    update = run(g.investigate(state, llm, tools.toolbox, settings(cost_budget_usd=0.25)))
    assert update == {"stop_reason": "cost budget reached ($0.3000 of $0.25)"}
    assert llm.seen == []
    # 0 means no cost limit
    update = run(g.investigate(state, FakeLLM([ai_text("DONE")]), tools.toolbox,
                               settings(cost_budget_usd=0)))
    assert update["stop_reason"] == "agent finished"


def test_time_limit_counts_from_the_start_of_the_run():
    from datetime import UTC, datetime
    state = {"started_at": "2026-12-15T10:00:00Z"}
    now = datetime(2026, 12, 15, 10, 21, tzinfo=UTC)
    assert g.limit_reached(state, settings(max_minutes=20), now) == "time limit reached (21 of 20 min)"
    assert g.limit_reached(state, settings(max_minutes=30), now) is None
    assert g.limit_reached(state, settings(max_minutes=0), now) is None


def test_investigate_adds_usage_and_cost_for_a_priced_model():
    tools = FakeTools()
    reply = ai_call("get_service_health")
    reply.usage_metadata = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
                            "input_token_details": {"cache_read": 400}}
    update = run(g.investigate(triaged(tools), FakeLLM([reply]), tools.toolbox,
                               settings(model="ollama:qwen3:8b")))
    assert update["usage"] == {"llm_calls": 1, "input": 600, "cached": 400, "output": 100,
                               "cost_usd": 0.0}


def test_near_repeat_with_only_the_window_changed_is_refused():
    tools = FakeTools()
    state = triaged(tools)
    for i, minutes in enumerate((30, 60, 90)):
        state = apply(state, {"messages": [ai_call("query_metrics", "guess", f"c{i}",
                                                   service="svc-a", minutes=minutes)]})
        update = run(g.act(state, tools.toolbox, settings()))
        state = apply(state, update)
    assert len(tools.calls) == 2 + 2   # 30 and 60 ran; 90 refused
    assert update["messages"][0].content.startswith(
        "Refused: already looked at this 2 times with only the time window changed")
    assert state["counters"]["near_repeats_refused"] == 1


def test_repeating_refused_calls_stops_the_investigation():
    tools = FakeTools()
    state = triaged(tools)
    for i in range(3):
        state = apply(state, {"messages": [ai_call("get_recent_changes", "again", f"c{i}")]})
        state = apply(state, run(g.act(state, tools.toolbox, settings(max_repeats=3))))
    assert state["stop_reason"] == ("stopped: the agent kept asking for calls it had already made "
                                    "(3 rounds in a row with nothing new)")
    assert g.after_act(state) == "conclude"
