"""First agent: Groq LLM + our MCP tools, using LangChain's ready-made agent loop.

Two phases, because some models (gpt-oss-120b on Groq) sometimes end the tool loop
with an empty message, and a forced "Finding" tool call then fails with a 400:
  1. investigate: the agent loop with the MCP tools, free-text answer;
  2. conclude: one structured-output call on the whole history -> Finding.
"""
import asyncio
import os
import sys
from typing import Literal

import groq
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from tools.config import PROJECT

load_dotenv()


class Finding(BaseModel):
    """Final conclusion of the investigation. Submit this when you are done."""
    likely_cause: str = Field(description="One sentence, or 'INCONCLUSIVE', or 'NO PROBLEM FOUND'")
    service: str = Field(description="Service where the ROOT CAUSE is (not where the alert fired), or 'none'")
    confidence: Literal["high", "medium", "low"]
    evidence: list[str] = Field(description="Facts copied from tool results")


# Start our MCP server the same way that worked in the Inspector. The MCP client passes on
# only a few basic variables (PATH, HOME...), so the project setting is handed over explicitly.
SERVERS = {
    "mcpServers": {
        "sre": {"command": "uv", "args": ["run", "python", "-m", "tools.server"],
                "env": {"OTEL_DEMO_PROJECT": PROJECT}},
    }
}

DEFAULT_MODEL = "openai/gpt-oss-120b"
STEP_LIMIT = 20          # graph steps in phase 1, nudges included (hard limit)
MAX_NUDGES = 2           # times phase 1 is resumed after an empty answer
NUDGE = ("Continue the investigation: call your next tool, or say DONE if the "
         "evidence is clear.")
CONCLUDE_RETRIES = 2     # extra attempts at the Finding after the first one
CONCLUDE_PROMPT = ("Investigation finished. Submit your Finding now based only on "
                   "the tool results above.")
FALLBACK = Finding(likely_cause="INCONCLUSIVE", service="none", confidence="low",
                   evidence=["agent failed to produce a conclusion"])

# Groq takes reasoning_effort only for some models, each with its own values.
# (model name prefix, allowed values, default)
REASONING = [
    ("openai/gpt-oss", {"low", "medium", "high"}, "medium"),
    ("qwen/qwen3", {"none", "default"}, "default"),
]

SYSTEM_PROMPT = """You are an on-call engineer investigating an alert in a microservice online shop.
Alerts can be false alarms. Find out what is really happening; do not explain the alert at any cost.

Tools, roughly in this order:
1. get_service_health: always first. Restarts and crash clues are the strongest evidence.
2. query_metrics: confirm the alert's symptom is real and find when it started.
3. get_traces: find where errors or slowness START (the origin), not where they show up.
4. search_logs: read what the errors say. NEW patterns (not in the baseline) matter most.
5. get_recent_changes: compare change times with when symptoms started.
   A change on its own is NOT evidence.
6. run_safe_command: only for things the others cannot show (disk space, config, startup output).

Rules:
- Before each call, state in one line the guess you are checking.
- Do not repeat a call with the same inputs.
- Stop as soon as the evidence is clear. Fewer steps is better.
- Use exact service names from tool output.

Confidence:
- high: direct evidence in the blamed service (crash message, restarts, or errors starting there in traces) and the timing fits
- medium: indirect evidence only
- low: a guess, so answer INCONCLUSIVE instead

End with exactly this format:
LIKELY CAUSE: <one sentence>, or INCONCLUSIVE, or NO PROBLEM FOUND
SERVICE: <service where the ROOT CAUSE is, not where the alert fired>, or none
CONFIDENCE: high / medium / low
EVIDENCE:
- <fact copied from a tool result>
You can only look at the system. You cannot change anything."""


def reasoning_effort(model: str, wanted: str | None = None) -> str | None:
    """The reasoning_effort to send for this model, or None if it takes none."""
    for prefix, allowed, default in REASONING:
        if model.startswith(prefix):
            if wanted and wanted not in allowed:
                raise ValueError(f"AGENT_REASONING_EFFORT={wanted!r} is not valid for {model}; "
                                 f"use one of {sorted(allowed)}")
            return wanted or default
    return None


def make_model(name: str | None = None) -> ChatGroq:
    """ChatGroq for AGENT_MODEL (default openai/gpt-oss-120b)."""
    name = name or os.getenv("AGENT_MODEL") or DEFAULT_MODEL
    effort = reasoning_effort(name, os.getenv("AGENT_REASONING_EFFORT") or None)
    extra = {"reasoning_effort": effort} if effort else {}
    return ChatGroq(model=name, temperature=0, **extra)


def is_empty(msg: BaseMessage) -> bool:
    return isinstance(msg, AIMessage) and not msg.tool_calls and not str(msg.content).strip()


def show_empty_last_message(msgs: list[BaseMessage]) -> None:
    """Phase 1 ended on an empty answer: print what the model actually sent."""
    if not msgs or not is_empty(msgs[-1]):
        return
    last = msgs[-1]
    print("\n=== PHASE 1 ENDED WITH AN EMPTY MESSAGE ===")
    print(f"content: {last.content!r}")
    print(f"reasoning_content: {last.additional_kwargs.get('reasoning_content')!r}")
    print(f"finish_reason: {last.response_metadata.get('finish_reason')!r}")
    print(f"usage: {last.usage_metadata}")


async def investigate(model, tools, alert: str) -> list[BaseMessage]:
    """Phase 1: the tool loop, no response_format. Returns the message history.

    gpt-oss sometimes stops with an empty answer, its next tool call written only
    in its reasoning. Then the empty answer is replaced by NUDGE and the loop
    resumes, at most MAX_NUDGES times. Every step, and each nudge, counts against
    STEP_LIMIT. If the limit is hit or the API rejects a reply (e.g. a call to a
    tool that doesn't exist), the history so far still goes to phase 2.
    """
    agent = create_agent(model, tools, system_prompt=SYSTEM_PROMPT)
    msgs: list[BaseMessage] = [HumanMessage(alert)]
    steps_left, nudges = STEP_LIMIT, 0
    while True:
        # stream_mode="values" yields the input state, then one state per step; that
        # matches what each run uses of its recursion_limit (its start costs 1 step,
        # so a nudge counts as 1 step)
        steps = 0
        try:
            async for state in agent.astream(
                {"messages": msgs}, config={"recursion_limit": steps_left}, stream_mode="values",
            ):
                msgs, steps = state["messages"], steps + 1
        except GraphRecursionError:
            print(f"\n=== STEP LIMIT ({STEP_LIMIT}) REACHED: concluding from what was found ===")
            return msgs
        except groq.APIStatusError as e:
            print(f"\n=== PHASE 1 STOPPED BY AN API ERROR: concluding from what was found ===\n{e}")
            return msgs
        steps_left -= steps
        # a nudge needs room for its own step plus a model call, a tool call and an answer
        if not is_empty(msgs[-1]) or nudges >= MAX_NUDGES or steps_left < 4:
            return msgs
        show_empty_last_message(msgs)
        nudges += 1
        print(f"=== NUDGE {nudges}/{MAX_NUDGES}: resuming ({steps_left} steps left) ===")
        msgs = [*msgs[:-1], HumanMessage(NUDGE)]


async def conclude(model, msgs: list[BaseMessage]) -> tuple[Finding, list[AIMessage]]:
    """Phase 2: turn the history into a Finding. Returns (finding, raw model replies).

    Tries 1 + CONCLUDE_RETRIES times; falls back to an INCONCLUSIVE Finding.
    """
    history = list(msgs)
    while history and is_empty(history[-1]):  # an empty assistant turn helps nobody
        history.pop()
    prompt = [SystemMessage(SYSTEM_PROMPT), *history, HumanMessage(CONCLUDE_PROMPT)]
    structured = model.with_structured_output(Finding, include_raw=True)
    replies: list[AIMessage] = []
    for attempt in range(1, CONCLUDE_RETRIES + 2):
        try:
            out = await structured.ainvoke(prompt)
        except Exception as e:  # noqa: BLE001 - API errors (e.g. Groq 400) mean "try again"
            print(f"conclude attempt {attempt} failed: {type(e).__name__}: {str(e)[:300]}")
            continue
        if out.get("raw") is not None:
            replies.append(out["raw"])
        finding = out.get("parsed")
        if finding and finding.likely_cause.strip():
            return finding, replies
        print(f"conclude attempt {attempt} came back empty: {out.get('parsing_error')}")
    return FALLBACK, replies


def count_tool_calls(msgs: list[BaseMessage]) -> int:
    """Calls to our MCP tools (the Finding step is not a tool call)."""
    return sum(1 for m in msgs if m.type == "tool" and m.name != "Finding")


def count_tokens(msgs: list[BaseMessage]) -> int:
    return sum((getattr(m, "usage_metadata", None) or {}).get("total_tokens", 0) for m in msgs)


async def main(alert: str) -> Finding:
    model = make_model()
    print(f"model: {model.model_name} | reasoning_effort: {model.reasoning_effort}")
    async with MCPAdapter(SERVERS) as adapter:
        # read-only tools only: the server also offers action tools (restart, rollback)
        tools = [t for t in await adapter.list_tools()
                 if t.name not in ("restart_service", "rollback_change")]
        msgs = await investigate(model, tools, alert)

    for msg in msgs:
        msg.pretty_print()
    show_empty_last_message(msgs)

    finding, replies = await conclude(model, msgs)
    print("\n=== FINDING ===")
    print(finding.model_dump_json(indent=2))

    print(f"--- tool calls: {count_tool_calls(msgs)} | tokens: {count_tokens(msgs + replies)} "
          f"(investigate {count_tokens(msgs)}, conclude {count_tokens(replies)}) ---")
    return finding


if __name__ == "__main__":
    alert = sys.argv[1] if len(sys.argv) > 1 else "ALERT: checkout error rate is high"
    asyncio.run(main(alert))
