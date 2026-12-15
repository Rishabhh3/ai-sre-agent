"""CLI: investigate an alert with the LangGraph agent.

    uv run python -m agent.run "ALERT: ..." [--thread-id ID]
"""
import argparse
import asyncio
import json
import time
import uuid
import warnings

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.graph import Settings, build_graph
from agent.llm import make_model, model_name, structured_method
from agent.runlog import append_run, run_record
from agent.tools import Toolbox

warnings.filterwarnings("ignore", message=".*langchain.mcp.*is in beta")
from langchain.mcp import MCPAdapter

SERVERS = {"mcpServers": {"sre": {"command": "uv", "args": ["run", "python", "-m", "tools.server"]}}}


def show(node: str, update: dict) -> None:
    """Print what each node did, as it happens (the full record of a run)."""
    if not update:
        return
    if node == "triage":
        print("=== TRIAGE ===")
        for name, text in (update.get("triage") or {}).items():
            print(f"--- {name} ---\n{text}")
    elif node == "investigate":
        for m in update.get("messages", []):
            if isinstance(m, AIMessage):
                reasoning = m.additional_kwargs.get("reasoning_content")
                if reasoning:
                    print(f"--- reasoning ---\n{reasoning}")
                if str(m.content).strip():
                    print(f"--- agent ---\n{m.content}")
                for tc in m.tool_calls:
                    print(f">>> {tc['name']}({json.dumps(tc['args'])})")
            elif isinstance(m, HumanMessage):
                print(f"--- sent to agent ---\n{m.content}")
        if update.get("stop_reason"):
            print(f"=== investigation ended: {update['stop_reason']} ===")
    elif node == "act":
        for m in update.get("messages", []):
            if isinstance(m, ToolMessage):
                print(f"<<< {m.name}\n{m.content}")
        if update.get("stop_reason"):
            print(f"=== investigation ended: {update['stop_reason']} ===")
    elif node == "conclude":
        print("=== FINDING ===")
        print(json.dumps(update.get("finding"), indent=2))
    else:
        for key in ("proposed_action", "approval", "action_result", "verification", "report"):
            if key in update:
                print(f"=== {node}: {key} ===\n{json.dumps(update[key], indent=2, default=str)}")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("alert")
    p.add_argument("--thread-id", help="resume or name a run (default: a new id)")
    return p.parse_args(argv)


async def main(argv=None) -> dict:
    args = parse_args(argv)
    load_dotenv()
    model = model_name()
    llm = make_model()
    run_id = uuid.uuid4().hex[:12]
    thread_id = args.thread_id or run_id
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 200}
    settings = Settings(structured_method=structured_method(model))
    started = time.monotonic()
    print(f"model: {model} | thread: {thread_id} | token budget: {settings.token_budget}")

    async with MCPAdapter(SERVERS) as adapter:
        tools = Toolbox.from_langchain(await adapter.list_tools())
        graph = build_graph(llm, tools, settings, checkpointer=InMemorySaver())
        async for chunk in graph.astream({"alert": args.alert, "run_id": run_id}, config,
                                         stream_mode="updates"):
            for node, update in chunk.items():
                show(node, update)
        state = (await graph.aget_state(config)).values

    duration = time.monotonic() - started
    record = run_record(state, thread_id=thread_id, model=model, duration_s=duration, finished=True)
    append_run(record)
    c = record["counters"]
    print(f"--- tool calls: {record['tool_calls']} | tokens: {record['tokens']} | "
          f"duration: {duration:.0f} s | empty endings: {c.get('empty_endings', 0)} | "
          f"nudges: {c.get('nudges', 0)} | rescued: {c.get('rescued_calls', 0)} | "
          f"429 retries: {c.get('retries_429', 0)} | phase-2 failures: {c.get('phase2_failures', 0)} ---")
    return state


if __name__ == "__main__":
    asyncio.run(main())
