"""CLI: investigate an alert with the LangGraph agent.

    uv run python -m agent.run "ALERT: ..." [--thread-id ID] [--approval cli|web|auto]
    uv run python -m agent.run --thread-id ID        # resume a paused or killed run

A proposed fix waits for a person's approval:
  --approval cli (default)  answer y/N at the prompt (--approver NAME is recorded)
  --approval web            answer on the web page (uv run python -m agent.web); no answer
                            within --approval-timeout minutes counts as a rejection
  --approval auto           TESTS ONLY: approved and recorded as 'auto-approved (test)'
                            (--auto-approve is the same)
Runs are checkpointed in Postgres: a run that crashed or was killed continues from
its last completed step when started again with the same --thread-id (a run
waiting for approval asks again, or picks up the web decision).

Safety limits, cost and dry run: see Settings in agent/graph.py (AGENT_MAX_STEPS,
AGENT_TOKEN_BUDGET, AGENT_COST_BUDGET_USD, AGENT_MAX_MINUTES, AGENT_DRY_RUN).
Langfuse tracing: agent/tracing.py (on when LANGFUSE_* keys are set).
"""
import argparse
import asyncio
import getpass
import json
import os
import sys
import time
import uuid
import warnings
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent import tracing
from agent.approvals import (
    MemoryApprovals,
    PostgresApprovals,
    as_answer,
    wait_for_decision,
)
from agent.graph import Settings, build_graph
from agent.llm import (
    make_model,
    model_id,
    model_options,
    num_ctx,
    provider,
    structured_method,
)
from agent.report import DB_URL, PostgresReports
from agent.runlog import append_run, run_record
from agent.sysmon import MemorySampler, ollama_loaded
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


AUTO_APPROVER = "auto-approved (test)"
APPROVAL_URL = os.getenv("APPROVAL_URL", "http://127.0.0.1:8765")


def approval_mode(args: argparse.Namespace) -> str:
    if getattr(args, "auto_approve", False):
        return "auto"
    return getattr(args, "approval", None) or "cli"


@dataclass
class RunContext:
    """What answering an approval needs beyond the request itself."""
    thread_id: str = ""
    run_id: str = ""
    approvals: object = None            # PostgresApprovals or MemoryApprovals (web mode)
    timeout_s: float = 3600
    poll_s: float = 2.0
    sleep: object = asyncio.sleep


async def answer_interrupt(interrupt, args: argparse.Namespace, ctx: RunContext | None) -> dict:
    """The person's answer to an approval interrupt, from the prompt or the web page."""
    if approval_mode(args) != "web":
        return ask_approval(interrupt.value, args)
    show_request(interrupt.value)
    request = interrupt.value
    row = ctx.approvals.create(interrupt.id, ctx.thread_id, ctx.run_id, request.get("alert", ""),
                               request)
    if row["status"] == "pending":
        print(f"waiting for a decision at {APPROVAL_URL}/approvals/{row['id']} "
              f"(up to {ctx.timeout_s / 60:g} min; no answer = rejected). "
              f"Start the page with: uv run python -m agent.web")
    row = await wait_for_decision(ctx.approvals, row["id"], ctx.timeout_s, ctx.poll_s, ctx.sleep)
    print(f"decision: {row['status']} by {row['approver']}"
          + (f" ({row['comment']})" if row.get("comment") else ""))
    return as_answer(row)


def show_request(request: dict) -> None:
    finding, action = request["finding"], request["proposed_action"]
    print("\n=== APPROVAL NEEDED ===")
    print(f"likely cause: {finding['likely_cause']}")
    print(f"service: {finding['service']} | confidence: {finding['confidence']}")
    print("evidence:")
    for e in finding.get("evidence", []):
        print(f"  - {e}")
    print(f"proposed action: {action['action']}({action['target']})")
    print(f"reason: {action['reason']}")


def ask_approval(request: dict, args: argparse.Namespace, prompt=input) -> dict:
    """Show the finding, its evidence and the proposed action; get approve/reject."""
    show_request(request)
    at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if approval_mode(args) == "auto":
        print(f"decision: approve ({AUTO_APPROVER})")
        return {"decision": "approve", "approver": AUTO_APPROVER, "at": at}
    answer = prompt("Approve this action? [y/N]: ").strip().lower()
    approver = args.approver or getpass.getuser()
    return {"decision": "approve" if answer in ("y", "yes") else "reject", "approver": approver,
            "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}


def pending_interrupts(snapshot) -> list:
    return [i for task in snapshot.tasks for i in task.interrupts]


@asynccontextmanager
async def open_checkpointer(kind: str):
    """Postgres (default): survives a killed process. memory: for quick experiments."""
    if kind == "memory":
        yield InMemorySaver()
        return
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with AsyncPostgresSaver.from_conn_string(DB_URL) as saver:
        await saver.setup()  # creates its tables the first time; harmless after
        yield saver


FINISHED = object()


async def first_payload(graph, config: dict, args: argparse.Namespace, run_id: str,
                        ctx: RunContext | None = None):
    """What to send first: a new run's input, a resume command, or FINISHED."""
    snapshot = await graph.aget_state(config)
    thread = config["configurable"]["thread_id"]
    if not snapshot.values:
        if not args.alert:
            raise SystemExit(f"no run with thread id {thread}; give an alert to start one")
        return {"alert": args.alert, "run_id": run_id, "thread_id": thread}
    if args.alert and args.alert != snapshot.values.get("alert"):
        print(f"(thread {thread} already has an alert; ignoring the new one)")
    waiting = pending_interrupts(snapshot)
    if waiting:
        print(f"=== RESUMING thread {thread} at: {', '.join(snapshot.next)} ===")
        return Command(resume=await answer_interrupt(waiting[0], args, ctx))
    if snapshot.next:
        print(f"=== RESUMING thread {thread} at: {', '.join(snapshot.next)} ===")
        return None  # continue from the last checkpoint
    print(f"thread {thread} already finished; report: {snapshot.values.get('report')}")
    return FINISHED


async def drive(graph, config: dict, payload, args: argparse.Namespace,
                ctx: RunContext | None = None) -> dict:
    """Run until the graph ends, answering approval interrupts on the way."""
    while True:
        async for chunk in graph.astream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node != "__interrupt__":
                    show(node, update if isinstance(update, dict) else {})
        snapshot = await graph.aget_state(config)
        waiting = pending_interrupts(snapshot)
        if not waiting:
            return snapshot.values
        payload = Command(resume=await answer_interrupt(waiting[0], args, ctx))


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("alert", nargs="?", help="the alert text (not needed to resume a thread)")
    p.add_argument("--thread-id", help="resume or name a run (default: a new id)")
    p.add_argument("--approval", choices=["cli", "web", "auto"], default="cli",
                   help="how a person approves a fix (auto: TESTS ONLY)")
    p.add_argument("--auto-approve", action="store_true",
                   help="TESTS ONLY: same as --approval auto")
    p.add_argument("--approval-timeout", type=float, default=60,
                   help="web approval: minutes to wait before treating it as rejected")
    p.add_argument("--approver", help="name recorded as approver (default: your login name)")
    p.add_argument("--checkpointer", choices=["postgres", "memory"], default="postgres")
    args = p.parse_args(argv)
    if not args.alert and not args.thread_id:
        p.error("give an alert, or --thread-id to resume a run")
    return args


async def main(argv=None) -> dict:
    args = parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # progress shows at once, even into a file
    load_dotenv()
    model, options = model_id(), model_options()
    llm = make_model()
    run_id = uuid.uuid4().hex[:12]
    thread_id = args.thread_id or run_id
    trace = tracing.start(thread_id, run_id, model)
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 200, **trace.config}
    settings = Settings(model=model, structured_method=structured_method(),
                        report_store=PostgresReports(), context_limit=num_ctx())
    ctx = RunContext(thread_id=thread_id, run_id=run_id, timeout_s=args.approval_timeout * 60,
                     approvals=(MemoryApprovals() if args.checkpointer == "memory"
                                else PostgresApprovals()))
    started = time.monotonic()
    print(f"model: {model} {json.dumps(options)} | thread: {thread_id} | "
          f"approval: {approval_mode(args)} | keep rounds: {settings.keep_rounds}")
    print(f"limits: {settings.max_tool_calls} tool calls, {settings.max_llm_steps} LLM steps, "
          f"{settings.token_budget} tokens, ${settings.cost_budget_usd:g}, "
          f"{settings.max_minutes:g} min | dry run: {settings.dry_run} | "
          f"tracing: {'Langfuse' if trace.enabled else 'off'}")

    loaded = []
    with MemorySampler() as memory:
        async with MCPAdapter(SERVERS) as adapter, open_checkpointer(args.checkpointer) as saver:
            tools = Toolbox.from_langchain(await adapter.list_tools())
            graph = build_graph(llm, tools, settings, checkpointer=saver)
            try:
                payload = await first_payload(graph, config, args, run_id, ctx)
                if payload is FINISHED:
                    return (await graph.aget_state(config)).values
                resumed = not isinstance(payload, dict)
                state = await drive(graph, config, payload, args, ctx)
            finally:
                trace.flush()
            if provider() == "ollama":
                loaded = ollama_loaded()  # while the model is still in memory

    duration = time.monotonic() - started
    record = run_record(state, thread_id=thread_id, model=model, duration_s=duration, finished=True)
    record["resumed"] = resumed
    record["model_options"] = options
    record["trace_url"] = trace.trace_url()
    record["session_url"] = trace.session_url(thread_id)
    trace.score_run(thread_id, record.get("usage") or {}, state.get("stop_reason"))
    trace.flush()
    record["memory"] = memory.result() | ({"ollama_loaded": loaded} if loaded else {})
    append_run(record)
    c = record["counters"]
    mem = record["memory"]
    if state.get("report"):
        print(f"report: {state['report']['path']} (db id {state['report']['db_id']})")
    print(f"--- tool calls: {record['tool_calls']} | tokens: {record['tokens']} | "
          f"duration: {duration:.0f} s | empty endings: {c.get('empty_endings', 0)} | "
          f"nudges: {c.get('nudges', 0)} | rescued: {c.get('rescued_calls', 0)} | "
          f"429 retries: {c.get('retries_429', 0)} | "
          f"timeout/server retries: {c.get('retries_transient', 0)} | phase-2 failures: {c.get('phase2_failures', 0)} | "
          f"context near limit: {c.get('context_near_limit', 0)} ---")
    usage = record.get("usage") or {}
    print(f"--- cost: ${usage.get('cost_usd', 0):.4f} | input {usage.get('input', 0)} | "
          f"cached {usage.get('cached', 0)} | output {usage.get('output', 0)} | "
          f"stop: {state.get('stop_reason')} ---")
    if record["trace_url"]:
        print(f"--- trace: {record['trace_url']} ---")
    if record["session_url"]:
        print(f"--- session (all traces of this run): {record['session_url']} ---")
    if mem.get("available"):
        print(f"--- memory: peak pressure {mem['peak_pressure']} | lowest free {mem['min_free_pct']}% | "
              f"max swap used {mem['max_swap_used_mb']} MB | swapouts {mem.get('swapouts_during_run')} ---")
    return state


if __name__ == "__main__":
    asyncio.run(main())
