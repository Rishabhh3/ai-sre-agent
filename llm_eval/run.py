"""Replay recorded incidents to one model and grade every run.

    uv run python -m llm_eval.run --model deepseek:deepseek-v4-pro --thinking off --repeats 3
    uv run python -m llm_eval.run --model groq:openai/gpt-oss-120b --cases c05-ad-high-cpu

The model investigates each incident as it would live: the same graph, prompts, guards
and limits (agent/graph.py), with tools answered from the snapshot (llm_eval/snapshot.py)
and as a dry run: the proposed fix is approved automatically and never applied.
Each run is one JSON line in results/llm-eval/runs.jsonl; its full transcript goes to
results/llm-eval/transcripts/. With Langfuse configured, each run is traced (tags
llm-eval, the eval id and the case) and gets scores: passed, wrong_fix, grounded.

A run the provider's API cut short ("API error" as its stop reason) is replayed when the
eval is started again, up to MAX_ATTEMPTS times; after that its failure stands. Every
attempt stays in runs.jsonl, and the last one per case and repeat is the one counted.

--dataset replays the snapshots of another folder (default: datasets/incidents). An eval id
belongs to one folder, so results of different recordings are never mixed.

Runs of one model go one at a time (a local model, and free-tier rate limits, are
shared); run several models side by side as separate processes.
"""
import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

DATASET = Path("datasets/incidents")  # as in snapshot.py, imported only once the environment is set
RESULTS = Path("results/llm-eval")
RUNS = RESULTS / "runs.jsonl"
APPROVE = {"decision": "approve", "approver": "llm-eval (dry run)"}
MAX_ATTEMPTS = 3  # per case and repeat, for runs cut short by an API error


def _setup_env(args: argparse.Namespace) -> None:
    """The model is chosen through the same environment variables agent.run reads."""
    load_dotenv(".env")
    os.environ["AGENT_MODEL"] = args.model
    if args.thinking:
        os.environ["AGENT_THINKING"] = args.thinking
    if args.effort:
        os.environ["AGENT_REASONING_EFFORT"] = args.effort
    os.environ["AGENT_DRY_RUN"] = "on"


def label(model: str, options: dict) -> str:
    name = model.split(":", 1)[1]
    if "thinking" in options:
        name += "-think-" + ("on" if options["thinking"] else "off")
    if options.get("reasoning_effort") and "thinking" not in options:
        name += "-" + options["reasoning_effort"]
    return name.replace("/", "-").replace(":", "-")


async def replay_one(case, snapshot: dict, llm, settings_kw: dict, eval_id: str, model: str,
                     options: dict, repeat: int, attempt: int = 1, dataset: str = "") -> dict:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from agent import tracing
    from agent.graph import Settings, build_graph
    from llm_eval.grade import grade, groundedness, seen_text
    from llm_eval.snapshot import ReplayToolbox

    tools = ReplayToolbox(snapshot)
    notes: list[str] = []
    settings = Settings(**settings_kw, log=notes.append)
    run_id = uuid.uuid4().hex[:12]
    thread_id = f"llm-eval-{eval_id}-{label(model, options)}-{case.id}-r{repeat}"
    if attempt > 1:
        thread_id += f"-a{attempt}"  # its own trace, and its own judge verdict
    trace = tracing.start(thread_id, run_id, model, extra_tags=("llm-eval", eval_id, case.id))
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 200, **trace.config}
    graph = build_graph(llm, tools, settings, checkpointer=InMemorySaver())
    started = time.monotonic()
    payload = {"alert": snapshot["alert"], "run_id": run_id, "thread_id": thread_id}
    error = None
    try:
        while True:
            async for _ in graph.astream(payload, config, stream_mode="updates"):
                pass
            snap = await graph.aget_state(config)
            waiting = [i for t in snap.tasks for i in t.interrupts]
            if not waiting:
                break
            payload = Command(resume=APPROVE | {"at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")})
    except Exception as e:  # noqa: BLE001 - a crashed run is a result too
        error = f"{type(e).__name__}: {' '.join(str(e).split())[:300]}"
    seconds = time.monotonic() - started
    state = (await graph.aget_state(config)).values

    cause_id = (snapshot.get("meta") or {}).get("change_ids", {}).get("cause")
    result = grade(case, state, cause_id)
    if error:
        result["passed"] = False
        result["checks"]["completed"] = False
    finding = state.get("finding") or {}
    ground = groundedness(finding.get("evidence") or [], seen_text(state))
    history = state.get("tool_history") or []
    calls = [r for r in history if r.get("phase") == "investigate"
             and not str(r.get("outcome", "")).startswith("refused")]
    row = {
        "eval_id": eval_id, "dataset": dataset, "case": case.id,
        "repeat": repeat, "attempt": attempt, "model": model,
        "label": label(model, options), "options": options, "thread_id": thread_id,
        "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "seconds": round(seconds, 1),
        "error": error, "stop_reason": state.get("stop_reason"),
        "finding": finding, "proposed_action": state.get("proposed_action"),
        "grade": result, "groundedness": ground,
        "tool_calls": len(calls), "tools_used": dict(Counter(r["tool"] for r in calls)),
        "refused": sum(1 for r in history if str(r.get("outcome", "")).startswith("refused")),
        "llm_steps": state.get("steps", 0), "tokens": state.get("tokens", 0),
        "usage": state.get("usage") or {}, "counters": state.get("counters") or {},
        "replay": dict(tools.stats), "replay_misses": [x for x in tools.log if x["match"] != "exact"],
        "trace_url": trace.trace_url(), "notes": notes[-20:],
    }
    _transcript(row, state)
    if trace.enabled:
        _score(trace, thread_id, row)
        trace.score_run(thread_id, row["usage"], state.get("stop_reason"))
        trace.flush()
    return row


def _score(trace, thread_id: str, row: dict) -> None:
    try:
        trace.client.create_score(name="passed", value=1.0 if row["grade"]["passed"] else 0.0,
                                  session_id=thread_id, data_type="BOOLEAN",
                                  comment=json.dumps(row["grade"]["checks"]))
        trace.client.create_score(name="wrong_fix", value=1.0 if row["grade"]["wrong_fix"] else 0.0,
                                  session_id=thread_id, data_type="BOOLEAN")
        if row["groundedness"]["rate"] is not None:
            trace.client.create_score(name="grounded", value=row["groundedness"]["rate"],
                                      session_id=thread_id, data_type="NUMERIC")
    except Exception as e:  # noqa: BLE001 - tracing must never break a run
        print(f"(could not send scores to Langfuse: {e})", file=sys.stderr)


def _transcript(row: dict, state: dict) -> None:
    """The run as text: what the model asked, what it was shown, what it concluded."""
    from langchain_core.messages import (
        AIMessage,
        HumanMessage,
        SystemMessage,
        ToolMessage,
    )

    out = [f"# {row['case']} | {row['label']} | repeat {row['repeat']} | {row['at']}",
           f"passed: {row['grade']['passed']} {row['grade']['checks']}", ""]
    for m in state.get("messages") or []:
        if isinstance(m, SystemMessage):
            continue
        if isinstance(m, HumanMessage):
            out.append(f"--- user ---\n{m.content}")
        elif isinstance(m, AIMessage):
            if str(m.content).strip():
                out.append(f"--- agent ---\n{m.content}")
            for tc in m.tool_calls:
                out.append(f">>> {tc['name']}({json.dumps(tc['args'])})")
        elif isinstance(m, ToolMessage):
            out.append(f"<<< {m.name}\n{m.content}")
    out += ["=== FINDING ===", json.dumps(row["finding"], indent=2),
            "=== PROPOSED ===", json.dumps(row["proposed_action"], indent=2),
            "=== GROUNDEDNESS ===", json.dumps(row["groundedness"], indent=2)]
    path = RESULTS / "transcripts" / row["eval_id"] / row["label"] / f"{row['case']}-r{row['repeat']}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")


async def main_async(args: argparse.Namespace) -> None:
    from agent.llm import (
        make_model,
        model_id,
        model_options,
        num_ctx,
        structured_method,
    )
    from llm_eval.cases import BY_ID, CASES
    from llm_eval.snapshot import load, snapshot_path

    dataset = args.dataset
    _check_dataset(args.eval_id, dataset)
    model, options = model_id(), model_options()
    wanted = [BY_ID[c] for c in args.cases] if args.cases else list(CASES)
    cases = [c for c in wanted if snapshot_path(dataset, c.id).exists()]
    skipped = [c.id for c in wanted if c not in cases]
    if not cases:
        raise SystemExit(f"no recorded snapshot of these cases in {dataset}")
    llm = make_model()
    print(f"eval {args.eval_id} | {dataset} | {model} {json.dumps(options)} | {len(cases)} cases x "
          f"{args.repeats} | not recorded: {', '.join(skipped) or 'none'}", flush=True)
    settings_kw = {"model": model, "structured_method": structured_method(), "dry_run": True,
                   "context_limit": num_ctx(),
                   "report_dir": RESULTS / "reports" / args.eval_id / label(model, options)}
    done, attempts = _done(args.eval_id, label(model, options))
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    for repeat in range(1, args.repeats + 1):  # every case once, then again: spreads out drift
        for case in cases:
            if (case.id, repeat) in done:
                continue
            snapshot = load(snapshot_path(dataset, case.id))
            row = await replay_one(case, snapshot, llm, settings_kw, args.eval_id, model,
                                   options, repeat, attempts.get((case.id, repeat), 0) + 1,
                                   str(dataset))
            with RUNS.open("a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            g = row["grade"]
            print(f"{case.id} r{repeat}: {'PASS' if g['passed'] else 'FAIL'} | "
                  f"{g['blamed']} | {g['action']}({g['target']}) | "
                  f"grounded {row['groundedness']['grounded']}/{row['groundedness']['total']} | "
                  f"{row['tool_calls']} calls | {row['tokens']} tok | "
                  f"${row['usage'].get('cost_usd', 0):.4f} | {row['seconds']:.0f} s | "
                  f"replay {row['replay']}" + (f" | ERROR {row['error']}" if row["error"] else ""),
                  flush=True)


def api_error(row: dict) -> bool:
    """The provider's API cut the run short: a failure of the service, not of the agent."""
    return str(row.get("stop_reason") or "").startswith("API error")


def _check_dataset(eval_id: str, dataset: Path) -> None:
    """Stop if this eval id already has runs on another snapshot folder. Runs from before
    the folder was logged used the default one."""
    if not RUNS.exists():
        return
    for line in RUNS.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        used = Path(r.get("dataset") or DATASET)
        if r.get("eval_id") == eval_id and used.resolve() != dataset.resolve():
            raise SystemExit(f"eval {eval_id} already has runs on {used}: use a new --eval-id "
                             f"for {dataset}")


def _done(eval_id: str, lab: str) -> tuple[set[tuple[str, int]], dict[tuple[str, int], int]]:
    """Runs already in the log for this eval and model, so a restarted eval continues:
    (done, API-error attempts so far). A crashed run, or one cut short by an API error
    fewer than MAX_ATTEMPTS times, is not done."""
    done: set[tuple[str, int]] = set()
    attempts: dict[tuple[str, int], int] = {}
    if RUNS.exists():
        for line in RUNS.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("eval_id") != eval_id or r.get("label") != lab or r.get("error"):
                continue
            key = (r["case"], r["repeat"])
            if api_error(r):
                attempts[key] = attempts.get(key, 0) + 1
                if attempts[key] < MAX_ATTEMPTS:
                    continue
            done.add(key)
    return done, attempts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="provider:name, as AGENT_MODEL")
    p.add_argument("--thinking", choices=["on", "off"], help="AGENT_THINKING (Ollama, DeepSeek)")
    p.add_argument("--effort", help="AGENT_REASONING_EFFORT")
    p.add_argument("--cases", nargs="*", help="case ids (default: every recorded case)")
    p.add_argument("--dataset", type=Path, default=DATASET,
                   help="folder with the snapshots (default: %(default)s)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--eval-id", default=datetime.now(UTC).strftime("%Y%m%d"))
    args = p.parse_args()
    _setup_env(args)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
