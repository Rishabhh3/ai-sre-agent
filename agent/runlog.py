"""One JSON line per agent run in runs/agent_runs.jsonl."""
import json
from pathlib import Path

RUN_LOG = Path("runs/agent_runs.jsonl")


def run_record(state: dict, *, thread_id: str, model: str, duration_s: float,
               finished: bool) -> dict:
    history = state.get("tool_history") or []
    investigate_calls = [r for r in history if r.get("phase") == "investigate"
                         and not str(r.get("outcome", "")).startswith("refused")]
    return {
        "run_id": state.get("run_id"),
        "thread_id": thread_id,
        "model": model,
        "alert": state.get("alert"),
        "started_at": state.get("started_at"),
        "duration_s": round(duration_s, 1),
        "finished": finished,              # False: paused (e.g. waiting for approval)
        "stop_reason": state.get("stop_reason"),
        "finding": state.get("finding"),
        "hypotheses": state.get("hypotheses"),
        "tool_calls": len(investigate_calls),
        "tool_calls_total": len([r for r in history
                                 if not str(r.get("outcome", "")).startswith("refused")]),
        "tokens": state.get("tokens", 0),
        "usage": state.get("usage") or {},
        "llm_steps": state.get("steps", 0),
        "counters": state.get("counters") or {},
        "proposed_action": state.get("proposed_action"),
        "approval": state.get("approval"),
        "action_result": state.get("action_result"),
        "verification": state.get("verification"),
        "report": state.get("report"),
    }


def append_run(record: dict, path: Path = RUN_LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")
