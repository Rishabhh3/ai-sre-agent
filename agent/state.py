"""What the investigation graph carries from node to node.

Everything here is plain data (dicts, lists, strings), so a checkpointer can
store it and a killed run can resume.
"""
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

HypothesisStatus = Literal["open", "confirmed", "rejected"]
COUNTERS = (
    "empty_endings",          # investigate step that came back with nothing at all
    "nudges",                 # "continue the investigation" messages sent after an empty ending
    "rescued_calls",          # tool calls recovered from the model's reasoning or a rejected reply
    "retries_429",            # waits after a Groq rate-limit reply
    "retries_transient",      # waits after a timeout, dropped connection or server error
    "invalid_tool_calls",     # replies the API rejected (bad tool name or arguments)
    "repeats_refused",        # same tool + same arguments asked twice (not run again; the earlier result is returned)
    "near_repeats_refused",   # same call again with only the time window changed
    "missing_hypothesis",     # tool call refused because no hypothesis was stated
    "action_calls_refused",   # investigation asked for a tool it may not use
    "phase2_failures",        # structured-output attempts that failed (Finding or action)
    "context_near_limit",     # prompt within 10% of the local model's context window (Ollama cuts silently)
)


class Finding(BaseModel):
    """Final conclusion of the investigation."""
    likely_cause: str = Field(description="One sentence, or 'INCONCLUSIVE', or 'NO PROBLEM FOUND'")
    service: str = Field(description="Service where the ROOT CAUSE is (not where the alert fired), or 'none'")
    confidence: Literal["high", "medium", "low"]
    evidence: list[str] = Field(description="Facts copied from tool results")


class ProposedAction(BaseModel):
    """One remediation step, or none."""
    action: Literal["rollback_change", "restart_service", "scale_service", "clear_disk", "none"]
    target: str = Field(description="change id for rollback_change; service name for "
                                    "restart_service, scale_service and clear_disk; '' for none")
    reason: str = Field(description="One line tying the action to the evidence")


class Hypothesis(TypedDict):
    text: str
    status: HypothesisStatus
    evidence: list[str]


class ToolCallRecord(TypedDict, total=False):
    tool: str
    args: dict
    hypothesis: str
    phase: str      # triage, investigate, apply_fix, verify
    at: str         # UTC
    chars: int      # size of the result
    outcome: str    # ok, refused: <why>, error: <why>


class State(TypedDict, total=False):
    run_id: str
    thread_id: str
    alert: str
    started_at: str
    triage: dict[str, str]              # tool name -> result text
    hypotheses: list[Hypothesis]
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int                          # LLM calls made while investigating
    tokens: int                         # all LLM tokens of the run
    usage: dict                         # tokens by kind and USD cost (agent/cost.py)
    tool_history: list[ToolCallRecord]
    counters: dict[str, int]
    idle_rounds: int                    # tool-call rounds in a row that ran nothing new
    stop_reason: str                    # why the investigation ended
    finding: dict                       # Finding as a dict
    proposed_action: dict               # ProposedAction as a dict
    approval: dict                      # decision, approver, at
    action_result: dict                 # what apply_fix did
    verification: dict                  # recovered, checks, polls
    report: dict                        # path, db id


def bump(state: State, **deltas: int) -> dict[str, int]:
    """Counters with some incremented (returns a new dict for the state update)."""
    counters = {name: 0 for name in COUNTERS} | dict(state.get("counters") or {})
    for name, n in deltas.items():
        counters[name] = counters.get(name, 0) + n
    return counters
