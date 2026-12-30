"""What the LLM sees each step: the start, a running summary, and only the recent rounds.

The full message history stays in the graph state (and the checkpoint). Sending all of
it every step makes each step cost more than the one before: twelve tool results are
sent twelve times. Instead each step gets

    system prompt + alert and triage            (always)
    running summary                             (hypotheses, calls used, older results digested)
    the last `keep_rounds` rounds in full       (an AI tool-call message + its results)

A digest keeps only the lines of a result that carry signal (abnormal verdicts, errors,
restarts, summaries). Nothing here knows any service or fault: it reads the tools' own
words (ABOVE NORMAL, error, restarted, ...).
"""
import json
import re

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent.state import Hypothesis, ToolCallRecord

DIGEST_CHARS = 500
# keys whose values are always worth keeping
KEEP_KEYS = {"summary", "error", "reasons", "first_abnormal_at", "current_since", "abnormal_for", "note",
             "started_at", "origin", "error_origin", "last_error_at", "first_error_at",
             "example_error", "error_rate_in_recent_sample"}
# values worth keeping wherever they appear
SIGNAL = re.compile(r"ABOVE|BELOW|error|fail|restart|crash|unusual|killed|exception|timeout|"
                    r"refused|abnormal|slower|not running", re.IGNORECASE)
# keys that name the thing a nested entry is about (used as its label in the digest)
LABEL_KEYS = ("service", "operation", "origin", "name", "container", "metric")


def _walk(value, path: str, out: list[str]) -> None:
    if isinstance(value, dict):
        label = next((str(value[k]) for k in LABEL_KEYS if isinstance(value.get(k), str)), None)
        base = f"{path}[{label}]" if label and path else (label or path)
        for key, sub in value.items():
            if key in LABEL_KEYS and isinstance(sub, str):
                continue
            sub_path = f"{base}.{key}" if base else key
            if key in KEEP_KEYS and not isinstance(sub, dict | list):
                out.append(f"{sub_path}: {sub}")
            elif key in KEEP_KEYS and isinstance(sub, list) and all(isinstance(x, str) for x in sub):
                out.append(f"{sub_path}: {'; '.join(sub)}")
            else:
                _walk(sub, sub_path, out)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _walk(item, path if isinstance(item, dict) else f"{path}[{i}]", out)
    elif isinstance(value, str) and SIGNAL.search(value):
        out.append(f"{path}: {value}")


def digest(text: str, limit: int = DIGEST_CHARS) -> str:
    """The signal in one tool result, in at most `limit` characters."""
    text = str(text)
    if len(text) <= limit:
        return " ".join(text.split())
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        data = None
    lines: list[str] = []
    if data is not None:
        _walk(data, "", lines)
    else:
        lines = [ln.strip() for ln in text.splitlines() if SIGNAL.search(ln)]
    if not lines:
        return "nothing abnormal in it: " + " ".join(text.split())[:limit // 3] + " ..."
    seen, kept = set(), []
    for ln in lines:
        if ln not in seen:
            seen.add(ln)
            kept.append(ln)
    out = " | ".join(kept)
    return out if len(out) <= limit else out[:limit - 4] + " ..."


def split_rounds(messages: list[BaseMessage]) -> tuple[list[BaseMessage], list[list[BaseMessage]]]:
    """(head, rounds). head = system prompt + the first message (alert and triage).
    A round starts at each AI message and holds its tool results and any note after them."""
    head_end = next((i + 1 for i, m in enumerate(messages) if isinstance(m, HumanMessage)), len(messages))
    head, rest = messages[:head_end], messages[head_end:]
    rounds: list[list[BaseMessage]] = []
    for m in rest:
        if isinstance(m, AIMessage) or not rounds:
            rounds.append([m])
        else:
            rounds[-1].append(m)
    return head, rounds


def _round_lines(round_: list[BaseMessage]) -> list[str]:
    lines = []
    results = {m.tool_call_id: m for m in round_ if isinstance(m, ToolMessage)}
    for m in round_:
        if isinstance(m, AIMessage):
            if str(m.content).strip():
                lines.append(f"- you said: {' '.join(str(m.content).split())[:300]}")
            for tc in m.tool_calls:
                args = dict(tc.get("args") or {})
                why = args.pop("hypothesis", "")
                if tc["name"] == "update_hypothesis":
                    continue  # the hypotheses list below has these
                result = results.get(tc["id"])
                lines.append(f"- {tc['name']}({json.dumps(args, sort_keys=True)})"
                             + (f"  checking: {why}" if why else ""))
                if result is not None:
                    lines.append(f"  result: {digest(result.content)}")
    return lines


def hypotheses_text(hypotheses: list[Hypothesis]) -> str:
    if not hypotheses:
        return "(none stated yet)"
    return "\n".join(f"- [{h['status']}] {h['text']}"
                     + (f" (evidence: {'; '.join(h['evidence'])})" if h["evidence"] else "")
                     for h in hypotheses)


def summary_message(older: list[list[BaseMessage]], hypotheses: list[Hypothesis],
                    history: list[ToolCallRecord], max_calls: int) -> HumanMessage | None:
    used = sum(1 for r in history if r.get("phase") == "investigate"
               and not str(r.get("outcome", "")).startswith("refused"))
    if not older and not hypotheses and not used:
        return None
    parts = [f"PROGRESS SO FAR: {used} of {max_calls} tool calls used."]
    if older:
        lines = [ln for r in older for ln in _round_lines(r)]
        parts.append("Earlier steps (full results no longer shown; record facts you need with "
                      "update_hypothesis):\n" + "\n".join(lines))
    parts.append("Hypotheses:\n" + hypotheses_text(hypotheses))
    return HumanMessage("\n\n".join(parts))


def build_context(messages: list[BaseMessage], hypotheses: list[Hypothesis],
                  history: list[ToolCallRecord], max_calls: int,
                  keep_rounds: int) -> list[BaseMessage]:
    """The messages to send this step (see the module docstring)."""
    head, rounds = split_rounds(messages)
    keep = rounds[-keep_rounds:] if keep_rounds > 0 else []
    older = rounds[:len(rounds) - len(keep)]
    summary = summary_message(older, hypotheses, history, max_calls)
    out = list(head)
    if summary is not None:
        out.append(summary)
    for r in keep:
        out.extend(r)
    return out


def as_text(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Context as system prompt + ONE plain-text message (for the Finding step: with tool
    calls in the history, models tend to call a tool again even when none is offered)."""
    system = next((m for m in messages if isinstance(m, SystemMessage)), None)
    lines = []
    for m in messages:
        if isinstance(m, SystemMessage):
            continue
        if isinstance(m, AIMessage):
            if str(m.content).strip():
                lines.append(f"[agent] {m.content}")
            for tc in m.tool_calls:
                args = {k: v for k, v in (tc.get("args") or {}).items() if k != "hypothesis"}
                why = (tc.get("args") or {}).get("hypothesis")
                lines.append(f"[call] {tc['name']}({json.dumps(args)})"
                             + (f"  checking: {why}" if why else ""))
        elif isinstance(m, ToolMessage):
            lines.append(f"[result of {m.name}]\n{m.content}")
        else:
            lines.append(str(m.content))
    out = [system] if system else []
    return [*out, HumanMessage("\n\n".join(lines))]
