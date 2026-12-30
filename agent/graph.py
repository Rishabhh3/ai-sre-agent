"""The incident graph.

    triage -> investigate <-> act -> conclude -> propose_fix -> approval -> apply_fix
                                                     |             |           |
                                                     +-------------+--> verify -> report

triage collects service health and recent changes without the LLM. investigate
asks the LLM for its next step; act runs the tool calls it asked for, with the
guards (read-only tools only, a hypothesis per call, no repeats, a call limit).
conclude turns everything into a structured Finding. propose_fix, approval,
apply_fix and verify are in agent/remediate.py; report in agent/report.py.

Safety limits (Settings): the investigation stops at the first of a tool-call
limit, an LLM-step limit, a token budget, a USD cost budget and a time limit, or
when several rounds in a row bring nothing new (only repeats or refused calls). A
repeat is answered with the earlier result rather than run again: older results are
digested out of the context, so a repeat is often the model looking for one it can no
longer see. conclude and propose_fix
still make their own call after a stop, so every run ends with a Finding.
"""
import asyncio
import json
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from agent import cost, prompts, remediate
from agent.context import as_text, build_context, hypotheses_text
from agent.llm import (
    API_ERRORS,
    DailyLimitError,
    Sleep,
    call_llm,
    is_bad_request,
    is_empty,
    is_tool_use_failure,
    near_context_limit,
    rescue_from_reasoning,
    rescue_from_rejection,
    tokens_of,
)
from agent.report import write_report
from agent.state import Finding, Hypothesis, State, ToolCallRecord, bump
from agent.tools import ACTIONS, UPDATE_HYPOTHESIS, Toolbox

FALLBACK_FINDING = Finding(likely_cause="INCONCLUSIVE", service="none", confidence="low",
                           evidence=["agent failed to produce a conclusion"])


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


def _env_bool(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    model: str = ""                     # "provider:name", for pricing (agent/cost.py)
    max_tool_calls: int = 12
    token_budget: int = field(default_factory=lambda: _env_int("AGENT_TOKEN_BUDGET", 60000))
    max_llm_steps: int = field(default_factory=lambda: _env_int("AGENT_MAX_STEPS", 30))
    cost_budget_usd: float = field(  # 0 = no limit
        default_factory=lambda: _env_float("AGENT_COST_BUDGET_USD", 0.25))
    max_minutes: float = field(default_factory=lambda: _env_float("AGENT_MAX_MINUTES", 20))
    max_near_repeats: int = 2           # same call with only the time window changed
    max_repeats: int = 3                # rounds in a row with nothing new before the investigation is stopped
    dry_run: bool = field(default_factory=lambda: _env_bool("AGENT_DRY_RUN"))
    max_nudges: int = 2
    max_invalid_replies: int = 3
    conclude_retries: int = 2           # extra attempts after the first
    structured_method: str = "json_schema"
    keep_rounds: int = field(default_factory=lambda: _env_int("AGENT_KEEP_ROUNDS", 3))
    conclude_keep_rounds: int = field(default_factory=lambda: _env_int("AGENT_CONCLUDE_KEEP_ROUNDS", 5))
    context_limit: int | None = None    # the local model's num_ctx, to flag silent cut-offs
    changes_minutes: int = 120
    # After a fix, span metrics still hold up to 5 minutes of the bad period (rate over [5m])
    # and a restarted service needs a few minutes to warm up: give recovery 15 minutes.
    verify_interval_s: int = field(default_factory=lambda: _env_int("AGENT_VERIFY_INTERVAL_S", 60))
    verify_timeout_s: int = field(default_factory=lambda: _env_int("AGENT_VERIFY_TIMEOUT_S", 900))
    report_dir: Path = Path("reports")
    report_store: object = None         # has save(row) -> id; None = Markdown only
    sleep: Sleep = asyncio.sleep
    log: Callable[[str], None] = print


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def call_key(tool: str, args: dict) -> str:
    return f"{tool} {json.dumps(args, sort_keys=True, default=str)}"


def earlier_results(state: State, tools: Toolbox) -> dict[str, str]:
    """call_key -> result text of every call already made: triage's, and every tool call
    the model made that ran (refusals are not results)."""
    results = {}
    for r in state.get("tool_history") or []:
        if r["phase"] == "triage" and r["outcome"] == "ok":
            results[call_key(r["tool"], r["args"])] = (state.get("triage") or {}).get(r["tool"], "")
    keys = {}
    for m in state.get("messages") or []:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                name, args = tc["name"], dict(tc.get("args") or {})
                args.pop("hypothesis", None)
                if name in tools.tools:
                    keys[tc["id"]] = call_key(name, tools.normalize(name, args))
        elif (isinstance(m, ToolMessage) and m.tool_call_id in keys
              and not str(m.content).startswith(("Refused", "Already called"))):
            results.setdefault(keys[m.tool_call_id], str(m.content))
    return {k: v for k, v in results.items() if v}


def _short(error: Exception, limit: int = 300) -> str:
    return " ".join(str(error).split())[:limit]


WINDOW_ARGS = ("minutes", "limit", "since_minutes")


def near_key(tool: str, args: dict) -> str:
    """The call without its time window: two calls with the same near key look at the same thing."""
    return call_key(tool, {k: v for k, v in args.items() if k not in WINDOW_ARGS})


def _parse_utc(iso: str) -> datetime:
    return datetime.strptime(iso[:20], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def limit_reached(state: State, s: Settings, now: datetime | None = None) -> str | None:
    """Why the investigation must stop before another LLM call, or None."""
    tokens = state.get("tokens", 0)
    if tokens >= s.token_budget:
        return f"token budget reached ({tokens} of {s.token_budget})"
    steps = state.get("steps", 0)
    if steps >= s.max_llm_steps:
        return f"step limit reached ({steps} of {s.max_llm_steps} LLM steps)"
    spent = (state.get("usage") or {}).get("cost_usd", 0.0)
    if s.cost_budget_usd > 0 and spent >= s.cost_budget_usd:
        return f"cost budget reached (${spent:.4f} of ${s.cost_budget_usd:g})"
    started = state.get("started_at")
    if started and s.max_minutes > 0:
        minutes = ((now or datetime.now(UTC)) - _parse_utc(started)).total_seconds() / 60
        if minutes >= s.max_minutes:
            return f"time limit reached ({minutes:.0f} of {s.max_minutes:g} min)"
    return None


def calls_made(state: State) -> int:
    """Tool calls the investigation has run (triage and refused calls do not count)."""
    return sum(1 for r in state.get("tool_history") or []
               if r["phase"] == "investigate" and not r["outcome"].startswith("refused"))


def last_step_reason(state: State, s: Settings) -> str | None:
    """Why the coming LLM step has to be the conclusion, or None. Without this the agent is
    cut off with its answer ready: it cannot see the token count, and its last allowed tool
    call would end the run before it could use the result."""
    if calls_made(state) >= s.max_tool_calls:
        return f"all {s.max_tool_calls} tool calls are used"
    last = next((m for m in reversed(state.get("messages") or []) if isinstance(m, AIMessage)), None)
    if last is not None and state.get("tokens", 0) + tokens_of(last) >= s.token_budget:
        return "the token budget has no room for another step after this one"
    return None


# ---------- triage ----------

async def triage(state: State, tools: Toolbox, s: Settings) -> dict:
    """Service health and recent changes, straight from the tools (no LLM)."""
    history: list[ToolCallRecord] = []
    results = {}
    for name, args in (("get_service_health", {}),
                       ("get_recent_changes", {"since_minutes": s.changes_minutes})):
        try:
            text, outcome = await tools.call(name, args), "ok"
        except Exception as e:  # noqa: BLE001 - a broken tool must not stop the run
            text, outcome = f"error: {_short(e)}", f"error: {_short(e, 100)}"
        results[name] = text
        history.append({"tool": name, "args": tools.normalize(name, args), "hypothesis": "",
                        "phase": "triage", "at": now_utc(), "chars": len(text), "outcome": outcome})
    first = HumanMessage(prompts.TRIAGE_MESSAGE.format(
        alert=state["alert"], health=results["get_service_health"],
        changes=results["get_recent_changes"]))
    return {
        "started_at": state.get("started_at") or now_utc(),
        "triage": results,
        "messages": [SystemMessage(prompts.INVESTIGATE_SYSTEM.format(max_calls=s.max_tool_calls)),
                     first],
        "tool_history": history,
        "hypotheses": [],
        "steps": 0,
        "tokens": state.get("tokens", 0),
        "counters": bump(state),
    }


def retry_hooks(counters: dict, s: Settings):
    """Callbacks for call_llm: count and log each wait."""
    def on_retry(wait: float) -> None:
        counters["retries_429"] += 1
        s.log(f"[rate limited: waiting {wait:.0f} s]")

    def on_transient(wait: float, error: Exception) -> None:
        counters["retries_transient"] += 1
        s.log(f"[{_short(error, 120)}: trying again in {wait:.0f} s]")
    return on_retry, on_transient


# ---------- investigate ----------

async def investigate(state: State, llm, tools: Toolbox, s: Settings) -> dict:
    """One LLM step: it either asks for tool calls or gives its conclusion."""
    counters, tokens = bump(state), state.get("tokens", 0)
    limit = limit_reached(state, s)
    if limit:
        return {"stop_reason": limit}

    on_retry, on_transient = retry_hooks(counters, s)
    allowed = [*tools.read_only(), UPDATE_HYPOTHESIS]
    bound = llm.bind_tools(tools.investigation_specs())
    update: dict = {"steps": state.get("steps", 0) + 1, "counters": counters}
    context = build_context(state["messages"], state.get("hypotheses") or [],
                            state.get("tool_history") or [], s.max_tool_calls, s.keep_rounds)
    last_step = last_step_reason(state, s)
    if last_step:
        context.append(HumanMessage(prompts.LAST_STEP.format(why=last_step)))
    try:
        ai = await call_llm(lambda: bound.ainvoke(context), on_retry, s.sleep,
                            on_transient=on_transient)
    except DailyLimitError as e:
        return update | {"stop_reason": f"API error: {_short(e)}"}
    except API_ERRORS as e:  # rejected replies, limits, connection and server errors
        if not is_bad_request(e):
            return update | {"stop_reason": f"API error: {_short(e)}"}
        counters["invalid_tool_calls"] += 1
        call = rescue_from_rejection(e, tools.schemas(allowed)) if is_tool_use_failure(e) else None
        if call:
            counters["rescued_calls"] += 1
            return update | {"messages": [AIMessage(content="", tool_calls=[call])]}
        if is_tool_use_failure(e) and counters["invalid_tool_calls"] <= s.max_invalid_replies:
            return update | {"messages": [HumanMessage(prompts.INVALID_CALL.format(error=_short(e)))]}
        return update | {"stop_reason": f"API error: {_short(e)}"}

    if near_context_limit(ai, s.context_limit):
        counters["context_near_limit"] += 1
        used = (ai.usage_metadata or {}).get("input_tokens")
        s.log(f"[warning: prompt used {used} tokens, close to the {s.context_limit}-token context]")
    update["tokens"] = tokens + tokens_of(ai)
    update["usage"] = cost.add(state.get("usage"), ai, s.model)
    if ai.tool_calls:
        return update | {"messages": [ai]}
    if is_empty(ai):
        counters["empty_endings"] += 1
        call = rescue_from_reasoning(ai, tools.schemas(allowed))
        if call:
            counters["rescued_calls"] += 1
            rescued = AIMessage(content="", tool_calls=[call],
                                additional_kwargs=ai.additional_kwargs,
                                response_metadata=ai.response_metadata)
            return update | {"messages": [rescued]}
        if counters["nudges"] < s.max_nudges:
            counters["nudges"] += 1
            return update | {"messages": [HumanMessage(prompts.NUDGE)]}
        return update | {"stop_reason": f"empty answer after {s.max_nudges} nudges"}
    return update | {"messages": [ai], "stop_reason": "agent finished"}


def after_investigate(state: State) -> str:
    if state.get("stop_reason"):
        return "conclude"
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "act"
    return "investigate"  # a nudge or a correction was added


# ---------- act ----------

def _note_hypothesis(hypotheses: list[Hypothesis], text: str, status: str | None = None,
                     evidence: str | None = None) -> Hypothesis:
    for h in hypotheses:
        if h["text"].strip().lower() == text.strip().lower():
            break
    else:
        h = {"text": text.strip(), "status": "open", "evidence": []}
        hypotheses.append(h)
    if status in ("open", "confirmed", "rejected"):
        h["status"] = status
    if evidence and evidence.strip() and evidence.strip() not in h["evidence"]:
        h["evidence"].append(evidence.strip())
    return h


async def act(state: State, tools: Toolbox, s: Settings) -> dict:
    """Run the tool calls the LLM asked for, through the guards."""
    ai = state["messages"][-1]
    counters = bump(state)
    history = list(state.get("tool_history") or [])
    hypotheses = [dict(h, evidence=list(h["evidence"])) for h in state.get("hypotheses") or []]
    seen = {call_key(r["tool"], r["args"]) for r in history if r["outcome"] == "ok"}
    looked = Counter(near_key(r["tool"], r["args"]) for r in history if r["outcome"] == "ok")
    made = calls_made(state)
    made_before, asked = made, 0
    earlier = earlier_results(state, tools)
    replies = []

    for tc in ai.tool_calls:
        name, args = tc["name"], dict(tc.get("args") or {})
        hypothesis = str(args.pop("hypothesis", "") or "").strip()
        record: ToolCallRecord = {"tool": name, "args": args, "hypothesis": hypothesis,
                                  "phase": "investigate", "at": now_utc(), "chars": 0}

        if name == UPDATE_HYPOTHESIS:
            h = _note_hypothesis(hypotheses, str(args.get("text", "")), args.get("status"),
                                 str(args.get("evidence", "")))
            replies.append(ToolMessage(f"noted: [{h['status']}] {h['text']}", tool_call_id=tc["id"],
                                       name=name))
            continue

        asked += 1
        refusal = None
        norm = tools.normalize(name, args) if name in tools.tools else args
        if name in ACTIONS:
            counters["action_calls_refused"] += 1
            refusal = "not available while investigating: only read-only tools may be used"
        elif name not in tools.read_only():
            counters["invalid_tool_calls"] += 1
            refusal = f"no tool named '{name}'. Tools: {', '.join(tools.read_only())}"
        elif not hypothesis:
            counters["missing_hypothesis"] += 1
            refusal = "state the guess this call checks in the 'hypothesis' argument, then call again"
        elif call_key(name, norm) in seen:
            counters["repeats_refused"] += 1
            if call_key(name, norm) in earlier:
                text = ("Already called with these arguments, so it was not run again. "
                        f"The earlier result:\n{earlier[call_key(name, norm)]}")
                history.append(record | {"args": norm, "outcome": "refused: repeat (earlier result returned)"})
                replies.append(ToolMessage(text, tool_call_id=tc["id"], name=name))
                continue
            refusal = "already called with these arguments. Try something else"
        elif looked[near_key(name, norm)] >= s.max_near_repeats:
            counters["near_repeats_refused"] += 1
            refusal = (f"already looked at this {looked[near_key(name, norm)]} times with only the "
                       f"time window changed. Try something else")
        elif made >= s.max_tool_calls:
            refusal = f"tool-call limit ({s.max_tool_calls}) reached. Give your conclusion now"

        if refusal:
            text = f"Refused: {refusal}."
            record |= {"args": norm, "outcome": f"refused: {refusal}"}
        else:
            try:
                text, outcome = await tools.call(name, args), "ok"
            except Exception as e:  # noqa: BLE001 - report the failure to the LLM
                text, outcome = f"error: {_short(e)}", f"error: {_short(e, 100)}"
            made += 1
            seen.add(call_key(name, norm))
            looked[near_key(name, norm)] += 1
            _note_hypothesis(hypotheses, hypothesis)
            record |= {"args": norm, "chars": len(text), "outcome": outcome}
        history.append(record)
        replies.append(ToolMessage(text, tool_call_id=tc["id"], name=name))

    # A round that asked for tool calls but ran none brought nothing new.
    idle = state.get("idle_rounds", 0) + 1 if asked and made == made_before else 0
    update = {"messages": replies, "tool_history": history, "hypotheses": hypotheses,
              "counters": counters, "idle_rounds": idle}
    # The round that makes the last allowed call still gets a step to conclude from it. Asking
    # for more after that ends the run.
    if asked and made_before >= s.max_tool_calls:
        update["stop_reason"] = f"tool-call limit reached ({s.max_tool_calls})"
    elif idle >= s.max_repeats:
        update["stop_reason"] = (f"stopped: the agent kept asking for calls it had already made "
                                 f"({idle} rounds in a row with nothing new)")
    return update


def after_act(state: State) -> str:
    return "conclude" if state.get("stop_reason") else "investigate"


# ---------- conclude ----------

async def structured_call(llm, schema, messages, s: Settings, counters: dict,
                          label: str, usage: dict | None = None) -> tuple[object | None, int]:
    """Phase-2 style: ask for `schema`, retrying; returns (parsed or None, tokens used).
    `usage` (agent/cost.py), if given, is updated in place with every reply."""
    structured = llm.with_structured_output(schema, method=s.structured_method, include_raw=True)

    on_retry, on_transient = retry_hooks(counters, s)
    tokens = 0
    for attempt in range(1, s.conclude_retries + 2):
        try:
            out = await call_llm(lambda: structured.ainvoke(messages), on_retry, s.sleep,
                                 on_transient=on_transient)
        except DailyLimitError as e:
            counters["phase2_failures"] += 1
            s.log(f"[{label} attempt {attempt} failed, daily limit: {_short(e, 200)}]")
            break  # no point retrying today
        except API_ERRORS as e:
            counters["phase2_failures"] += 1
            s.log(f"[{label} attempt {attempt} failed: {_short(e, 200)}]")
            continue
        tokens += tokens_of(out.get("raw"))
        if usage is not None:
            usage.update(cost.add(usage, out.get("raw"), s.model))
        parsed = out.get("parsed")
        if parsed is not None and (not isinstance(parsed, Finding) or parsed.likely_cause.strip()):
            return parsed, tokens
        counters["phase2_failures"] += 1
        s.log(f"[{label} attempt {attempt} came back empty: {out.get('parsing_error')}]")
    return None, tokens


def transcript(messages: list) -> list:
    """The messages as plain text (see context.as_text); nudges left out."""
    return as_text([m for m in messages
                    if not (isinstance(m, HumanMessage) and m.content == prompts.NUDGE)])


def _canonical_service(name: str, services: list[str]) -> str:
    """'Service Alpha' -> 'alpha' when it names a known service; otherwise as given."""
    plain = name.strip().lower()
    for candidate in (plain, plain.removeprefix("service ").strip(), plain.removesuffix(" service").strip()):
        if candidate in services:
            return candidate
    return name.strip()


async def conclude(state: State, llm, s: Settings) -> dict:
    counters = bump(state)
    context = build_context(state["messages"], state.get("hypotheses") or [],
                            state.get("tool_history") or [], s.max_tool_calls,
                            s.conclude_keep_rounds)
    hypotheses = state.get("hypotheses") or []
    listed = f"\nYour hypotheses:\n{hypotheses_text(hypotheses)}" if hypotheses else ""
    prompt = [*transcript(context), HumanMessage(prompts.CONCLUDE.format(hypotheses=listed))]
    usage = cost.new_usage() | dict(state.get("usage") or {})
    finding, used = await structured_call(llm, Finding, prompt, s, counters, "conclude", usage)
    out = (finding or FALLBACK_FINDING).model_dump()
    if out["service"].strip().lower() != "none":
        out["service"] = _canonical_service(out["service"], remediate.known_services(state))
    return {"finding": out, "tokens": state.get("tokens", 0) + used, "counters": counters,
            "usage": usage}


# ---------- the graph ----------

def build_graph(llm, tools: Toolbox, settings: Settings | None = None, checkpointer=None):
    s = settings or Settings()

    async def triage_node(state: State) -> dict:
        return await triage(state, tools, s)

    async def investigate_node(state: State) -> dict:
        return await investigate(state, llm, tools, s)

    async def act_node(state: State) -> dict:
        return await act(state, tools, s)

    async def conclude_node(state: State) -> dict:
        return await conclude(state, llm, s)

    async def propose_fix_node(state: State) -> dict:
        return await remediate.propose_fix(state, llm, s)

    async def apply_fix_node(state: State) -> dict:
        return await remediate.apply_fix(state, tools, s)

    async def verify_node(state: State) -> dict:
        return await remediate.verify(state, tools, s)

    async def report_node(state: State) -> dict:
        return {"report": write_report(state, s.report_dir, s.report_store)}

    g = StateGraph(State)
    g.add_node("triage", triage_node)
    g.add_node("investigate", investigate_node)
    g.add_node("act", act_node)
    g.add_node("conclude", conclude_node)
    g.add_node("propose_fix", propose_fix_node)
    g.add_node("approval", remediate.approval)
    g.add_node("apply_fix", apply_fix_node)
    g.add_node("verify", verify_node)
    g.add_node("report", report_node)
    g.add_edge(START, "triage")
    g.add_edge("triage", "investigate")
    g.add_conditional_edges("investigate", after_investigate, ["act", "investigate", "conclude"])
    g.add_conditional_edges("act", after_act, ["investigate", "conclude"])
    g.add_edge("conclude", "propose_fix")
    g.add_conditional_edges("propose_fix", remediate.after_propose, ["approval", "report"])
    g.add_conditional_edges("approval", remediate.after_approval, ["apply_fix", "report"])
    g.add_conditional_edges("apply_fix", remediate.after_apply, ["verify", "report"])
    g.add_edge("verify", "report")
    g.add_edge("report", END)
    return g.compile(checkpointer=checkpointer)
