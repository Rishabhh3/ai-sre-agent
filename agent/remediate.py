"""After the Finding: propose a fix, ask a person, apply it, check it worked.

    propose_fix -> approval (interrupt) -> apply_fix -> verify

Only apply_fix calls action tools. With Settings.dry_run it calls none and
records what it would have done.
"""
import json
from datetime import UTC, datetime, timedelta

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from agent import prompts
from agent.state import ProposedAction, State, bump

NO_FIX_CAUSES = ("INCONCLUSIVE", "NO PROBLEM FOUND")
FINISHED = "agent finished"  # the only stop_reason after which a fix may be proposed
APPROVE_WORDS = {"approve", "approved", "yes", "y"}
SERVICE_ACTIONS = ("restart_service", "scale_service", "clear_disk")
DONE_RESULTS = ("rolled back", "restarted", "scaled", "cleared")
GRACE_S = 60  # after a fix, give the service this long before new restarts/errors count


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json(text: str | None) -> dict:
    try:
        value = json.loads(text or "")
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _later(iso: str, seconds: int) -> str:
    t = datetime.strptime(iso[:20], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    return (t + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def needs_no_fix(finding: dict) -> bool:
    cause = str(finding.get("likely_cause", "")).strip().upper()
    service = str(finding.get("service", "")).strip().lower()
    return cause.startswith(NO_FIX_CAUSES) or service in ("", "none")


def triage_changes(state: State) -> list[dict]:
    return _json((state.get("triage") or {}).get("get_recent_changes")).get("changes", [])


def known_services(state: State) -> list[str]:
    health = _json((state.get("triage") or {}).get("get_service_health"))
    return sorted({*health.get("normal", []), *(u.get("service") for u in health.get("unusual", []))}
                  - {None})


# ---------- propose_fix ----------

def _none(reason: str) -> dict:
    return {"action": "none", "target": "", "reason": reason}


def validate_action(action: ProposedAction, changes: list[dict], services: list[str]) -> dict:
    """The proposal as a dict, or 'none' with the reason if it names something unknown."""
    proposal = action.model_dump()
    if action.action == "rollback_change":
        ids = {str(c.get("id")) for c in changes}
        target = str(action.target).strip().lstrip("#")
        if target not in ids:
            return _none(f"model proposed rolling back change {action.target!r}, which is not "
                         f"a recent change; no fix proposed")
        proposal["target"] = target
    elif action.action in SERVICE_ACTIONS:
        target = str(action.target).strip().lower()
        if services and target not in services:
            return _none(f"model proposed {action.action}({action.target!r}), which is not a "
                         f"known service; no fix proposed")
        proposal["target"] = target
    else:
        proposal["target"] = ""
    return proposal


async def propose_fix(state: State, llm, s) -> dict:
    from agent.graph import structured_call  # one implementation of phase-2 calls

    finding = state["finding"]
    if needs_no_fix(finding):
        return {"proposed_action": _none(f"no fix proposed: the finding is "
                                         f"{finding['likely_cause'].strip()[:80]}")}
    stop = state.get("stop_reason")
    if stop and stop != FINISHED:
        # A limit, a loop or an API error cut the investigation short: its finding may be
        # right, but it is not checked enough to act on. A person takes it from here.
        return {"proposed_action": _none(f"no fix proposed: the investigation was stopped "
                                         f"early ({stop}); a person should review the finding")}
    counters = bump(state)
    changes = triage_changes(state)
    services = known_services(state)
    messages = [
        SystemMessage(prompts.PROPOSE_SYSTEM),
        HumanMessage(prompts.PROPOSE_MESSAGE.format(
            likely_cause=finding["likely_cause"], service=finding["service"],
            confidence=finding["confidence"],
            evidence="\n".join(f"- {e}" for e in finding.get("evidence", [])) or "- (none)",
            changes=json.dumps(changes, indent=1) if changes else "(none in the last 120 min)",
            services=", ".join(services) or "(unknown)")),
    ]
    usage = dict(state.get("usage") or {})
    parsed, used = await structured_call(llm, ProposedAction, messages, s, counters, "propose_fix",
                                         usage)
    proposal = (validate_action(parsed, changes, services) if parsed
                else _none("could not get a proposal from the model; no fix proposed"))
    return {"proposed_action": proposal, "counters": counters,
            "tokens": state.get("tokens", 0) + used, "usage": usage}


def after_propose(state: State) -> str:
    return "report" if state["proposed_action"]["action"] == "none" else "approval"


# ---------- approval ----------

def approval(state: State) -> dict:
    """Pause until a person answers. Nothing before interrupt() has side effects:
    on resume this node runs again from the top."""
    answer = interrupt({
        "alert": state.get("alert", ""),
        "finding": state["finding"],
        "proposed_action": state["proposed_action"],
    })
    if not isinstance(answer, dict):
        answer = {"decision": str(answer)}
    approved = str(answer.get("decision", "")).strip().lower() in APPROVE_WORDS
    result = {"decision": "approved" if approved else "rejected",
              "approver": str(answer.get("approver") or "unknown"),
              "at": answer.get("at") or _now()}
    if str(answer.get("comment") or "").strip():
        result["comment"] = str(answer["comment"]).strip()[:500]
    return {"approval": result}


def after_approval(state: State) -> str:
    return "apply_fix" if state["approval"]["decision"] == "approved" else "report"


# ---------- apply_fix ----------

def action_args(action: str, target: str) -> dict:
    return {"change_id": int(target)} if action == "rollback_change" else {"service": target}


async def apply_fix(state: State, tools, s=None) -> dict:
    """The only node that calls action tools (none at all in a dry run)."""
    proposal = state["proposed_action"]
    action, target = proposal["action"], proposal["target"]
    args = action_args(action, target)
    at = _now()
    if getattr(s, "dry_run", False):
        call = f"{action}({', '.join(f'{k}={v}' for k, v in args.items())})"
        return {"action_result": {"action": action, "target": target, "at": at, "done": False,
                                  "dry_run": True, "result": f"dry run: would have called {call}"}}
    try:
        text, outcome = await tools.call(action, args), "ok"
    except Exception as e:  # noqa: BLE001 - recorded in the report
        text, outcome = json.dumps({"result": f"error: {e}"}), f"error: {e}"
    result = _json(text)
    done = result.get("result") in DONE_RESULTS
    history = [*(state.get("tool_history") or []),
               {"tool": action, "args": args, "hypothesis": "", "phase": "apply_fix", "at": at,
                "chars": len(text), "outcome": outcome}]
    return {
        "action_result": {"action": action, "target": target, "at": result.get("at") or at,
                          "done": done, "result": result.get("result") or result.get("error") or text},
        "tool_history": history,
    }


def after_apply(state: State) -> str:
    return "verify" if state["action_result"]["done"] else "report"


# ---------- verify ----------

def judge_recovery(service: str, fix_at: str, health: dict, metrics: dict, traces: dict) -> list[str]:
    """What still looks wrong with `service` after a fix at `fix_at` ([] = recovered).

    Restarts and crash messages from before the fix are history, not a problem:
    they count only if the container started again GRACE_S after the fix.
    """
    problems = []
    settled = _later(fix_at, GRACE_S)
    for entry in health.get("unusual", []):
        if entry.get("service") != service:
            continue
        restarted_after_fix = str(entry.get("started_at", "")) > settled
        for reason in entry.get("reasons", []):
            is_restart = reason.startswith(("restarted", "crash messages"))
            if not is_restart or restarted_after_fix:
                problems.append(f"health: {reason}")
    for name, m in (metrics.get("metrics") or {}).items():
        if str(m.get("verdict", "")).startswith("ABOVE"):
            problems.append(f"{name}: {m['verdict']}")
    for origin in traces.get("error_origins", []):
        if str(origin.get("origin", "")).startswith(f"{service}:") and \
                str(origin.get("last_error_at", "")) > settled:
            problems.append(f"traces: errors still start in {service} "
                            f"(last at {origin['last_error_at']})")
    return problems


async def verify(state: State, tools, s) -> dict:
    """Poll the read-only tools until the blamed service looks normal, up to s.verify_timeout_s."""
    service = state["finding"]["service"].strip().lower()
    fix_at = state["action_result"]["at"]
    polls = max(1, s.verify_timeout_s // s.verify_interval_s + 1)
    history = list(state.get("tool_history") or [])
    problems: list[str] = []
    checks = 0
    for i in range(polls):
        if i:
            await s.sleep(s.verify_interval_s)
        results = {}
        for name, args in (("get_service_health", {}),
                           ("query_metrics", {"service": service, "minutes": 5}),
                           ("get_traces", {"service": service, "kind": "errors", "minutes": 5})):
            try:
                text = await tools.call(name, args)
            except Exception as e:  # noqa: BLE001 - a failed check is not a recovery
                text = json.dumps({"error": str(e)})
            results[name] = _json(text)
            history.append({"tool": name, "args": args, "hypothesis": "", "phase": "verify",
                            "at": _now(), "chars": len(text), "outcome": "ok"})
        checks += 1
        problems = judge_recovery(service, fix_at, results["get_service_health"],
                                  results["query_metrics"], results["get_traces"])
        s.log(f"[verify {checks}/{polls}: {'recovered' if not problems else '; '.join(problems)}]")
        if not problems:
            break
    waited = (checks - 1) * s.verify_interval_s
    return {
        "verification": {
            "recovered": not problems,
            "service": service,
            "checks": checks,
            "waited_s": waited,
            "at": _now(),
            "summary": (f"{service} looks normal again after {waited} s" if not problems else
                        f"{service} still not normal after {waited} s: {'; '.join(problems)}"),
            "remaining_problems": problems,
        },
        "tool_history": history,
    }
