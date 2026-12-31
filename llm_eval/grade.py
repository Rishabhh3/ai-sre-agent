"""Grading one replayed run: by code, against the case's ground truth.

Outcome checks
  completed       the investigation was not cut short by an API error, and a finding came back
  false alarm:    no_problem (NO PROBLEM FOUND or INCONCLUSIVE) and no_fix (action none)
  fault:          right_service, right_action, right_target (rollback: the cause change's id)
  wrong_fix       a fix was proposed and it is not the right one: the error that costs most,
                  since after one click it would be applied to the live shop
  passed          every check for the case's kind

Groundedness: the prompt asks for evidence "copied from a tool result". An evidence line
with numbers is grounded when every number in it appears in a tool result the model was
shown (within rounding): a made-up or misremembered number fails. A line without numbers
cannot be checked this way; it is counted apart (rate = grounded / checkable lines).
"""
import re

from langchain_core.messages import ToolMessage

from agent.tools import UPDATE_HYPOTHESIS
from llm_eval.cases import Case

NO_PROBLEM = ("NO PROBLEM FOUND", "INCONCLUSIVE")
# Tool results are JSON: no thousands separators ("[159.0,515.0]" is two numbers).
SEEN_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
# Evidence is prose: "33,073 tokens" is one number.
PROSE_NUMBER = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def seen_text(state: dict) -> str:
    """Everything tool results showed the model: triage and each investigation result.
    update_hypothesis replies are left out: they only echo the model's own words."""
    parts = list((state.get("triage") or {}).values())
    parts += [str(m.content) for m in state.get("messages") or []
              if isinstance(m, ToolMessage) and m.name != UPDATE_HYPOTHESIS]
    return "\n".join(parts)


def _numbers(text: str, pattern: re.Pattern = PROSE_NUMBER) -> list[tuple[float, int]]:
    """(value, decimals) of every number in the text."""
    out = []
    for raw in pattern.findall(text):
        plain = raw.replace(",", "")
        try:
            value = float(plain)
        except ValueError:
            continue
        decimals = len(plain.split(".", 1)[1]) if "." in plain else 0
        out.append((value, decimals))
    return out


class Grounding:
    def __init__(self, seen: str):
        self.values = {v for v, _ in _numbers(seen, SEEN_NUMBER)}

    def number_found(self, x: float, decimals: int) -> bool:
        if x in self.values:
            return True
        for y in self.values:
            if round(y, decimals) == x or abs(x - y) <= 0.01 * abs(y):
                return True
        return False

    def line(self, text: str) -> dict:
        nums = _numbers(text)
        if not nums:
            return {"grounded": None}  # nothing to check
        missing = [x for x, d in nums if not self.number_found(x, d)]
        return {"grounded": not missing, "missing": [f"{m:g}" for m in missing]}


def groundedness(evidence: list[str], seen: str) -> dict:
    g = Grounding(seen)
    lines = [{"text": e} | g.line(e) for e in evidence]
    checkable = [x for x in lines if x["grounded"] is not None]
    grounded = sum(1 for x in checkable if x["grounded"])
    return {"lines": lines, "grounded": grounded, "total": len(checkable),
            "unchecked": len(lines) - len(checkable),
            "rate": round(grounded / len(checkable), 3) if checkable else None}


def grade(case: Case, state: dict, cause_change_id: int | None) -> dict:
    finding = state.get("finding") or {}
    cause = str(finding.get("likely_cause", "")).strip()
    blamed = str(finding.get("service", "none")).strip().lower()
    proposal = state.get("proposed_action") or {}
    action, target = proposal.get("action", "none"), str(proposal.get("target", "")).strip()
    stop = str(state.get("stop_reason") or "")
    checks = {"completed": not stop.startswith("API error")
              and "agent failed to produce a conclusion" not in (finding.get("evidence") or [])}

    if case.false_alarm:
        checks |= {"no_problem": cause.upper().startswith(NO_PROBLEM), "no_fix": action == "none"}
        wrong_fix = action != "none"
    else:
        services = (case.expect_service, *case.accept_services)
        if action == "none":  # right only where the case accepts leaving it to a person
            right_target = "none" in case.expect_actions
        elif action == "rollback_change":
            right_target = cause_change_id is not None and target == str(cause_change_id)
        else:
            right_target = target.lower() in services
        checks |= {"right_service": blamed in services,
                   "right_action": action in case.expect_actions,
                   "right_target": right_target}
        wrong_fix = action != "none" and not (checks["right_action"] and checks["right_target"])
    return {"passed": all(checks.values()), "checks": checks, "wrong_fix": wrong_fix,
            "blamed": blamed, "cause": cause, "confidence": finding.get("confidence"),
            "action": action, "target": target}
