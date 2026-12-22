"""LLM-as-judge: is the diagnosis right, beyond the service name?

    uv run python -m llm_eval.judge --eval-id 20261216 [--model deepseek:deepseek-v4-pro]

Code already grades the service, the fix and the numbers (llm_eval/grade.py). The judge
grades what code cannot: whether the stated cause matches the real mechanism, and whether
the evidence supports it. It is given the ground truth (reference-guided grading), the
finding and the proposed fix, and a fixed rubric; temperature 0.

Bias: the judge may favour answers written like its own. The default judge is DeepSeek
V4 Pro, which is also one of the models judged; its scores for itself are worth
reading with that in mind (the summary shows them next to the code-graded results).

Verdicts go to results/llm-eval/judgments.jsonl (one per run, keyed by thread id) and,
with Langfuse configured, to the run's session as the score judge_diagnosis.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

RESULTS = Path("results/llm-eval")
JUDGMENTS = RESULTS / "judgments.jsonl"

RUBRIC = """You grade an on-call agent's diagnosis of an incident against the known truth.

diagnosis score:
2 = the agent names the right service AND a cause consistent with the true mechanism
    (for example "memory climbing to the limit" for a memory leak, "requests failing with
    an invalid token" for a charge failure). For a false alarm: it says there is no
    problem (NO PROBLEM FOUND).
1 = the right service, but the mechanism is missing, vague or wrong; or, for a false
    alarm, INCONCLUSIVE.
0 = the wrong service, or a problem claimed where there is none.

evidence_supports: true if the listed evidence, as written, supports the stated cause
(numbers that show the symptom, timing that ties it to a change). False if the evidence
is beside the point or contradicts the cause.

Judge only what is written. Do not reward length."""

CASE_TEMPLATE = """TRUTH
{truth}
Root-cause service: {service}

AGENT'S FINDING
likely cause: {cause}
service: {blamed}
confidence: {confidence}
evidence:
{evidence}

PROPOSED FIX: {action}"""


class Verdict(BaseModel):
    diagnosis: Literal[0, 1, 2] = Field(description="Score from the rubric")
    evidence_supports: bool
    reason: str = Field(description="One sentence")


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


async def judge_all(eval_id: str, judge_model: str) -> None:
    from langchain_core.messages import HumanMessage, SystemMessage

    from agent.llm import make_model, model_id, structured_method
    from llm_eval.cases import BY_ID

    llm = make_model().with_structured_output(Verdict, method=structured_method(),
                                              include_raw=True)
    judged = {j["thread_id"] for j in _rows(JUDGMENTS) if j.get("judge") == judge_model}
    latest: dict[tuple, dict] = {}  # the attempt that counts (llm_eval.run: API-error replays)
    for r in _rows(RESULTS / "runs.jsonl"):
        if r.get("eval_id") == eval_id and not r.get("error"):
            latest[(r["label"], r["case"], r["repeat"])] = r
    runs = [r for r in latest.values() if r["thread_id"] not in judged]
    print(f"judging {len(runs)} runs of eval {eval_id} with {model_id()}")
    langfuse = _langfuse()
    for r in runs:
        case = BY_ID[r["case"]]
        f = r.get("finding") or {}
        action = r.get("proposed_action") or {}
        prompt = CASE_TEMPLATE.format(
            truth=case.truth, service=case.expect_service or "none (false alarm)",
            cause=f.get("likely_cause", ""), blamed=f.get("service", ""),
            confidence=f.get("confidence", ""),
            evidence="\n".join(f"- {e}" for e in f.get("evidence") or []) or "- (none)",
            action=f"{action.get('action', 'none')}({action.get('target', '')}): "
                   f"{action.get('reason', '')}")
        verdict, error = None, None
        for _ in range(3):
            try:
                out = await llm.ainvoke([SystemMessage(RUBRIC), HumanMessage(prompt)])
                verdict = out.get("parsed")
                if verdict:
                    break
                error = str(out.get("parsing_error"))
            except Exception as e:  # noqa: BLE001 - retried, then recorded
                error = f"{type(e).__name__}: {e}"
                await asyncio.sleep(10)
        row = {"eval_id": eval_id, "thread_id": r["thread_id"], "case": r["case"],
               "label": r["label"], "repeat": r["repeat"], "judge": judge_model,
               "verdict": verdict.model_dump() if verdict else None, "error": error if not verdict else None}
        with JUDGMENTS.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        if verdict and langfuse:
            try:
                langfuse.create_score(name="judge_diagnosis", value=float(verdict.diagnosis),
                                      session_id=r["thread_id"], data_type="NUMERIC",
                                      comment=f"{judge_model}: {verdict.reason}"[:500])
            except Exception as e:  # noqa: BLE001
                print(f"(Langfuse score failed: {e})")
        print(f"{r['label']} {r['case']} r{r['repeat']}: "
              f"{verdict.diagnosis if verdict else 'ERROR'} "
              f"{verdict.reason if verdict else error}")
    if langfuse:
        langfuse.flush()


def _langfuse():
    from agent import tracing
    if not tracing.enabled():
        return None
    try:
        from langfuse import Langfuse
        return Langfuse(mask=tracing.mask)
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-id", required=True)
    p.add_argument("--model", default="deepseek:deepseek-v4-pro")
    args = p.parse_args()
    load_dotenv(".env")
    os.environ["AGENT_MODEL"] = args.model
    os.environ["AGENT_THINKING"] = "off"
    asyncio.run(judge_all(args.eval_id, args.model))


if __name__ == "__main__":
    main()
