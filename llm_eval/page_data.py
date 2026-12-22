"""Build doc/data.js, the run records behind the project page's benchmark charts.

    uv run python -m llm_eval.page_data --before 20261216 --after 20261217-loopfix

"before" and "after" are two evals of the same model. Each run is the attempt that
counts (llm_eval.summarize.load), with its judge verdict.
"""
import argparse
import json
import re
from pathlib import Path

from llm_eval.cases import CASES
from llm_eval.snapshot import DATASET
from llm_eval.summarize import load

OUT = Path("doc/data.js")
DETAIL = re.compile(r" \([^()]*\)$")  # "(3 refused)": the page groups by the reason only
HEADER = "// Generated from results/llm-eval (runs.jsonl, judgments.jsonl) and llm_eval/cases.py\n"


def short(case_id: str) -> str:
    return case_id.split("-", 1)[0]


def case_rows() -> list[dict]:
    return [{"id": short(c.id), "name": c.id.split("-", 1)[1].replace("-", " "),
             "alert": c.alert.removeprefix("ALERT: "), "truth": c.truth,
             "difficulty": c.difficulty, "expect": c.expect_service or "none",
             "recorded": (DATASET / f"{c.id}.json.gz").exists()} for c in CASES]


def run_rows(eval_id: str, tag: str) -> list[dict]:
    runs, verdicts = load(eval_id)
    out = []
    for r in runs:
        g, v = r["grade"], verdicts.get(r["thread_id"]) or {}
        out.append({"e": tag, "c": short(r["case"]), "r": r["repeat"], "p": g["passed"],
                    "wf": g["wrong_fix"], "svc": g["blamed"], "act": g["action"],
                    "tgt": g["target"], "j": v.get("diagnosis"),
                    "usd": round(r["usage"].get("cost_usd", 0), 4), "tok": r["tokens"],
                    "s": round(r["seconds"]), "calls": r["tool_calls"],
                    "stop": DETAIL.sub("", r.get("stop_reason") or ""),
                    "g": [r["groundedness"]["grounded"], r["groundedness"]["total"]]})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    args = p.parse_args()
    data = {"cases": case_rows(),
            "runs": run_rows(args.before, "before") + run_rows(args.after, "after")}
    OUT.write_text(HEADER + "window.EVAL = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"{OUT}: {len(data['runs'])} runs, {sum(c['recorded'] for c in data['cases'])} recorded cases")


if __name__ == "__main__":
    main()
