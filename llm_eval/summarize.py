"""Tables for one evaluation: per model, and per case.

    uv run python -m llm_eval.summarize --eval-id 20261216

Writes results/llm-eval/summary-<eval id>.md and .json.

pass@1     share of runs that passed, with a 95% Wilson interval (small samples)
pass^k     share of cases that passed in ALL k repeats: how often it can be trusted
pass@k     share of cases that passed in at least one of k repeats
consistent share of cases where every repeat reached the same answer (service and fix)
wrong fix  share of runs that proposed a fix that is not the right one
grounded   evidence lines whose numbers all appear in tool results / lines with numbers
judge      mean diagnosis score from llm_eval/judge.py, out of 2
"""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from llm_eval.cases import BY_ID, CASES

RESULTS = Path("results/llm-eval")


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = passed / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _rows(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def load(eval_id: str) -> tuple[list[dict], dict[str, dict]]:
    """The eval's runs (the last one per model, case and repeat) and the judge's verdicts."""
    latest: dict[tuple, dict] = {}
    for r in _rows(RESULTS / "runs.jsonl"):
        if r.get("eval_id") == eval_id:
            latest[(r["label"], r["case"], r["repeat"])] = r
    verdicts = {j["thread_id"]: j["verdict"] for j in _rows(RESULTS / "judgments.jsonl")
                if j.get("eval_id") == eval_id and j.get("verdict")}
    return list(latest.values()), verdicts


def model_stats(runs: list[dict], verdicts: dict[str, dict]) -> dict:
    by_case = defaultdict(list)
    for r in runs:
        by_case[r["case"]].append(r)
    n = len(runs)
    passed = sum(r["grade"]["passed"] for r in runs)
    k = min(len(v) for v in by_case.values()) if by_case else 0
    all_k = sum(all(r["grade"]["passed"] for r in v) for v in by_case.values())
    any_k = sum(any(r["grade"]["passed"] for r in v) for v in by_case.values())
    same = sum(len({(r["grade"]["blamed"], r["grade"]["action"], r["grade"]["target"])
                    for r in v}) == 1 for v in by_case.values())
    fa = [r for r in runs if BY_ID[r["case"]].false_alarm]
    faults = [r for r in runs if not BY_ID[r["case"]].false_alarm]
    grounded = sum(r["groundedness"]["grounded"] for r in runs)
    checkable = sum(r["groundedness"]["total"] for r in runs)
    judged = [verdicts[r["thread_id"]] for r in runs if r["thread_id"] in verdicts]
    replay = defaultdict(int)
    for r in runs:
        for how, count in (r.get("replay") or {}).items():
            replay[how] += count
    calls = sum(replay.values())
    lo, hi = wilson(passed, n)
    return {
        "runs": n, "cases": len(by_case), "k": k, "passed": passed,
        "pass@1": passed / n if n else 0.0, "pass@1_ci95": [lo, hi],
        "pass^k": all_k / len(by_case) if by_case else 0.0,
        "pass@k": any_k / len(by_case) if by_case else 0.0,
        "consistent": same / len(by_case) if by_case else 0.0,
        "fault_pass": sum(r["grade"]["passed"] for r in faults) / len(faults) if faults else None,
        "fault_right_service": (sum(r["grade"]["checks"].get("right_service", False) for r in faults)
                                / len(faults) if faults else None),
        "false_alarm_pass": sum(r["grade"]["passed"] for r in fa) / len(fa) if fa else None,
        "wrong_fix": sum(r["grade"]["wrong_fix"] for r in runs) / n if n else 0.0,
        "grounded": grounded / checkable if checkable else None,
        "judge": statistics.mean(v["diagnosis"] for v in judged) if judged else None,
        "judge_evidence_supports": (sum(v["evidence_supports"] for v in judged) / len(judged)
                                    if judged else None),
        "judged": len(judged),
        "tool_calls": statistics.mean(r["tool_calls"] for r in runs) if runs else 0,
        "tokens": statistics.mean(r["tokens"] for r in runs) if runs else 0,
        "cost_usd_per_run": statistics.mean(r["usage"].get("cost_usd", 0) for r in runs) if runs else 0,
        "cost_usd_total": sum(r["usage"].get("cost_usd", 0) for r in runs),
        "seconds_median": statistics.median(r["seconds"] for r in runs) if runs else 0,
        "errors": sum(1 for r in runs if r.get("error") or not r["grade"]["checks"]["completed"]),
        "replayed_after_api_error": sum(1 for r in runs if r.get("attempt", 1) > 1),
        "replay_exact": replay["exact"] / calls if calls else None,
        "replay_approximate": replay["approximate"], "replay_miss": replay["miss"],
    }


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def render(eval_id: str, stats: dict[str, dict], runs: list[dict]) -> str:
    models = sorted(stats, key=lambda m: (-stats[m]["pass@1"], stats[m]["cost_usd_per_run"]))
    lines = [f"# LLM evaluation {eval_id}", "",
             ("| model | pass@1 (95% CI) | pass^k | pass@k | consistent | faults right | "
             "false alarms right | wrong fix | grounded | judge /2 | tool calls | tokens | "
             "cost/run | median time |"),
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        s = stats[m]
        lo, hi = s["pass@1_ci95"]
        judge = "–" if s["judge"] is None else f"{s['judge']:.2f}"
        lines.append(
            f"| {m} | {pct(s['pass@1'])} ({pct(lo)}–{pct(hi)}) | {pct(s['pass^k'])} | "
            f"{pct(s['pass@k'])} | {pct(s['consistent'])} | {pct(s['fault_pass'])} | "
            f"{pct(s['false_alarm_pass'])} | {pct(s['wrong_fix'])} | {pct(s['grounded'])} | "
            f"{judge} | "
            f"{s['tool_calls']:.1f} | {s['tokens']:,.0f} | ${s['cost_usd_per_run']:.4f} | "
            f"{s['seconds_median']:.0f} s |")
    lines += ["", (f"Runs per model: {', '.join(f'{m} {stats[m]['runs']}' for m in models)}. "
              f"k = repeats per case."
              + "".join(f" {m}: {stats[m]['replayed_after_api_error']} run(s) replayed again after "
                        f"an API error (the last attempt counts)."
                        for m in models if stats[m].get("replayed_after_api_error"))), ""]
    case_ids = [c.id for c in CASES if any(r["case"] == c.id for r in runs)]
    lines += ["## Per case (passed / runs)", "",
              "| case | difficulty | " + " | ".join(models) + " |",
              "|---|---|" + "---|" * len(models)]
    for cid in case_ids:
        cells = []
        for m in models:
            rs = [r for r in runs if r["label"] == m and r["case"] == cid]
            cells.append(f"{sum(r['grade']['passed'] for r in rs)}/{len(rs)}" if rs else "–")
        lines.append(f"| {cid} | {BY_ID[cid].difficulty} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-id", required=True)
    args = p.parse_args()
    runs, verdicts = load(args.eval_id)
    by_model = defaultdict(list)
    for r in runs:
        by_model[r["label"]].append(r)
    stats = {m: model_stats(rs, verdicts) for m, rs in by_model.items()}
    text = render(args.eval_id, stats, runs)
    (RESULTS / f"summary-{args.eval_id}.md").write_text(text)
    (RESULTS / f"summary-{args.eval_id}.json").write_text(json.dumps(stats, indent=1))
    print(text)


if __name__ == "__main__":
    main()
