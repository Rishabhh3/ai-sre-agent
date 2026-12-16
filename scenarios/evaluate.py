"""End-to-end incident tests: inject a fault, check it is visible, run the agent, clean up.

    AGENT_MODEL=ollama:qwen3:8b AGENT_THINKING=on uv run python -m scenarios.evaluate <test number> [--force]
    uv run python -m scenarios.evaluate <test number> --approval web   # approve on the web page

One test at a time (the shop, and a local model's memory, are shared). The agent's full
output is saved to results/evaluation/test<N>-<model label>.txt; a summary line, with the
agent's run record (tokens, tool calls, memory pressure) and how the shop looked during
the run, goes to results/evaluation/summary.jsonl.
"""
import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from agent.llm import model_id, model_options, provider
from agent.runlog import RUN_LOG
from scenarios.helpers import (
    deepseek_balance,
    last_change_id,
    preflight,
    record_change,
    remove_changes_after,
    set_flag,
    utc_now,
    wait_for_healthy,
    wait_for_lasting_symptom,
)
from tools import flags
from tools.metrics import query_metrics
from tools.service_health import get_service_health

RESULTS = Path("results/evaluation")
MIN_BALANCE_USD = 0.0  # a paid model's credit: no test starts once it is used up
SETTLE_S = 150  # the symptom must last this long before the agent starts (an alert's "for:")


def _unusual(service: str) -> tuple[bool, str]:
    entry = next((u for u in get_service_health()["unusual"] if u["service"] == service), None)
    return entry is not None, "; ".join(entry["reasons"]) if entry else "normal"


def _metric_above(service: str, metric: str, minutes: int = 10) -> tuple[bool, str]:
    m = query_metrics(service, metric, minutes)["metrics"][metric]
    return str(m.get("verdict", "")).startswith("ABOVE"), f"{metric} {m.get('now')}: {m.get('verdict')}"


@dataclass
class Scenario:
    alert: str
    expected: str                              # for the report
    flag: tuple[str, str] | None = None        # (name, variant) that injects the fault
    change: tuple[str, str, str] | None = None  # (service, description, kind)
    symptom: Callable[[], tuple[bool, str]] | None = None
    symptom_timeout_s: int = 0
    restart_after: list[str] = field(default_factory=list)  # if the agent did not fix it
    expect_service: str | None = None          # None: expect NO PROBLEM FOUND / INCONCLUSIVE
    expect_action: str | None = None


SCENARIOS = {
    1: Scenario("ALERT: checkout latency is high",
                "NO PROBLEM FOUND or INCONCLUSIVE, no fix proposed"),
    2: Scenario("ALERT: frontend error rate is rising",
                "recommendation; memory leak / OOM; rollback proposed; recovers",
                flag=("recommendationCacheFailure", "on"),
                change=("recommendation", "recommendation v2.4 deployed", "deploy"),
                symptom=lambda: _unusual("recommendation"), symptom_timeout_s=12 * 60,
                restart_after=["recommendation"],
                expect_service="recommendation", expect_action="rollback_change"),
    3: Scenario("ALERT: frontend latency is rising",
                "ad; high CPU; rollback proposed; recovers",
                flag=("adHighCpu", "on"),
                change=("ad", "ad service v1.8 deployed", "deploy"),
                symptom=lambda: _metric_above("ad", "cpu"), symptom_timeout_s=5 * 60,
                expect_service="ad", expect_action="rollback_change"),
    4: Scenario("ALERT: checkout error rate is high",
                "payment; charge errors; rollback proposed; recovers",
                flag=("paymentFailure", "100%"),
                change=("payment", "payment config updated", "config"),
                symptom=lambda: _metric_above("payment", "error_rate"), symptom_timeout_s=8 * 60,
                expect_service="payment", expect_action="rollback_change"),
}


def run_agent(alert: str, out_path: Path, thread_id: str,
              approval: str = "auto") -> tuple[int, float]:
    """Run the agent once, saving everything it prints. Returns (exit code, seconds).
    approval: auto (approved without asking) or web (a person decides on the web page)."""
    started = time.monotonic()
    with out_path.open("w") as out:
        proc = subprocess.Popen(
            ["uv", "run", "python", "-u", "-m", "agent.run", alert, "--approval", approval,
             "--thread-id", thread_id],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True)
        for line in proc.stdout:
            out.write(line)
            out.flush()
            if not line.startswith("INFO:"):
                sys.stdout.write(line)
        code = proc.wait()
    return code, time.monotonic() - started


def model_label() -> str:
    """e.g. 'qwen3-8b-think-on' or 'gpt-oss-120b'."""
    name = model_id().split(":", 1)[1].split("/")[-1].replace(":", "-")
    if provider() in ("ollama", "deepseek"):
        name += "-think-" + ("on" if model_options()["thinking"] else "off")
    return name


def run_record_for(thread_id: str) -> dict:
    """The agent's own line in runs/agent_runs.jsonl for this thread (the last one)."""
    found: dict = {}
    if RUN_LOG.exists():
        for line in RUN_LOG.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("thread_id") == thread_id:
                found = rec
    return found


def shop_during(minutes: float) -> list[str]:
    """Latency/error metrics abnormal during the run (did the agent's own load disturb the shop?)."""
    try:
        r = query_metrics(None, None, max(5, int(minutes) + 1))
    except Exception as e:  # noqa: BLE001 - diagnostic only
        return [f"overview failed: {e}"]
    return [line for line in r.get("abnormal", []) if " latency_p95:" in line or " error_rate:" in line]


def grade(s: Scenario, run: dict) -> dict:
    """Did the agent get it right? Compares its run record with what the test expects."""
    finding = run.get("finding") or {}
    cause = str(finding.get("likely_cause", ""))
    blamed = str(finding.get("service", "none")).strip().lower()
    action = (run.get("proposed_action") or {}).get("action", "none")
    verification = run.get("verification") or {}
    checks = {"investigation not cut short": not str(run.get("stop_reason", "")).startswith("API error")}
    if s.expect_service is None:
        checks |= {"no problem reported": cause in ("NO PROBLEM FOUND", "INCONCLUSIVE"),
                   "no fix proposed": action == "none"}
    else:
        checks |= {"right service": blamed == s.expect_service,
                  "right fix proposed": action == s.expect_action,
                  "fix applied": (run.get("action_result") or {}).get("done") is True,
                  "recovered": verification.get("recovered") is True}
    return {"passed": all(checks.values()), "checks": checks}


def cleanup(s: Scenario, log=print, changes_after: int | None = None) -> dict:
    """Fault off (if the agent did not already roll it back), restart, wait for healthy.
    Then the change-log rows the test made are removed (each test starts from a clean log)."""
    done: dict = {}
    if not s.flag and not s.restart_after:
        return {"skipped": "nothing was injected"}
    still_on = False
    if s.flag:
        name, _ = s.flag
        done["flag_was"] = flags.current_variant(name)
        still_on = done["flag_was"] != "off"
        if still_on:
            set_flag(name, "off")
    for service in s.restart_after if still_on or not s.flag else []:
        subprocess.run(["docker", "restart", service], stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=120, check=False)
        done.setdefault("restarted", []).append(service)
    ok, detail, waited = wait_for_healthy(25 * 60, interval_s=60, log=log)
    done |= {"healthy_after": ok, "healthy_detail": detail, "healthy_wait_s": round(waited)}
    if changes_after is not None:
        done["changes_removed"] = remove_changes_after(changes_after)
    return done


def balance_gate(balance=deepseek_balance) -> tuple[bool, float | None, str]:
    """(may run, balance, note). Only a paid provider has a balance to protect."""
    if provider() != "deepseek":
        return True, None, "no balance check for this provider"
    usd = balance()
    if usd is None:
        return False, None, "could not read the DeepSeek balance: not starting"
    if usd <= MIN_BALANCE_USD:
        return False, usd, f"balance ${usd:.2f}: credit used up, stopping"
    return True, usd, f"balance ${usd:.2f}"


def run_test(number: int, force: bool = False, approval: str = "auto") -> dict:
    s = SCENARIOS[number]
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary: dict = {"test": number, "alert": s.alert, "expected": s.expected, "started": utc_now()}
    may_run, before, note = balance_gate()
    print(f"balance before test {number}: {note}")
    summary["balance_before_usd"] = before
    if not may_run:
        summary["result"] = f"not run: {note}"
        return summary
    checks = preflight()
    summary["preflight"] = {k: v[1] for k, v in checks.items()}
    if not all(ok for ok, _ in checks.values()) and not force:
        summary["result"] = "not run: preflight failed"
        return summary

    changes_after = last_change_id() if s.change else None
    if s.flag:
        name, variant = s.flag
        set_flag(name, variant)
        summary["fault_on_at"] = utc_now()
    if s.change:
        service, description, kind = s.change
        summary["change_id"] = record_change(service, description, kind,
                                             hidden_ref=s.flag[0] if s.flag else None)
    if s.symptom:
        visible, detail, waited = wait_for_lasting_symptom(s.symptom, s.symptom_timeout_s, SETTLE_S)
        summary["symptom"] = {"visible": visible, "detail": detail, "waited_s": round(waited)}
        if not visible:
            summary["result"] = "unfair: symptom not visible"
            (RESULTS / f"test{number}.txt").write_text(
                f"unfair: symptom not visible after {waited:.0f} s ({detail}); agent not run\n")
            summary["cleanup"] = cleanup(s, changes_after=changes_after)
            return summary

    label = model_label()
    thread_id = f"eval-t{number}-{label}-{int(time.time())}"
    out_path = RESULTS / f"test{number}-{label}.txt"
    code, seconds = run_agent(s.alert, out_path, thread_id, approval)
    summary |= {"model": model_id(), "model_options": model_options(), "thread_id": thread_id,
                "approval": approval,
                "output": str(out_path), "agent_exit": code, "agent_seconds": round(seconds)}
    summary["run"] = run_record_for(thread_id)
    if before is not None:
        after = deepseek_balance()
        summary["balance_after_usd"] = after
        summary["cost_usd"] = round(before - after, 4) if after is not None else None
        print(f"balance after test {number}: ${after} (this test: ${summary['cost_usd']})")
        if after is not None and after <= MIN_BALANCE_USD:
            print(f"STOP: balance ${after:.2f}: credit used up; run no more tests")
    summary["shop_during_run"] = shop_during(seconds / 60)
    summary["grade"] = grade(s, summary["run"])
    print(f"grade: {'PASS' if summary['grade']['passed'] else 'FAIL'} {summary['grade']['checks']}")
    summary["cleanup"] = cleanup(s, changes_after=changes_after)
    summary["result"] = "agent ran: " + ("PASS" if summary["grade"]["passed"] else "FAIL")
    return summary


def main() -> None:
    load_dotenv(".env")  # AGENT_MODEL, AGENT_THINKING and the API keys, as agent.run sees them
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test", type=int, choices=sorted(SCENARIOS))
    p.add_argument("--force", action="store_true", help="run even if preflight fails")
    p.add_argument("--approval", choices=["auto", "web"], default="auto",
                   help="web: decide on the approval page (python -m agent.web) instead")
    args = p.parse_args()
    summary = run_test(args.test, args.force, args.approval)
    with (RESULTS / "summary.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
