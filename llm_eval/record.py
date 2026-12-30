"""Record incident snapshots from the live shop, one case at a time.

    uv run python -m llm_eval.record                 # every case without a snapshot yet
    uv run python -m llm_eval.record c05-ad-high-cpu --dataset datasets/new-tools

--dataset is the folder to save to (default: datasets/incidents). A snapshot already there
is never overwritten, because published results depend on it: to record a case again, use
another folder.

Per case: wait for a clean shop (preflight), log the case's changes, inject its fault,
wait until the symptom has lasted SETTLE_S (an alert's "for:"), capture the snapshot,
then clean up: fault off, restart what the flag does not undo, wait for healthy, remove
the change-log rows the case made. A fault that never shows is recorded as unfair and
no snapshot is written. Progress goes to results/llm-eval/record.jsonl.

No model is called: recording is free. The agent's own tools do the capturing, through
the MCP server, so a snapshot holds exactly what the agent would have seen.
"""
import argparse
import asyncio
import json
import subprocess
import time
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

from agent.run import SERVERS
from agent.tools import Toolbox
from llm_eval.cases import BY_ID, CASES, Case
from llm_eval.snapshot import DATASET, capture, save, snapshot_path
from scenarios.helpers import (
    MONITORING,
    last_change_id,
    preflight,
    remove_changes_after,
    set_flag,
    utc_now,
    wait_for_healthy,
    wait_for_lasting_symptom,
)
from tools import changelog, flags
from tools.metrics import query_metrics
from tools.scrub import FLAG_TEXT, redact_flag_names
from tools.service_health import get_service_health

warnings.filterwarnings("ignore", message=".*langchain.mcp.*is in beta")
from langchain.mcp import MCPAdapter

SETTLE_S = 150
LOG = Path("results/llm-eval/record.jsonl")
PREFLIGHT_WAIT_S = 45 * 60


def visible(services: tuple[str, ...]):
    """The fault shows: one of the services is unusual in health, or has a metric above
    normal over the last 10 minutes."""
    def check() -> tuple[bool, str]:
        unusual = {u["service"]: u["reasons"] for u in get_service_health()["unusual"]}
        for s in services:
            if s in unusual:
                return True, f"{s} unusual: {'; '.join(unusual[s])}"[:300]
        for s in services:
            above = [f"{name} {m.get('now')} ({m.get('verdict')})"
                     for name, m in query_metrics(s, None, 10)["metrics"].items()
                     if str(m.get("verdict", "")).startswith("ABOVE")]
            if above:
                return True, f"{s}: {', '.join(above)}"[:300]
        return False, f"{', '.join(services)} normal"
    return check


def wait_for_clean_shop(log=print) -> dict:
    """Preflight until it passes (a previous case's errors must leave the windows first)."""
    started = time.monotonic()
    while True:
        checks = preflight(log=log)
        if all(ok for ok, _ in checks.values()):
            return {k: v[1] for k, v in checks.items()}
        if time.monotonic() - started > PREFLIGHT_WAIT_S:
            raise RuntimeError(f"shop not clean after {PREFLIGHT_WAIT_S / 60:.0f} min: "
                               f"{ {k: v[1] for k, v in checks.items() if not v[0]} }")
        log("preflight not clean yet; checking again in 2 min")
        time.sleep(120)


def log_changes(case: Case) -> dict[str, list[int] | int | None]:
    ids: dict = {"cause": None, "decoys": []}
    now = datetime.now(UTC)
    for c in sorted(case.changes, key=lambda c: -c.minutes_ago):
        if FLAG_TEXT.search(c.description):
            raise ValueError(f"change text must not mention the flag system: {c.description!r}")
        at = now - timedelta(minutes=c.minutes_ago) if c.minutes_ago else None
        cid = changelog.record_change(c.service, c.kind, c.description, "deploy-bot",
                                      hidden_ref=case.flag[0] if c.cause and case.flag else None,
                                      changed_at=at)
        if c.cause:
            ids["cause"] = cid
        else:
            ids["decoys"].append(cid)
    return ids


def leak_check(snapshot: dict, case: Case) -> list[str]:
    """No flag name or flag word anywhere in what the agent could be shown."""
    bad = []
    for key, text in snapshot["calls"].items():
        if redact_flag_names(text)[1] or (case.flag and case.flag[0].lower() in text.lower()):
            bad.append(key)
    return bad


def cleanup(case: Case, changes_after: int, log=print) -> dict:
    done: dict = {}
    if case.flag:
        done["flag_was"] = flags.current_variant(case.flag[0])
        if done["flag_was"] != "off":
            set_flag(case.flag[0], "off", confirm_timeout_s=90)
        for service in case.restart_after:
            subprocess.run(["docker", "restart", service], stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=180, check=False)
            done.setdefault("restarted", []).append(service)
        ok, detail, waited = wait_for_healthy(25 * 60, interval_s=60, log=log)
        done |= {"healthy_after": ok, "healthy_detail": detail, "healthy_wait_s": round(waited)}
    done["changes_removed"] = remove_changes_after(changes_after)
    return done


def abnormal_now(minutes: int) -> list[str]:
    """Metrics above normal in the last `minutes`, shop services only."""
    return [line for line in query_metrics(None, None, minutes).get("abnormal", [])
            if "ABOVE" in line and line.split(" ", 1)[0] not in MONITORING]


CAPTURE_ATTEMPTS = 3


async def capture_checked(case: Case, log=print) -> dict:
    """Capture, noting what was abnormal just before and just after. The capture runs in
    the same machine as the shop; on a false alarm the shop must still be clean after it,
    else (the capture, or a passing hiccup, disturbed it) wait and capture again."""
    for attempt in range(1, CAPTURE_ATTEMPTS + 1):
        before = abnormal_now(5)
        async with MCPAdapter(SERVERS) as adapter:
            tools = Toolbox.from_langchain(await adapter.list_tools())
            snapshot = await capture(tools, log=log)
        after = abnormal_now(2)
        snapshot |= {"abnormal_before": before, "abnormal_after": after, "attempts": attempt}
        if not case.false_alarm or not after or attempt == CAPTURE_ATTEMPTS:
            return snapshot
        log(f"shop disturbed during the capture ({'; '.join(after)[:300]}): waiting to capture again")
        wait_for_healthy(15 * 60, interval_s=60, log=log)
        await asyncio.sleep(120)
    return snapshot


async def record_case(case: Case, dataset: Path = DATASET, log=print) -> dict:
    row: dict = {"case": case.id, "dataset": str(dataset), "started": utc_now()}
    row["preflight"] = wait_for_clean_shop(log)
    changes_after = last_change_id()
    try:
        row["change_ids"] = log_changes(case)
        if case.flag:
            set_flag(*case.flag, confirm_timeout_s=90)
            row["fault_on_at"] = utc_now()
            ok, detail, waited = wait_for_lasting_symptom(
                visible(case.symptom_services), case.symptom_timeout_s, SETTLE_S, log=log)
            row["symptom"] = {"visible": ok, "detail": detail, "waited_s": round(waited)}
            if not ok:
                row["result"] = "unfair: symptom not visible"
                return row
        snapshot = await capture_checked(case, log)
        leaks = leak_check(snapshot, case)
        if leaks:
            row["result"] = f"not saved: flag text in {len(leaks)} results"
            row["leaks"] = leaks[:10]
            return row
        snapshot |= {"case": case.id, "alert": case.alert,
                     "meta": {"change_ids": row["change_ids"], "symptom": row.get("symptom"),
                              "fault_on_at": row.get("fault_on_at"),
                              "abnormal_before": snapshot.pop("abnormal_before"),
                              "abnormal_after": snapshot.pop("abnormal_after"),
                              "capture_attempts": snapshot.pop("attempts")}}
        path = save(snapshot, snapshot_path(dataset, case.id))
        row |= {"result": "recorded", "snapshot": str(path), "calls": len(snapshot["calls"]),
                "capture_errors": len(snapshot["capture_errors"]),
                "captured_at": snapshot["captured_at"], "finished_at": snapshot["finished_at"]}
        return row
    finally:
        row["cleanup"] = cleanup(case, changes_after, log)
        row["ended"] = utc_now()


def to_record(case_ids: list[str], dataset: Path) -> list[Case]:
    """The cases to record into `dataset`. Named cases already there are refused here,
    before anything touches the shop."""
    if not case_ids:
        return [c for c in CASES if not snapshot_path(dataset, c.id).exists()]
    if unknown := [c for c in case_ids if c not in BY_ID]:
        raise ValueError(f"unknown case: {', '.join(unknown)}")
    if there := [c for c in case_ids if snapshot_path(dataset, c).exists()]:
        raise ValueError(f"already recorded in {dataset}: {', '.join(there)}. Snapshots are "
                         "never overwritten; choose another folder with --dataset")
    return [BY_ID[c] for c in dict.fromkeys(case_ids)]


def main() -> None:
    load_dotenv(".env")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*", help="case ids (default: every case not recorded yet)")
    p.add_argument("--dataset", type=Path, default=DATASET,
                   help="folder to save snapshots to (default: %(default)s)")
    args = p.parse_args()
    try:
        todo = to_record(args.cases, args.dataset)
    except ValueError as e:
        p.error(str(e))
    print(f"recording {len(todo)} cases to {args.dataset}: {', '.join(c.id for c in todo)}")
    print(f"(the monitoring stack, {', '.join(MONITORING)}, is not counted in 'healthy')")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for case in todo:
        print(f"\n===== {case.id} ({utc_now()}) =====")
        try:
            row = asyncio.run(record_case(case, args.dataset))
        except Exception as e:  # noqa: BLE001 - one broken case must not stop the night
            row = {"case": case.id, "dataset": str(args.dataset), "result": f"error: {e}", "ended": utc_now()}
        with LOG.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(json.dumps({k: row.get(k) for k in ("case", "result", "symptom", "calls")}, default=str))


if __name__ == "__main__":
    main()
