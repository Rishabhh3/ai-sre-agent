"""Reusable test-harness helpers: inject faults, log changes, wait for symptoms.

This is the operator's side. It knows about the flag system; the agent never
sees anything from here except the change-log text, which must read like a
normal change (record_change refuses text that mentions flags).
"""
import json
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx

from tools import changelog, flags, metrics
from tools.prometheus import instant_query
from tools.scrub import FLAG_TEXT
from tools.service_health import get_service_health

JAEGER = "http://localhost:8080/jaeger/ui/api/v3"
CHECKOUT_OP = "oteldemo.CheckoutService/PlaceOrder"


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def set_flag(name: str, variant: str, confirm_timeout_s: float = 20.0) -> str:
    """Set a demo flag (edits flagd's file, then confirms flagd serves it). Returns the old variant."""
    return flags.set_flag(name, variant, confirm_timeout_s=confirm_timeout_s)


def record_change(service: str, description: str, kind: str = "deploy",
                  changed_by: str = "deploy-bot", hidden_ref: str | None = None) -> int:
    """Log a realistic change, timestamped now (UTC). hidden_ref (e.g. the flag that
    really caused it) is private: rollback_change uses it, the agent never sees it."""
    if FLAG_TEXT.search(description) or FLAG_TEXT.search(service):
        raise ValueError(f"change text must not mention the flag system: {description!r}")
    return changelog.record_change(service, kind, description, changed_by, hidden_ref)


REMOVED_CHANGES = Path("results/evaluation/changes_removed.jsonl")


def last_change_id() -> int:
    with changelog._connect() as conn:
        return conn.execute("SELECT COALESCE(MAX(id), 0) AS id FROM changes").fetchone()["id"]


def remove_changes_after(last_id: int, keep: Path = REMOVED_CHANGES) -> list[int]:
    """Delete the change-log rows a test made (its simulated change, the agent's actions on it),
    so the next test does not see them as history. They are appended to `keep` first."""
    with changelog._connect() as conn:
        rows = conn.execute("SELECT * FROM changes WHERE id > %(id)s ORDER BY id",
                            {"id": last_id}).fetchall()
        if rows:
            keep.parent.mkdir(parents=True, exist_ok=True)
            with keep.open("a") as f:
                for r in rows:
                    f.write(json.dumps({k: str(v) for k, v in r.items()}) + "\n")
            conn.execute("DELETE FROM changes WHERE id > %(id)s", {"id": last_id})
    return [r["id"] for r in rows]


def wait_for(check: Callable[[], tuple[bool, str]], timeout_s: float, interval_s: float = 20,
             label: str = "condition", log: Callable[[str], None] = print,
             sleep: Callable[[float], None] = time.sleep) -> tuple[bool, str, float]:
    """Call check() until it returns (True, detail) or timeout_s passes.
    Returns (met, last detail, seconds waited)."""
    started = time.monotonic()
    while True:
        try:
            met, detail = check()
        except Exception as e:  # noqa: BLE001 - a failed check just means "not yet"
            met, detail = False, f"check failed: {e}"
        waited = time.monotonic() - started
        log(f"[{utc_now()}] {label}: {'yes' if met else 'not yet'} ({detail}) after {waited:.0f} s")
        if met:
            return True, detail, waited
        if waited + interval_s > timeout_s:
            return False, detail, waited
        sleep(interval_s)


def wait_for_symptom(check: Callable[[], tuple[bool, str]], timeout_s: float, **kw):
    return wait_for(check, timeout_s, label="symptom visible", **kw)


def wait_for_lasting_symptom(check: Callable[[], tuple[bool, str]], timeout_s: float,
                             settle_s: float, sleep: Callable[[float], None] = time.sleep,
                             log: Callable[[str], None] = print, **kw):
    """Like an alert rule's 'for:' clause: the symptom must be visible, and still visible
    settle_s later, so metrics and traces hold a few minutes of it. Returns
    (visible, detail, waited seconds)."""
    started = time.monotonic()
    while True:
        left = timeout_s - (time.monotonic() - started)
        visible, detail, _ = wait_for_symptom(check, max(0.0, left), sleep=sleep, log=log, **kw)
        if not visible:
            return False, detail, time.monotonic() - started
        log(f"symptom visible; checking it lasts {settle_s:.0f} s")
        sleep(settle_s)
        try:
            visible, detail = check()
        except Exception as e:  # noqa: BLE001 - a failed check just means "not yet"
            visible, detail = False, f"check failed: {e}"
        if visible:
            return True, detail, time.monotonic() - started
        if time.monotonic() - started >= timeout_s:
            return False, f"came and went: {detail}", time.monotonic() - started


# The monitoring stack, not the shop. Its memory moves with how hard it is queried (the agent's
# own trace searches make Jaeger grow), so the test harness does not count it when it asks
# "is the shop healthy?". The agent still sees it in get_service_health. Preflight checks
# separately that traces can be read (orders_flowing).
MONITORING = ("grafana", "jaeger", "opensearch", "otel-collector", "prometheus")


def healthy_now(ignore: tuple[str, ...] = MONITORING) -> tuple[bool, str]:
    health = get_service_health()
    unusual = {u["service"]: u["reasons"] for u in health["unusual"] if u["service"] not in ignore}
    ignored = sorted(u["service"] for u in health["unusual"] if u["service"] in ignore)
    detail = (f"{len(unusual)} shop services look unusual: {unusual}" if unusual
              else "all shop services normal")
    if ignored:
        detail += f" (monitoring stack, not counted: {', '.join(ignored)} unusual)"
    return not unusual, detail


def wait_for_healthy(timeout_s: float, **kw):
    return wait_for(healthy_now, timeout_s, label="all services normal", **kw)


# ---------- preflight ----------

def orders_flowing() -> tuple[bool, str]:
    """Real orders: PlaceOrder rate > 0 (span metrics) and PlaceOrder spans in Jaeger in 5 min."""
    rate = sum(instant_query(
        'sum(rate(traces_span_metrics_calls_total{service_name="checkout",'
        f'span_name="{CHECKOUT_OP}",span_kind="SPAN_KIND_SERVER"}}[5m]))', label="x").values())
    end = time.time()
    params = {"query.service_name": "checkout", "query.operation_name": CHECKOUT_OP,
              "query.start_time_min": datetime.fromtimestamp(end - 300, UTC).isoformat(),
              "query.start_time_max": datetime.fromtimestamp(end, UTC).isoformat(),
              "query.search_depth": 50}
    resp = httpx.get(f"{JAEGER}/traces", params=params, timeout=30)
    recent = 0
    if resp.status_code == 200:
        for rs in resp.json()["result"]["resourceSpans"]:
            for ss in rs.get("scopeSpans", []):
                for span in ss.get("spans", []):
                    if span["name"] == CHECKOUT_OP and int(span["startTimeUnixNano"]) >= (end - 300) * 1e9:
                        recent += 1
    return rate > 0 and recent > 0, f"PlaceOrder {rate:.3f}/s, {recent} order spans in Jaeger (5 min)"


def flags_all_off() -> tuple[bool, str]:
    on = flags.all_off()
    return not on, "all off" if not on else f"{len(on)} not off"


def caffeinate_running() -> tuple[bool, str]:
    """On macOS, caffeinate must keep the laptop awake. It does not exist elsewhere."""
    if sys.platform != "darwin":
        return True, f"not needed on {sys.platform}"
    out = subprocess.run(["pgrep", "-x", "caffeinate"], capture_output=True, text=True, check=False)
    return out.returncode == 0, "running" if out.returncode == 0 else "not running"


QUIET_MINUTES = 20  # the agent's traces cover 15 min and its metrics 30: a previous test's
                    # errors in that window would look like part of the next incident


def no_recent_errors(minutes: int = QUIET_MINUTES) -> tuple[bool, str]:
    """No shop service had an abnormal error rate in the last `minutes`."""
    lines = [line for line in metrics.query_metrics(None, "error_rate", minutes).get("abnormal", [])
             if line.split(" ", 1)[0] not in MONITORING]
    if lines:
        return False, f"errors in the last {minutes} min: " + "; ".join(lines)[:400]
    return True, f"no abnormal error rate in the last {minutes} min"


def preflight(log: Callable[[str], None] = print) -> dict[str, tuple[bool, str]]:
    checks = {"orders flowing": orders_flowing, "flags all off": flags_all_off,
              "services normal": healthy_now, "no recent errors": no_recent_errors,
              "caffeinate": caffeinate_running}
    results = {}
    for name, check in checks.items():
        try:
            results[name] = check()
        except Exception as e:  # noqa: BLE001
            results[name] = (False, f"check failed: {e}")
        log(f"preflight {name}: {'OK' if results[name][0] else 'FAIL'} ({results[name][1]})")
    return results


# ---------- paid model credit ----------

DEEPSEEK_BALANCE_URL = "https://api.deepseek.com/user/balance"


def deepseek_balance(get=httpx.get) -> float | None:
    """The DeepSeek account's USD balance, or None if it cannot be read."""
    import os

    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        return None
    try:
        resp = get(DEEPSEEK_BALANCE_URL, headers={"Authorization": f"Bearer {key}"}, timeout=15)
        resp.raise_for_status()
        infos = resp.json().get("balance_infos", [])
    except (httpx.HTTPError, ValueError):
        return None
    usd = [float(b["total_balance"]) for b in infos if b.get("currency") == "USD"]
    return usd[0] if usd else None
