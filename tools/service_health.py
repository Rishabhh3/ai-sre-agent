"""get_service_health: one-call overview of every shop service.

Only services that look unusual get details; the rest are listed by name.
Every number shown sits next to the service's own baseline value.
"""
import difflib
import json
import re
import subprocess

from tools.baseline import load_baseline
from tools.config import HIDDEN, PROJECT
from tools.prometheus import instant_query

CRASH_WORDS = re.compile(
    r"OutOfMemoryError|Exception|panic|fatal|Killed|Terminating|ERROR", re.IGNORECASE
)
FLAG_WORDS = re.compile(r"feature_flag|flagd", re.IGNORECASE)
NOISE = re.compile(r"JAVA_TOOL_OPTIONS|sun\.misc\.Unsafe|restricted method", re.IGNORECASE)

CPU_RATIO = 1.5     # unusual: CPU over 1.5x its baseline average...
CPU_MIN_GAP = 2.0   # ...and at least 2 points above it (ignores 0.6% -> 1.0% jitter)
MEM_MARGIN = 5.0    # unusual: memory clearly (5 points) above its own baseline max


def _docker(*args: str) -> list[dict]:
    out = subprocess.run(
        ["docker", *args, "--format", "{{json .}}"],
        stdin=subprocess.DEVNULL,  # never inherit the MCP server's stdin
        capture_output=True, text=True, check=True, timeout=10,
    ).stdout
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def _container_logs(name: str, minutes: int) -> list[str]:
    out = subprocess.run(
        ["docker", "logs", "-t", "--since", f"{minutes}m", name],
        stdin=subprocess.DEVNULL,  # never inherit the MCP server's stdin
        check=False, capture_output=True, text=True, timeout=10,
    )
    # stdout and stderr come back separately; timestamps put them back in order
    return sorted((out.stdout + out.stderr).splitlines())


def _scan_logs(name: str, minutes: int, limit: int = 3) -> tuple[list[dict], list[dict]]:
    """Return (crash clues, suppressed noise) from the container's recent logs.

    Noise = lines that contain crash words but are known to be harmless.
    Flag-system lines are dropped entirely: the agent never sees them.
    """
    clues: dict[str, dict] = {}
    noise: dict[str, dict] = {}
    for line in _container_logs(name, minutes):
        stamp, _, msg = line.partition(" ")
        msg = msg.strip()
        if not CRASH_WORDS.search(msg) or FLAG_WORDS.search(msg):
            continue
        bucket = noise if NOISE.search(msg) else clues
        entry = bucket.setdefault(msg[:200], {"message": msg[:200], "count": 0})
        entry["count"] += 1
        entry["last_seen"] = stamp[:19] + "Z"

    def latest(found: dict[str, dict]) -> list[dict]:
        return sorted(found.values(), key=lambda c: c["last_seen"])[-limit:]

    return latest(clues), latest(noise)


def _load_normal() -> dict:
    try:
        return load_baseline()["services"]
    except FileNotFoundError:
        return {}


def _compare(row: dict, normal: dict | None) -> list[str]:
    """Reasons CPU / memory look unusual vs this service's own baseline."""
    if not normal:
        return []
    reasons = []
    cpu, avg = row["cpu_pct_of_core"], normal.get("cpu_pct_avg")
    if avg is not None and cpu > avg * CPU_RATIO and cpu - avg >= CPU_MIN_GAP:
        reasons.append(
            f"cpu {cpu}% of a core vs baseline avg {avg}% ({cpu / max(avg, 0.1):.1f}x)"
        )
    mem, peak = row["mem_pct_of_limit"], normal.get("mem_pct_max")
    if peak is not None and mem > peak + MEM_MARGIN:
        reasons.append(f"memory {mem}% of limit vs baseline max {peak}%")
    return reasons


def _numbers(row: dict, normal: dict | None) -> dict:
    """CPU / memory now, each next to its baseline. Omitted when there is no baseline."""
    normal = normal or {}
    out = {}
    if normal.get("cpu_pct_avg") is not None:
        out["cpu_pct_of_core"] = {
            "now": row["cpu_pct_of_core"],
            "baseline_avg": normal["cpu_pct_avg"],
            "baseline_max": normal.get("cpu_pct_max"),
        }
    if normal.get("mem_pct_max") is not None:
        out["mem_pct_of_limit"] = {
            "now": row["mem_pct_of_limit"],
            "baseline_avg": normal.get("mem_pct_avg"),
            "baseline_max": normal["mem_pct_max"],
        }
    return {k: {f: v for f, v in d.items() if v is not None} for k, d in out.items()}


def _summary(n_unusual: int, names: list[str], baseline: dict) -> str:
    if n_unusual == 0:
        text = f"All {len(names)} services look normal"
        text += " compared with baseline" if baseline else ""
    else:
        verb = "looks" if n_unusual == 1 else "look"
        text = f"{n_unusual} of {len(names)} services {verb} unusual"
    missing = [n for n in names if n not in baseline]
    if not baseline:
        text += "; no baseline file, so CPU/memory not checked (run: python -m tools.baseline)"
    elif missing:
        text += f"; no baseline for {', '.join(missing)} (CPU/memory not checked)"
    return text


def shop_services() -> list[str]:
    """Names of the shop's containers (the flag system is hidden)."""
    ps = _docker("ps", "-a", "--filter", f"label=com.docker.compose.project={PROJECT}")
    return sorted(c["Names"] for c in ps if c["Names"] not in HIDDEN)


def resolve_service(service: str | None) -> tuple[str, dict | None]:
    """Normalise a service name from the agent: (name, None), or ("", error listing valid names)."""
    service = (service or "").strip().lower()
    valid = shop_services()
    if not service:
        return "", {"error": f"service is required. Valid services: {', '.join(valid)}"}
    if service not in valid:
        close = difflib.get_close_matches(service, valid, n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        return "", {"error": f"Unknown service '{service}'.{hint} Valid services: {', '.join(valid)}"}
    return service, None


def get_service_health(window_minutes: int = 15) -> dict:
    names = shop_services()
    if not names:
        return {"summary": "No shop containers found", "unusual": [], "normal": [],
                "suppressed_noise": []}

    info = {i["Name"].lstrip("/"): i for i in _docker("inspect", *names)}
    w = f"{window_minutes}m"
    restarts = instant_query(f"max by (container_name)(resets(container_uptime_seconds[{w}]))")
    cpu = instant_query("max by (container_name)(100 * rate(container_cpu_usage_nanoseconds_total[2m]) / 1e9)")
    mem = instant_query("max by (container_name)(container_memory_percent_ratio)")

    baseline = _load_normal()
    unusual, normal, suppressed = [], [], []

    for name in names:
        state = info[name]["State"]
        status = state["Status"]
        restarted = int(restarts.get(name, 0))
        row = {
            "cpu_pct_of_core": round(cpu.get(name, 0.0), 1),
            "mem_pct_of_limit": round(mem.get(name, 0.0), 1),
        }

        reasons, clues = [], []
        if status != "running":
            reasons.append(f"container is {status}, not running")
        if restarted > 0:
            reasons.append(f"restarted {restarted}x in the last {window_minutes} min (baseline: 0)")
        if state["OOMKilled"]:
            reasons.append("Docker killed it for running out of memory (OOMKilled)")
        if reasons:  # only read logs when something already went wrong
            clues, noise = _scan_logs(name, window_minutes)
            suppressed += [{"service": name, **n} for n in noise]
            if clues:
                reasons.append("crash messages in recent logs (see crash_clues)")
        reasons += _compare(row, baseline.get(name))

        if not reasons:
            normal.append(name)
            continue
        entry = {"service": name, "reasons": reasons}
        if restarted > 0:
            entry["restarts_in_window"] = {"now": restarted, "baseline": 0}
            entry["started_at"] = state["StartedAt"][:19] + "Z"
        entry.update(_numbers(row, baseline.get(name)))
        if clues:
            entry["crash_clues"] = clues
        unusual.append(entry)

    return {
        "summary": _summary(len(unusual), names, baseline),
        "unusual": unusual,
        "normal": normal,
        "suppressed_noise": suppressed,
    }
