"""get_service_health: one-call overview of every shop service."""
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


def _crash_clues(name: str, minutes: int, limit: int = 3) -> list[dict]:
    seen: dict[str, dict] = {}
    for line in _container_logs(name, minutes):
        stamp, _, msg = line.partition(" ")
        msg = msg.strip()
        if not CRASH_WORDS.search(msg) or FLAG_WORDS.search(msg) or NOISE.search(msg):
            continue
        clue = seen.setdefault(msg[:200], {"message": msg[:200], "count": 0})
        clue["count"] += 1
        clue["last_seen"] = stamp[:19] + "Z"
    return sorted(seen.values(), key=lambda c: c["last_seen"])[-limit:]

CPU_RATIO = 2.0     # flag CPU above 2x normal...
CPU_MIN_GAP = 2.0   # ...and at least 2 percentage points above normal
MEM_MARGIN = 5.0    # flag memory 5 points above the healthy peak


def _load_normal() -> dict:
    try:
        return load_baseline()["services"]
    except FileNotFoundError:
        return {}


def _compare(row: dict, normal: dict | None) -> list[str]:
    if not normal:
        return []
    notes = []
    cpu, avg = row["cpu_pct_of_core"], normal.get("cpu_pct_avg")
    if (
        avg is not None
        and cpu > max(avg * CPU_RATIO, normal.get("cpu_pct_max", 0))
        and cpu - avg >= CPU_MIN_GAP
    ):
        notes.append(f"cpu {cpu / max(avg, 0.1):.1f}x normal ({cpu}% vs {avg}%)")
    mem, peak = row["mem_pct_of_limit"], normal.get("mem_pct_max")
    if peak is not None and mem > peak + MEM_MARGIN:
        notes.append(f"memory above healthy peak ({mem}% vs max {peak}%)")
    return notes

def get_service_health(window_minutes: int = 15) -> dict:
    ps = _docker("ps", "-a", "--filter", f"label=com.docker.compose.project={PROJECT}")
    names = sorted(c["Names"] for c in ps if c["Names"] not in HIDDEN)
    if not names:
        return {"summary": "No shop containers found", "unhealthy": [], "services": []}

    info = {i["Name"].lstrip("/"): i for i in _docker("inspect", *names)}
    w = f"{window_minutes}m"
    restarts = instant_query(f"max by (container_name)(resets(container_uptime_seconds[{w}]))")
    cpu = instant_query("max by (container_name)(100 * rate(container_cpu_usage_nanoseconds_total[2m]) / 1e9)")
    mem = instant_query("max by (container_name)(container_memory_percent_ratio)")

    normal = _load_normal()
    services, unhealthy, unusual = [], [], []

    for name in names:
        state = info[name]["State"]
        row = {
            "service": name,
            "status": state["Status"],
            "started_at": state["StartedAt"][:19] + "Z",
            "restarts_in_window": int(restarts.get(name, 0)),
            "docker_restart_count": info[name]["RestartCount"],
            "oom_killed": state["OOMKilled"],
            "cpu_pct_of_core": round(cpu.get(name, 0.0), 1),
            "mem_pct_of_limit": round(mem.get(name, 0.0), 1),
        }
        if row["status"] != "running" or row["restarts_in_window"] > 0 or row["oom_killed"]:
            row["crash_clues"] = _crash_clues(name, window_minutes)
            unhealthy.append(name)

        notes = _compare(row, normal.get(name))
        if notes:
            row["vs_normal"] = notes
            unusual.append(name)

        services.append(row)

    return {
        "window": f"last {window_minutes} min",
        "summary": (
            f"{len(services)} services, {len(unhealthy)} crashed or restarted, "
            f"{len(unusual)} unusual vs normal"
        ),
        "unhealthy": unhealthy,
        "unusual": unusual,
        "services": services,
        "note": "compared with baseline" if normal else "no baseline file; run: python -m tools.baseline",
    }