"""get_service_health: one-call overview of every shop service."""
import json
import os
import re
import subprocess

from tools.prometheus import instant_query

PROJECT = os.getenv("OTEL_DEMO_PROJECT", "opentelemetry-demo")
HIDDEN = {"flagd", "flagd-ui"}  # anti-cheat: agent never sees the flag system
CRASH_WORDS = re.compile(
    r"OutOfMemoryError|Exception|panic|fatal|Killed|Terminating|ERROR", re.IGNORECASE
)
FLAG_WORDS = re.compile(r"feature_flag|flagd", re.IGNORECASE)
NOISE = re.compile(r"JAVA_TOOL_OPTIONS|sun\.misc\.Unsafe|restricted method", re.IGNORECASE)


def _docker(*args: str) -> list[dict]:
    out = subprocess.run(
        ["docker", *args, "--format", "{{json .}}"],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def _container_logs(name: str, minutes: int) -> list[str]:
    out = subprocess.run(
        ["docker", "logs", "-t", "--since", f"{minutes}m", name],
        check=False, capture_output=True, text=True, timeout=30,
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

    services, unhealthy = [], []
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
        services.append(row)

    return {
        "window": f"last {window_minutes} min",
        "summary": f"{len(services)} services, {len(unhealthy)} crashed, stopped or restarted",
        "unhealthy": unhealthy,
        "services": services,
        "note": "CPU and memory are shown but not judged; compare with baseline.",
    }