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
CPU_FLOOR = 25.0    # ...AND above 25% of one core (a 2x jump from 3% to 7% is not a problem)...
CPU_FLOOR_OF_LIMIT = 0.5  # ...or above 50% of the container's CPU limit, if it has one
CPU_MIN_GAP = 2.0   # query_metrics: CPU only counts as BELOW normal if 2+ points under
MEM_MARGIN = 5.0    # unusual: memory clearly above its own baseline max: 5 points...
MEM_MARGIN_REL = 0.25  # ...or 25% of that max, whichever is more (long-running services drift up)


def mem_threshold(peak: float) -> float:
    """Memory (% of limit) above which memory counts as unusual for a service with this max."""
    return peak + max(MEM_MARGIN, MEM_MARGIN_REL * peak)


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


def cpu_limit_cores(host_config: dict | None) -> float | None:
    """The container's CPU limit in cores (docker --cpus or a CFS quota), or None."""
    host_config = host_config or {}
    if host_config.get("NanoCpus"):
        return host_config["NanoCpus"] / 1e9
    quota, period = host_config.get("CpuQuota") or 0, host_config.get("CpuPeriod") or 0
    return quota / period if quota > 0 and period > 0 else None


def container_cpu_limit(name: str) -> float | None:
    """CPU limit of one container, read with docker inspect (None if unlimited or unknown)."""
    try:
        return cpu_limit_cores(_docker("inspect", name)[0].get("HostConfig"))
    except (subprocess.SubprocessError, IndexError, json.JSONDecodeError):
        return None


def cpu_floor(limit: float | None) -> float:
    """CPU (% of one core) below which CPU is never called unusual."""
    return 100 * limit * CPU_FLOOR_OF_LIMIT if limit else CPU_FLOOR


def cpu_is_high(cpu: float, avg: float | None, limit: float | None) -> bool:
    """Over 1.5x its own baseline AND high in absolute terms."""
    return avg is not None and cpu > avg * CPU_RATIO and cpu > cpu_floor(limit)


def cpu_in_words(cpu: float, limit: float | None) -> str:
    """e.g. '7.5% of one core (low)' or '60% of one core, 75% of its 0.8-core limit (high)'."""
    floor = cpu_floor(limit)
    level = "high" if cpu > floor else "moderate" if cpu > floor / 2 else "low"
    text = f"{cpu:g}% of one core"
    if limit:
        text += f", {cpu / limit:.0f}% of its {limit:g}-core limit"
    return f"{text} ({level})"


def _compare(row: dict, normal: dict | None, limit: float | None = None) -> list[str]:
    """Reasons CPU / memory look unusual vs this service's own baseline."""
    if not normal:
        return []
    reasons = []
    cpu, avg = row["cpu_pct_of_core"], normal.get("cpu_pct_avg")
    if cpu_is_high(cpu, avg, limit):
        reasons.append(
            f"cpu {cpu_in_words(cpu, limit)} vs baseline avg {avg}% ({cpu / max(avg, 0.1):.1f}x)"
        )
    mem, peak = row["mem_pct_of_limit"], normal.get("mem_pct_max")
    if peak is not None and mem > mem_threshold(peak):
        reasons.append(f"memory {mem}% of limit vs baseline max {peak}%")
    return reasons


def _numbers(row: dict, normal: dict | None, limit: float | None = None) -> dict:
    """CPU / memory now, each next to its baseline. Omitted when there is no baseline."""
    normal = normal or {}
    out = {}
    if normal.get("cpu_pct_avg") is not None:
        out["cpu_pct_of_core"] = {
            "now": row["cpu_pct_of_core"],
            "now_in_words": cpu_in_words(row["cpu_pct_of_core"], limit),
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
        limit = cpu_limit_cores(info[name].get("HostConfig"))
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
        reasons += _compare(row, baseline.get(name), limit)

        if not reasons:
            normal.append(name)
            continue
        entry = {"service": name, "reasons": reasons}
        if restarted > 0:
            entry["started_at"] = state["StartedAt"][:19] + "Z"
        # numbers only where they say something: a reason, or at/above the baseline max
        entry.update({k: v for k, v in _numbers(row, baseline.get(name), limit).items()
                      if v["now"] >= v.get("baseline_max", v.get("baseline_avg", 0))})
        if clues:
            entry["crash_clues"] = clues
        unusual.append(entry)

    result = {
        "summary": _summary(len(unusual), names, baseline),
        "unusual": unusual,
        "normal": normal,
    }
    if suppressed:
        result["suppressed_noise"] = suppressed
    return result
