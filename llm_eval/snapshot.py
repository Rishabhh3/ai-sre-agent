"""Record once, replay many times.

capture(): while an incident is live, call every read-only tool over a grid of arguments
through the same MCP server the agent uses, and keep each result's exact text.

ReplayToolbox: a Toolbox (agent/tools.py) that answers from a snapshot, so every model
sees the same evidence. A call the grid did not cover gets the nearest time window
recorded for the same tool and target (counted as approximate); anything else gets the
answer the real server gives: unknown arguments are ignored, a bad value or a missing
required argument gets the server's validation-error text, an unknown service the tool's
own "unknown service" reply. A call that still has no answer raises "no data recorded"
(counted as a miss; the graph shows the model an error, as for a failed tool).

Snapshot file: <dataset folder>/<case id>.json.gz (default folder: datasets/incidents)
  {"case": id, "captured_at": UTC, "meta": {...change ids, symptom...},
   "specs": [{name, description, schema}], "calls": {call key: text}}
Only tool results are stored: they went through the server's scrub(), like everything
the agent sees.
"""
import asyncio
import gzip
import json
import math
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

from agent.graph import call_key
from agent.tools import READ_ONLY, Tool, Toolbox

DATASET = Path("datasets/incidents")
METRICS = ("latency_p95", "error_rate", "request_rate", "cpu", "memory")
COMMANDS = ("disk_usage", "container_config", "network_settings", "recent_output")
WINDOW_ARGS = ("minutes", "since_minutes", "limit")
TARGET_ARGS = ("service", "container")
UNKNOWN = "zz-unknown-service"  # recorded once per tool: the real "unknown service" reply


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def grid(services: list[str], containers: list[str]) -> list[tuple[str, dict]]:
    """Every call to record, the likeliest first (they are closest to the alert moment)."""
    calls: list[tuple[str, dict]] = [
        ("get_service_health", {}),
        ("get_recent_changes", {"since_minutes": 120}),
        ("query_metrics", {}),
        ("run_safe_command", {"command": "list_containers"}),
    ]
    calls += [("get_traces", {"service": s, "kind": k}) for s in services for k in ("errors", "slow")]
    calls += [("query_metrics", {"service": s}) for s in services]
    calls += [("run_safe_command", {"command": c, "container": n}) for n in containers for c in COMMANDS]
    calls += [("get_recent_changes", {"since_minutes": m})
              for m in (10, 15, 30, 60, 90, 180, 240, 360, 720, 1440)]
    calls += [("query_metrics", {"service": s, "metric": x}) for s in services for x in METRICS]
    for m in (10, 60):
        calls += [("query_metrics", {"metric": x, "minutes": m}) for x in (None, *METRICS)]
        calls += [("query_metrics", {"service": s, "minutes": m}) for s in services]
    calls += [("query_metrics", {"metric": x}) for x in METRICS]
    # Trace searches are the heaviest calls and run in the same machine as the shop: only
    # the windows the agent uses (default 15 min, sometimes 5 or 30).
    for m in (5, 30):
        calls += [("get_traces", {"service": s, "kind": k, "minutes": m})
                  for s in services for k in ("errors", "slow")]
    calls += [("query_metrics", {"service": UNKNOWN}), ("get_traces", {"service": UNKNOWN}),
              ("run_safe_command", {"command": "recent_output", "container": UNKNOWN})]
    return calls


def key_for(tools: Toolbox, name: str, args: dict) -> str:
    return call_key(name, tools.normalize(name, {k: v for k, v in args.items() if v is not None}))


# Every call the capture makes runs in the same machine as the shop. With 8 at a time the
# shop itself slowed down (latency up 2x in several services while recording): measuring
# changed what was measured. Two at a time keeps the capture's own load small.
PARALLEL = 2


async def capture(tools: Toolbox, log: Callable[[str], None] = print,
                  parallel: int = PARALLEL) -> dict:
    """Record the grid. Returns the snapshot (without case metadata)."""
    started = utc_now()
    health = json.loads(await tools.call("get_service_health", {}))
    services = sorted({*health.get("normal", []), *(u["service"] for u in health.get("unusual", []))})
    listing = json.loads(await tools.call("run_safe_command", {"command": "list_containers"}))
    containers = sorted(line.split(":", 1)[0] for line in listing.get("output", []))
    plan = grid(services, containers)
    calls: dict[str, str] = {}
    errors: list[str] = []
    gate = asyncio.Semaphore(parallel)

    async def one(name: str, args: dict) -> None:
        key = key_for(tools, name, args)
        if key in calls:
            return
        calls[key] = ""  # reserve: the same call twice in the plan runs once
        async with gate:
            try:
                calls[key] = await tools.call(name, {k: v for k, v in args.items() if v is not None})
            except Exception as e:  # noqa: BLE001 - kept as the tool's answer
                calls[key] = f"error: {' '.join(str(e).split())[:300]}"
                errors.append(key)

    # The triage pair first and alone, so it is the closest record of the alert moment.
    await one("get_service_health", {})
    await one("get_recent_changes", {"since_minutes": 120})
    await asyncio.gather(*(one(n, a) for n, a in plan))
    log(f"captured {len(calls)} calls ({len(errors)} errors) between {started} and {utc_now()}")
    return {
        "captured_at": started,
        "finished_at": utc_now(),
        "services": services,
        "containers": containers,
        "specs": [{"name": t.name, "description": t.description, "schema": t.schema}
                  for t in tools.tools.values() if t.name in READ_ONLY],
        "calls": calls,
        "capture_errors": errors,
    }


def snapshot_path(dataset: Path, case_id: str) -> Path:
    return dataset / f"{case_id}.json.gz"


def save(snapshot: dict, path: Path) -> Path:
    """Write a new snapshot. An existing one is never overwritten: results depend on it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "xt", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, separators=(",", ":"))
    return path


def load(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


# ---------- replay ----------

def _split(key: str) -> tuple[str, dict]:
    name, _, args = key.partition(" ")
    return name, json.loads(args)


def _window_distance(want: dict, have: dict) -> float:
    """How far apart two calls' time windows are (log scale); inf if anything else differs."""
    if {k: v for k, v in want.items() if k not in WINDOW_ARGS} != \
       {k: v for k, v in have.items() if k not in WINDOW_ARGS}:
        return math.inf
    d = 0.0
    for k in WINDOW_ARGS:
        a, b = want.get(k), have.get(k)
        if a == b:
            continue
        if a is None or b is None:
            return math.inf
        d += abs(math.log(max(float(a), 1)) - math.log(max(float(b), 1)))
    return d


class ReplayToolbox(Toolbox):
    """Read-only tools answered from a snapshot. Action tools are absent: replays are dry
    runs, and the graph's dry run never calls them."""

    def __init__(self, snapshot: dict):
        self.snapshot = snapshot
        self.calls: dict[str, str] = snapshot["calls"]
        self.by_tool: dict[str, list[tuple[dict, str]]] = {}
        for key, text in self.calls.items():
            name, args = _split(key)
            self.by_tool.setdefault(name, []).append((args, text))
        self.stats: Counter = Counter()
        self.log: list[dict] = []
        tools = [Tool(s["name"], s["description"], s["schema"], self._runner(s["name"]))
                 for s in snapshot["specs"]]
        super().__init__(tools)

    def _runner(self, name: str) -> Callable[[dict], Awaitable[str]]:
        async def run(args: dict) -> str:
            return self.answer(name, args)
        return run

    def _clean(self, name: str, args: dict) -> dict:
        """As the MCP server would see them: validated, coerced, names normalized."""
        props = self.tools[name].schema.get("properties") or {}
        out = {}
        for k, v in args.items():
            if k not in props:
                continue  # the server ignores arguments it does not know
            if isinstance(v, str) and k in TARGET_ARGS:
                v = v.strip().lower()
            if k in WINDOW_ARGS and v is not None and not (isinstance(v, str) and not v.strip()):
                try:
                    v = int(float(v))
                except (TypeError, ValueError):
                    raise ValueError(f"{k}\n  Input should be a valid integer, unable to parse "
                                     f"string as an integer") from None
            allowed = _enum(props[k])
            if allowed and v not in (None, "") and v not in allowed:
                raise ValueError(f"{k}\n  Input should be "
                                 f"{', '.join(map(repr, allowed[:-1]))} or {allowed[-1]!r}")
            out[k] = v
        for r in self.tools[name].schema.get("required") or []:
            if out.get(r) in (None, ""):
                raise ValueError(f"{r}\n  Field required")
        return out

    def answer(self, name: str, args: dict) -> str:
        try:
            clean = self._clean(name, args)
        except ValueError as e:  # the server answers with the validation error, as text
            self._note(name, args, "invalid")
            return f"Error executing tool {name}: 1 validation error for {name}Arguments\n{e}"
        key = call_key(name, self.normalize(name, clean))
        if key in self.calls:
            self._note(name, clean, "exact")
            return self.calls[key]
        want = _split(key)[1]
        target = want.get("service") or want.get("container")
        if target and target not in self.snapshot["services"] + self.snapshot["containers"]:
            self._note(name, clean, "unknown target")
            return self._unknown(name, want, target)
        best = min(self.by_tool.get(name, []), key=lambda at: _window_distance(want, at[0]),
                   default=None)
        if best and _window_distance(want, best[0]) < math.inf:
            self._note(name, clean, "approximate")
            return best[1]
        self._note(name, clean, "miss")
        raise RuntimeError("no data recorded for this call")

    def _unknown(self, name: str, want: dict, target: str) -> str:
        for args, text in self.by_tool.get(name, []):
            if UNKNOWN in (args.get("service"), args.get("container")):
                return text.replace(UNKNOWN, target)
        return json.dumps({"error": f"Unknown service {target!r}."})

    def _note(self, name: str, args: dict, how: str) -> None:
        self.stats[how] += 1
        self.log.append({"tool": name, "args": args, "match": how})


def _enum(spec: dict) -> list:
    if "enum" in spec:
        return list(spec["enum"])
    for alt in spec.get("anyOf") or []:
        if "enum" in alt:
            return list(alt["enum"])
    return []
