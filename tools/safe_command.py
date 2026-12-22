"""run_safe_command: a fixed menu of read-only docker commands for the agent.

The agent picks a command name and a container; the argv list is built here.
Nothing goes through a shell, so a container name can never become a command.
"""
import json
import logging
import re
import subprocess
from typing import Literal

from tools.config import HIDDEN, PROJECT
from tools.scrub import FLAG_TEXT, REDACTED, scrub
from tools.service_health import resolve_service, shop_services

log = logging.getLogger(__name__)

Command = Literal[
    "list_containers", "disk_usage", "container_config", "network_settings", "recent_output"
]
COMMANDS: tuple[str, ...] = Command.__args__
NEEDS_CONTAINER = {"disk_usage", "container_config", "network_settings", "recent_output"}

TIMEOUT_S = 10
MAX_LINES = 60
MAX_CHARS = 3000
LOG_MINUTES = 20   # recent_output reads this window ...
LOG_LINES = 1000   # ... up to this many lines, then collapses repeats

# Only names like "product-catalog": checked before anything runs (belt and braces;
# the name must also be in the shop's container list).
SAFE_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,62}")
# Env var names whose values are secrets. "VALKEY" (the cart's database) is removed
# first, so VALKEY_ADDR stays readable while VALKEY_PASSWORD is still caught.
SECRET_NAME = re.compile(r"PASSWORD|PASSWD|TOKEN|SECRET|KEY", re.IGNORECASE)
URL_PASSWORD = re.compile(r"(://[^/:@\s]+:)[^@\s]+@")
FLAG_ENV = re.compile(r"FLAG", re.IGNORECASE)
NOT_FOUND = re.compile(r"executable file not found|no such file or directory|not found", re.IGNORECASE)
NOT_RUNNING = re.compile(r"is not running|is paused|is restarting", re.IGNORECASE)


class Unavailable(Exception):
    """The command can't run here; the message is for the agent."""


def _run(argv: list[str]) -> str:
    """Run one docker command: argv list, no shell, no stdin, 10 s limit."""
    try:
        out = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,  # never inherit the MCP server's stdin
            capture_output=True, text=True, timeout=TIMEOUT_S, check=False,
        )
    except subprocess.TimeoutExpired:
        raise Unavailable(f"timed out after {TIMEOUT_S} s") from None
    except FileNotFoundError:
        raise Unavailable("docker is not available on this machine") from None
    if out.returncode == 0:
        return out.stdout + out.stderr
    err = (out.stderr or out.stdout).strip()
    if NOT_RUNNING.search(err):
        raise Unavailable("the container is not running, so nothing can run inside it")
    if argv[1] == "exec" and (out.returncode in (126, 127) or NOT_FOUND.search(err)):
        raise Unavailable(f"'{argv[3]}' is not available in this container "
                          "(minimal image without that tool)")
    last = err.splitlines()[-1][:200] if err else "no message"
    raise Unavailable(f"docker failed (exit {out.returncode}): {last}")


def _list_containers() -> list[str]:
    out = _run(["docker", "ps", "-a", "--filter", f"label=com.docker.compose.project={PROJECT}",
                "--format", "{{.Names}}\t{{.Status}}"])
    rows = []
    for line in out.splitlines():
        name, _, status = line.partition("\t")
        if name and name not in HIDDEN:
            rows.append(f"{name}: {status}")
    return sorted(rows)


def _is_secret(name: str) -> bool:
    return bool(SECRET_NAME.search(re.sub("VALKEY", "", name, flags=re.IGNORECASE)))


def _env_lines(env: list[str]) -> list[str]:
    """NAME=value lines, secrets redacted, anything about flags dropped."""
    lines = []
    for item in env or []:
        name, has_value, value = item.partition("=")
        if FLAG_ENV.search(item) or FLAG_TEXT.search(item):
            continue
        if has_value and value and _is_secret(name):
            value = REDACTED
        value = URL_PASSWORD.sub(rf"\1{REDACTED}@", value)
        lines.append(f"{name}={value}" if has_value else name)
    return lines


def _container_config(container: str) -> list[str]:
    raw = _run(["docker", "inspect", "--type", "container", container])
    info = json.loads(raw)[0]
    cfg, host = info.get("Config") or {}, info.get("HostConfig") or {}
    command = [*(cfg.get("Entrypoint") or []), *(cfg.get("Cmd") or [])]
    policy = host.get("RestartPolicy") or {}
    restart = policy.get("Name") or "no"
    if restart == "on-failure" and policy.get("MaximumRetryCount"):
        restart += f" (max {policy['MaximumRetryCount']} retries)"
    return [
        f"image: {cfg.get('Image', '?')}",
        f"command: {' '.join(command) or '(image default)'}",
        f"restart policy: {restart}",
        "env:",
        *(f"  {line}" for line in _env_lines(cfg.get("Env"))),
    ]


DOCKER_TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d+)?Z\s")
VARYING = re.compile(r"\b[0-9a-f]{8,}\b|\d+", re.IGNORECASE)  # ids, pids, times, counts


def _template(text: str) -> str:
    return VARYING.sub("#", text)


def collapse_repeats(lines: list[str]) -> tuple[list[str], int]:
    """Lines that differ only in numbers and ids (timestamps, pids, trace ids) become one
    line: the newest instance, with how often and since when it was logged. Kept in the
    order of each line's newest instance, so the newest lines stay last.
    Returns (lines, how many repeats were folded)."""
    groups: dict[str, dict] = {}
    for i, line in enumerate(lines):
        m = DOCKER_TS.match(line)
        ts, text = (m.group(1), line[m.end():]) if m else ("", line)
        g = groups.setdefault(_template(text), {"count": 0, "first": ts})
        g.update(count=g["count"] + 1, last=ts, text=text, newest=i)
    out = []
    for g in sorted(groups.values(), key=lambda g: g["newest"]):
        stamp = f"{g['last']}Z " if g["last"] else ""
        if g["count"] > 1:
            since = f" since {g['first'][11:]}Z" if g["first"] else ""
            out.append(f"{stamp}[x{g['count']}{since}] {g['text']}")
        else:
            out.append(f"{stamp}{g['text']}")
    return out, len(lines) - len(out)


def _recent_output(container: str) -> list[str]:
    # -t puts timestamps on stdout and stderr lines so the two streams can be merged in order
    out = _run(["docker", "logs", "--since", f"{LOG_MINUTES}m", "--tail", str(LOG_LINES), "-t",
                container])
    return sorted(out.splitlines())


def _argv_lines(command: str, container: str) -> list[str]:
    if command == "list_containers":
        return _list_containers()
    if command == "container_config":
        return _container_config(container)
    if command == "recent_output":
        return _recent_output(container)
    tool = ["df", "-h"] if command == "disk_usage" else ["tc", "qdisc", "show"]
    return _run(["docker", "exec", container, *tool]).splitlines()


def _truncate(lines: list[str], keep_end: bool) -> tuple[list[str], str | None]:
    """Cut to MAX_LINES / MAX_CHARS. Logs keep the newest lines, everything else the first."""
    total_lines, total_chars = len(lines), sum(len(x) + 1 for x in lines)
    if total_lines <= MAX_LINES and total_chars <= MAX_CHARS:
        return lines, None
    ordered = list(reversed(lines)) if keep_end else list(lines)
    kept, size = [], 0
    for line in ordered[:MAX_LINES]:
        if size + len(line) + 1 > MAX_CHARS:
            if not kept:  # one huge line: keep its start
                kept.append(line[: MAX_CHARS - 20] + " …")
            break
        kept.append(line)
        size += len(line) + 1
    if keep_end:
        kept.reverse()
    which = "newest" if keep_end else "first"
    return kept, (f"output truncated: showing the {which} {len(kept)} of {total_lines} lines "
                  f"(limit {MAX_LINES} lines / {MAX_CHARS} characters)")


def run_safe_command(command: str | None, container: str | None = None) -> dict:
    command = (command or "").strip()
    raw_name = (container or "").strip()
    result = _run_checked(command, raw_name)
    size = len(json.dumps(result, default=str))
    log.info("run_safe_command command=%s container=%s result_chars=%d%s",
             command or "-", raw_name or "-", size, " (refused)" if "error" in result else "")
    return result


def _run_checked(command: str, raw_name: str) -> dict:
    if command not in COMMANDS:
        return {"error": f"Unknown command '{command}'. Valid commands: {', '.join(COMMANDS)}"}

    name = ""
    if command in NEEDS_CONTAINER:
        lowered = raw_name.lower()
        if not lowered:
            return {"error": f"{command} needs a container. Valid services: {', '.join(shop_services())}"}
        # Refused before anything runs: flag system, and anything that isn't a plain name.
        if lowered in HIDDEN or FLAG_TEXT.search(lowered) or not SAFE_NAME.fullmatch(lowered):
            return {"error": "Unknown service. Use list_containers to see valid names."}
        name, error = resolve_service(lowered)
        if error:
            return error

    try:
        lines = _argv_lines(command, name)
    except Unavailable as why:
        return scrub({"command": command, "container": name or None, "result": str(why)})

    # Lines about the flag system are dropped, not shown as [redacted].
    lines = [line for line in lines if not FLAG_TEXT.search(line)]
    notes = []
    if command == "recent_output":
        total = len(lines)
        lines, folded = collapse_repeats(lines)
        notes.append(f"last {LOG_MINUTES} min: {total} lines"
                     + (f", {folded} repeats folded into [xN] lines" if folded else ""))
        if total >= LOG_LINES:
            notes.append(f"only the newest {LOG_LINES} lines were read")
    lines, note = _truncate(lines, keep_end=command == "recent_output")
    if note:
        notes.append(note)
    out = {"command": command, "container": name or None, "output": lines or ["(no output)"]}
    if notes:
        out["note"] = "; ".join(notes)
    return scrub(out)
