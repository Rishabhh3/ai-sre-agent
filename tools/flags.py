"""Operator side of the flag system: used by the test scenarios and by rollback_change.

Never exposed to the agent. flagd reads the demo's flag file from the host
folder and reloads it when it changes, so setting a flag means editing that file.
"""
import json
import os
import time
from pathlib import Path

import httpx

FLAG_FILE = Path(os.getenv(
    "FLAGD_CONFIG_FILE",
    Path(__file__).resolve().parents[2] / "opentelemetry-demo/src/flagd/demo.flagd.json",
))
# flagd's evaluation API, behind the demo's proxy: used to confirm a change took effect
RESOLVE_ALL_URL = os.getenv(
    "FLAGD_RESOLVE_URL",
    "http://localhost:8080/flagservice/flagd.evaluation.v1.Service/ResolveAll",
)


def _load() -> dict:
    return json.loads(FLAG_FILE.read_text())


def current_variant(name: str) -> str:
    return _load()["flags"][name]["defaultVariant"]


def served_variants() -> dict[str, str]:
    """What flagd is actually serving now: {flag: variant}."""
    resp = httpx.post(RESOLVE_ALL_URL, json={"context": {}}, timeout=10)
    resp.raise_for_status()
    return {k: v.get("variant") for k, v in resp.json()["flags"].items()}


def set_flag(name: str, variant: str, confirm_timeout_s: float = 20.0) -> str:
    """Set a flag's default variant; returns the previous one.

    Written in place with one write (flagd watches the file), then confirmed
    through flagd's own API. Raises if the name or variant does not exist, or if
    flagd does not serve the new variant within confirm_timeout_s.
    """
    config = _load()
    flags = config["flags"]
    if name not in flags:
        raise KeyError(f"no flag named {name!r}")
    if variant not in flags[name]["variants"]:
        raise ValueError(f"flag {name!r} has no variant {variant!r}: {sorted(flags[name]['variants'])}")
    previous = flags[name]["defaultVariant"]
    flags[name]["defaultVariant"] = variant
    text = json.dumps(config, indent=2) + "\n"
    with FLAG_FILE.open("r+") as f:
        f.seek(0)
        f.write(text)
        f.truncate()
    if confirm_timeout_s > 0:
        deadline = time.monotonic() + confirm_timeout_s
        while served_variants().get(name) != variant:
            if time.monotonic() > deadline:
                raise TimeoutError(f"flagd still serves the old variant of {name!r}")
            time.sleep(1)
    return previous


def all_off() -> dict[str, str]:
    """Flags flagd serves with a variant other than 'off' ({} when all are off)."""
    return {k: v for k, v in served_variants().items() if v != "off"}
