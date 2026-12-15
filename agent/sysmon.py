"""Mac memory pressure during a run (a local model shares RAM with the shop's containers).

Samples every few seconds in a background thread:
  kern.memorystatus_vm_pressure_level  1 normal, 2 warning, 4 critical (Activity Monitor's colour)
  memory_pressure                      "System-wide memory free percentage: N%"
  vm.swapusage                         swap in use
  vm_stat                              swapouts / pageouts over the run
Off a Mac (or if a command is missing) it returns {"available": False}.
"""
import re
import subprocess
import threading
from typing import Self

LEVELS = {1: "normal", 2: "warning", 4: "critical"}


def _run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def pressure_level() -> int | None:
    out = _run("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip()
    return int(out) if out.isdigit() else None


def free_percent() -> int | None:
    m = re.search(r"free percentage:\s*(\d+)%", _run("memory_pressure"))
    return int(m.group(1)) if m else None


def swap_used_mb() -> float | None:
    m = re.search(r"used = ([\d.]+)M", _run("sysctl", "-n", "vm.swapusage"))
    return float(m.group(1)) if m else None


def vm_counters() -> dict[str, int]:
    out = _run("vm_stat")
    return {k.lower(): int(v) for k, v in re.findall(r"^(Swapouts|Pageouts):\s+(\d+)", out, re.MULTILINE)}


class MemorySampler:
    """with MemorySampler() as m: ...; m.result() -> peak pressure, lowest free %, swap."""

    def __init__(self, interval_s: float = 5.0):
        self.interval_s = interval_s
        self.levels: list[int] = []
        self.free: list[int] = []
        self.swap: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._start_counters: dict[str, int] = {}
        self._end_counters: dict[str, int] = {}

    def sample(self) -> None:
        for value, into in ((pressure_level(), self.levels), (free_percent(), self.free),
                            (swap_used_mb(), self.swap)):
            if value is not None:
                into.append(value)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> Self:
        self._start_counters = vm_counters()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        self.sample()
        self._end_counters = vm_counters()

    def result(self) -> dict:
        if not (self.levels or self.free):
            return {"available": False}
        peak = max(self.levels) if self.levels else None
        out = {
            "available": True,
            "samples": max(len(self.levels), len(self.free)),
            "peak_pressure": LEVELS.get(peak, str(peak)) if peak is not None else None,
            "time_at_warning_or_worse_pct": (round(100 * sum(lv >= 2 for lv in self.levels)
                                                   / len(self.levels)) if self.levels else None),
            "min_free_pct": min(self.free) if self.free else None,
            "max_swap_used_mb": round(max(self.swap)) if self.swap else None,
        }
        for key in ("swapouts", "pageouts"):
            if key in self._start_counters and key in self._end_counters:
                out[f"{key}_during_run"] = self._end_counters[key] - self._start_counters[key]
        return out


def ollama_loaded(base_url: str = "http://localhost:11434") -> list[dict]:
    """Models Ollama has in memory right now, with their size (GB)."""
    import httpx

    try:
        models = httpx.get(f"{base_url}/api/ps", timeout=3).json().get("models", [])
    except Exception:  # noqa: BLE001 - informational only
        return []
    return [{"name": m.get("name"), "size_gb": round(m.get("size", 0) / 1e9, 1),
             "context_length": m.get("context_length")} for m in models]

