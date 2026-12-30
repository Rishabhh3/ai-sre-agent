"""Which containers belong to the shop: the one place that decides what the agent may see or touch.

This machine also runs other people's containers. Only those Docker Compose labelled with
the demo's project (PROJECT, setting OTEL_DEMO_PROJECT) count, minus the flag system (HIDDEN).
Docker is asked every time, so a container that joins or leaves the project is noticed.
Without an answer there is no list: callers fail instead of falling back to every container.
"""
import subprocess

from tools.config import HIDDEN, PROJECT

PROJECT_LABEL = "com.docker.compose.project"
TIMEOUT_S = 10


class DockerUnavailable(RuntimeError):
    """Docker could not list the containers, so nothing can be said to be in the shop."""


def shop_containers() -> dict[str, str]:
    """{name: status text} of the demo project's containers, stopped ones included."""
    try:
        out = subprocess.run(
            ["docker", "ps", "-a", "--filter", f"label={PROJECT_LABEL}={PROJECT}",
             "--format", "{{.Names}}\t{{.Status}}"],
            stdin=subprocess.DEVNULL,  # never inherit the MCP server's stdin
            capture_output=True, text=True, timeout=TIMEOUT_S, check=False,
        )
    except subprocess.TimeoutExpired:
        raise DockerUnavailable(f"docker timed out after {TIMEOUT_S} s") from None
    except FileNotFoundError:
        raise DockerUnavailable("docker is not available on this machine") from None
    if out.returncode != 0:
        lines = out.stderr.strip().splitlines()
        raise DockerUnavailable("cannot list containers: "
                                + (lines[-1][:200] if lines else f"docker exit {out.returncode}"))
    found = dict(line.partition("\t")[::2] for line in out.stdout.splitlines() if line.strip())
    return {name: found[name] for name in sorted(found) if name not in HIDDEN}
