"""A shared machine: other people's containers run next to the demo. No tool may show one,
and no action may touch one. Docker and Prometheus are faked at the lowest level, so the real
tools, the shared helper and the MCP server's output path all run."""
import asyncio
import json
import subprocess
import sys

import pytest

from agent import first_agent
from agent import remediate as r
from agent.tools import Tool, Toolbox
from tools import actions, changelog, config, flags, safe_command, shop_containers
from tools import baseline as bl
from tools import metrics as mt
from tools import service_health as sh
from tools.server import mcp

DEMO = "opentelemetry-demo"
HOST = {  # container name -> Compose project (None: started with plain docker run)
    "cart": DEMO, "payment": DEMO, "flagd": DEMO, "flagd-ui": DEMO,
    "other-team-db": "other-team", "stray-notebook": None,
    "demo-copy-api": DEMO + "-2",  # the project name must match exactly
}
OUTSIDE = ["other-team-db", "stray-notebook", "demo-copy-api"]
INVISIBLE = [*OUTSIDE, "flagd", "flagd-ui"]


class FakeDocker:
    """subprocess.run for a host with HOST's containers; honours the label filter of docker ps."""

    def __init__(self):
        self.calls: list[list[str]] = []
        self.down = False

    def __call__(self, argv, **kwargs):
        assert argv[0] == "docker"
        self.calls.append(argv)
        if self.down:
            return subprocess.CompletedProcess(argv, 1, "", "permission denied: docker API")
        out = ""
        if argv[1] == "ps":
            names = list(HOST)
            if "--filter" in argv:
                key, _, project = argv[argv.index("--filter") + 1].rpartition("=")
                assert key == "label=com.docker.compose.project"
                names = [n for n in HOST if HOST[n] == project]
            out = "".join(f"{n}\tUp 5 hours\n" for n in names)
        elif argv[1] == "inspect":
            state = {"Status": "running", "OOMKilled": False, "StartedAt": "2026-12-15T08:41:16Z"}
            out = "".join(json.dumps({"Name": f"/{n}", "State": state}) + "\n"
                          for n in argv[2:] if n in HOST)
        return subprocess.CompletedProcess(argv, 0, out, "")

    def changing(self) -> list[list[str]]:
        return [c for c in self.calls if c[1] not in ("ps", "inspect")]


@pytest.fixture
def docker(monkeypatch):
    fake = FakeDocker()
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(shop_containers, "PROJECT", DEMO)
    return fake


@pytest.fixture
def prom(monkeypatch):
    """Prometheus knows every container on the machine, all of them restarting and busy."""
    def instant(query, label="container_name", at=None):
        if "count_over_time" in query:
            return {"?": 20.0} if "[20m]" in query else {"?": 5.0}
        return dict.fromkeys(HOST, 0.0 if "resets" in query else 90.0)

    def by(promql, label, start, end, step):
        return {n: [(t, 90.0) for t in range(start, end + 1, step)] for n in HOST}

    row = {"cpu_pct_avg": 1.0, "cpu_pct_max": 2.0, "mem_pct_avg": 10.0, "mem_pct_max": 12.0}
    base = {"captured_at": "2026-12-15T08:00:00Z", "window_minutes": 20,
            "services": {n: row for n in HOST}}  # an old baseline that still has outsiders in it
    for module in (bl, sh):
        monkeypatch.setattr(module, "instant_query", instant)
    monkeypatch.setattr(mt, "range_query_by", by)
    monkeypatch.setattr(sh, "load_baseline", lambda: base)
    monkeypatch.setattr(mt, "load_baseline", lambda: base)
    monkeypatch.setattr(bl, "capture_self_time", lambda services, *_: {s: {} for s in services})


@pytest.fixture
def log_of_changes(monkeypatch):
    """The change log, with a deploy of an outside container in it (id 9)."""
    recorded = []
    row = {"id": 9, "service": "other-team-db", "kind": "deploy", "description": "v2 deployed",
           "hidden_ref": "someFault"}

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params):
            self.row = row if params.get("id") == 9 else None
            return self

        def fetchone(self):
            return self.row

    monkeypatch.setattr(changelog, "_connect", Conn)
    monkeypatch.setattr(changelog, "record_change", lambda *a, **k: recorded.append(a) or 101)
    monkeypatch.setattr(flags, "set_flag", lambda name, variant: "on")
    return recorded


def call(tool: str, **args) -> str:
    return asyncio.run(mcp.call_tool(tool, args)).content[0].text


# ---------- never visible ----------

def test_helper_lists_only_the_projects_containers(docker):
    assert list(shop_containers.shop_containers()) == ["cart", "payment"]


def test_project_name_is_a_setting(docker, monkeypatch):
    monkeypatch.setattr(shop_containers, "PROJECT", "other-team")
    assert list(shop_containers.shop_containers()) == ["other-team-db"]


@pytest.mark.parametrize(("tool", "args"), [
    ("get_service_health", {}),
    ("query_metrics", {}),
    ("query_metrics", {"service": "no-such-service"}),   # the error lists the valid names
    ("run_safe_command", {"command": "list_containers"}),
    ("run_safe_command", {"command": "disk_usage"}),     # so does this one
])
def test_outside_containers_never_appear_in_tool_output(docker, prom, tool, args):
    text = call(tool, **args)
    assert "cart" in text and "payment" in text
    for name in INVISIBLE:
        assert name not in text


@pytest.mark.parametrize("name", OUTSIDE)
def test_asking_for_an_outside_container_looks_like_a_name_that_does_not_exist(docker, prom, name):
    unknown = {"error": f"Unknown service '{name}'. Valid services: cart, payment"}
    assert json.loads(call("query_metrics", service=name)) == unknown
    for command in sorted(safe_command.NEEDS_CONTAINER):
        assert json.loads(call("run_safe_command", command=command, container=name)) == unknown
    assert {c[1] for c in docker.calls} == {"ps"}  # nothing was run on, or read from, it


def test_baseline_has_only_the_projects_containers(docker, prom):
    result = bl.capture_baseline()
    assert list(result["services"]) == ["cart", "payment"]
    assert set(result["self_time"]) == {"cart", "payment"}


def test_an_outside_restart_does_not_block_the_baseline(docker, prom, monkeypatch):
    plain = bl.instant_query
    monkeypatch.setattr(bl, "instant_query", lambda q, **k: (
        {"other-team-db": 3.0} if "resets" in q else plain(q, **k)))
    assert bl.capture_baseline()["warnings"] == []


def test_without_docker_nothing_is_shown_or_saved(docker, prom, log_of_changes):
    docker.down = True
    assert "permission denied" in safe_command.run_safe_command("list_containers")["result"]
    with pytest.raises(SystemExit, match="Not saving baseline"):
        bl.capture_baseline(force=True)
    with pytest.raises(shop_containers.DockerUnavailable):
        actions.restart_service("cart")
    assert docker.changing() == []


def test_baseline_refuses_a_project_with_no_containers(docker, prom, monkeypatch):
    monkeypatch.setattr(shop_containers, "PROJECT", "typo")
    with pytest.raises(SystemExit, match="no containers in Compose project"):
        bl.capture_baseline(force=True)


# ---------- never touched ----------

def test_restart_works_inside_the_project(docker, log_of_changes):
    assert json.loads(call("restart_service", service="cart"))["result"] == "restarted"
    assert docker.changing() == [["docker", "restart", "cart"]]


@pytest.mark.parametrize("name", INVISIBLE)
@pytest.mark.parametrize("tool", ["restart_service", "scale_service", "clear_disk"])
def test_actions_refuse_containers_outside_the_shop(docker, log_of_changes, tool, name):
    assert "error" in json.loads(call(tool, service=name))
    assert docker.changing() == [] and log_of_changes == []


@pytest.mark.parametrize("name", INVISIBLE)
def test_restart_is_refused_even_after_human_approval(docker, log_of_changes, name):
    async def restart(args):
        return (await mcp.call_tool("restart_service", args)).content[0].text

    state = {"proposed_action": {"action": "restart_service", "target": name, "reason": "x"},
             "approval": {"decision": "approved", "approver": "ana", "at": "t"}}
    assert r.after_approval(state) == "apply_fix"
    update = asyncio.run(r.apply_fix(state, Toolbox([Tool("restart_service", "", {}, restart)])))
    assert update["action_result"]["done"] is False
    # the refusal; for the flag system scrub() hides the whole message
    assert update["action_result"]["result"].startswith(("Unknown service", "[redacted]"))
    assert docker.changing() == [] and log_of_changes == []


def test_rolling_back_a_deploy_does_not_restart_an_outside_container(docker, log_of_changes):
    result = actions.rollback_change(9)
    assert result["containers_replaced"] is False
    assert docker.changing() == []


# ---------- the setting ----------

def test_project_setting_from_environment_then_env_file_then_default(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("OTEL_DEMO_PROJECT", raising=False)
    assert config._project() == "opentelemetry-demo"
    (tmp_path / ".env").write_text("OTEL_DEMO_PROJECT=from-file\n")
    assert config._project() == "from-file"
    monkeypatch.setenv("OTEL_DEMO_PROJECT", "from-env")
    assert config._project() == "from-env"
    monkeypatch.setenv("OTEL_DEMO_PROJECT", " ")  # blank is never "any project"
    assert config._project() == "from-file"


def test_project_setting_reaches_the_mcp_server_process():
    """The MCP client hands the server only basic variables plus what SERVERS lists."""
    from mcp.client.stdio import get_default_environment

    env = get_default_environment() | first_agent.SERVERS["mcpServers"]["sre"]["env"]
    assert env["OTEL_DEMO_PROJECT"] == config.PROJECT
    out = subprocess.run([sys.executable, "-c", "from tools.config import PROJECT; print(PROJECT)"],
                         env=env | {"OTEL_DEMO_PROJECT": "handed-over"}, capture_output=True,
                         text=True, check=True, cwd=config.ENV_FILE.parent)
    assert out.stdout.strip() == "handed-over"
