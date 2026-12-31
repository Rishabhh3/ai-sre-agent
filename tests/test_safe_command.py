import asyncio
import json
import logging
import subprocess

import pytest

from tools import safe_command as sc
from tools import service_health as sh

SERVICES = ["cart", "checkout", "frontend", "payment", "product-catalog"]


class FakeDocker:
    """Stands in for subprocess.run: records every argv and answers from a table."""

    def __init__(self):
        self.calls: list[list[str]] = []
        self.answers: dict[str, tuple[int, str, str]] = {}

    def __call__(self, argv, **kwargs):
        assert isinstance(argv, list), "argv must be a list"
        assert "shell" not in kwargs or kwargs["shell"] is False
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert kwargs["timeout"] == 10
        self.calls.append(argv)
        key = " ".join(argv[1:3]) if argv[1] != "exec" else f"exec {argv[3]}"
        code, out, err = self.answers.get(key, (0, "", ""))
        return subprocess.CompletedProcess(argv, code, out, err)


@pytest.fixture
def docker(monkeypatch):
    fake = FakeDocker()
    monkeypatch.setattr(sc.subprocess, "run", fake)
    # The shop's container list comes from a docker call too; fix it so `calls`
    # only shows what run_safe_command itself runs.
    monkeypatch.setattr(sh, "shop_services", lambda: SERVICES)
    monkeypatch.setattr(sc, "shop_services", lambda: SERVICES)
    return fake


def inspect_json(env):
    return json.dumps([{
        "Config": {"Image": "ghcr.io/open-telemetry/demo:latest-cart", "Env": env,
                   "Entrypoint": None, "Cmd": ["./cart"]},
        "HostConfig": {"RestartPolicy": {"Name": "unless-stopped", "MaximumRetryCount": 0}},
    }])


@pytest.mark.parametrize("name", [
    "cart; rm -rf /", "cart && cat /etc/passwd", "$(reboot)", "cart`id`", "../cart", "cart\nid",
])
def test_injection_attempt_is_refused_and_nothing_runs(docker, name):
    result = sc.run_safe_command("disk_usage", name)
    assert "error" in result
    assert docker.calls == []


@pytest.mark.parametrize("name", ["flagd", "flagd-ui", "FLAGD", " flagd-ui "])
def test_flag_system_is_refused(docker, name):
    for command in ("disk_usage", "container_config", "recent_output", "network_settings"):
        result = sc.run_safe_command(command, name)
        assert result == {"error": "Unknown service. Use list_containers to see valid names."}
    assert docker.calls == []


def test_list_containers_hides_flag_system(docker):
    docker.answers["ps -a"] = (0, ("cart\tUp 5 hours\nflagd\tUp 5 hours\nflagd-ui\tUp 5 hours\n"
                                  "checkout\tUp 2 minutes (healthy)\n"), "")
    result = sc.run_safe_command("list_containers")
    assert result["output"] == ["cart: Up 5 hours", "checkout: Up 2 minutes (healthy)"]
    assert "--filter" in docker.calls[0]


def test_unknown_service_and_blank_container(docker):
    assert "Did you mean 'cart'" in sc.run_safe_command("disk_usage", "carts")["error"]
    blank = sc.run_safe_command("disk_usage", "  ")
    assert blank["error"].startswith("disk_usage needs a container. Valid services: cart")
    assert sc.run_safe_command("rm", "cart")["error"].startswith("Unknown command 'rm'")
    assert docker.calls == []


def test_argv_for_each_command(docker):
    docker.answers["inspect --type"] = (0, inspect_json([]), "")
    for command in ("disk_usage", "network_settings", "recent_output", "container_config"):
        sc.run_safe_command(command, "Cart")
    assert docker.calls == [
        ["docker", "exec", "cart", "df", "-h"],
        ["docker", "exec", "cart", "tc", "qdisc", "show"],
        ["docker", "logs", "--since", "20m", "--tail", "1000", "-t", "cart"],
        ["docker", "inspect", "--type", "container", "cart"],
    ]


def test_container_config_redacts_secrets_and_drops_flag_vars(docker):
    docker.answers["inspect --type"] = (0, inspect_json([
        "VALKEY_ADDR=valkey-cart:6379",
        "VALKEY_PASSWORD=hunter2",
        "API_KEY=abc123",
        "GITHUB_TOKEN=ghp_xyz",
        "CLIENT_SECRET=s3cr3t",
        "DB_CONNECTION_STRING=postgres://shop_user:shop_pass@astronomy-db/catalog?sslmode=disable",
        "EMPTY_PASSWORD",
        "FLAGD_HOST=flagd",
        "FLAGD_PORT=8013",
        "MY_FEATURE_FLAG_SOURCE=file",
        "CART_PORT=7070",
    ]), "")
    out = sc.run_safe_command("container_config", "cart")["output"]
    text = "\n".join(out)
    assert out[:4] == ["image: ghcr.io/open-telemetry/demo:latest-cart", "command: ./cart",
                       "restart policy: unless-stopped", "env:"]
    for secret in ("hunter2", "abc123", "ghp_xyz", "s3cr3t", "shop_pass"):
        assert secret not in text
    assert "  VALKEY_ADDR=valkey-cart:6379" in out     # not a secret despite "VAL-KEY"
    assert "  VALKEY_PASSWORD=[redacted]" in out
    assert "  API_KEY=[redacted]" in out
    assert "  DB_CONNECTION_STRING=postgres://shop_user:[redacted]@astronomy-db/catalog?sslmode=disable" in out
    assert "  EMPTY_PASSWORD" in out
    assert "FLAG" not in text.upper() and "8013" not in text
    assert "  CART_PORT=7070" in out


def test_tool_missing_in_image_is_a_clear_message(docker):
    docker.answers["exec tc"] = (127, "", ('OCI runtime exec failed: exec failed: unable to start '
                                 'container process: exec: "tc": executable file not found in $PATH'))
    result = sc.run_safe_command("network_settings", "checkout")
    assert result == {"command": "network_settings", "container": "checkout",
                      "result": "'tc' is not available in this container (minimal image without that tool)"}


def test_stopped_container_and_timeout(docker, monkeypatch):
    docker.answers["exec df"] = (1, "", "Error response from daemon: container abc is not running")
    assert "not running" in sc.run_safe_command("disk_usage", "payment")["result"]

    def slow(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 10)
    monkeypatch.setattr(sc.subprocess, "run", slow)
    assert sc.run_safe_command("disk_usage", "payment")["result"] == "timed out after 10 s"


def test_long_output_is_truncated_and_says_so(docker):
    docker.answers["exec df"] = (0, "\n".join(f"/dev/disk{i} 10G 1G 9G 10% /m{i}" for i in range(100)), "")
    result = sc.run_safe_command("disk_usage", "cart")
    assert len(result["output"]) == 60
    assert result["output"][0].startswith("/dev/disk0 ")
    assert result["note"] == ("output truncated: showing the first 60 of 100 lines "
                              "(limit 60 lines / 3000 characters)")


def test_long_log_keeps_newest_lines_within_char_limit(docker):
    lines = [f"2026-12-15T09:00:{i:02d}Z line {chr(65 + i % 26)}{chr(65 + i // 26)} " + "x" * 200
             for i in range(50)]
    docker.answers["logs --since"] = (0, "\n".join(lines), "")
    result = sc.run_safe_command("recent_output", "cart")
    assert sum(len(x) + 1 for x in result["output"]) <= 3000
    assert result["output"][-1] == lines[-1]
    assert "newest" in result["note"]


def test_short_output_has_no_note(docker):
    docker.answers["exec df"] = (0, "Filesystem Size\noverlay 223G\n", "")
    result = sc.run_safe_command("disk_usage", "cart")
    assert result["output"] == ["Filesystem Size", "overlay 223G"]
    assert "note" not in result


def test_log_lines_about_flags_are_dropped_and_streams_merged(docker):
    docker.answers["logs --since"] = (
        0, "2026-12-15T09:00:02Z GetCart ok\n",
        "2026-12-15T09:00:01Z flagd connection refused\n2026-12-15T09:00:03Z cache miss\n",
    )
    result = sc.run_safe_command("recent_output", "cart")
    assert result["output"] == ["2026-12-15T09:00:02Z GetCart ok", "2026-12-15T09:00:03Z cache miss"]


def test_every_call_is_logged(docker, caplog):
    with caplog.at_level(logging.INFO, logger="tools.safe_command"):
        sc.run_safe_command("disk_usage", "cart; rm -rf /")
        sc.run_safe_command("list_containers")
    messages = [r.getMessage() for r in caplog.records]
    assert messages[0].startswith("run_safe_command command=disk_usage container=cart; rm -rf / "
                                  "result_chars=")
    assert messages[0].endswith("(refused)")
    assert messages[1].startswith("run_safe_command command=list_containers container=- result_chars=")


def test_registered_with_optional_container(docker):
    from tools.server import mcp
    tool = next(t for t in asyncio.run(mcp.list_tools()) if t.name == "run_safe_command")
    schema = tool.input_schema
    assert schema["required"] == ["command"]
    assert "list_containers" in json.dumps(schema["properties"]["command"])
    docker.answers["ps -a"] = (0, "cart\tUp 5 hours\n", "")
    text = asyncio.run(mcp.call_tool("run_safe_command", {"command": "list_containers", "container": ""}))
    assert "cart: Up 5 hours" in str(text)


def test_recent_output_reads_a_time_window(docker):
    sc.run_safe_command("recent_output", "cart")
    assert docker.calls == [["docker", "logs", "--since", f"{sc.LOG_MINUTES}m",
                             "--tail", str(sc.LOG_LINES), "-t", "cart"]]


def test_repeated_log_lines_are_folded_so_rare_ones_stay_visible(docker):
    noise = [f"2026-12-15T09:{i // 60:02d}:{i % 60:02d}.12345Z db [{1000 + i}] FATAL: role "
             f"\"root\" does not exist" for i in range(0, 600, 5)]
    rare = "2026-12-15T09:01:07.5Z db [77] ERROR: could not read block 42"
    docker.answers["logs --since"] = (0, "\n".join(sorted([*noise, rare])), "")
    result = sc.run_safe_command("recent_output", "cart")
    assert result["output"] == [
        "2026-12-15T09:01:07Z db [77] ERROR: could not read block 42",
        "2026-12-15T09:09:55Z [x120 since 09:00:00Z] db [1595] FATAL: role \"root\" does not exist",
    ]
    assert result["note"] == f"last {sc.LOG_MINUTES} min: 121 lines, 119 repeats folded into [xN] lines"


def test_collapse_keeps_single_lines_as_they_are():
    lines = ["2026-12-15T09:00:01Z a", "2026-12-15T09:00:02Z b", "no timestamp"]
    assert sc.collapse_repeats(lines) == (["2026-12-15T09:00:01Z a", "2026-12-15T09:00:02Z b",
                                           "no timestamp"], 0)
