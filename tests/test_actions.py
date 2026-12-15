"""Action tools (restart_service, rollback_change) and the operator-side flag helper.
Everything external is mocked: no container restarts, no flag changes, no database."""
import asyncio
import json
import subprocess

import pytest

from tools import actions, changelog, flags
from tools import service_health as sh

SERVICES = ["cart", "checkout", "payment"]


class FakeConn:
    def __init__(self, rows):
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        row = self.rows.get(params["id"])

        class Result:
            def fetchone(self_inner):
                return row
        return Result()


@pytest.fixture
def world(monkeypatch):
    state = {"flags": [], "changes": [], "docker": []}
    rows = {
        7: {"id": 7, "service": "payment", "kind": "config", "description": "payment config updated",
            "hidden_ref": "secretFaultName"},
        8: {"id": 8, "service": "cart", "kind": "deploy", "description": "cart v3 deployed",
            "hidden_ref": None},
        9: {"id": 9, "service": "cart", "kind": "deploy", "description": "cart v4 deployed",
            "hidden_ref": "otherFaultName"},
    }
    monkeypatch.setattr(changelog, "_connect", lambda: FakeConn(rows))
    monkeypatch.setattr(changelog, "record_change",
                        lambda *a, **k: state["changes"].append((a, k)) or 100 + len(state["changes"]))
    monkeypatch.setattr(flags, "set_flag", lambda name, variant: state["flags"].append((name, variant)) or "on")
    monkeypatch.setattr(sh, "shop_services", lambda: SERVICES)

    def fake_run(argv, **kw):
        assert isinstance(argv, list) and kw["stdin"] is subprocess.DEVNULL
        state["docker"].append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")
    monkeypatch.setattr(actions.subprocess, "run", fake_run)
    return state


def test_rollback_turns_the_hidden_flag_off_without_naming_it(world):
    result = actions.rollback_change(7)
    assert world["flags"] == [("secretFaultName", "off")]
    assert result["result"] == "rolled back" and result["recorded_as_change"] == 101
    assert "secretFaultName" not in json.dumps(result)
    (service, kind, description, actor), _ = world["changes"][0]
    assert (service, kind, actor) == ("payment", "rollback", "ai-sre-agent")
    assert description == "rolled back change 7: payment config updated"
    assert world["docker"] == [] and "containers_replaced" not in result  # a config change


def test_rolling_back_a_deploy_replaces_the_containers(world):
    result = actions.rollback_change(9)
    assert world["flags"] == [("otherFaultName", "off")]
    assert world["docker"] == [["docker", "restart", "cart"]]
    assert result["result"] == "rolled back" and result["containers_replaced"] is True
    assert "otherFaultName" not in json.dumps(result)


def test_rollback_without_a_recorded_rollback(world):
    result = actions.rollback_change("8")
    assert result["result"].startswith("cannot be rolled back automatically")
    assert world["flags"] == [] and world["changes"] == []


def test_rollback_unknown_or_bad_id(world):
    assert actions.rollback_change(999) == {"error": "no change with id 999"}
    assert actions.rollback_change("7; DROP TABLE changes")["error"].startswith("change_id must be a number")
    assert world["flags"] == []


def test_rollback_failure_hides_the_reason(world, monkeypatch):
    def boom(name, variant):
        raise TimeoutError(f"flagd still serves the old variant of {name!r}")
    monkeypatch.setattr(flags, "set_flag", boom)
    result = actions.rollback_change(7)
    assert result["result"] == "rollback failed"
    assert "secretFaultName" not in json.dumps(result)


def test_restart_service(world):
    result = actions.restart_service(" Payment ")
    assert world["docker"] == [["docker", "restart", "payment"]]
    assert result["result"] == "restarted"
    (service, kind, _, actor), _ = world["changes"][0]
    assert (service, kind, actor) == ("payment", "restart", "ai-sre-agent")


@pytest.mark.parametrize("name", ["flagd", "flagd-ui", "payment; rm -rf /", "", "nosuch"])
def test_restart_refuses_anything_not_a_shop_service(world, name):
    assert "error" in actions.restart_service(name)
    assert world["docker"] == []


def test_action_tools_are_registered_but_scrubbed(world):
    from tools.server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"restart_service", "rollback_change"} <= names
    out = asyncio.run(mcp.call_tool("rollback_change", {"change_id": 7}))
    assert "secretFaultName" not in out.content[0].text and "rolled back" in out.content[0].text


# ---------- flags (operator side) ----------

@pytest.fixture
def flag_file(tmp_path, monkeypatch):
    path = tmp_path / "flags.json"
    path.write_text(json.dumps({"flags": {"someFault": {
        "defaultVariant": "off", "state": "ENABLED", "variants": {"on": True, "off": False}}}}, indent=2))
    monkeypatch.setattr(flags, "FLAG_FILE", path)
    return path


def test_set_flag_edits_the_file_and_confirms(flag_file, monkeypatch):
    served = iter([{"someFault": "off"}, {"someFault": "on"}])
    monkeypatch.setattr(flags, "served_variants", lambda: next(served))
    monkeypatch.setattr(flags.time, "sleep", lambda s: None)
    assert flags.set_flag("someFault", "on") == "off"
    assert json.loads(flag_file.read_text())["flags"]["someFault"]["defaultVariant"] == "on"


def test_set_flag_rejects_unknown_names_and_variants(flag_file):
    with pytest.raises(KeyError):
        flags.set_flag("nope", "on", confirm_timeout_s=0)
    with pytest.raises(ValueError):
        flags.set_flag("someFault", "50%", confirm_timeout_s=0)
    assert json.loads(flag_file.read_text())["flags"]["someFault"]["defaultVariant"] == "off"


def test_set_flag_times_out_if_flagd_never_picks_it_up(flag_file, monkeypatch):
    monkeypatch.setattr(flags, "served_variants", lambda: {"someFault": "off"})
    monkeypatch.setattr(flags.time, "sleep", lambda s: None)
    with pytest.raises(TimeoutError):
        flags.set_flag("someFault", "on", confirm_timeout_s=0.01)
