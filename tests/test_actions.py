"""Action tools (restart, rollback, scale, clear disk) and the operator-side flag helper.
Everything external is mocked: no container restarts, no flag changes, no database."""
import asyncio
import json
import subprocess
from datetime import UTC, datetime

import pytest

from tools import actions, changelog, flags
from tools import service_health as sh

SERVICES = ["cart", "checkout", "payment"]


class FakeConn:
    """Answers the change lookup by id, and the cooldown query from `recent`."""

    def __init__(self, rows, recent=None):
        self.rows, self.recent = rows, recent if recent is not None else {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        if "id" in params:
            row = self.rows.get(params["id"])
        else:
            assert params["actor"] == "ai-sre-agent"
            row = self.recent.get(params["service"])

        class Result:
            def fetchone(self_inner):
                return row
        return Result()


@pytest.fixture
def world(monkeypatch):
    state = {"flags": [], "changes": [], "docker": [], "recent": {}, "answers": {}}
    rows = {
        7: {"id": 7, "service": "payment", "kind": "config", "description": "payment config updated",
            "hidden_ref": "secretFaultName"},
        8: {"id": 8, "service": "cart", "kind": "deploy", "description": "cart v3 deployed",
            "hidden_ref": None},
        9: {"id": 9, "service": "cart", "kind": "deploy", "description": "cart v4 deployed",
            "hidden_ref": "otherFaultName"},
    }
    monkeypatch.setattr(changelog, "_connect", lambda: FakeConn(rows, state["recent"]))
    monkeypatch.setattr(changelog, "record_change",
                        lambda *a, **k: state["changes"].append((a, k)) or 100 + len(state["changes"]))
    monkeypatch.setattr(flags, "set_flag", lambda name, variant: state["flags"].append((name, variant)) or "on")
    monkeypatch.setattr(sh, "shop_services", lambda: SERVICES)

    def fake_run(argv, **kw):
        assert isinstance(argv, list) and kw["stdin"] is subprocess.DEVNULL
        state["docker"].append(argv)
        for prefix, answer in state["answers"].items():  # (returncode, stdout, stderr)
            if " ".join(argv).startswith(prefix):
                code, out, err = answer.pop(0) if isinstance(answer, list) else answer
                return subprocess.CompletedProcess(argv, code, out, err)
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


def test_service_actions_have_a_cooldown(world):
    world["recent"]["payment"] = {"id": 50, "kind": "restart",
                                  "changed_at": datetime(2026, 12, 15, 9, 0, tzinfo=UTC)}
    for act in (actions.restart_service, actions.scale_service, actions.clear_disk):
        result = act("payment")
        assert result["result"].startswith("refused: the agent already acted on payment at "
                                           "2026-12-15T09:00:00Z")
    assert world["docker"] == [] and world["changes"] == []
    assert "error" not in actions.restart_service("cart")  # other services are not blocked


def test_cooldown_zero_turns_it_off(world, monkeypatch):
    world["recent"]["payment"] = {"id": 50, "kind": "restart",
                                  "changed_at": datetime(2026, 12, 15, 9, 0, tzinfo=UTC)}
    monkeypatch.setattr(actions, "COOLDOWN_MIN", 0)
    assert actions.restart_service("payment")["result"] == "restarted"


# ---------- scale_service ----------

MIB = 1024 * 1024


def test_scale_doubles_memory_and_keeps_swap_headroom(world):
    world["answers"]["docker inspect"] = (0, f"{300 * MIB} {600 * MIB} 0\n", "")
    result = actions.scale_service("cart")
    assert world["docker"][-1] == ["docker", "update", "--memory", str(600 * MIB),
                                   "--memory-swap", str(1200 * MIB), "cart"]
    assert result["result"] == "scaled" and result["changes"] == ["memory 300 MiB -> 600 MiB"]
    (service, kind, description, actor), _ = world["changes"][0]
    assert (service, kind, actor) == ("cart", "scale", "ai-sre-agent")
    assert description == "scaled up: memory 300 MiB -> 600 MiB"


def test_scale_plan_respects_caps_and_cpu_limits(monkeypatch):
    monkeypatch.setattr(actions, "MAX_MEMORY_MB", 500)
    monkeypatch.setattr(actions, "MAX_CPUS", 1.5)
    flags_, changes = actions.plan_scale({"memory": 400 * MIB, "swap": -1, "cpus": 1.0}, 2.0)
    assert flags_ == ["--memory", str(500 * MIB), "--cpus", "1.5"]   # swap -1 (unlimited) untouched
    assert changes == ["memory 400 MiB -> 500 MiB", "cpus 1 -> 1.5"]
    assert actions.plan_scale({"memory": 500 * MIB, "swap": 0, "cpus": 1.5}, 2.0) == ([], [])


def test_scale_with_no_limits_changes_nothing(world):
    world["answers"]["docker inspect"] = (0, "0 0 0\n", "")
    result = actions.scale_service("cart")
    assert result["result"].startswith("nothing to scale")
    assert not any(a[:2] == ["docker", "update"] for a in world["docker"]) and world["changes"] == []


@pytest.mark.parametrize("factor", [1, 0.5, 3, "lots"])
def test_scale_refuses_bad_factors(world, factor):
    assert "error" in actions.scale_service("cart", factor)
    assert world["docker"] == []


def test_scale_refuses_hidden_services(world):
    assert "error" in actions.scale_service("flagd")
    assert world["docker"] == []


# ---------- clear_disk ----------

def test_clear_disk_deletes_only_old_temp_files(world):
    world["answers"]["docker exec cart du"] = [(1, "20480\t/tmp\n", "du: /var/tmp: No such file"),
                                               (0, "4096\t/tmp\n", "")]
    result = actions.clear_disk("cart")
    find = next(a for a in world["docker"] if "find" in a)
    assert find == ["docker", "exec", "cart", "find", "/tmp", "-xdev", "-type", "f",
                    "-mmin", "+10", "-delete"]
    assert result["result"] == "cleared" and result["freed_mb"] == 16.0
    (service, kind, description, _), _ = world["changes"][0]
    assert (service, kind) == ("cart", "clear_disk") and "freed 16.0 MiB" in description


def test_clear_disk_on_an_image_without_tools(world):
    world["answers"]["docker exec cart du"] = (126, "", 'exec: "du": executable file not found')
    result = actions.clear_disk("cart")
    assert result["result"].startswith("cannot clear disk")
    assert not any("find" in a for a in world["docker"]) and world["changes"] == []


def test_action_tools_are_registered_but_scrubbed(world):
    from tools.server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"restart_service", "rollback_change", "scale_service", "clear_disk"} <= names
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


TARGETED = {"defaultVariant": "off", "state": "ENABLED", "variants": {"on": True, "off": False},
            "targeting": {"if": [{"==": [{"var": "product_id"}, "P1"]}, "off", "off"]}}


def test_set_flag_switches_a_targeted_flag_through_its_rule(flag_file, monkeypatch):
    config = json.loads(flag_file.read_text())
    config["flags"]["oneProduct"] = TARGETED
    flag_file.write_text(json.dumps(config))
    assert flags.set_flag("oneProduct", "on", confirm_timeout_s=0) == "off"
    saved = json.loads(flag_file.read_text())["flags"]["oneProduct"]
    assert saved["targeting"]["if"][1:] == ["on", "off"]
    assert saved["defaultVariant"] == "off"
    assert flags.current_variant("oneProduct") == "on"
    assert flags.set_flag("oneProduct", "off", confirm_timeout_s=0) == "on"
    assert flags.current_variant("oneProduct") == "off"
    assert flags.current_variant("someFault") == "off"


def test_served_variants_resolves_with_the_targeted_context(flag_file, monkeypatch):
    config = json.loads(flag_file.read_text())
    config["flags"]["oneProduct"] = TARGETED
    flag_file.write_text(json.dumps(config))
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"flags": {"someFault": {"variant": "off"}, "oneProduct": {"variant": "on"}}}

    def post(url, json, timeout):
        sent.update(json)
        return Resp()

    monkeypatch.setattr(flags.httpx, "post", post)
    assert flags.served_variants() == {"someFault": "off", "oneProduct": "on"}
    assert sent == {"context": {"product_id": "P1"}}
    assert flags.all_off() == {"oneProduct": "on"}


def test_set_flag_times_out_if_flagd_never_picks_it_up(flag_file, monkeypatch):
    monkeypatch.setattr(flags, "served_variants", lambda: {"someFault": "off"})
    monkeypatch.setattr(flags.time, "sleep", lambda s: None)
    with pytest.raises(TimeoutError):
        flags.set_flag("someFault", "on", confirm_timeout_s=0.01)
