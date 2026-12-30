"""Preflight's keep-awake check: required on macOS, not applicable elsewhere."""
import subprocess

import pytest

from scenarios import helpers


def test_not_needed_outside_macos(monkeypatch):
    monkeypatch.setattr(helpers.sys, "platform", "linux")
    monkeypatch.setattr(helpers.subprocess, "run", lambda *a, **k: pytest.fail("nothing to look for"))
    assert helpers.caffeinate_running() == (True, "not needed on linux")


@pytest.mark.parametrize(("exit_code", "ok"), [(0, True), (1, False)])
def test_required_on_macos(monkeypatch, exit_code, ok):
    monkeypatch.setattr(helpers.sys, "platform", "darwin")
    monkeypatch.setattr(helpers.subprocess, "run",
                        lambda argv, **k: subprocess.CompletedProcess(argv, exit_code, "", ""))
    assert helpers.caffeinate_running()[0] is ok
