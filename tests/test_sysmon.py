"""Memory pressure sampling (Mac commands faked)."""
from agent import sysmon


def test_parsers(monkeypatch):
    outputs = {
        ("sysctl", "-n", "kern.memorystatus_vm_pressure_level"): "2\n",
        ("memory_pressure",): "Pageouts: 5\n\nSystem-wide memory free percentage: 17%\n",
        ("sysctl", "-n", "vm.swapusage"): "total = 9216.00M  used = 8215.38M  free = 1000.62M  (encrypted)",
        ("vm_stat",): "Pageouts:     100.\nSwapouts:    250.\n",
    }
    monkeypatch.setattr(sysmon, "_run", lambda *cmd: outputs[cmd])
    assert (sysmon.pressure_level(), sysmon.free_percent(), sysmon.swap_used_mb()) == (2, 17, 8215.38)
    assert sysmon.vm_counters() == {"pageouts": 100, "swapouts": 250}


def test_result_summarises_samples():
    m = sysmon.MemorySampler()
    m.levels, m.free, m.swap = [1, 2, 4, 1], [40, 12, 30], [100.0, 900.4]
    m._start_counters, m._end_counters = {"swapouts": 10}, {"swapouts": 25}
    assert m.result() == {"available": True, "samples": 4, "peak_pressure": "critical",
                          "time_at_warning_or_worse_pct": 50, "min_free_pct": 12,
                          "max_swap_used_mb": 900, "swapouts_during_run": 15}


def test_unavailable_off_a_mac(monkeypatch):
    monkeypatch.setattr(sysmon, "_run", lambda *cmd: "")
    with sysmon.MemorySampler(interval_s=0.01) as m:
        pass
    assert m.result() == {"available": False}
