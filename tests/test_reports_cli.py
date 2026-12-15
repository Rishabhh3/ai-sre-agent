"""python -m agent.reports: list and show stored reports."""
from datetime import UTC, datetime
from typing import ClassVar

from agent import reports


class Store:
    rows: ClassVar[dict] = {
        1: {"id": 1, "created_at": datetime(2026, 12, 15, 9, 0, tzinfo=UTC), "title": "old one",
            "likely_cause": "x", "service": "svc-a", "action": "none", "verification": "n/a",
            "evidence": ["e1"], "cost_usd": None, "markdown": None},
        2: {"id": 2, "created_at": datetime(2026, 12, 15, 10, 0, tzinfo=UTC), "title": "new one",
            "service": "svc-b", "verification": "RECOVERED: fine", "cost_usd": 0.0123,
            "markdown": "# new one\n"},
    }

    def list(self, limit):
        return sorted(self.rows.values(), key=lambda r: -r["id"])[:limit]

    def get(self, report_id):
        return self.rows.get(report_id)

    def latest_id(self):
        return max(self.rows)


def test_list_and_show():
    out = []
    assert reports.main([], Store(), out.append) == 0
    assert out[0].splitlines()[0] == "#2  2026-12-15 10:00Z  [svc-b] $0.0123  new one"
    out.clear()
    assert reports.main(["show", "latest"], Store(), out.append) == 0
    assert out == ["# new one\n"]
    out.clear()
    assert reports.main(["show", "#1"], Store(), out.append) == 0
    assert out[0].startswith("# old one") and "- e1" in out[0]   # saved before Markdown was kept
    out.clear()
    assert reports.main(["show", "9"], Store(), out.append) == 1 and out == ["no report 9"]
