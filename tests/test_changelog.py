from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from tools import changelog


def _db_up() -> bool:
    try:
        psycopg.connect(changelog.DB_URL, connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


pytestmark = pytest.mark.skipif(not _db_up(), reason="Postgres not running")


@pytest.fixture(autouse=True)
def cleanup():
    yield
    with changelog._connect() as conn:
        conn.execute("DELETE FROM changes WHERE service = 'test-svc'")


def test_hidden_ref_never_reaches_agent():
    cid = changelog.record_change(
        "test-svc", "deploy", "test-svc v9.9 deployed", "pytest", hidden_ref="secretFlagName"
    )
    result = changelog.get_recent_changes(minutes=5, service="test-svc")
    assert [c["id"] for c in result["changes"]] == [cid]
    assert "secretFlagName" not in str(result)


def test_window_and_service_filter():
    old = datetime.now(UTC) - timedelta(hours=3)
    changelog.record_change("test-svc", "config", "old change", "pytest", changed_at=old)
    changelog.record_change("test-svc", "restart", "new change", "pytest")
    result = changelog.get_recent_changes(minutes=120, service="test-svc")
    assert [c["description"] for c in result["changes"]] == ["new change"]


def test_bad_kind_rejected():
    with pytest.raises(psycopg.errors.CheckViolation):
        changelog.record_change("test-svc", "deplyo", "typo", "pytest")