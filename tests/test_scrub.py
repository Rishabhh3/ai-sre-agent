import json
import logging
from pathlib import Path

from tools.config import FLAG_NAMES
from tools.scrub import redact_flag_names, scrub
from tools.server import _out


def test_otlp_flag_attributes_and_events_removed():
    span = {
        "name": "GetProduct",
        "attributes": [
            {"key": "rpc.method", "value": {"stringValue": "GetProduct"}},
            {"key": "feature_flag.key", "value": {"stringValue": "x"}},
            {"key": "demo.feature_flag.recommendation_cache", "value": {"boolValue": True}},
        ],
        "events": [{"name": "feature_flag.evaluation"}, {"name": "feature_flag"}, {"name": "exception"}],
    }
    clean = scrub(span)
    assert [a["key"] for a in clean["attributes"]] == ["rpc.method"]
    assert clean["events"] == [{"name": "exception"}]


def test_flag_text_redacted_whole():
    assert scrub({"msg": "Error: Product Catalog Fail Feature Flag Enabled"}) == {"msg": "[redacted]"}
    assert scrub(["flagd unavailable", "ok", "adFailure on"]) == ["[redacted]", "ok", "[redacted]"]
    assert scrub({"msg": "payment declined"}) == {"msg": "payment declined"}


def test_redact_flag_names_reports_what_it_found():
    text, found = redact_flag_names('{"x": "cartFailure and CARTFAILURE"}')
    assert text == '{"x": "[redacted] and [redacted]"}'
    assert found == ["CARTFAILURE", "cartFailure"]
    assert redact_flag_names("all clear") == ("all clear", [])


def test_out_guard_catches_what_scrub_misses(caplog):
    # scrub() never rewrites dict keys, so a flag name used as a key gets through it
    with caplog.at_level(logging.WARNING, logger="tools.server"):
        text = _out({"paymentFailure": 3, "service": "payment"})
    assert "paymentFailure" not in text
    assert json.loads(text) == {"[redacted]": 3, "service": "payment"}
    assert "anti-cheat guard" in caplog.text and "paymentFailure" in caplog.text


def test_out_quiet_when_clean(caplog):
    with caplog.at_level(logging.WARNING, logger="tools.server"):
        assert json.loads(_out({"service": "payment"})) == {"service": "payment"}
    assert caplog.text == ""


def test_flag_name_list_matches_the_demo():
    flag_file = Path(__file__).parents[2] / "opentelemetry-demo/src/flagd/demo.flagd.json"
    if not flag_file.exists():
        return  # demo not checked out next to this repo
    demo_flags = set(json.loads(flag_file.read_text())["flags"])
    assert demo_flags <= set(FLAG_NAMES), f"add to tools/config.py: {demo_flags - set(FLAG_NAMES)}"


def test_out_keeps_unicode_readable():
    assert '"frontend → checkout"' in _out({"typical_path": "frontend → checkout"})
