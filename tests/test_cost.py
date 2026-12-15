"""Token and USD accounting (agent/cost.py)."""
from datetime import UTC, datetime

import pytest
from langchain_core.messages import AIMessage

from agent import cost

PRO = "deepseek:deepseek-v4-pro"
OFF_PEAK = datetime(2026, 12, 15, 16, 0, tzinfo=UTC)   # Tuesday 16:00 UTC
PEAK = datetime(2026, 12, 15, 7, 0, tzinfo=UTC)        # Tuesday 07:00 UTC


def reply(prompt=1_000_000, cached=0, output=0):
    return AIMessage(content="", usage_metadata={
        "input_tokens": prompt, "output_tokens": output, "total_tokens": prompt + output,
        "input_token_details": {"cache_read": cached}})


@pytest.fixture(autouse=True)
def no_env_prices(monkeypatch):
    for k in ("INPUT", "CACHED", "OUTPUT"):
        monkeypatch.delenv(f"AGENT_PRICE_{k}", raising=False)


def test_peak_hours():
    assert not cost.is_peak(OFF_PEAK)
    assert cost.is_peak(PEAK)
    assert not cost.is_peak(datetime(2026, 12, 19, 7, 0, tzinfo=UTC))  # Saturday


def test_deepseek_pro_cached_and_uncached_input_and_output():
    usage = cost.add(None, reply(prompt=1_000_000, cached=400_000, output=100_000), PRO, OFF_PEAK)
    # 600k uncached * 0.66 + 400k cached * 0.022 + 100k out * 1.98, per 1M
    assert usage == {"llm_calls": 1, "input": 600_000, "cached": 400_000, "output": 100_000,
                     "cost_usd": round(0.396 + 0.0088 + 0.198, 6)}
    peak = cost.add(None, reply(prompt=1_000_000), PRO, PEAK)
    assert peak["cost_usd"] == 1.32


def test_usage_accumulates_and_unpriced_models_cost_nothing():
    usage = cost.add(None, reply(prompt=10, output=5), "ollama:qwen3:8b")
    usage = cost.add(usage, reply(prompt=20, output=5), "ollama:qwen3:8b")
    assert usage == {"llm_calls": 2, "input": 30, "cached": 0, "output": 10, "cost_usd": 0.0}
    assert cost.add(usage, None, PRO) == usage   # a failed call adds nothing


def test_env_prices_override_the_table(monkeypatch):
    monkeypatch.setenv("AGENT_PRICE_INPUT", "1")
    monkeypatch.setenv("AGENT_PRICE_OUTPUT", "2")
    usage = cost.add(None, reply(prompt=1_000_000, output=1_000_000), "groq:openai/gpt-oss-120b")
    assert usage["cost_usd"] == 3.0
    monkeypatch.setenv("AGENT_PRICE_INPUT", "cheap")
    with pytest.raises(ValueError):
        cost.price_for(PRO)
