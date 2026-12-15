"""What the run's LLM calls cost: tokens by kind, and USD when the model has a price.

Prices are USD per 1M tokens. Models not listed cost nothing (local models, free
tiers). To price any model, set AGENT_PRICE_INPUT, AGENT_PRICE_CACHED and
AGENT_PRICE_OUTPUT (USD per 1M tokens); they override the table.
"""
import os
from dataclasses import dataclass
from datetime import UTC, datetime

from langchain_core.messages import BaseMessage


@dataclass(frozen=True)
class Price:
    input: float    # prompt tokens not served from the provider's cache
    cached: float   # prompt tokens served from the cache
    output: float   # completion tokens (reasoning included)


# DeepSeek: off-peak and peak prices; peak is 01:00-04:00 and 06:00-10:00 UTC, Monday-Friday.
DEEPSEEK = {
    "deepseek:deepseek-v4-pro": (Price(0.66, 0.022, 1.98), Price(1.32, 0.044, 3.96)),
    "deepseek:deepseek-flash": (Price(0.15, 0.003, 0.60), Price(0.30, 0.006, 1.20)),
}
PEAK_HOURS_UTC = ((1, 4), (6, 10))


def is_peak(at: datetime) -> bool:
    at = at.astimezone(UTC)
    return at.weekday() < 5 and any(start <= at.hour < end for start, end in PEAK_HOURS_UTC)


def _env_price() -> Price | None:
    raw = [os.getenv(f"AGENT_PRICE_{k}", "") for k in ("INPUT", "CACHED", "OUTPUT")]
    if not any(v.strip() for v in raw):
        return None
    try:
        values = [float(v) if v.strip() else 0.0 for v in raw]
    except ValueError as e:
        raise ValueError(f"AGENT_PRICE_* must be numbers (USD per 1M tokens): {raw}") from e
    return Price(*values)


def price_for(model: str, at: datetime | None = None) -> Price | None:
    """The price of `model` ("provider:name") at `at` (default now); None = free / unknown."""
    override = _env_price()
    if override:
        return override
    prices = DEEPSEEK.get(model)
    if prices is None:
        return None
    return prices[1] if is_peak(at or datetime.now(UTC)) else prices[0]


def new_usage() -> dict:
    return {"llm_calls": 0, "input": 0, "cached": 0, "output": 0, "cost_usd": 0.0}


def add(usage: dict | None, msg: BaseMessage | None, model: str,
        at: datetime | None = None) -> dict:
    """`usage` plus one LLM reply (a new dict)."""
    out = new_usage() | dict(usage or {})
    meta = getattr(msg, "usage_metadata", None) or {}
    if not meta:
        return out
    prompt = int(meta.get("input_tokens") or 0)
    cached = int((meta.get("input_token_details") or {}).get("cache_read") or 0)
    output = int(meta.get("output_tokens") or 0)
    out["llm_calls"] += 1
    out["input"] += prompt - cached
    out["cached"] += cached
    out["output"] += output
    price = price_for(model, at)
    if price:
        out["cost_usd"] = round(out["cost_usd"] + ((prompt - cached) * price.input
                                                   + cached * price.cached
                                                   + output * price.output) / 1e6, 6)
    return out
