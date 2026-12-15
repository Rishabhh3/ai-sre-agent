"""The LLM side: model setup, rate-limit retries, and recovering lost tool calls."""
import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable
from typing import Any

import groq
from langchain_core.messages import AIMessage, BaseMessage

DEFAULT_MODEL = "openai/gpt-oss-120b"
MAX_429_RETRIES = 6
MAX_WAIT_S = 90.0

# Groq takes reasoning_effort only for some models, each with its own values.
# (model name prefix, allowed values, default)
REASONING = [
    ("openai/gpt-oss", {"low", "medium", "high"}, "medium"),
    ("qwen/qwen3", {"none", "default"}, "default"),
]
# Models that support json_schema structured output on Groq (no tool call needed).
JSON_SCHEMA_MODELS = ("openai/gpt-oss",)

Sleep = Callable[[float], Awaitable[None]]


def model_name() -> str:
    """AGENT_MODEL, with or without the 'groq:' prefix."""
    name = os.getenv("AGENT_MODEL") or DEFAULT_MODEL
    return name.removeprefix("groq:")


def reasoning_effort(model: str, wanted: str | None = None) -> str | None:
    for prefix, allowed, default in REASONING:
        if model.startswith(prefix):
            if wanted and wanted not in allowed:
                raise ValueError(f"AGENT_REASONING_EFFORT={wanted!r} is not valid for {model}; "
                                 f"use one of {sorted(allowed)}")
            return wanted or default
    return None


def structured_method(model: str) -> str:
    return "json_schema" if model.startswith(JSON_SCHEMA_MODELS) else "function_calling"


def make_model():
    """ChatGroq for AGENT_MODEL. Groq's own retries are off: call_llm counts and waits."""
    from langchain_groq import ChatGroq

    name = model_name()
    effort = reasoning_effort(name, os.getenv("AGENT_REASONING_EFFORT") or None)
    extra = {"reasoning_effort": effort} if effort else {}
    return ChatGroq(model=name, temperature=0, max_retries=0, **extra)


class DailyLimitError(Exception):
    """Groq's per-day quota (tokens or requests) is used up: waiting minutes will not help."""


def is_daily_limit(error: groq.RateLimitError) -> bool:
    text = str(error)
    return "per day" in text or "(TPD)" in text or "(RPD)" in text


def retry_after(error: groq.RateLimitError) -> float:
    """Seconds Groq asks us to wait ('Please try again in 6.19s' or 'in 1m2.5s')."""
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(error))
    if match:
        return int(match.group(1) or 0) * 60 + float(match.group(2))
    header = getattr(getattr(error, "response", None), "headers", {}).get("retry-after")
    try:
        return float(header)
    except (TypeError, ValueError):
        return 10.0


async def call_llm(make_call: Callable[[], Awaitable[Any]], on_retry: Callable[[float], None],
                   sleep: Sleep = asyncio.sleep, max_retries: int = MAX_429_RETRIES) -> Any:
    """Run one LLM call; on a 429, wait as long as Groq asks and try again.

    A per-day limit raises DailyLimitError at once: retrying only burns requests
    (rejected calls count against the daily request quota too)."""
    for attempt in range(max_retries + 1):
        try:
            return await make_call()
        except groq.RateLimitError as e:
            if is_daily_limit(e):
                raise DailyLimitError(" ".join(str(e).split())[:300]) from e
            if attempt == max_retries:
                raise
            wait = min(retry_after(e) + 0.5, MAX_WAIT_S)
            on_retry(wait)
            await sleep(wait)
    raise AssertionError("unreachable")


def tokens_of(msg: BaseMessage | None) -> int:
    return (getattr(msg, "usage_metadata", None) or {}).get("total_tokens", 0)


def is_empty(msg: BaseMessage) -> bool:
    return isinstance(msg, AIMessage) and not msg.tool_calls and not str(msg.content).strip()


# ---------- rescue: tool calls the model wrote down but did not make ----------

def _last_json_object(text: str) -> tuple[dict, int, int] | None:
    """The outermost JSON object that ends last in text: (object, start, end)."""
    decoder = json.JSONDecoder()
    best: tuple[dict, int, int] | None = None
    for m in re.finditer(r"\{", text):
        try:
            value, length = decoder.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        end = m.start() + length
        if isinstance(value, dict) and (best is None or end > best[2]):
            best = (value, m.start(), end)
    return best


def _match_tool(obj: dict, specs: dict[str, dict]) -> tuple[str, dict] | None:
    """Which tool these arguments belong to: by explicit name, or by a unique schema match."""
    for name_key, args_key in (("name", "arguments"), ("name", "parameters"), ("tool", "args")):
        if obj.get(name_key) in specs and isinstance(obj.get(args_key, {}), dict):
            return obj[name_key], dict(obj.get(args_key) or {})
    if not obj:
        return None
    fits = []
    for name, schema in specs.items():
        props = set(schema.get("properties", {}))
        required = set(schema.get("required", [])) - {"hypothesis"}
        if set(obj) <= props and required <= set(obj):
            fits.append(name)
    return (fits[0], dict(obj)) if len(fits) == 1 else None


def rescue_from_reasoning(msg: AIMessage, specs: dict[str, dict]) -> dict | None:
    """gpt-oss sometimes writes its next call's JSON at the end of its reasoning and
    stops without calling. Turn that into a real tool call when it is unambiguous."""
    reasoning = str(msg.additional_kwargs.get("reasoning_content") or "")
    found = _last_json_object(reasoning)
    if not found:
        return None
    obj, start, end = found
    if reasoning[end:].strip():
        return None  # JSON in the middle of the reasoning is a quote, not a call
    matched = _match_tool(obj, specs)
    if not matched:
        return None
    name, args = matched
    if not str(args.get("hypothesis") or "").strip():
        before = reasoning[:start].strip()
        sentences = re.split(r"(?<=[.!?])\s+", before)
        args["hypothesis"] = (" ".join(sentences[-2:]) or "(stated in reasoning)")[:300]
    return {"name": name, "args": args, "id": f"rescued_{abs(hash(reasoning)) % 10**8}"}


def rescue_from_rejection(error: groq.BadRequestError, specs: dict[str, dict]) -> dict | None:
    """A reply Groq rejected (tool_use_failed) may still hold a valid call to a real tool."""
    body = getattr(error, "body", None) or {}
    detail = body.get("error", body) if isinstance(body, dict) else {}
    generation = str(detail.get("failed_generation") or "")
    found = _last_json_object(generation)
    if not found:
        return None
    matched = _match_tool(found[0], specs)
    if not matched:
        return None
    name, args = matched
    args.setdefault("hypothesis", "(not stated)")
    return {"name": name, "args": args, "id": f"rescued_{abs(hash(generation)) % 10**8}"}


def is_tool_use_failure(error: groq.BadRequestError) -> bool:
    return "tool_use_failed" in str(error) or "tool call validation failed" in str(error).lower()
