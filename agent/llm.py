"""The LLM side: model setup, rate-limit retries, and recovering lost tool calls.

AGENT_MODEL picks the provider and model, as init_chat_model understands it:
  groq:openai/gpt-oss-120b (default; the "groq:" prefix is optional)
  ollama:qwen3:8b          (local; AGENT_NUM_CTX, AGENT_THINKING, AGENT_NUM_PREDICT)
  deepseek:deepseek-v4-pro (paid API; AGENT_THINKING, AGENT_REASONING_EFFORT low/high/max)
"""
import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable
from typing import Any

import groq
import httpx
import openai
from langchain_core.messages import AIMessage, BaseMessage

DEFAULT_MODEL = "openai/gpt-oss-120b"
PROVIDERS = ("groq", "ollama", "deepseek")
MAX_429_RETRIES = 6
MAX_WAIT_S = 90.0
TRANSIENT_WAITS_S = (5.0, 15.0, 30.0)  # timeouts, dropped connections, 5xx: retry after these
DEFAULT_NUM_CTX = 16384     # Ollama's own default (2048-4096) would silently cut the history
DEFAULT_NUM_PREDICT = 8192  # caps one reply (thinking included) so a loop cannot run forever

# reasoning_effort is taken only by some models, each with its own values.
# (model name prefix, allowed values, default)
REASONING = [
    ("openai/gpt-oss", {"low", "medium", "high"}, "medium"),
    ("qwen/qwen3", {"none", "default"}, "default"),
    ("deepseek", {"low", "high", "max"}, "high"),
]
# Models that support json_schema structured output on Groq (no tool call needed).
JSON_SCHEMA_MODELS = ("openai/gpt-oss",)

Sleep = Callable[[float], Awaitable[None]]


def _provider_and_name() -> tuple[str, str]:
    raw = (os.getenv("AGENT_MODEL") or DEFAULT_MODEL).strip()
    head, _, rest = raw.partition(":")
    if head in PROVIDERS and rest:
        return head, rest
    return "groq", raw  # e.g. "openai/gpt-oss-120b"


def provider() -> str:
    return _provider_and_name()[0]


def model_name() -> str:
    """The model's own name, without the provider prefix."""
    return _provider_and_name()[1]


def model_id() -> str:
    """provider:name, as logged in runs/agent_runs.jsonl."""
    return ":".join(_provider_and_name())


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


def thinking_on() -> bool:
    """AGENT_THINKING: on (default) or off. Only used for Ollama (e.g. qwen3's thinking mode)."""
    value = (os.getenv("AGENT_THINKING") or "on").strip().lower()
    if value not in ("on", "off", "true", "false", "1", "0", "yes", "no"):
        raise ValueError(f"AGENT_THINKING={value!r}: use on or off")
    return value in ("on", "true", "1", "yes")


def num_ctx() -> int | None:
    """Ollama context window (tokens), or None for providers that manage their own."""
    return _env_int("AGENT_NUM_CTX", DEFAULT_NUM_CTX) if provider() == "ollama" else None


def model_options() -> dict:
    """What else shaped the model's behaviour, for the run log."""
    if provider() == "ollama":
        return {"thinking": thinking_on(), "num_ctx": num_ctx(),
                "num_predict": _env_int("AGENT_NUM_PREDICT", DEFAULT_NUM_PREDICT)}
    if provider() == "deepseek":
        thinking = thinking_on()
        effort = reasoning_effort(model_name(), os.getenv("AGENT_REASONING_EFFORT") or None)
        return {"thinking": thinking} | ({"reasoning_effort": effort} if thinking else {})
    effort = reasoning_effort(model_name(), os.getenv("AGENT_REASONING_EFFORT") or None)
    return {"reasoning_effort": effort} if effort else {}


def reasoning_effort(model: str, wanted: str | None = None) -> str | None:
    for prefix, allowed, default in REASONING:
        if model.startswith(prefix):
            if wanted and wanted not in allowed:
                raise ValueError(f"AGENT_REASONING_EFFORT={wanted!r} is not valid for {model}; "
                                 f"use one of {sorted(allowed)}")
            return wanted or default
    return None


def structured_method(model: str | None = None) -> str:
    """json_schema where the provider enforces the schema itself (no tool call needed)."""
    if provider() == "ollama":
        return "json_schema"  # Ollama's `format` = the JSON schema
    if provider() == "deepseek":
        return "function_calling"  # DeepSeek has no json_schema response format
    model = model or model_name()
    return "json_schema" if model.startswith(JSON_SCHEMA_MODELS) else "function_calling"


def make_model():
    """The chat model for AGENT_MODEL, through init_chat_model.

    Groq: its own retries are off, call_llm counts and waits.
    Ollama: num_ctx set explicitly (else long investigations are silently cut off),
    thinking on or off as AGENT_THINKING says."""
    from langchain.chat_models import init_chat_model

    prov, name = _provider_and_name()
    if prov == "deepseek":
        opts = model_options()
        extra = ({"reasoning_effort": opts["reasoning_effort"]} if opts["thinking"]
                 else {"extra_body": {"thinking": {"type": "disabled"}}})
        return deepseek_model()(model=name, temperature=0, max_retries=0, **extra)
    if prov == "ollama":
        opts = model_options()
        return init_chat_model(f"ollama:{name}", temperature=0, num_ctx=opts["num_ctx"],
                               reasoning=opts["thinking"], num_predict=opts["num_predict"])
    effort = reasoning_effort(name, os.getenv("AGENT_REASONING_EFFORT") or None)
    extra = {"reasoning_effort": effort} if effort else {}
    return init_chat_model(f"groq:{name}", temperature=0, max_retries=0, **extra)


def deepseek_model():
    """ChatDeepSeek that sends each assistant message's reasoning_content back.

    DeepSeek's thinking mode with tools requires it in every later request ("the
    reasoning_content must be fully passed back ... or the API will return a 400 error");
    langchain-deepseek keeps it on the message but does not send it."""
    from langchain_deepseek import ChatDeepSeek

    class ChatDeepSeekWithReasoning(ChatDeepSeek):
        def _get_request_payload(self, input_, *, stop=None, **kwargs) -> dict:
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            return with_reasoning(payload, self._convert_input(input_).to_messages())

    return ChatDeepSeekWithReasoning


def with_reasoning(payload: dict, messages: list[BaseMessage]) -> dict:
    """Copy reasoning_content from AI messages onto the payload's assistant messages, in order."""
    ais = [m for m in messages if isinstance(m, AIMessage)]
    outs = [m for m in payload.get("messages", []) if m.get("role") == "assistant"]
    for lc, out in zip(ais, outs, strict=False):
        out["reasoning_content"] = lc.additional_kwargs.get("reasoning_content") or ""
    return payload


def _ollama_errors() -> tuple[type[Exception], ...]:
    try:
        from ollama import RequestError, ResponseError
    except ImportError:  # pragma: no cover - langchain-ollama is a dependency
        return ()
    return (ResponseError, RequestError)


# Errors from any provider that end one LLM call (not the run): API, connection, server.
API_ERRORS: tuple[type[Exception], ...] = (groq.APIError, openai.APIError, httpx.HTTPError,
                                           ConnectionError, *_ollama_errors())
RATE_LIMITS = (groq.RateLimitError, openai.RateLimitError)
# Errors that say nothing about the request itself: the same call usually works a little later.
TRANSIENT = (openai.APIConnectionError, openai.InternalServerError,  # includes timeouts
             groq.APIConnectionError, groq.InternalServerError,
             httpx.TimeoutException, httpx.NetworkError)


class DailyLimitError(Exception):
    """Groq's per-day quota (tokens or requests) is used up: waiting minutes will not help."""


def is_daily_limit(error: Exception) -> bool:
    text = str(error)
    return "per day" in text or "(TPD)" in text or "(RPD)" in text


def retry_after(error: Exception) -> float:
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
                   sleep: Sleep = asyncio.sleep, max_retries: int = MAX_429_RETRIES,
                   on_transient: Callable[[float, Exception], None] | None = None) -> Any:
    """Run one LLM call; on a 429, wait as long as Groq asks and try again.

    A per-day limit raises DailyLimitError at once: retrying only burns requests
    (rejected calls count against the daily request quota too). A timeout, dropped
    connection or server error is retried after TRANSIENT_WAITS_S, then raised."""
    limited = transient = 0
    while True:
        try:
            return await make_call()
        except RATE_LIMITS as e:
            if is_daily_limit(e):
                raise DailyLimitError(" ".join(str(e).split())[:300]) from e
            if limited == max_retries:
                raise
            limited += 1
            wait = min(retry_after(e) + 0.5, MAX_WAIT_S)
            on_retry(wait)
        except TRANSIENT as e:
            if transient == len(TRANSIENT_WAITS_S):
                raise
            wait = TRANSIENT_WAITS_S[transient]
            transient += 1
            if on_transient:
                on_transient(wait, e)
        await sleep(wait)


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


def rescue_from_rejection(error: Exception, specs: dict[str, dict]) -> dict | None:
    """A rejected reply (Groq tool_use_failed, Ollama parse error) may still hold a valid
    call to a real tool."""
    body = getattr(error, "body", None) or {}
    detail = body.get("error", body) if isinstance(body, dict) else {}
    generation = str(detail.get("failed_generation") or "") or str(error)
    found = _last_json_object(generation)
    if not found:
        return None
    matched = _match_tool(found[0], specs)
    if not matched:
        return None
    name, args = matched
    args.setdefault("hypothesis", "(not stated)")
    return {"name": name, "args": args, "id": f"rescued_{abs(hash(generation)) % 10**8}"}


def is_tool_use_failure(error: Exception) -> bool:
    """The model wrote a broken tool call (Groq: tool_use_failed; Ollama: a parse error)."""
    text = str(error).lower()
    return ("tool_use_failed" in text or "tool call validation failed" in text
            or "error parsing tool call" in text)


def is_bad_request(error: Exception) -> bool:
    """A rejected reply worth correcting (not a network or server failure)."""
    if isinstance(error, groq.BadRequestError | openai.BadRequestError):
        return True
    return isinstance(error, _ollama_errors()) and is_tool_use_failure(error)


def near_context_limit(msg: BaseMessage | None, limit: int | None, share: float = 0.9) -> bool:
    """Ollama keeps only the last num_ctx tokens of a prompt, silently. Flag prompts close to it."""
    if not limit:
        return False
    used = (getattr(msg, "usage_metadata", None) or {}).get("input_tokens", 0)
    return used >= limit * share
