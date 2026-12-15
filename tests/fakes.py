"""Fake LLM, fake tools and fake API errors for the graph tests."""
import json
import tempfile
from pathlib import Path

import groq
import httpx
from langchain_core.messages import AIMessage

from agent.graph import Settings
from agent.tools import Tool, Toolbox

REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def usage(total: int = 100) -> dict:
    return {"input_tokens": total - 10, "output_tokens": 10, "total_tokens": total}


def ai_call(name: str, hypothesis: str | None = "guess", call_id: str = "c1", **args) -> AIMessage:
    if hypothesis is not None:
        args["hypothesis"] = hypothesis
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}],
                     usage_metadata=usage())


def ai_text(text: str, reasoning: str | None = None) -> AIMessage:
    extra = {"reasoning_content": reasoning} if reasoning else {}
    return AIMessage(content=text, additional_kwargs=extra, usage_metadata=usage(),
                     response_metadata={"finish_reason": "stop"})


def rate_limited(wait: str = "6.2s") -> groq.RateLimitError:
    return groq.RateLimitError(f"Rate limit reached. Please try again in {wait}.",
                               response=httpx.Response(429, request=REQUEST), body=None)


def rejected(failed_generation: str, message: str = "tool call validation failed") -> groq.BadRequestError:
    body = {"error": {"message": message, "code": "tool_use_failed",
                      "failed_generation": failed_generation}}
    return groq.BadRequestError(f"Error code: 400 - {body}",
                                response=httpx.Response(400, request=REQUEST), body=body)


class _Bound:
    def __init__(self, llm):
        self.llm = llm

    async def ainvoke(self, messages):
        self.llm.seen.append(list(messages))
        reply = self.llm.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class _Structured:
    def __init__(self, llm, schema, method):
        self.llm, self.schema, self.method = llm, schema, method

    async def ainvoke(self, messages):
        self.llm.structured_seen.append((self.schema, self.method, list(messages)))
        reply = self.llm.structured.pop(0)
        if isinstance(reply, Exception):
            raise reply
        raw = AIMessage(content="", usage_metadata=usage(50))
        return {"raw": raw, "parsed": reply, "parsing_error": None if reply else "no output"}


class FakeLLM:
    """Scripted replies: `replies` for tool-calling steps, `structured` for schema calls."""

    def __init__(self, replies=(), structured=()):
        self.replies, self.structured = list(replies), list(structured)
        self.seen: list[list] = []
        self.bound: list[list[dict]] = []
        self.structured_seen: list[tuple] = []

    def bind_tools(self, tools, **kwargs):
        self.bound.append(list(tools))
        return _Bound(self)

    def with_structured_output(self, schema, method=None, include_raw=False):
        assert include_raw
        return _Structured(self, schema, method)


SCHEMAS = {
    "get_service_health": {"type": "object", "properties": {}},
    "get_recent_changes": {"type": "object", "properties": {
        "since_minutes": {"type": "integer", "default": 120}}},
    "query_metrics": {"type": "object", "properties": {
        "service": {"type": "string"},
        "metric": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "minutes": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": 30}},
        "required": ["service"]},
    "get_traces": {"type": "object", "properties": {
        "service": {"type": "string"},
        "kind": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": "errors"},
        "minutes": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": 15},
        "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": 20}},
        "required": ["service"]},
    "run_safe_command": {"type": "object", "properties": {
        "command": {"type": "string"}, "container": {"type": "string", "default": None}},
        "required": ["command"]},
    "restart_service": {"type": "object", "properties": {"service": {"type": "string"}},
                        "required": ["service"]},
    "rollback_change": {"type": "object", "properties": {"change_id": {"type": "integer"}},
                        "required": ["change_id"]},
    "scale_service": {"type": "object", "properties": {
        "service": {"type": "string"}, "factor": {"type": "number", "default": 2.0}},
        "required": ["service"]},
    "clear_disk": {"type": "object", "properties": {"service": {"type": "string"}},
                   "required": ["service"]},
}


class FakeTools:
    """Records every call; answers from `answers` (name -> text or callable(args))."""

    def __init__(self, answers=None, names=None):
        self.calls: list[tuple[str, dict]] = []
        self.answers = {
            "get_service_health": json.dumps({"summary": "All 3 services look normal"}),
            "get_recent_changes": json.dumps({"count": 1, "changes": [
                {"id": 7, "changed_at": "2026-12-15T09:00:00Z", "service": "svc-b",
                 "kind": "deploy", "description": "svc-b v2 deployed", "changed_by": "deploy-bot"}]}),
            "query_metrics": json.dumps({"metrics": {"error_rate": {"verdict": "normal"}}}),
            "get_traces": json.dumps({"error_origins": []}),
            "run_safe_command": json.dumps({"output": ["ok"]}),
            "restart_service": json.dumps({"result": "restarted"}),
            "rollback_change": json.dumps({"result": "rolled back"}),
            "scale_service": json.dumps({"result": "scaled"}),
            "clear_disk": json.dumps({"result": "cleared"}),
        } | (answers or {})
        self.toolbox = Toolbox([
            Tool(name, f"{name} tool", SCHEMAS[name], self._runner(name))
            for name in (names or SCHEMAS)
        ])

    def _runner(self, name):
        async def run(args):
            self.calls.append((name, dict(args)))
            answer = self.answers[name]
            if isinstance(answer, Exception):
                raise answer
            return answer(args) if callable(answer) else answer
        return run


async def no_sleep(seconds: float) -> None:
    no_sleep.waits.append(seconds)


no_sleep.waits = []


def settings(**overrides) -> Settings:
    no_sleep.waits.clear()
    defaults = {"sleep": no_sleep, "log": lambda msg: None, "token_budget": 60000,
                "report_dir": Path(tempfile.mkdtemp(prefix="reports-")), "report_store": None}
    return Settings(**(defaults | overrides))
