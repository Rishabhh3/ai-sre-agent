"""The graph's view of the MCP tools: who may call what, and with which schema."""
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

READ_ONLY = ("get_service_health", "get_recent_changes", "query_metrics", "get_traces",
             "run_safe_command")
ACTIONS = ("restart_service", "rollback_change", "scale_service", "clear_disk")
UPDATE_HYPOTHESIS = "update_hypothesis"

HYPOTHESIS_ARG = {
    "type": "string",
    "description": "One sentence: the guess this call checks.",
}
UPDATE_HYPOTHESIS_SPEC = {
    "name": UPDATE_HYPOTHESIS,
    "description": ("Mark a hypothesis confirmed or rejected (or open), with the fact from a "
                    "tool result that decided it. Does not count as a tool call."),
    "parameters": {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "The hypothesis, as you stated it."},
            "status": {"type": "string", "enum": ["open", "confirmed", "rejected"]},
            "evidence": {"type": "string", "description": "Fact copied from a tool result."},
        },
        "required": ["text", "status", "evidence"],
    },
}


@dataclass
class Tool:
    name: str
    description: str
    schema: dict                                   # JSON schema of the arguments
    run: Callable[[dict], Awaitable[Any]]


def as_text(result: Any) -> str:
    """MCP tools return content blocks; the graph works with plain text."""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in result)
    if isinstance(result, tuple) and result:  # (content, artifact)
        return as_text(result[0])
    return json.dumps(result, default=str)


class Toolbox:
    """Named tools. Read-only ones are for investigating; actions only for apply_fix."""

    def __init__(self, tools: list[Tool]):
        self.tools = {t.name: t for t in tools}

    @classmethod
    def from_langchain(cls, tools) -> "Toolbox":
        """Wrap LangChain tools (e.g. from MCPAdapter.list_tools())."""
        wrapped = []
        for t in tools:
            schema = t.args_schema if isinstance(t.args_schema, dict) else (
                t.args_schema.model_json_schema() if t.args_schema else {"type": "object"})
            wrapped.append(Tool(t.name, t.description or "", schema,
                                lambda args, _t=t: _t.ainvoke(args)))
        return cls(wrapped)

    def read_only(self) -> list[str]:
        return [n for n in READ_ONLY if n in self.tools]

    def actions(self) -> list[str]:
        return [n for n in ACTIONS if n in self.tools]

    def investigation_specs(self) -> list[dict]:
        """What the investigating LLM may call: read-only tools, each with a required
        `hypothesis`, plus update_hypothesis. Never the action tools."""
        specs = []
        for name in self.read_only():
            tool = self.tools[name]
            params = json.loads(json.dumps(tool.schema))  # deep copy
            params.setdefault("type", "object")
            params.setdefault("properties", {})["hypothesis"] = HYPOTHESIS_ARG
            params["required"] = ["hypothesis", *[r for r in params.get("required", [])
                                                  if r != "hypothesis"]]
            params.pop("title", None)
            specs.append({"name": name, "description": tool.description, "parameters": params})
        specs.append(UPDATE_HYPOTHESIS_SPEC)
        return [{"type": "function", "function": s} for s in specs]

    def schemas(self, names) -> dict[str, dict]:
        """Argument schemas by name (for matching rescued calls)."""
        out = {}
        for spec in self.investigation_specs():
            fn = spec["function"]
            if fn["name"] in names:
                out[fn["name"]] = fn["parameters"]
        return out

    def normalize(self, name: str, args: dict) -> dict:
        """Arguments as the tool will see them: blanks dropped, defaults filled in.
        Two calls with the same normalized arguments are the same call."""
        props = (self.tools[name].schema.get("properties") or {}) if name in self.tools else {}
        out = {}
        for key, spec in props.items():
            if "default" in spec and spec["default"] is not None:
                out[key] = spec["default"]
        for key, value in args.items():
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            out[key] = value.strip() if isinstance(value, str) else value
        return dict(sorted(out.items()))

    async def call(self, name: str, args: dict) -> str:
        return as_text(await self.tools[name].run(args))
