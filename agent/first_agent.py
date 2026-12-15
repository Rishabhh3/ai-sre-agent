"""First agent: Groq LLM + our MCP tools, using LangChain's ready-made agent loop."""
import asyncio
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

load_dotenv()

# Start our MCP server the same way that worked in the Inspector.
SERVERS = {
    "mcpServers": {
        "sre": {"command": "uv", "args": ["run", "python", "-m", "tools.server"]},
    }
}

MODEL = "groq:openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are an on-call engineer investigating an alert in a microservice online shop.
Alerts can be false alarms. Your job is to find out what is really happening, not to explain the alert at any cost.

How to work:
1. Always start with get_service_health. Restarts and crashes are the strongest clues.
2. Check get_recent_changes. A change on its own is NOT evidence.
   Only blame a change if a tool result shows a real symptom that started after it.
3. First confirm the symptom in the alert is visible in tool results.
   If you have no tool that can check it, say so.
4. Do not repeat the same call with the same inputs.

Confidence rules:
- high: a crash message or restarts in the blamed service that explain the alert
- medium: indirect evidence (e.g. a downstream service shows symptoms, timing fits)
- low: a plausible guess with little evidence. In that case answer INCONCLUSIVE instead.

End with exactly this format:
LIKELY CAUSE: <one sentence>, or INCONCLUSIVE, or NO PROBLEM FOUND
SERVICE: <service where the ROOT CAUSE is, not where the alert fired>, or none
CONFIDENCE: high / medium / low
EVIDENCE:
- <fact copied from a tool result>
You can only look at the system. You cannot change anything."""


async def main(alert: str) -> None:
    async with MCPAdapter(SERVERS) as adapter:
        tools = await adapter.list_tools()
        agent = create_agent(MODEL, tools, system_prompt=SYSTEM_PROMPT)
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": alert}]},
            config={"recursion_limit": 20},  # hard step limit
        )
    msgs = result["messages"]
    for msg in msgs:
        msg.pretty_print()

    tool_calls = sum(1 for m in msgs if m.type == "tool")
    tokens = sum((getattr(m, "usage_metadata", None) or {}).get("total_tokens", 0) for m in msgs)
    print(f"\n--- tool calls: {tool_calls} | tokens: {tokens} ---")


if __name__ == "__main__":
    alert = sys.argv[1] if len(sys.argv) > 1 else "ALERT: checkout error rate is high"
    asyncio.run(main(alert))