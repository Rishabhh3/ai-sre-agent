"""What the LLM sees each step: head + running summary + the last rounds."""
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent.context import as_text, build_context, digest, split_rounds, summary_message

HEAD = [SystemMessage("system prompt"), HumanMessage("ALERT: x\n\ntriage ...")]


def round_(n: int, result: str | None = None) -> list:
    """One round: a tool call and its result."""
    call = {"name": "query_metrics", "args": {"service": f"svc-{n}", "hypothesis": f"guess {n}"},
            "id": f"c{n}"}
    text = result or json.dumps({"service": f"svc-{n}", "metrics": {"latency_p95": {
        "verdict": "normal", "now": 10 + n, "unit": "ms"}}})
    return [AIMessage(content="", tool_calls=[call]),
            ToolMessage(text, tool_call_id=f"c{n}", name="query_metrics")]


def history(n_calls: int) -> list[dict]:
    return [{"tool": "query_metrics", "args": {}, "hypothesis": "", "phase": "investigate",
             "at": "", "chars": 0, "outcome": "ok"}] * n_calls


def test_short_results_are_kept_whole():
    assert digest('{"a": 1,\n "b": 2}') == '{"a": 1, "b": 2}'


def test_digest_keeps_signal_and_drops_the_rest():
    result = {"summary": "2 of 20 services look unusual",
              "unusual": [{"service": "svc-a", "reasons": ["restarted 2x in the last 15 min"],
                           "padding": "x" * 400},
                          {"service": "svc-b", "reasons": ["memory 90% of limit vs max 60%"]}],
              "metrics": {"latency_p95": {"verdict": "ABOVE NORMAL (3.0x baseline)", "now": 900,
                                          "first_abnormal_at": "09:02Z"},
                          "cpu": {"verdict": "normal", "now": 3}},
              "normal": ["svc-c", "svc-d"] * 40}
    out = digest(json.dumps(result))
    assert "summary: 2 of 20 services look unusual" in out
    assert "unusual[svc-a].reasons: restarted 2x in the last 15 min" in out
    assert "unusual[svc-b].reasons: memory 90% of limit vs max 60%" in out
    assert "metrics.latency_p95.verdict: ABOVE NORMAL (3.0x baseline)" in out
    assert "metrics.latency_p95.first_abnormal_at: 09:02Z" in out
    assert "padding" not in out and "svc-c" not in out and "cpu" not in out
    assert len(out) <= 500


def test_digest_of_a_long_quiet_result_says_so():
    out = digest(json.dumps({"normal": [f"svc-{i}" for i in range(200)]}))
    assert out.startswith("nothing abnormal in it: ")


def test_digest_of_plain_text_keeps_signal_lines():
    text = "\n".join(["line ok"] * 200 + ["ERROR connection refused to db"])
    assert digest(text) == "ERROR connection refused to db"


def test_rounds_keep_calls_with_their_results():
    msgs = HEAD + round_(1) + round_(2) + [HumanMessage("nudge")]
    head, rounds = split_rounds(msgs)
    assert head == HEAD
    assert [len(r) for r in rounds] == [2, 3]  # the nudge stays with the round before it


def test_context_sends_only_the_last_rounds_plus_a_summary():
    msgs = HEAD + round_(1) + round_(2) + round_(3) + round_(4)
    hyps = [{"text": "svc-1 is slow", "status": "rejected", "evidence": ["p95 11 ms, normal"]}]
    ctx = build_context(msgs, hyps, history(4), max_calls=12, keep_rounds=2)
    assert ctx[:2] == HEAD
    summary = ctx[2]
    assert isinstance(summary, HumanMessage)
    assert "4 of 12 tool calls used" in summary.content
    assert 'query_metrics({"service": "svc-1"})  checking: guess 1' in summary.content
    assert 'query_metrics({"service": "svc-2"})' in summary.content
    assert "[rejected] svc-1 is slow (evidence: p95 11 ms, normal)" in summary.content
    assert ctx[3:] == round_(3) + round_(4)
    # every tool call sent is followed by its result
    ids = [tc["id"] for m in ctx if isinstance(m, AIMessage) for tc in m.tool_calls]
    assert ids == [m.tool_call_id for m in ctx if isinstance(m, ToolMessage)]


def test_context_cost_stops_growing():
    big = json.dumps({"normal": ["x" * 50] * 60, "summary": "all normal"})
    sizes = []
    for n in range(1, 11):
        msgs = HEAD + [m for i in range(1, n + 1) for m in round_(i, big)]
        ctx = build_context(msgs, [], history(n), max_calls=12, keep_rounds=3)
        sizes.append(sum(len(str(m.content)) for m in ctx))
    assert sizes[9] < sizes[2] * 1.6  # ten calls cost about what three do, not 3x more


def test_no_summary_before_anything_happened():
    assert build_context(HEAD, [], [], 12, 3) == HEAD
    assert summary_message([], [], [], 12) is None


def test_as_text_flattens_calls_and_results():
    [system, body] = as_text(HEAD + round_(1))
    assert system.content == "system prompt"
    assert '[call] query_metrics({"service": "svc-1"})  checking: guess 1' in body.content
    assert "[result of query_metrics]" in body.content
