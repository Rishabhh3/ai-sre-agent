// AI SRE Agent overview page: diagrams, walkthrough, content lists and charts.
// No dependencies. Numbers in the charts are computed from window.EVAL (data.js).
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const SVG = "http://www.w3.org/2000/svg";
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

function el(tag, attrs = {}, text) {
  const node = tag.startsWith("svg:") ? document.createElementNS(SVG, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
}

// ---------------------------------------------------------------- content

const ARCH = {
  alert: { title: "Alert", file: "agent/run.py", body: `
    <p>The run starts from one line of alert text, as a pager would send it: <code>"ALERT: checkout error rate is high"</code>.
    The alert names where users feel the problem, which is often not where it starts. False alarms are part of the job.</p>` },
  llm: { title: "LLM provider", file: "agent/llm.py, agent/cost.py", body: `
    <p>One <code>provider:model</code> setting: DeepSeek (default <code>deepseek-v4-pro</code>, thinking off), Groq, or a local Ollama model.
    Calls are retried after 429s, timeouts, dropped connections and 5xx errors (5, 15, 30 s).</p>
    <p>Every reply is priced by uncached input, cached input and output tokens, with DeepSeek's peak and off-peak prices built in,
    so each run has an exact cost and a USD budget.</p>` },
  langfuse: { title: "Langfuse tracing", file: "agent/tracing.py", body: `
    <p>Each graph node is a span; each LLM call carries its prompt, reply and token counts; each tool call carries its arguments,
    including the hypothesis it checks. A run paused for approval adds a second trace to the same session.</p>
    <p>The run's cost and stop reason are attached as session scores. Benchmark runs add <code>passed</code>, <code>wrong_fix</code>,
    <code>grounded</code> and the judge's score. Flag names are masked before anything leaves the machine.</p>` },
  agent: { title: "Agent: a LangGraph state machine", file: "agent/graph.py, agent/remediate.py, agent/state.py", body: `
    <p>The investigation is a loop between <code>investigate</code> (one LLM step) and <code>act</code> (run the tool calls it asked for, through the guards).
    Everything else is fixed code: triage without the LLM, a structured conclusion, a validated proposal, a hard pause for approval,
    one node allowed to change anything, verification and a report.</p>
    <p>The state is plain data (messages, tool history, hypotheses, counters, usage), so a checkpointer can save it after every node.
    The model sees the start of the run, a running summary and only the last 3 rounds in full, which keeps the cost of each step flat.</p>` },
  mcp: { title: "MCP tool server", file: "tools/server.py, tools/scrub.py", body: `
    <p>A separate process speaking the Model Context Protocol over stdio. It exposes 5 read-only tools and 4 actions;
    the agent reaches them through LangChain's MCP adapter with one persistent session, so parallel calls work.</p>
    <p>Every result passes through <code>scrub()</code>, the single choke point that removes the fault-injection system from what the agent can see.
    The same server is used by the agent, by the benchmark recorder and by the MCP Inspector.</p>` },
  prom: { title: "Prometheus and the baseline", file: "tools/metrics.py, tools/baseline.py", body: `
    <p>Span metrics from the OpenTelemetry Collector give per-service p95 latency, error rate and request rate; container metrics give CPU and memory.</p>
    <p>A recorded hour of healthy traffic is the baseline. Code, not the model, decides "normal (168–238 ms)" or "ABOVE NORMAL (2.8× baseline)",
    and filters harmless deviations: slow memory drift, a few milliseconds of latency, a single failure on a quiet service.</p>` },
  jaeger: { title: "Jaeger traces", file: "tools/traces.py", body: `
    <p>Error and slow traces for a service, with the span where errors <em>start</em> and where time is spent. Only complete traces are read
    (the window ends 60 s before now), and a trace is dated by the queried service's own spans, so stray spans can't mislead.</p>` },
  docker: { title: "Docker", file: "tools/service_health.py, tools/safe_command.py, tools/actions.py", body: `
    <p>Read side: container health, restarts and crash messages, plus an allow-listed set of diagnostic commands (no shell).
    Write side, reachable only after approval: restart, vertical scale through <code>docker update</code>, and temp-file cleanup.</p>` },
  changelog: { title: "Change log", file: "tools/changelog.py, db/schema.sql", body: `
    <p>Deploys and config changes in Postgres, the same way a CD system would record them. Timing against recent changes is the strongest
    root-cause signal, and <code>rollback_change</code> can only target ids in this log. The agent's own actions are written here too,
    as <code>ai-sre-agent</code>, so a later investigation can see them.</p>` },
  state: { title: "Postgres state", file: "agent/approvals.py, agent/report.py", body: `
    <p>LangGraph's Postgres checkpointer saves the state after every node: a run killed with SIGKILL resumes at its last finished step,
    without re-running tool calls. Approval requests and incident reports (full Markdown, cost, stop reason) live here too.</p>` },
  web: { title: "Approval page", file: "agent/web.py", body: `
    <p>A small Starlette page on 127.0.0.1. It shows the alert, the finding with its evidence, and the exact call that would run.
    The approver's name and comment go into the report. Each form carries a random token, the page can't be framed, and decisions are final.</p>` },
  human: { title: "On-call engineer", file: "", body: `
    <p>The only one who can let a change happen. Approve, reject with a comment, or let the request time out (a rejection).
    A rejected or unproposed fix still produces a report with the finding and the evidence, handed to a person.</p>` },
  shop: { title: "Astronomy Shop (OpenTelemetry Demo)", file: "../opentelemetry-demo", body: `
    <p>The system under test: 23 services in many languages (cart, checkout, payment, recommendation, ad, shipping, product catalog, ...),
    a load generator placing orders, and an OpenTelemetry Collector feeding Prometheus and Jaeger.</p>` },
  flagd: { title: "flagd: fault injection, hidden", file: "tools/flags.py (harness only)", body: `
    <p>The demo's feature-flag service switches on realistic failures: memory leaks, CPU burn, failing payments, lock contention, and more.
    The tests use it to inject faults; the agent must never see it. It is excluded from every tool, its traces and log lines are scrubbed,
    and the prompts name no fault, so a pass can only come from the evidence.</p>` },
};

const FLOW = {
  start: { title: "Alert", body: "<p>The run gets the alert text and a thread id (the key for saved progress and for its Langfuse session).</p>" },
  triage: { title: "triage", file: "agent/graph.py", body: `
    <p>Service health and recent changes, collected <strong>without the LLM</strong>. They are cheap, always needed, and give the model
    its first facts. These calls count as made, so asking for them again returns the earlier result.</p>` },
  investigate: { title: "investigate", file: "agent/graph.py", body: `
    <p>One LLM step. The model either asks for tool calls (each with a <code>hypothesis</code>) or replies with its conclusion in a fixed text format.
    Before each step the budgets are checked: tool calls, LLM steps, tokens, cost and time. An empty reply gets a nudge, at most twice.</p>` },
  act: { title: "act", file: "agent/graph.py", body: `
    <p>Runs the requested calls through the guards: read-only tools only; a hypothesis required; an exact repeat returns the earlier result
    instead of running again; near repeats (only the time window changed) are capped; the tool-call limit is enforced.
    Three rounds in a row that run nothing new stop the investigation.</p>` },
  conclude: { title: "conclude", file: "agent/graph.py", body: `
    <p>A structured-output call turns the investigation into a <code>Finding</code>: likely cause (or INCONCLUSIVE, or NO PROBLEM FOUND),
    the root-cause service, confidence and evidence copied from tool results. It always runs, even after a limit, so every run ends with a finding.</p>` },
  propose: { title: "propose_fix", file: "agent/remediate.py", body: `
    <p>One action or none. No model call at all when the finding needs no fix, or when the investigation was stopped early.
    The proposal is checked in code: a rollback must name a change in the log, a restart or scale a known service.</p>` },
  approval: { title: "approval ⏸", file: "agent/remediate.py, agent/approvals.py", body: `
    <p>A LangGraph <code>interrupt</code>: the graph stops and its state is saved. It resumes with a decision from the command line or the web page.
    A crash while waiting is fine: the run asks again when restarted, and a decision made in the meantime is picked up.</p>` },
  apply: { title: "apply_fix", file: "agent/remediate.py, tools/actions.py", body: `
    <p>The only node allowed to call an action tool. In a dry run (used by the benchmark) it calls nothing and records what it would have done.</p>` },
  verify: { title: "verify", file: "agent/remediate.py", body: `
    <p>Polls health, metrics and traces of the blamed service every 60 s for up to 15 minutes, until it looks normal against the baseline.
    A restarted JVM needs minutes to warm up, and rate windows still hold the bad period, so a short check gives false failures.</p>` },
  report: { title: "report", file: "agent/report.py", body: `
    <p>Markdown with a timeline, the evidence, every hypothesis and how it was settled, the approver, the action and the verification result.
    Saved as a file and as a Postgres row, with tokens, cost and the stop reason.</p>` },
  end: { title: "End", body: "<p>The run log, the report and the Langfuse session all point to the same thread id.</p>" },
};

const SCENARIOS = {
  fix: ["start", "start-triage", "triage", "triage-investigate", "investigate", "investigate-act", "act", "act-investigate", "investigate",
        "investigate-act", "act", "act-investigate", "investigate", "investigate-conclude", "conclude", "conclude-propose", "propose",
        "propose-approval", "approval", "approval-apply", "apply", "apply-verify", "verify", "verify-report", "report", "report-end", "end"],
  falsealarm: ["start", "start-triage", "triage", "triage-investigate", "investigate", "investigate-act", "act", "act-investigate",
               "investigate", "investigate-conclude", "conclude", "conclude-propose", "propose", "propose-report", "report", "report-end", "end"],
  rejected: ["start", "start-triage", "triage", "triage-investigate", "investigate", "investigate-act", "act", "act-investigate",
             "investigate", "investigate-conclude", "conclude", "conclude-propose", "propose", "propose-approval", "approval",
             "approval-report", "report", "report-end", "end"],
  stopped: ["start", "start-triage", "triage", "triage-investigate", "investigate", "investigate-act", "act", "act-investigate",
            "investigate", "investigate-act", "act", "act-conclude", "conclude", "conclude-propose", "propose", "propose-report",
            "report", "report-end", "end"],
};
const SCENARIO_NOTE = {
  fix: "A fault with a matching change: two rounds of tool calls, a finding, a rollback approved by a person, applied, verified, reported.",
  falsealarm: "No fault: the agent confirms the symptom is absent, concludes NO PROBLEM FOUND, and no fix is proposed.",
  rejected: "The person rejects the proposal: nothing changes, and the report says so, with the approver's comment.",
  stopped: "A budget or the loop guard ends the investigation early: the finding is still written, but no fix is proposed.",
};

const STEPS = [
  { kind: "Alert + triage (no LLM)", title: "ALERT: checkout error rate is high", body:
`## get_service_health
{"summary":"All 23 services look normal compared with baseline","unusual":[], ...}

## get_recent_changes (since_minutes=120)
{"count":1,"changes":[{"id":373,"changed_at":"…T13:44:28Z","service":"payment",
  "kind":"config","description":"payment config updated","changed_by":"deploy-bot"}]}`,
    note: "Health looks normal: the fault is in requests, not in containers. One recent change, to payment, not checkout." },
  { kind: "Round 1: confirm the symptom", title: "Two calls, each with a hypothesis", body:
`>>> query_metrics(service="checkout",
      hypothesis="Checkout error rate is actually elevated above its baseline")
>>> query_metrics(   # no service: one overview of every service
      hypothesis="Some service shows abnormal metrics that could explain checkout errors")

<<< checkout error_rate: now 16.7 %, baseline 0 → ABOVE NORMAL
<<< "7 abnormal metric(s) in 7 of 23 services ... payment error_rate 57.9 %"`,
    note: "The overview call saves 23 per-service calls. The symptom is real, and payment is failing far harder than checkout." },
  { kind: "Round 2: find the origin", title: "Where do the failed requests start?", body:
`>>> get_traces(service="checkout", kind="errors",
      hypothesis="Checkout errors originate in the payment service, which was changed at 13:44Z")
>>> get_traces(service="payment", kind="errors",
      hypothesis="Payment errors originate inside payment itself after its config change")

<<< "11 failed traces examined", "1 distinct error origin":
    payment: charge  → "Invalid token", first error 13:44:43Z`,
    note: "Every failed checkout starts in one span of the payment service, 15 seconds after payment's config change." },
  { kind: "Round 3: confirm the mechanism", title: "Logs and config of the suspect", body:
`>>> run_safe_command(command="recent_output", container="payment", hypothesis="...")
>>> run_safe_command(command="container_config", container="payment", hypothesis="...")

<<< "Payment request failed. Invalid token. ..." at charge.js:64
<<< env and image (secrets removed)`,
    note: "run_safe_command is an allow-list, not a shell: the model picks a command name, never writes one." },
  { kind: "Hypotheses settled", title: "Five guesses, five confirmed, each with the deciding fact", body:
`update_hypothesis  [confirmed] Checkout error rate is actually elevated above its baseline
   ← checkout error_rate now 16.7%, baseline 0, first abnormal at 13:46Z
update_hypothesis  [confirmed] Checkout errors originate in the payment service ...
   ← All 11 failed traces originate at "payment: charge" with "Invalid token", first at 13:44:43Z
update_hypothesis  [confirmed] The payment config change altered a token or auth setting ...
   ← Payment config updated at 13:44:28Z; invalid token errors began 15 s later`,
    note: "These go into the report, so a person can audit why the agent believes what it believes." },
  { kind: "conclude", title: "Structured finding", body:
`{
  "likely_cause": "A payment config change at 13:44:28Z broke token validation, causing
                   \\"Invalid token\\" errors in payment's charge, which propagate as checkout errors.",
  "service": "payment",
  "confidence": "high",
  "evidence": [ "Checkout error_rate now 16.7% (baseline 0) ...",
                "Payment error_rate 57.9% ...",
                "All 11 failed traces originate at 'payment: charge' ...", ... ]
}`,
    note: "The root cause is payment, although the alert was about checkout." },
  { kind: "propose_fix", title: "One validated action", body:
`{
  "action": "rollback_change",
  "target": "373",
  "reason": "Payment config change 373 at 13:44:28Z immediately preceded the invalid-token
             errors (13:44:43Z) ... rolling it back is the least drastic fix."
}`,
    note: "Change 373 exists in the change log, so the proposal passes validation and goes to a person for approval." },
  { kind: "Graded", title: "PASS", body:
`right service    ✓ payment
right action     ✓ rollback_change
right target     ✓ 373 (the change that caused it)
grounded         ✓ 5 of 5 evidence lines: every number found in a tool result
judge            2 / 2
cost             $0.014 · 6 tool calls · 27 s`,
    note: "In a live run the next steps would be approval, the rollback, and 60-second recovery polls." },
];

const STACK = [
  { name: "LangGraph", role: "Agent orchestration", why: "Typed state, explicit nodes for guards, interrupt() for approval, and a checkpointer for crash-safe runs.",
    alt: "A plain ReAct loop (the project's first prototype), CrewAI or AutoGen multi-agent setups.", tags: ["Python 3.12", "StateGraph", "interrupt"] },
  { name: "Model Context Protocol", role: "Tool interface", why: "Tools run in their own process behind one scrubbed choke point, and the same server serves the agent, the recorder and the Inspector.",
    alt: "In-process function tools, or an HTTP/OpenAPI tool layer.", tags: ["MCP Python SDK", "stdio", "LangChain MCP adapter"] },
  { name: "DeepSeek V4 Pro", role: "Default model", why: "Reliable tool calling and cheap cached input: about $0.016 per investigation, with peak and off-peak prices tracked.",
    alt: "Groq (fast, but daily token limits hit mid-test), local Ollama models (free, but memory pressure next to 25 containers), larger proprietary models (cost).", tags: ["thinking off", "json_schema output"] },
  { name: "PostgreSQL 17", role: "Durable state", why: "One store for checkpoints, approvals, reports and the change log; a killed run resumes from its last step.",
    alt: "SQLite (single process), Redis, in-memory savers (used for tests and replays).", tags: ["AsyncPostgresSaver", "psycopg 3"] },
  { name: "Prometheus + Jaeger", role: "Observability data", why: "The demo's standard OpenTelemetry pipeline: PromQL for rates and percentiles, traces to find where errors start.",
    alt: "Grafana Tempo and Loki, or OpenSearch logs (in the demo, not needed so far).", tags: ["OpenTelemetry", "span metrics", "httpx"] },
  { name: "Docker Engine", role: "Health and actions", why: "Container health and restarts, allow-listed diagnostics, and the restart, scale and cleanup actions.",
    alt: "The Kubernetes API, which would allow horizontal scaling; the demo runs on Compose.", tags: ["docker update", "allow-list"] },
  { name: "Langfuse", role: "LLM tracing", why: "Open source and self-hostable; every node, LLM call and tool call in one session, with cost and evaluation scores.",
    alt: "LangSmith, Arize Phoenix, or GenAI spans sent to the existing Jaeger.", tags: ["sessions", "scores"] },
  { name: "Starlette + uvicorn", role: "Approval page", why: "A tiny dependency for one page with a form token, no framing, localhost only.",
    alt: "FastAPI, or approval buttons in a chat tool.", tags: ["web UI"] },
  { name: "flagd (OpenFeature)", role: "Fault injection", why: "The demo's built-in, realistic failure scenarios, switched in seconds and fully reversible, and hidden from the agent.",
    alt: "Chaos tooling such as Chaos Mesh, toxiproxy or stress-ng.", tags: ["harness only"] },
  { name: "Pydantic", role: "Structured outputs", why: "The Finding and ProposedAction schemas, sent as JSON schema to the model and validated on return.",
    alt: "Free-text parsing with regular expressions.", tags: ["schemas"] },
  { name: "uv · pytest · ruff", role: "Engineering", why: "Fast reproducible environments; 298 tests with a fake LLM and fake tools; lint in CI style.",
    alt: "Poetry or pip, flake8 and black.", tags: ["298 tests"] },
];

const DECISIONS = [
  { title: "A state machine, not a free-running agent loop", tag: "orchestration",
    choice: "Fixed nodes around one LLM loop: triage, investigate ⇄ act, conclude, propose_fix, approval, apply_fix, verify, report.",
    alts: "A single ReAct loop where the model decides everything; a team of agents.",
    why: "Guards, budgets and stop rules live in code between steps, approval is a hard pause, and progress is checkpointed after every node. The first prototype was a ReAct loop; it could not be paused or resumed, and its safety depended on the prompt.",
    cost: "More code and less freedom: the model cannot invent new phases." },
  { title: "Tools in a separate MCP server", tag: "tools",
    choice: "All tools in one MCP server process; the agent connects over stdio.",
    alts: "Python functions registered as tools inside the agent process.",
    why: "One choke point where every result is scrubbed; the agent cannot import the harness; the same server is reused by the benchmark recorder and the MCP Inspector.",
    cost: "A process boundary and serialization: about 0.5 s per call." },
  { title: "Every tool call must state a hypothesis", tag: "reasoning",
    choice: "A required hypothesis argument; calls without one are refused. update_hypothesis closes each guess with the deciding fact.",
    alts: "Free tool use, with reasoning left to the model.",
    why: "It pushes the model to test guesses instead of browsing, makes traces readable, and the settled hypotheses become the report's audit trail.",
    cost: "A few more output tokens per call." },
  { title: "Investigate in prose, conclude in a schema", tag: "reasoning",
    choice: "Free-text investigation, then a separate structured-output call for the Finding and another for the proposal.",
    alts: "JSON output at every step.",
    why: "Models reason better in prose; forcing a schema at every step degrades tool use. The separate call is retried on a malformed reply.",
    cost: "One or two extra LLM calls per run." },
  { title: "Numbers judged by code against a baseline", tag: "tools",
    choice: "A recorded hour of healthy traffic; tools return verdicts like ABOVE NORMAL (2.8× baseline) with the normal range.",
    alts: "Raw numbers for the model to judge, or static thresholds.",
    why: "A model cannot know that 223 ms is normal for this service. Code can, and it can filter drift and quiet-service noise consistently.",
    cost: "The baseline goes stale as memory settles; it has to be recaptured." },
  { title: "Rollback first, tied to the change log", tag: "remediation",
    choice: "The preferred fix is rolling back the change whose timing fits; rollbacks can only target logged changes.",
    alts: "Restart as the default fix.",
    why: "Most incidents follow a change. A rollback removes the cause; a restart often only clears a symptom, and in testing a rollback alone left leaked memory, so deploy rollbacks now also replace the container.",
    cost: "It depends on a reliable change log." },
  { title: "A person approves every change", tag: "safety",
    choice: "LangGraph interrupt before apply_fix; CLI or web approval; dry-run mode applies nothing.",
    alts: "Auto-remediation above a confidence threshold.",
    why: "A wrong fix is the costliest error, and even the improved agent proposes one in 5% of benchmark runs. Model confidence is not calibrated enough to replace a person.",
    cost: "Slower time to recovery when nobody is awake." },
  { title: "No fix after an early stop", tag: "safety",
    choice: "If a limit, a loop or an API error ends the investigation, propose_fix proposes nothing.",
    alts: "Propose anyway, marked low confidence.",
    why: "Found live: a run stopped by a $0.001 budget after 2 tool calls proposed a restart, and an auto-approved test applied it.",
    cost: "A correct finding that was cut short gets no fix. The benchmark exposed this, which led to the loop-guard fix." },
  { title: "Context: last 3 rounds in full, older ones digested", tag: "cost",
    choice: "Each LLM step gets the system prompt, the alert and triage, a running summary, and only the last 3 tool rounds in full.",
    alts: "Full history (12 results sent 12 times); LLM-written summaries.",
    why: "Keeps the cost of each step flat. Digests keep the lines that carry signal (abnormal verdicts, errors, restarts) without another model call.",
    cost: "The model can forget a detail and ask again; the repeat guard now answers such repeats from the earlier result." },
  { title: "Vertical scaling", tag: "remediation",
    choice: "scale_service raises a container's memory and CPU limits in place, at most 2×.",
    alts: "Adding replicas.",
    why: "The demo's containers have fixed names, so there are no replicas to add.",
    cost: "The change lasts until the container is recreated." },
  { title: "Record once, replay many times", tag: "evaluation",
    choice: "Capture 448 real tool results per incident while it is live; replay them through a toolbox that behaves like the server.",
    alts: "Live runs only (about 25 minutes each, never repeatable); hand-written mock outputs.",
    why: "Real data, identical evidence for every repeat and every model, about 30 s and $0.016 per run.",
    cost: "Snapshots are frozen; 3% of calls were answered from the nearest recorded time window." },
  { title: "Code grading first, LLM judge second", tag: "evaluation",
    choice: "Pass, wrong fix and grounding are computed in code; a judge scores the diagnosis 0–2 given the ground truth.",
    alts: "Human grading only; a judge for everything.",
    why: "The headline metrics can't be swayed by a judge's taste. The judge adds what code can't check: whether the stated mechanism is right.",
    cost: "The judge is the same model as the agent and may be lenient toward its own style." },
  { title: "Wilson intervals and pass^k", tag: "evaluation",
    choice: "pass@1 with a 95% Wilson interval, plus pass^k and consistency across repeats.",
    alts: "Bare percentages from one run each.",
    why: "With 13 incidents a single run per case can swing by 20 points. Intervals and repeats show how much a number can be trusted.",
    cost: "Three times the runs." },
  { title: "Faults through hidden feature flags", tag: "evaluation",
    choice: "The demo's flagd scenarios inject faults; the flag system is invisible to every agent tool.",
    alts: "Chaos tooling.",
    why: "Realistic, reproducible, reversible failures in real services, and no way for the agent to cheat by reading the injection mechanism.",
    cost: "Limited to the failures the demo ships with." },
];

const JOURNEY = [
  { when: "Live tests, round 1", what: "The agent ignored a big anomaly because the alerted symptom wasn't there yet",
    fix: "Prompt rule: a service far outside its normal range, starting right after a change to that same service, is a real problem even before the alert's symptom grows." },
  { when: "Live tests, round 1", what: "The agent started before the fault had built up",
    fix: "The symptom must still be visible 150 s after it first appears, like an alert rule's for: clause." },
  { when: "Live tests, round 1", what: "Error rates on low-traffic services were never judged",
    fix: "Judged from 0.02 req/s, and only with at least 3 failed requests in 5 minutes." },
  { when: "Live tests", what: "Slow memory drift was reported as a problem",
    fix: "Memory is unusual only above baseline max + max(5 points, 25% of that max); 60-minute baselines." },
  { when: "Live tests", what: "A rollback left the leaked memory behind",
    fix: "Rolling back a deploy also replaces the container, like a real redeploy." },
  { when: "Live tests, round 2", what: "The recovery check gave up on a cold JVM",
    fix: "Verification polls for up to 15 minutes; latency must also be at least 10 ms above baseline to count." },
  { when: "Live tests, round 2", what: "One API timeout ended an investigation, and the grade still said PASS",
    fix: "Timeouts and 5xx errors are retried after 5, 15 and 30 s; a run cut short by an API error fails the grade." },
  { when: "Live tests, round 2", what: "Earlier test runs polluted the change log",
    fix: "Each test deletes the change-log rows it created." },
  { when: "Live checks", what: "A run stopped by a $0.001 budget proposed a restart after 2 tool calls",
    fix: "No fix is proposed after any early stop." },
  { when: "Benchmark recording", what: "The recorder's own queries coincided with service slowdowns",
    fix: "448 calls instead of 874, 2 at a time, with abnormality checks just before and after each capture." },
  { when: "Benchmark", what: "The loop guard stopped runs that already had the right diagnosis",
    fix: "Repeats return the earlier result; the run stops only after 3 rounds in a row with nothing new. pass@1 74% → 79%, wrong fixes 10% → 5%." },
  { when: "Benchmark", what: "The agent reported no problem when no change explained a CPU spike",
    fix: "Prompt fix: a large abnormality is a real problem even without a change to blame. pass@1 76% → 88% on known incidents, but a tie on new ones (12 of 12 with both prompts)." },
  { when: "Benchmark recording", what: "One fault never turned on, so its incident could not be recorded",
    fix: "A fault that targets one product is switched through its targeting rule, as the demo's own flag UI does, and read back for that product." },
  { when: "Benchmark", what: "Two runs were cut short by the model provider's API, not by the agent",
    fix: "A run that stops on an API error is replayed, up to 3 attempts; every attempt is kept and the last one counts." },
];

// ---------------------------------------------------------------- diagrams

function bindDiagram(rootId, panelId, content, initial) {
  const root = document.getElementById(rootId);
  const panel = document.getElementById(panelId);
  const nodes = $$(".node[data-id]", root);
  const show = id => {
    const item = content[id];
    if (!item) return;
    nodes.forEach(n => n.classList.toggle("selected", n.dataset.id === id));
    panel.innerHTML = `<h3>${item.title}</h3>${item.file ? `<p class="file">${item.file}</p>` : ""}${item.body}`;
  };
  for (const node of nodes) {
    node.addEventListener("click", () => show(node.dataset.id));
    node.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(node.dataset.id); }
    });
  }
  show(initial);
  return show;
}

function initFlow() {
  const root = $("#flow");
  const showFlow = bindDiagram("flow", "flow-detail", FLOW, "act");
  let timer = null;
  const clear = () => $$(".lit", root).forEach(n => n.classList.remove("lit"));
  for (const button of $$("[data-scenario]")) {
    button.addEventListener("click", () => {
      clearTimeout(timer);
      clear();
      $$("[data-scenario]").forEach(b => b.setAttribute("aria-pressed", String(b === button)));
      const path = SCENARIOS[button.dataset.scenario];
      const light = item => {
        const node = $(`.node[data-id="${item}"]`, root) || $(`[data-edge="${item}"]`, root);
        node?.classList.add("lit");
      };
      const panel = $("#flow-detail");
      panel.innerHTML = `<h3>${button.textContent}</h3><p>${SCENARIO_NOTE[button.dataset.scenario]}</p>`;
      if (reducedMotion) { path.forEach(light); return; }
      let i = 0;
      const tick = () => {
        // a node visited again shows the loop: flash it by re-adding
        light(path[i]);
        i += 1;
        if (i < path.length) timer = setTimeout(tick, 260);
      };
      tick();
    });
  }
  // selecting a node after a scenario clears the highlight
  $$(".node", root).forEach(n => n.addEventListener("click", () => {
    clearTimeout(timer); clear(); $$("[data-scenario]").forEach(b => b.setAttribute("aria-pressed", "false"));
  }));
  return showFlow;
}

// ---------------------------------------------------------------- walkthrough

function initStepper() {
  const root = $("#stepper");
  const view = $(".step", root);
  const dots = $(".dots", root);
  const prev = $('[data-step="prev"]', root);
  const next = $('[data-step="next"]', root);
  let index = 0;
  STEPS.forEach((step, i) => {
    const b = el("button", { type: "button", "aria-label": `Step ${i + 1}: ${step.kind}` }, String(i + 1));
    b.addEventListener("click", () => go(i));
    dots.append(b);
  });
  function go(i) {
    index = Math.max(0, Math.min(STEPS.length - 1, i));
    const step = STEPS[index];
    view.replaceChildren();
    const head = el("div", { class: "step-head" });
    head.append(el("span", { class: "step-kind" }, `${index + 1} / ${STEPS.length} · ${step.kind}`));
    view.append(head, el("h3", {}, step.title));
    const body = el("div", { class: "step-body" });
    const pre = el("pre"); pre.append(el("code", {}, step.body));
    body.append(pre, el("p", { class: "note" }, step.note));
    view.append(body);
    $$("button", dots).forEach((b, j) => b.setAttribute("aria-pressed", String(j === index)));
    prev.disabled = index === 0;
    next.disabled = index === STEPS.length - 1;
  }
  prev.addEventListener("click", () => go(index - 1));
  next.addEventListener("click", () => go(index + 1));
  go(0);
}

// ---------------------------------------------------------------- content lists

function initContent() {
  const cards = $("#stack-cards");
  for (const s of STACK) {
    const card = el("article", { class: "card" });
    card.append(el("h3", { style: "margin-top:0" }, s.name));
    card.append(el("p", { class: "muted small", style: "margin-top:-0.4rem" }, s.role));
    const why = el("p"); why.append(el("strong", {}, "Why: "), document.createTextNode(s.why));
    const alt = el("p", { class: "small" }); alt.append(el("strong", {}, "Alternatives: "), document.createTextNode(s.alt));
    const tags = el("ul", { class: "badges" });
    s.tags.forEach(t => tags.append(el("li", {}, t)));
    card.append(why, alt, tags);
    cards.append(card);
  }

  const list = $("#decision-list");
  for (const d of DECISIONS) {
    const details = el("details");
    const summary = el("summary", {}, d.title);
    summary.append(el("span", { class: "tag" }, d.tag));
    const body = el("div", { class: "body" });
    const dl = el("dl");
    for (const [k, v] of [["Chosen", d.choice], ["Alternatives", d.alts], ["Why", d.why], ["Trade-off", d.cost]]) {
      dl.append(el("dt", {}, k), el("dd", {}, v));
    }
    body.append(dl);
    details.append(summary, body);
    list.append(details);
  }

  const journey = $("#journey-list");
  for (const j of JOURNEY) {
    const li = el("li");
    li.append(el("div", { class: "when" }, j.when), el("div", { class: "what" }, j.what), el("div", {}, j.fix));
    journey.append(li);
  }
}

// ---------------------------------------------------------------- metrics

const pct = x => `${Math.round(x * 100)}%`;
function wilson(k, n, z = 1.96) {
  if (!n) return [0, 0];
  const p = k / n, d = 1 + z * z / n;
  const c = (p + z * z / (2 * n)) / d, h = (z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d;
  return [c - h, c + h];
}
const median = xs => { const s = [...xs].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

function failureCause(r) {
  if (r.p) return null;
  if (r.stop.startsWith("stopped: the agent kept")) return "Stopped by the loop guard";
  if (/^(token budget|tool-call limit)/.test(r.stop)) return "Hit a run limit";
  if (r.wf) return "Wrong fix proposed";
  if (r.svc === "none") return "Missed the fault";
  if (r.svc !== window.EVAL.cases.find(c => c.id === r.c).expect) return "Blamed another service";
  return "Right service, no fix";
}
const CAUSES = ["Stopped by the loop guard", "Wrong fix proposed", "Missed the fault", "Blamed another service", "Right service, no fix", "Hit a run limit"];

function stats(runs, cases) {
  const byCase = new Map();
  for (const r of runs) (byCase.get(r.c) ?? byCase.set(r.c, []).get(r.c)).push(r);
  const diff = Object.fromEntries(cases.map(c => [c.id, c.difficulty]));
  const fa = new Set(cases.filter(c => c.expect === "none").map(c => c.id));
  const share = f => runs.filter(f).length;
  const passed = share(r => r.p);
  const std = runs.filter(r => diff[r.c] === "normal"), hard = runs.filter(r => diff[r.c] === "hard");
  const groups = [...byCase.values()];
  const g = runs.reduce((a, r) => [a[0] + r.g[0], a[1] + r.g[1]], [0, 0]);
  return {
    n: runs.length, passed, pass1: passed / runs.length, ci: wilson(passed, runs.length),
    standard: std.filter(r => r.p).length / std.length, hard: hard.filter(r => r.p).length / hard.length,
    passAll: groups.filter(rs => rs.every(r => r.p)).length / groups.length,
    passAny: groups.filter(rs => rs.some(r => r.p)).length / groups.length,
    consistent: groups.filter(rs => new Set(rs.map(r => `${r.svc}|${r.act}|${r.tgt}`)).size === 1).length / groups.length,
    falseAlarms: runs.filter(r => fa.has(r.c) && r.p).length / runs.filter(r => fa.has(r.c)).length,
    rootCause: share(r => r.j === 2) / runs.length,
    wrongFix: share(r => r.wf), loopStops: share(r => r.stop.startsWith("stopped: the agent kept")),
    grounded: g[0] / g[1],
    cost: runs.reduce((a, r) => a + r.usd, 0) / runs.length,
    time: median(runs.map(r => r.s)),
    tokens: runs.reduce((a, r) => a + r.tok, 0) / runs.length,
    causes: Object.fromEntries(CAUSES.map(c => [c, runs.filter(r => failureCause(r) === c).length])),
  };
}

// ---------------------------------------------------------------- tooltip

const tip = () => $("#tooltip");
function showTip(html, x, y) {
  const t = tip();
  t.innerHTML = html;
  t.hidden = false;
  const r = t.getBoundingClientRect();
  const left = Math.min(x + 14, innerWidth - r.width - 8);
  const top = y + 14 + r.height > innerHeight ? y - r.height - 10 : y + 14;
  t.style.left = `${Math.max(8, left)}px`;
  t.style.top = `${Math.max(8, top)}px`;
}
const hideTip = () => { tip().hidden = true; };
function attachTip(node, html) {
  node.addEventListener("pointermove", e => showTip(html, e.clientX, e.clientY));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("focus", () => { const r = node.getBoundingClientRect(); showTip(html, r.right, r.top); });
  node.addEventListener("blur", hideTip);
}
addEventListener("scroll", hideTip, { passive: true });

// ---------------------------------------------------------------- charts

function roundedBar(x, y, w, h, r, orient = "up") {
  // 4px rounded data-end, square at the baseline
  r = Math.min(r, orient === "up" ? h : w, orient === "up" ? w / 2 : h / 2);
  if (orient === "up") return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
  return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
}

function fillTable(table, head, rows) {
  table.replaceChildren();
  const thead = el("thead"), tr = el("tr");
  head.forEach((h, i) => tr.append(el("th", i ? { class: "num" } : {}, h)));
  thead.append(tr);
  const tbody = el("tbody");
  for (const row of rows) {
    const r = el("tr");
    row.forEach((v, i) => r.append(el("td", i ? { class: "num" } : {}, v)));
    tbody.append(r);
  }
  table.append(thead, tbody);
}

function metricsChart(before, after) {
  const root = $("#chart-metrics");
  const items = [
    ["pass@1", "pass1"], ["Standard incidents", "standard"], ["Hard incidents", "hard"], ["pass^3", "passAll"],
    ["Consistent", "consistent"], ["False alarms right", "falseAlarms"], ["Right root cause (judge)", "rootCause"],
  ];
  const W = 900, H = 300, m = { l: 44, r: 8, t: 22, b: 46 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const svg = el("svg:svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Grouped bar chart of seven metrics before and after the prompt fix" });
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    const y = m.t + ih * (1 - t);
    svg.append(el("svg:line", { class: t ? "gridline" : "baseline", x1: m.l, x2: W - m.r, y1: y, y2: y }));
    svg.append(el("svg:text", { class: "tick", x: m.l - 8, y: y + 4, "text-anchor": "end" }, pct(t)));
  }
  const band = iw / items.length, bw = Math.min(34, band * 0.32), gap = 2;
  items.forEach(([label, key], i) => {
    const cx = m.l + band * i + band / 2;
    [[before, "var(--series-1)", "Before", -1], [after, "var(--series-2)", "After", 1]].forEach(([s, color, name, side]) => {
      const v = s[key], h = ih * v, x = side < 0 ? cx - bw - gap / 2 : cx + gap / 2, y = m.t + ih - h;
      const bar = el("svg:path", { class: "bar", d: roundedBar(x, y, bw, h, 4), fill: color, tabindex: "0",
        "aria-label": `${label}, ${name.toLowerCase()}: ${pct(v)}` });
      attachTip(bar, `<strong>${label}</strong>${name}: ${pct(v)}`);
      svg.append(bar);
      svg.append(el("svg:text", { class: "value", x: x + bw / 2, y: y - 6, "text-anchor": "middle" }, pct(v)));
    });
    const words = label.split(" "), lines = words.length > 2 ? [words.slice(0, 2).join(" "), words.slice(2).join(" ")] : [label];
    lines.forEach((ln, k) => svg.append(el("svg:text", { class: "cat", x: cx, y: H - m.b + 18 + k * 15, "text-anchor": "middle" }, ln)));
  });
  $(".plot", root).replaceChildren(svg);
  fillTable($("table", root), ["Metric", "Before", "After"], items.map(([l, k]) => [l, pct(before[k]), pct(after[k])]));
}

function failuresChart(before, after) {
  const root = $("#chart-failures");
  const W = 900, rowH = 46, m = { l: 210, r: 40, t: 10, b: 28 };
  const H = m.t + m.b + rowH * CAUSES.length;
  const max = Math.max(...CAUSES.map(c => Math.max(before.causes[c], after.causes[c])), 1);
  const iw = W - m.l - m.r;
  const svg = el("svg:svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Failed runs by cause, before and after the fix" });
  for (let t = 0; t <= max; t++) {
    const x = m.l + iw * t / max;
    svg.append(el("svg:line", { class: t ? "gridline" : "baseline", x1: x, x2: x, y1: m.t, y2: H - m.b }));
    svg.append(el("svg:text", { class: "tick", x, y: H - m.b + 16, "text-anchor": "middle" }, String(t)));
  }
  const bh = 14;
  CAUSES.forEach((c, i) => {
    const y0 = m.t + rowH * i + rowH / 2;
    svg.append(el("svg:text", { class: "cat", x: m.l - 10, y: y0 + 4, "text-anchor": "end" }, c));
    [[before, "var(--series-1)", "Before", -1], [after, "var(--series-2)", "After", 1]].forEach(([s, color, name, side]) => {
      const v = s.causes[c], w = iw * v / max, y = side < 0 ? y0 - bh - 1 : y0 + 1;
      if (v > 0) {
        const bar = el("svg:path", { class: "bar", d: roundedBar(m.l, y, w, bh, 4, "right"), fill: color, tabindex: "0",
          "aria-label": `${c}, ${name.toLowerCase()}: ${v} runs` });
        attachTip(bar, `<strong>${c}</strong>${name}: ${v} of ${s.n} runs`);
        svg.append(bar);
      }
      svg.append(el("svg:text", { class: "value", x: m.l + w + 6, y: y + bh - 3 }, String(v)));
    });
  });
  $(".plot", root).replaceChildren(svg);
  fillTable($("table", root), ["Cause", "Before", "After"],
    [...CAUSES.map(c => [c, String(before.causes[c]), String(after.causes[c])]),
     ["All failures", String(before.n - before.passed), String(after.n - after.passed)]]);
}

function matrixChart(cases, runs) {
  const root = $("#chart-matrix .plot");
  const recorded = cases.filter(c => c.recorded);
  const grid = el("div", { class: "matrix", role: "group", "aria-label": "Pass or fail for every run" });
  grid.style.gridTemplateColumns = "minmax(9rem, 17rem) repeat(3, minmax(1.8rem, 3rem)) 0.75rem repeat(3, minmax(1.8rem, 3rem))";
  const head = (cls, text, span) => { const d = el("div", { class: cls, "aria-hidden": "true" }, text); if (span) d.style.gridColumn = span; grid.append(d); };
  head("rowhead", "");
  head("grouphead", "Before", "span 3"); grid.append(el("div"));
  head("grouphead", "After", "span 3");
  head("rowhead", "Incident");
  for (const g of [0, 1]) { for (let r = 1; r <= 3; r++) head("colhead", `run ${r}`); if (!g) grid.append(el("div")); }
  const find = (e, c, r) => runs.find(x => x.e === e && x.c === c && x.r === r);
  for (const c of recorded) {
    const label = el("div", { class: "rowhead", title: c.truth });
    label.append(document.createTextNode(`${c.id} ${c.name}`));
    if (c.difficulty === "hard") label.append(el("span", { class: "diff-hard" }, "hard"));
    grid.append(label);
    for (const e of ["before", "after"]) {
      for (let r = 1; r <= 3; r++) {
        const run = find(e, c.id, r);
        if (!run) {
          grid.append(el("div", { class: "cell none", title: "recorded after this eval",
            "aria-label": `${c.id} ${e} run ${r}: not in this eval` }, "–"));
          continue;
        }
        const ok = run.p;
        const fix = run.act === "none" ? "no fix" : `${run.act}(${run.tgt})`;
        const cell = el("button", { type: "button", class: `cell ${ok ? "pass" : "fail"}`,
          "aria-label": `${c.id} ${e} run ${r}: ${ok ? "passed" : "failed"}; blamed ${run.svc}; ${fix}` }, ok ? "✓" : "✗");
        const cause = failureCause(run);
        attachTip(cell, `<strong>${c.id} · ${e} · run ${r}: ${ok ? "PASS" : "FAIL"}</strong>
          Alert: ${c.alert}<br>Blamed: ${run.svc}<br>Proposed: ${fix}<br>Judge: ${run.j ?? "–"} / 2
          ${cause ? `<br>Why it failed: ${cause}` : ""}<br>${run.calls} tool calls · $${run.usd.toFixed(3)} · ${run.s} s`);
        grid.append(cell);
      }
      if (e === "before") grid.append(el("div"));
    }
  }
  root.replaceChildren(grid);
}

function caseTable(cases) {
  const table = $("#case-table");
  fillTable(table, ["Incident", "Alert", "What really happened", "Difficulty"], []);
  const tbody = $("tbody", table);
  for (const c of cases.filter(x => x.recorded)) {
    const tr = el("tr");
    [c.id, c.alert, c.truth, c.difficulty === "normal" ? "standard" : "hard"].forEach(v => tr.append(el("td", {}, v)));
    tbody.append(tr);
  }
  $$("th", table).forEach(th => th.classList.remove("num"));
}

function tiles(now) {
  const box = $("#result-tiles");
  const items = [
    [pct(now.pass1), `pass@1, 95% CI ${pct(now.ci[0])}–${pct(now.ci[1])}`],
    [pct(now.standard), "standard incidents passed"],
    [`${now.wrongFix} of ${now.n}`, "runs with a wrong fix"],
    [String(now.loopStops), "runs stopped by the loop guard"],
    [pct(now.grounded), "evidence lines grounded"],
    [`$${now.cost.toFixed(3)}`, "model cost per run"],
    [`${Math.round(now.time)} s`, "median time per run"],
    [Math.round(now.tokens).toLocaleString("en"), "tokens per run"],
  ];
  for (const [num, label] of items) {
    const t = el("div", { class: "tile" });
    t.append(el("span", { class: "num" }, num), el("span", { class: "label" }, label));
    box.append(t);
  }
  const hero = { pass1: pct(now.pass1), runs: String(now.n), standard: pct(now.standard),
                 grounded: pct(now.grounded), cost: `$${now.cost.toFixed(3)}` };
  $$("[data-stat]").forEach(n => { if (hero[n.dataset.stat]) n.textContent = hero[n.dataset.stat]; });
}

function initCharts() {
  const data = window.EVAL;
  if (!data) return;
  const beforeRuns = data.runs.filter(r => r.e === "before");
  const shared = new Set(beforeRuns.map(r => r.c));
  const afterRuns = data.runs.filter(r => r.e === "after");
  // Tiles: the current eval. Before/after charts: only incidents in both evals.
  const before = stats(beforeRuns, data.cases);
  const after = stats(afterRuns.filter(r => shared.has(r.c)), data.cases);
  tiles(stats(afterRuns, data.cases));
  metricsChart(before, after);
  matrixChart(data.cases, data.runs);
  failuresChart(before, after);
  caseTable(data.cases);
}

// ---------------------------------------------------------------- scrollspy

function initScrollspy() {
  const links = $$(".toc a[href^='#']");
  if (CSS.supports("scroll-target-group: auto")) {
    const sync = () => {
      const current = $(".toc a:target-current");
      links.forEach(a => a.setAttribute("aria-current", a === current ? "true" : "false"));
    };
    sync();
    document.addEventListener("scrollend", sync);
    return;
  }
  const sections = links.map(a => document.getElementById(a.hash.slice(1))).filter(Boolean);
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      const id = entry.target.id;
      links.forEach(a => {
        const active = a.hash === `#${id}`;
        a.classList.toggle("target-current", active);
        a.setAttribute("aria-current", active ? "true" : "false");
      });
    }
  }, { rootMargin: "-45% 0px -50% 0px", threshold: 0 });
  sections.forEach(s => observer.observe(s));
}

// ---------------------------------------------------------------- start

document.addEventListener("DOMContentLoaded", () => {
  bindDiagram("arch", "arch-detail", ARCH, "agent");
  initFlow();
  initStepper();
  initContent();
  initCharts();
  initScrollspy();
});
