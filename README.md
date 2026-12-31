# AI SRE Agent

An LLM-powered on-call engineer for microservices. It takes an alert, investigates it with read-only observability tools, finds the root cause, and proposes a fix. A person approves the fix before anything changes. The agent then applies it, checks that the service recovered, and writes an incident report.

**[Interactive project overview →](https://rishabhh3.github.io/ai-sre-agent/)**: the architecture, design decisions and alternatives, a step-by-step investigation, and the benchmark results with charts (source in [`doc/`](doc/)).

It is built on [LangGraph](https://langchain-ai.github.io/langgraph/) and talks to its tools over the [Model Context Protocol](https://modelcontextprotocol.io). It is developed and evaluated against the [OpenTelemetry Demo](https://github.com/open-telemetry/opentelemetry-demo) (the "Astronomy Shop", about 25 services), using Prometheus metrics, Jaeger traces and Docker.

```
$ uv run python -m agent.run "ALERT: checkout error rate is high"      # output condensed

LIKELY CAUSE  A payment config change at 03:29:34Z broke token validation: every failed
              checkout starts in "payment: charge" ("Invalid token"), first error 47 s later
SERVICE       payment                  CONFIDENCE  high
PROPOSED FIX  rollback_change(299)     approve? [y/N] y
VERIFY        RECOVERED: payment looks normal again after 300 s
REPORT        reports/<time>-<run>.md (also in Postgres)          cost $0.03
```

## Highlights

- **Hypothesis-driven investigation.** Every tool call must state the hypothesis it tests. Each hypothesis is closed as confirmed or rejected, with the fact that decided it.
- **Root cause, not symptoms.** The agent follows errors to the service where they *start*, and checks the timing against recent deploys and config changes.
- **A person approves every change.** Approval can come from the command line or a small web page. Fixes are limited to four guarded actions: rollback, restart, vertical scale and temp-file cleanup.
- **Crash-safe.** State is checkpointed to Postgres after every step, so a killed run resumes exactly where it stopped.
- **Bounded.** Each run has budgets for steps, tokens, cost (USD) and time, plus loop detection. A run stopped early never proposes a fix.
- **Observable.** Langfuse traces every graph node, LLM call and tool call, with the run's cost attached.
- **Auditable.** Incident reports are stored in Postgres and as Markdown, each with a timeline, the evidence, the hypotheses, the approver and the verification result.
- **Evaluated end to end.** Real faults are injected into the live system and graded automatically ([results](docs/results/evaluation.md)).
- **Benchmarked by record and replay.** Incidents are recorded once from the live system (448 tool results each) and replayed to the model as often as needed: 88% pass@1 (95% CI 75–95%), 2% wrong fixes and 99% grounded evidence over 42 runs on 14 known incidents. On 4 new incidents, 12 of 12 runs passed, but so did the previous prompt ([details](#llm-evaluation-record-and-replay)).

## How it works

```mermaid
graph TD;
	start([alert]) --> triage;
	triage --> investigate;
	investigate -.-> act;
	act -.-> investigate;
	investigate -.-> conclude;
	act -.-> conclude;
	conclude --> propose_fix;
	propose_fix -.-> approval;
	propose_fix -.-> report;
	approval -.-> apply_fix;
	approval -.-> report;
	apply_fix -.-> verify;
	apply_fix -.-> report;
	verify --> report;
	report --> done([end]);
```

| Node | What it does |
|---|---|
| `triage` | Collects service health and recent changes, without calling the LLM |
| `investigate` ⇄ `act` | The LLM picks read-only tools, each tied to a hypothesis. Exact repeats are refused, and near repeats are limited. |
| `conclude` | Produces a structured finding: cause, service, confidence and evidence |
| `propose_fix` | Picks one action or none. It is checked against the known services and the change log. |
| `approval` | Pauses the graph (LangGraph `interrupt`) until a person approves or rejects |
| `apply_fix` | The only node allowed to call an action tool. In a dry run it calls nothing. |
| `verify` | Polls health, metrics and traces of the blamed service until it is normal, for up to 15 minutes |
| `report` | Writes Markdown plus a Postgres row |

Metrics are judged against a **baseline**: a recording of the system's normal ranges (`tools/baseline.py`). Then "latency 223 ms" becomes "normal (168–238 ms)" or "ABOVE NORMAL (2.8× baseline)". Small, harmless deviations are filtered out: a few milliseconds of latency, slow memory drift, or one failed request on a quiet service.

### Tools (MCP server: `tools/server.py`)

| Read-only (investigation) | Purpose |
|---|---|
| `get_service_health` | CPU, memory, restarts and crash messages per container, compared with the baseline |
| `query_metrics` | Latency p95, error rate, request rate, CPU and memory. With no service, it gives an overview of every service. |
| `get_traces` | Error and slow traces, with the service where errors start and where time is spent |
| `get_recent_changes` | Deploys, config changes and earlier remediation actions |
| `run_safe_command` | A fixed allow-list: container list, disk usage, config (secrets removed), network and recent logs |

| Action (approval required) | Guard rails |
|---|---|
| `rollback_change(change_id)` | Only changes in the change log. Rolling back a deploy also replaces the containers. |
| `restart_service(service)` | Only containers of the demo's Compose project (`OTEL_DEMO_PROJECT`), even after approval, with a 30-minute cooldown per service |
| `scale_service(service, factor)` | Vertical (memory and CPU limits), factor at most 2×, with hard caps and the cooldown |
| `clear_disk(service)` | Only files older than 10 minutes, and only in `/tmp` and `/var/tmp` |

Every action is recorded in the change log as `ai-sre-agent`, so later investigations can see it.

## Results

Four end-to-end scenarios on the live demo, with `deepseek-v4-pro`. Each test injects a fault, records a matching deploy or config change, waits until the fault has lasted 150 s, runs the agent, and grades the run.

| Alert | Injected fault | Agent's finding | Fix | Recovered | Cost |
|---|---|---|---|---|---|
| checkout latency is high | none (false alarm) | NO PROBLEM FOUND | none | n/a | < $0.01 |
| frontend error rate is rising | memory leak after a deploy | recommendation: OOM crashes right after the deploy | rollback | ✅ 30 s | $0.02 |
| frontend latency is rising | CPU burn after a deploy | ad: CPU 767× baseline right after the deploy | rollback | ✅ 5 min | $0.03 |
| checkout error rate is high | payment failures after a config change | payment: every failed checkout starts in `payment: charge` | rollback | ✅ 5 min | $0.03 |

The full write-up is in [docs/results/evaluation.md](docs/results/evaluation.md): per-test tool calls, tokens, durations, failure counters, and every failure found along the way with its general fix. The approval, resume, limits, dry-run and tracing checks are in [docs/architecture.md](docs/architecture.md#live-checks-16-dec-2026-deepseek-v4-pro).

### LLM evaluation (record and replay)

Each incident is recorded once from the live demo: the fault is injected, and once the symptom has lasted 150 s, 448 read-only tool results are saved. The agent is then replayed against the snapshot, with its real graph, prompts and limits, as often as needed: about 30 s and $0.016 per run, instead of about 25 minutes for a live test. Every repeat sees the same evidence. 14 incidents × 3 repeats with `deepseek-v4-pro`:

| Agent | pass@1 (95% CI) | standard / hard incidents | correct root cause (judge) | wrong fix | grounded evidence | cost / run |
|---|---|---|---|---|---|---|
| Previous prompt | 76%, 32/42 (61–87%) | 92% / 56% | 76% | 5% (2/42) | 99% | $0.016 |
| **Current prompt** | **88%, 37/42** (75–95%) | 92% / 83% | 81% | 2% (1/42) | 99% | $0.016 |

The incidents include 3 false alarms, a decoy deploy, a misrouted dependency, lock contention and a fault with no change to blame.

**What changed.** The old prompt allowed NO PROBLEM FOUND when no large abnormality had started after a recent change, which probably led the agent to dismiss a CPU spike that no change explained. The current prompt says that a large abnormality without a change is still a problem, and that trouble in the monitoring stack is not the root cause unless it affects users. That CPU incident went from 0/3 to 2/3.

**Is it really better? Not proven.** The two intervals overlap, and the prompt was written after studying failures on these same incidents. So 4 new, hard incidents were recorded (three faults with no change to blame, and a false alarm with two unrelated changes) and replayed 3 times with each prompt. Both prompts passed 12 of 12, so the gain did not show up there. These incidents were too easy to separate the two prompts.

**What did not help, or is not measured:**
- A rule to blame a recent change when errors name a dependency: 33/42 against 32/42, with 4 wrong fixes against 2. It was removed.
- Telling the agent when a step is its last, so it can answer before a limit cuts it off. A version that also withholds the tools fixed the cut-off in a small test, but one run then proposed a rollback with high confidence although its own evidence contradicted it. It was not merged.
- Later changes to the metrics tool (when the current problem began) and the log tool are in the code but not in these scores: replays return the tool results as they were recorded.

**What still fails (5 of 42 runs).** Twice the agent blamed the database named in an error, not the service whose deploy started the errors (once it still proposed the right rollback). Once it restarted a service instead of rolling back its deploy (lock contention), which is the one wrong fix. Twice it named the right service but reached a limit before it could propose a fix.

The method is in [docs/llm-evaluation.md](docs/llm-evaluation.md). Per-incident results, failure analysis and caveats are in [docs/results/llm-evaluation.md](docs/results/llm-evaluation.md), and the raw runs and transcripts are in `results/llm-eval/`.

**Fair evaluation:**
- The faults use the demo's built-in failure scenarios. The agent has no way to see the mechanism behind them: the control services are hidden from every tool, and a final filter (`tools/scrub.py`) removes any trace of it from tool output.
- The prompts describe method only. They name no service and no fault.
- One limit remains: the demo is public, and the model sometimes recognises it from its training data. In 2 replays of a new incident it guessed that a feature flag was involved, although no tool result mentions one.

## Getting started

### Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- Docker
- The [OpenTelemetry Demo](https://github.com/open-telemetry/opentelemetry-demo) running locally (Docker Compose), with Prometheus on `:9090` and Jaeger behind the frontend proxy on `:8080`
- An API key for one LLM provider (DeepSeek or Groq), or a local model through Ollama

### Setup

```bash
git clone https://github.com/Rishabhh3/ai-sre-agent.git
cd ai-sre-agent
uv sync

cp .env.example .env               # add your LLM key; Langfuse keys are optional
docker compose up -d               # Postgres for change log, checkpoints, approvals, reports

# with the demo running and healthy, record what "normal" looks like
uv run python -m tools.baseline --minutes 60
```

### Investigate an alert

```bash
uv run python -m agent.run "ALERT: checkout latency is high"     # approve at the prompt (y/N)
```

Approve on the web page instead:

```bash
uv run python -m agent.web                                         # http://127.0.0.1:8765
uv run python -m agent.run "ALERT: ..." --approval web
```

Resume a run that crashed, was killed, or is waiting for approval:

```bash
uv run python -m agent.run --thread-id <id>
```

Read incident reports:

```bash
uv run python -m agent.reports                  # latest reports, one line each
uv run python -m agent.reports show latest      # full Markdown
```

### Run the evaluation

```bash
uv run python -m scenarios.evaluate 1     # 1-4; injects the fault, runs the agent, grades, cleans up
```

Before each test, preflight checks the following:
- orders are flowing;
- no fault is active;
- every shop service is within its baseline;
- no service has had an abnormal error rate in the last 20 minutes.

Each test then removes the change-log rows it created, so the tests stay independent.

The replay benchmark needs only an API key; the snapshots are in `datasets/incidents/`, and the new incidents in `datasets/unseen/` (add `--dataset datasets/unseen`):

```bash
uv run python -m llm_eval.run --model deepseek:deepseek-v4-pro --thinking off --repeats 3 --eval-id E
uv run python -m llm_eval.judge --eval-id E        # LLM-as-judge diagnosis scores
uv run python -m llm_eval.summarize --eval-id E    # pass@1 with CI, pass^k, wrong fix, grounding, cost
uv run python -m llm_eval.record                   # record missing incidents from the live demo
```

## Configuration

Settings come from `.env` (see [.env.example](.env.example)).

| Variable | Default | Meaning |
|---|---|---|
| `OTEL_DEMO_PROJECT` | `opentelemetry-demo` | Docker Compose project of the demo. Containers outside it are never shown to the agent or acted on. |
| `AGENT_MODEL` | `deepseek:deepseek-v4-pro` | `provider:model`. Providers: `deepseek`, `groq`, `ollama`. |
| `AGENT_THINKING` | `off` | Reasoning mode, for DeepSeek and Ollama |
| `AGENT_MAX_STEPS` | `30` | LLM steps per investigation |
| `AGENT_TOKEN_BUDGET` | `60000` | Tokens per run |
| `AGENT_COST_BUDGET_USD` | `0.25` | USD per run (`0` = no limit). DeepSeek peak and off-peak prices are built in. |
| `AGENT_MAX_MINUTES` | `20` | Time from the alert to the end of the investigation |
| `AGENT_DRY_RUN` | `0` | `1`: approved fixes are recorded but not applied |
| `AGENT_VERIFY_TIMEOUT_S` | `900` | How long `verify` waits for recovery |
| `ACTION_COOLDOWN_MIN` | `30` | Minimum gap between two actions on the same service |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` | empty | Turn on tracing |

## Observability of the agent itself

- **Langfuse.** When the Langfuse keys are set, each run becomes a Langfuse session. The session holds one trace per graph invocation, so a run that paused for approval has two. You can see:
  - every node, LLM prompt and reply, with token counts;
  - every MCP tool call, with its hypothesis;
  - the run's cost and stop reason, as scores.

  Text related to the fault-injection system is masked before it is sent.
- **Run log.** `runs/agent_runs.jsonl` holds one line per run: tool calls, tokens, cost, counters, and memory pressure on the host.

## Project layout

```
agent/
  graph.py        LangGraph state machine: triage, investigate/act, conclude, limits
  remediate.py    propose_fix, approval, apply_fix, verify
  prompts.py      system prompts (method only)
  llm.py          model setup for DeepSeek, Groq and Ollama; retries for 429s and timeouts
  run.py          command line: run, resume, approval modes
  web.py          approval and report web page (Starlette)
  approvals.py    approval requests in Postgres
  report.py       incident reports (Markdown and Postgres); reports.py is the report CLI
  cost.py         per-call pricing; tracing.py for Langfuse
tools/
  server.py       MCP server: the agent's only way into the system
  metrics.py, traces.py, service_health.py, changelog.py, safe_command.py
  actions.py      rollback, restart, scale, clear_disk
  baseline.py     records normal ranges
  scrub.py        last filter on every tool result
scenarios/
  evaluate.py     end-to-end tests: inject, wait, run, grade, clean up
  helpers.py      preflight, symptom waits, change-log hygiene
llm_eval/
  cases.py        the 21 incident definitions and their ground truth
  record.py       records an incident's tool results from the live demo
  snapshot.py     capture grid and the replay toolbox
  run.py          replays incidents to a model; grade.py grades each run
  judge.py        LLM-as-judge; summarize.py builds the tables
datasets/incidents/     recorded snapshots (gzipped JSON); datasets/unseen/ holds the new incidents
doc/                    interactive project overview page (GitHub Pages)
docs/
  architecture.md       approvals, saved progress, limits, tracing, reports
  results/evaluation.md evaluation results and lessons
  llm-evaluation.md     replay benchmark method; results/llm-evaluation.md its results
db/schema.sql           change log and reports tables
compose.yaml            Postgres
```

## Development

```bash
uv run pytest -q          # 355 tests; the LLM, tools and Docker are faked
uv run ruff check .
```
