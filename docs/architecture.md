# Architecture: approvals, saved progress, safety limits, tracing and reports

The incident graph, with its fix tools, approval step, saved progress, safety limits, tracing and reports.
Unit-tested with a fake LLM and fake tools, and checked live on the demo (results at the end).

## The graph

```mermaid
graph TD;
	__start__([start]) --> triage;
	triage --> investigate;
	investigate -.-> act;
	act -.-> investigate;
	investigate -.-> investigate;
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
	report --> __end__([end]);
```

Generated from the compiled graph with `get_graph().draw_mermaid()`. Dotted edges are decisions.

| Step | Node | What happens |
|---|---|---|
| alert → triage | `triage` | Service health and recent changes, collected without the LLM |
| guess → check → update | `investigate` ⇄ `act` | Every tool call must name the hypothesis it checks. `update_hypothesis` marks each guess confirmed or rejected, with the fact that decided it. Only read-only tools are allowed. |
| conclude | `conclude` | Structured Finding: cause, service, confidence, evidence |
| propose fix | `propose_fix` | One action or none, checked against the known services and changes |
| wait for approval | `approval` | The graph pauses (LangGraph `interrupt`) until a person answers |
| apply fix | `apply_fix` | The only node that may call an action tool. Calls none in a dry run. |
| check recovery | `verify` | Polls health, metrics and traces of the blamed service, every 60 s for up to 15 min |
| write report | `report` | Markdown file plus a Postgres row that holds the full Markdown |

## Fix tools (all need approval)

| Tool | What it does | Guard rails |
|---|---|---|
| `rollback_change(change_id)` | Undoes a recorded change. For a fault change, turns its hidden flag off. | Only changes in the change log. The result never names the flag. |
| `restart_service(service)` | `docker restart` | Only containers of the demo's Compose project (`OTEL_DEMO_PROJECT`), checked when the action runs, after approval. Never `flagd`/`flagd-ui`. Cooldown applies. |
| `scale_service(service, factor=2)` | Raises the container's memory limit (and CPU limit, if it has one) in place with `docker update` | Factor above 1 and at most 2. Capped by `SCALE_MAX_MEMORY_MB` / `SCALE_MAX_CPUS`. Cooldown applies. |
| `clear_disk(service)` | Deletes regular files older than 10 min in `/tmp` and `/var/tmp` inside the container | Nothing else is touched. Images without `du`/`find` say so instead of failing. Cooldown applies. |

The demo's containers have fixed names (`container_name`), so there are no replicas to add. "Scale" is therefore vertical, and it lasts until the container is recreated from compose.

Every action is written to the change log as `ai-sre-agent`. The agent may not restart, scale or clear the same service twice within `ACTION_COOLDOWN_MIN` (30 min), so a fix that doesn't help can't be repeated in a loop.

## Approval

```bash
uv run python -m agent.run "ALERT: ..."                    # cli: answer y/N at the prompt
uv run python -m agent.web                                 # page at http://127.0.0.1:8765
uv run python -m agent.run "ALERT: ..." --approval web     # the run waits for the page
uv run python -m scenarios.evaluate 2 --approval web          # a fault test, approved on the page
```

**Web mode**
- The request is stored in the Postgres `approvals` table, and the run polls it every 2 s.
- The page shows the alert, the finding with its evidence, the exact call that would run and its reason.
- The approver enters their name and an optional comment. Both go into the report.
- No answer within `--approval-timeout` (60 min) counts as a rejection.

**Safety of the page**
- Decisions are final.
- Each form carries the request's random token, so another site can't post a decision.
- The page can't be framed.
- It listens on 127.0.0.1 only. It has no login: anyone who can reach it can decide.

`--approval auto` (or `--auto-approve`) is for tests only, and it is recorded as `auto-approved (test)`.

## Saved progress

LangGraph's Postgres checkpointer saves the state after every node. A run that crashed or was killed continues from its last finished step when started again with the same thread id:

```bash
uv run python -m agent.run --thread-id <id>
```

If it was waiting for approval, it asks again. In web mode it picks up the same request, including a decision made while it was down.

## Safety limits

The investigation stops at the first limit reached. `conclude` still makes its one call, so every run ends with a Finding and a report. The reason for the stop goes into the report and the run log.

**After an early stop, no fix is proposed.** That covers a limit, a loop, an empty answer or an API error. The finding may be right, but it hasn't been checked enough to act on, so the report hands it to a person. `propose_fix` makes no model call in that case. (Found in the live check: a run stopped by a $0.001 budget after 2 tool calls proposed restarting a service, and the auto-approved test run applied it.)

| Limit | Setting | Default |
|---|---|---|
| Tool calls | `Settings.max_tool_calls` | 12 |
| LLM steps | `AGENT_MAX_STEPS` | 30 |
| Tokens | `AGENT_TOKEN_BUDGET` | 60000 |
| Cost | `AGENT_COST_BUDGET_USD` (0 = none) | $0.25 |
| Time | `AGENT_MAX_MINUTES` | 20 |
| Exact repeat | not run again: the earlier result is returned | |
| Near repeat (same call, only the time window changed) | `Settings.max_near_repeats` | 2 allowed |
| Stuck in a loop (rounds in a row that run nothing new) | `Settings.max_repeats` | stop after 3 |
| Dry run | `AGENT_DRY_RUN=1` | off |

How cost is computed (`agent/cost.py`):
- Each reply is priced by its uncached input, cached input and output tokens.
- DeepSeek peak and off-peak prices are built in. Other models cost $0 unless `AGENT_PRICE_*` is set.
- The cost appears at the end of the run, in `runs/agent_runs.jsonl` and in the report.

## Langfuse tracing

Tracing is off until `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set in `.env`. `AGENT_TRACING=off` turns it off without removing the keys.

**What a trace shows**
- Each node is a span.
- Each LLM call has its full prompt, the reply, the reasoning (when the model returns it) and the token counts.
- Each tool call has its arguments, including the hypothesis it checks.
- All traces of a run share one session: the thread id. A run that pauses for approval adds a second trace when it resumes.
- The trace URL and the session URL (all of the run's traces) are printed at the end of the run and saved in the run log.
- The run's cost from `agent/cost.py` is a session score, `cost_usd`, with `stop_reason` beside it. Langfuse has no price for deepseek-v4-pro, or for its peak hours, so its own cost column stays empty.
- Reading traces through the API: Langfuse Cloud removed the old `/api/public/traces` and `/scores` endpoints on 2026-11-16. Use `GET /api/public/v2/observations` (rows carry `traceId` and `sessionId`) and `GET /api/public/v3/scores`.
- Flag names are masked before anything is sent. The agent never reads traces.

**Where to run Langfuse**

| Option | Notes |
|---|---|
| Langfuse Cloud (free Hobby tier) | Simplest. Create a project and copy its two keys into `.env`. Prompts and tool results (already scrubbed of flags) are then stored outside this machine. |
| Self-hosted | Langfuse's own docker compose: web, worker, Postgres, ClickHouse, Redis, MinIO. Several GB of RAM, which is a lot next to the shop on a 16 GB Mac. Set `LANGFUSE_BASE_URL` to it. |

## Incident reports

Each report is saved two ways:
- as Markdown in `reports/`;
- as a row in the Postgres `reports` table, which keeps the full Markdown plus the thread id, stop reason, tokens and cost.

```bash
uv run python -m agent.reports                 # the latest 20, one line each
uv run python -m agent.reports show latest     # one report's Markdown
uv run python -m agent.reports show 12
```

The web page lists recent reports and renders them (`/reports/<id>`, raw Markdown at `/reports/<id>.md`).

## Live checks (16 Dec 2026, deepseek-v4-pro)

| # | Check | How | Result |
|---|---|---|---|
| 1 | Unit tests, lint | `uv run pytest -q`, `uv run ruff check .` | 279 passed, clean |
| 2 | Langfuse | the runs below with keys set | ✅ The investigation trace holds every node, 7–8 LLM generations (model, input, cached and output tokens) and every MCP tool call. A run paused for approval adds a second trace to the same session (apply_fix, `rollback_change`, verification polls, report). No flag text reached Langfuse. Added after the check: cost and stop-reason scores, and the session link. |
| 3 | Web approval | Test 4 with `--approval web`, approved on the page with a comment | ✅ The agent paused (request #20) and the page showed it. After approval, `rollback_change` was applied and payment recovered in 300 s. Report #29 shows "approved by live-check" and the comment. Graded PASS. |
| 4 | Rejection | Test 3 with `--approval web`, rejected on the page | ✅ Nothing applied. Report #27: "not verified: the action was rejected", with the comment in the timeline and the follow-up "decide on a fix by hand". Cleanup turned the fault off. |
| 5 | Dry run | Test 2 with `AGENT_DRY_RUN=1` | ✅ "dry run: would have called rollback_change(change_id=324)". Nothing changed. Report #28 says so. |
| 6 | Crash resume | run killed with SIGKILL after 9 tool results, then `agent.run --thread-id <id>` | ✅ "RESUMING thread … at: investigate". The 6 tool calls already made were kept, not rerun, and the run finished in 10 s. (Ctrl-C could not be sent: a background job ignores SIGINT. SIGKILL is the harsher test.) |
| 7 | Limits | `AGENT_MAX_STEPS=3`, then `AGENT_COST_BUDGET_USD=0.001` | ✅ "step limit reached (3 of 3 LLM steps)" and "cost budget reached ($0.0014 of $0.001)". Both concluded and wrote a report. **Bug found and fixed:** the cost-limited run, after only 2 tool calls, had proposed a restart, which the auto-approved run applied. Now no fix is proposed after an early stop (see Safety limits). Rechecked live. |
| 8 | Reports | `python -m agent.reports`, `show latest`, `/reports/<id>` | ✅ List, show and the web page (rendered and `.md`) all read from Postgres. |

**Found on the way**
- Back-to-back runs of the same fault mislead the agent. The previous run's errors are still in its 15-minute trace window and 30-minute metric window, so they look older than the new change. The test runner's preflight now waits until no shop service has had an abnormal error rate for 20 minutes.
- Grades of FAIL for checks 4 and 5 are expected: the test grade also asks for "fix applied" and "recovered".

`scale_service` and `clear_disk` have no demo fault that needs them. They are tested with fakes, and checked live only read-only: the scale plan and temp-folder sizes for `ad`, `recommendation` and `checkout`.
