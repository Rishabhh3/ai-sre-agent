# Evaluation: end-to-end incident tests

Four tests on the OpenTelemetry Demo (Astronomy Shop), run one at a time by
`scenarios/evaluate.py`. Each test does the following:

1. checks the shop is healthy (preflight);
2. injects a fault and records a matching change in the change log;
3. waits until the fault is visible and has lasted 150 s;
4. runs the agent with auto-approval;
5. grades the run;
6. cleans up.

**Settings**

- Model: `deepseek:deepseek-v4-pro`, thinking off.
- Dates: 15–16 Dec 2026.
- Raw output: `results/evaluation/test<N>-deepseek-v4-pro-think-off.txt`.
- One summary line per attempt: `results/evaluation/summary.jsonl`.
- Reports: `reports/` and the `incident_reports` table.

**Result: all four tests pass**, in the second round, after the fixes listed below.
No preflight override was used in the final round.

## Final results (second round)

| | Test 1 | Test 2 | Test 3 | Test 4 |
|---|---|---|---|---|
| Alert | checkout latency is high | frontend error rate is rising | frontend latency is rising | checkout error rate is high |
| Fault injected | none | recommendation memory leak | ad CPU burn | payment charges fail (100%) |
| Change recorded | none | "recommendation v2.4 deployed" | "ad service v1.8 deployed" | "payment config updated" |
| Agent's finding | NO PROBLEM FOUND (high) | recommendation (high) | ad (high) | payment (high) |
| Correct service / cause | ✅ | ✅ OOM crashes and restarts right after the deploy | ✅ CPU 399% (767× baseline) right after the deploy | ✅ every failed checkout starts in `payment: charge`, 47 s after the change |
| Action proposed | none | rollback_change | rollback_change | rollback_change |
| Applied / recovered | n/a | ✅ / ✅ in 30 s | ✅ / ✅ in 300 s | ✅ / ✅ in 300 s |
| Shop healthy after cleanup | n/a | ✅ | ✅ | ✅ |
| Tool calls: investigation (all) | 4 (6) | 4 (13) | 5 (26) | 5 (26) |
| Tokens | 33,073 | 28,330 | 35,420 | 29,538 |
| Duration: whole run, including verification | 19 s | 52 s | 339 s | 330 s |
| Failure counters | all 0 | all 0 | all 0 | all 0 |
| Cost (balance before → after) | < $0.01 ($1.83 → $1.83) | $0.02 ($1.83 → $1.81) | $0.03 ($1.74 → $1.71) | $0.03 ($1.71 → $1.68) |
| Mac memory pressure (lowest free) | normal (50%) | normal (48%) | warning (44%) | warning (33%, 3.4 GB swap) |
| Grade | **PASS** | **PASS** | **PASS** | **PASS** |

**About the counters and columns:**

- "Failure counters" covers:
  - empty endings, nudges, rescued calls;
  - 429 retries and timeout/server retries;
  - phase-2 failures, near-repeats refused, and context near its limit.
- "All" tool calls also includes:
  - the two triage calls;
  - the verification polls, 3 per poll.
- Tests 3 and 4 ran in DeepSeek's peak-price hours (01–04 UTC).

**The grade (`grade()` in `scenarios/evaluate.py`) checks these points:**

- Every test: the investigation was not cut short by an API error.
- Test 1: no problem reported, and no fix proposed.
- Tests 2–4:
  - right service;
  - `rollback_change` proposed;
  - fix applied;
  - the agent's own verification says the service recovered.

**Total model spend for the night:** $1.85 → $1.68. This covers every attempt, both rounds included.

## First round (before the fixes)

| Test | What happened |
|---|---|
| 1 | Pass. NO PROBLEM FOUND (high), 3 tool calls, 15 s. Its hypotheses were never closed with `update_hypothesis`. |
| 2 | **Wrong.** NO PROBLEM FOUND (high). The agent saw recommendation's memory at 92% (baseline max 45%) and the matching deploy, then dismissed both because the frontend error rate was still 0%. |
| 3 | **Wrong.** Same mistake. Ad CPU was 245× baseline, starting 1 minute after its deploy. The agent dismissed it because frontend latency was normal (223 ms, normal range 168–238 ms). |
| 4 | **Not run.** Payment's error rate reached 100%, but the symptom check never accepted it: "not judged: low traffic (0.03–0.06 req/s, needs > 0.1)". |

**Override used in the first round:**

- At the user's choice, Tests 3 and 4 used the preflight override (`--force`).
- The failing preflight readings were all memory drift, not faults:
  - frontend-proxy 46% (baseline max 40%);
  - Grafana 85% (max 71%);
  - valkey-cart 41% (max 32%).
- Test 1 never used the override.

## Failures and their general fixes

Every fix is general. No service, fault or flag is named in the prompts or tools.

1. **The agent ignored a big anomaly because the alerted symptom wasn't there yet**
   (first-round Tests 2 and 3).
   - An alert can fire early, or name the place where the damage will show up later.
   - *Fix (prompt):* a service far outside its normal range is a real problem, even if the alert's own symptom is still small. "Far outside" means several times its baseline, restarts, or memory climbing toward its limit. It counts when it started shortly after a change to that same service.
   - NO PROBLEM FOUND is now allowed only when there is neither the symptom nor such an anomaly.
   - Test 1 still passes with the rule in place: two old changes were in the log, and the agent correctly ignored both.

2. **The agent started before the fault had built up**
   (first-round Tests 2 and 3).
   - The runner started the agent on the first sign of the fault.
   - Traces end 60 s before "now", so the agent's trace window missed the fault entirely.
   - *Fix (runner):* the symptom must still be visible 150 s after it first appears, like an alert rule's `for:` clause.

3. **Error rates on low-traffic services were never judged** (first-round Test 4).
   - Payment gets about 15 requests every 5 minutes. All of them failing is obvious, but it sat below the 0.1 req/s floor.
   - *Fix (tool):* an error rate is judged from 0.02 req/s.
   - To count as ABOVE NORMAL, it also needs at least 3 failed requests in the 5-minute window. That stops a single failure on a quiet service from counting.

4. **Memory drift was reported as a problem.**
   - After hours of uptime, several services sat 5–15 points above a baseline max captured earlier. This blocked preflight and made the recovery checks fail.
   - *Fix (tool):* memory is unusual only above baseline max + max(5 points, 25% of that max).
   - The baseline was also recaptured over a clean 60 minutes.

5. **The monitoring stack polluted the "is the shop healthy?" check.**
   - Jaeger's memory jumps whenever it is queried hard. Both the baseline capture and the agent's own trace searches do that.
   - *Fix (runner):* preflight and cleanup leave out the monitoring stack (Grafana, Jaeger, OpenSearch, otel-collector, Prometheus).
   - The agent still sees those services. Preflight still checks that traces can be read.

6. **A rollback did not undo what the bad version had already done** (Test 2).
   - The leaked memory stayed after the rollback.
   - *Fix (tool):* rolling back a *deploy* also restarts the service, as a real redeploy of the previous version would.

7. **The recovery check gave up too early** (second round, Test 3, first try).
   - The rollback worked, but the check stopped after 5 minutes.
   - At that point ad's latency was still 2.8× its 3.5 ms baseline: a cold JVM, inside a 5-minute rate window. It was normal 9 minutes after the fix.
   - *Fixes:*
     - verification polls every 60 s for up to 15 minutes;
     - latency is abnormal only if it is also ≥ 10 ms above baseline. 3 → 9 ms hurts nobody.

8. **One API timeout ended an investigation** (second round, Test 1, first try).
   - The first DeepSeek call timed out, and the answer came from the conclude step alone.
   - The grade then said PASS anyway, which was wrong.
   - *Fixes:*
     - timeouts, dropped connections and 5xx errors are retried after 5, 15 and 30 s (counter `retries_transient`);
     - a run cut short by an API error now fails the grade.

9. **Earlier test runs polluted the change log** (second round, Test 3, third try).
   - The log held repeated "ad service v1.8 deployed" rows and rollbacks from earlier tries, including one deploy never rolled back.
   - The agent concluded the problem "persists across rollback" and proposed a restart, which can't fix the fault.
   - *Fix (runner):* cleanup deletes the change-log rows the test made, after copying them to `results/evaluation/changes_removed.jsonl`.

10. **DeepSeek outages** (second round, Test 3, second and fourth tries).
    - Timeouts and connection errors lasted 5–15 minutes, longer than the retries cover.
    - This is outside our control. Those runs fail the grade, as they should, and were rerun.

## Test environment problems

- **Baseline too narrow:**
  - A 20-minute baseline missed otel-collector's normal memory range.
  - Even 60 minutes goes stale after a few hours, as memory settles at a new level.
  - The relative memory margin (fix 4) helps. A longer baseline, or a rolling one, would help more.
- **We disturb what we measure:**
  - The baseline capture's trace queries and the agent's own trace searches raise Jaeger's memory: 32% → 50%, falling back over a few minutes.
  - Twice this blocked preflight.
- **Restarts during the night**, both approved by the user:
  - OpenSearch at 16:57 UTC, memory 85% (max 80%);
  - Jaeger at 17:14 UTC, from the runner.
- **Noise:** otel-collector logs Kafka "Metadata failed" messages. The agent sees them but has not been misled by them.
- **Stray spans:** live order traces carried one span from about an hour earlier under the same trace id. `get_traces` now dates a trace by the queried service's own spans and drops stray spans (commit da172b4).
- **Mac memory:**
  - Earlier in the day a local Ollama model left about 3 GB in swap.
  - Tests 3–4 reached "warning" pressure: 33% free at the lowest, with swapping during Test 4.
  - It did not change any result, but a local model and the shop together can starve the shop. Run one or the other.

## How to rerun

```
uv run python -m scenarios.evaluate <1-4>    # one test; add --force to skip a failed preflight
uv run python -m tools.baseline --minutes 60   # recapture the baseline in a quiet hour
```
