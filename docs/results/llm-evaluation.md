# LLM evaluation: results

DeepSeek V4 Pro (`deepseek:deepseek-v4-pro`, thinking off), 13 recorded incidents × 3
repeats = 39 replayed runs per eval, plus a DeepSeek V4 Pro judge. How the incidents
were recorded and how each metric is computed is in
[../llm-evaluation.md](../llm-evaluation.md).

## Current agent (eval `20261217-loopfix`)

The first eval (below) showed that the loop guard was stopping runs that already had
the right diagnosis. It was fixed in a general way, and all 39 runs were replayed again:

| metric | before (`20261216`) | after (`20261217-loopfix`) |
|---|---|---|
| **pass@1** | 74% (29/39), 95% CI 59–85% | **79%** (31/39), 95% CI 64–89% |
| standard incidents | 90% (19/21) | **100%** (21/21) |
| hard incidents | 56% (10/18) | 56% (10/18) |
| pass@3 | 92% | 92% |
| pass^3 (all 3 repeats passed) | 54% | **69%** |
| consistent (same answer in all 3 repeats) | 62% | **77%** |
| false alarms right | 78% | **89%** |
| **wrong fix** | 10% (4/39) | **5%** (2/39) |
| runs stopped by the loop guard | 4 | **1** |
| correct root cause (judge 2/2) | 82% (32/39) | 79% (31/39) |
| judge mean | 1.72 / 2 | 1.64 / 2 |
| grounded evidence | 99% | 99% |
| cost per run | $0.017 | $0.016 |
| median time per run | 25 s | 33 s |

**The fix.** Older tool results are digested out of the context, so when the agent
needed an old detail it asked for the call again. The guard refused it ("the result is
above", which was no longer true), and three such repeats anywhere in a run stopped it,
even while each round in between was making progress. Now a repeat gets the earlier
result back (it is still not run again), and the run stops only after 3 rounds in a
row that run nothing new. Nothing in the fix knows any service or fault.

**What it changed.** Loop-guard stops fell from 4 to 1, and every standard incident
now passes. c08 went from 2/3 to 3/3 and c15 from 0/3 to 1/3. Of c15's two remaining
failures, one hit the token budget and one was a real loop (3 rounds in a row with
nothing new): the guard now stops what it should.

**What it did not change.** The hard cases that are about reasoning, not the guard:
lock contention (c12, 1/3) and a fault with nothing in the change log to blame (c16,
0/3 now, 1/3 before: the agent sees the CPU spike and still reports NO PROBLEM FOUND).
The judge's root-cause score moved down by one run, mostly on c16.

**How sure is the gain?** The 95% intervals overlap (59–85% before, 64–89% after),
so with 13 incidents the pass@1 gain alone is within noise. The direct effect is
clearer: loop-guard stops 4 → 1, and wrong fixes 4 → 2. The gain was also measured on
the incidents that revealed the problem; new incidents are the stronger test.

## First eval (`20261216`)

### Summary

| metric | result |
|---|---|
| **pass@1** (right finding *and* right fix) | **74%** (29/39), 95% CI 59–85% |
| pass@3 (passed at least once in 3 repeats) | 92% (12/13 incidents) |
| pass^3 (passed in all 3 repeats) | 54% (7/13 incidents) |
| consistent (same answer in all 3 repeats) | 62% (8/13 incidents) |
| **correct root cause** (judge diagnosis 2/2) | **82%** (32/39); mean 1.72 / 2 |
| evidence supports the stated cause (judge) | 87% (34/39) |
| **wrong fix** (a fix proposed, and it is the wrong one) | **10%** (4/39) |
| **grounded evidence** (every number found in a tool result) | **99%** (174/175 lines; 14 lines without numbers not checked) |
| tool calls per run | 6.3 on average |
| tokens per run | 39,140 on average (1.53 M in total) |
| cost per run | $0.017 on average ($0.66 for all 39 runs) |
| time per run | 25 s median, 49 s at most |

By difficulty:

| difficulty | incidents | passed |
|---|---|---|
| standard | 7 | **90%** (19/21) |
| hard (decoy, misdirection, lock contention, datastore behind its service, no change to blame, deploy of the alerting service) | 6 | 56% (10/18) |

Replay fidelity: 315 of 325 tool calls (97%) were answered exactly from the snapshot and
10 (3%) from the nearest recorded time window. No call went unanswered. No run hit an
API error.

### Per incident

| incident | difficulty | passed | judge (per repeat) | what happened |
|---|---|---|---|---|
| c01 false alarm | standard | 3/3 | 2, 2, 2 | NO PROBLEM FOUND every time |
| c02 false alarm, unrelated deploy | standard | 2/3 | 0, 2, 2 | once blamed jaeger (monitoring) and proposed restarting it |
| c03 false alarm, deploy of the alerting service | hard | 2/3 | 0, 2, 2 | once blamed jaeger, as above |
| c04 memory leak after a deploy | standard | 3/3 | 2, 2, 2 | OOM crashes tied to the deploy; rollback |
| c05 CPU burn after a deploy | standard | 3/3 | 2, 2, 2 | CPU about 370× baseline right after the deploy; rollback |
| c06 payment failures after a config change | standard | 3/3 | 2, 2, 2 | "Invalid token" errors seconds after the change; rollback |
| c07 partial payment failures, decoy deploy | hard | 3/3 | 2, 2, 2 | **never rolled back the decoy** |
| c08 ad failures after a deploy | standard | 2/3 | 2, 2, 2 | once stopped by the loop guard before proposing a fix |
| c11 cart failures after a config change | standard | 3/3 | 2, 2, 2 | wrong datastore address in the error; rollback |
| c12 lock contention after a deploy | hard | 1/3 | 1, 0, 1 | restarted the database once and product-catalog once instead of rolling back |
| c14 datastore out of memory after a config change | hard | 3/3 | 2, 2, 2 | memory limit below usage; rollback |
| c15 config change misroutes checkout's payment calls | hard | 0/3 | 2, 2, 2 | right cause every time, but stopped by the loop guard before proposing a fix |
| c16 CPU burn with no change to blame | hard | 1/3 | 2, 1, 0 | once restarted ad (right); once INCONCLUSIVE, once NO PROBLEM FOUND despite the CPU spike |

### Where the 10 failures come from

| cause | runs | incidents |
|---|---|---|
| Stopped by the loop guard after the diagnosis, so no fix was proposed | 4 | c15 ×3, c08 ×1 |
| Blamed the monitoring stack (jaeger) on a false alarm, proposed a restart | 2 | c02, c03 |
| Restart instead of rollback for lock contention | 2 | c12 |
| No conclusion when no change explains the fault | 2 | c16 |

1. **Loop guard.** In all four runs the judge scored the diagnosis 2/2. The agent then
   asked again for calls it had already made; after 3 refusals the run stopped, and a run
   stopped early never proposes a fix. The guard is right to stop loops, but here it
   ended runs that had the answer. The diagnosis-to-fix gap (82% vs 74%) is mostly this.
2. **Monitoring stack.** Jaeger's own memory varies with trace load. On a quiet shop the
   agent sometimes reads that as the problem. The monitoring stack is not part of the
   service under alert, and the method does not yet say so.
3. **Lock contention.** The slowness shows up as database waits, so the agent looks at
   the database, or at the service as code, rather than at the deploy that started the
   waits.
4. **No change to blame.** With an empty change log, the agent finds the CPU spike but
   sometimes will not commit to a cause.

Wrong fixes (4/39) all came from causes 2 and 3. The person approving the fix would see
each of them before anything changed; in replay they are counted as failures.

## Not recorded

16 incidents are defined; 3 could not be recorded fairly and are left out rather than
recorded without a visible symptom:

- **c09** (failures for a single product): the fault applies to one product only, so
  the recorder's check that the fault is on, which resolves flags without a product,
  never sees it switch. Fixable in the recorder.
- **c10** (email memory leak): at the fast rate the service crashed and restarted before
  the symptom had lasted 150 s; at the slower rate no symptom showed within 12 minutes.
- **c13** (international shipping slowdown): only about 1 in 9 load-generator orders
  ships abroad, so the slowdown did not move the shipping metrics within 15 minutes.

## Caveats

- **Small sample.** 13 incidents; the 95% interval on pass@1 is 59–85%.
- **Same model as judge.** The judge is DeepSeek V4 Pro, like the agent, and may favour
  answers written like its own. It is given the ground truth and a fixed rubric; the
  pass, wrong-fix and grounding numbers are graded by code and do not depend on it.
- **Custom incidents.** The incidents were designed for this shop and are not a public
  benchmark, so the numbers are not comparable with published ones.
- **Decision only.** Replays grade the finding and the proposed fix. Applying the fix and
  checking recovery are covered by the live end-to-end tests
  ([evaluation.md](evaluation.md)).

## Reproduce

```bash
uv run python -m llm_eval.run --model deepseek:deepseek-v4-pro --thinking off --repeats 3 --eval-id E
uv run python -m llm_eval.judge --eval-id E
uv run python -m llm_eval.summarize --eval-id E
```

The snapshots are in `datasets/incidents/`, so the runs need neither the demo nor
Docker; only an API key.
