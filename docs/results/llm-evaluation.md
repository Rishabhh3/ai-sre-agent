# LLM evaluation: results

DeepSeek V4 Pro (`deepseek:deepseek-v4-pro`, thinking off), 3 repeats of every recorded
incident, plus a DeepSeek V4 Pro judge. The current eval has 14 incidents (42 runs), and 4
new incidents were replayed separately with the previous and the current prompt (12 runs
each). How the incidents were recorded and how each metric is computed is in
[../llm-evaluation.md](../llm-evaluation.md).

## Current agent (eval `20261230-no-change`)

### Summary: 14 incidents

The only difference between the two evals is the investigation prompt.

| metric | previous prompt (`20261217-loopfix`) | current prompt (`20261230-no-change`) |
|---|---|---|
| **pass@1** (right finding *and* right fix) | 76% (32/42), 95% CI 61–87% | **88%** (37/42), 95% CI 75–95% |
| standard incidents | 92% (22/24) | 92% (22/24) |
| hard incidents | 56% (10/18) | **83%** (15/18) |
| pass@3 (passed at least once in 3 repeats) | 93% (13/14 incidents) | 100% (14/14) |
| pass^3 (passed in all 3 repeats) | 64% (9/14) | 71% (10/14) |
| consistent (same answer in all 3 repeats) | 71% (10/14) | 71% (10/14) |
| false alarms right | 89% (8/9) | 100% (9/9) |
| **wrong fix** | 5% (2/42) | 2% (1/42) |
| correct root cause (judge 2/2) | 76% (32/42); mean 1.57 / 2 | 81% (34/42); mean 1.76 / 2 |
| grounded evidence | 99% (188/190 lines) | 99% (176/177 lines) |
| cost per run | $0.016 | $0.016 ($0.67 for all 42 runs) |
| median time per run | 33 s | 26 s |

No run of the current eval ended on an API error.

### What changed in the prompt

The previous prompt allowed NO PROBLEM FOUND when no large abnormality had started after a
recent change. c16 (high CPU, nothing in the change log) failed 3 of 3 times that way: the
agent saw the spike and reported no problem. The current prompt says, in general terms:

- a service far outside its normal range is a real problem even if no change explains it;
- trouble in the monitoring system is not the root cause unless it affects user requests;
- CPU or memory far above normal, with no rise in traffic, counts as a stuck service.

It names no service, fault or flag.

### Is it really better?

**Not proven.** Three things speak for caution:

1. The 95% intervals overlap (61–87% and 75–95%).
2. The prompt was written after studying failures on c16 and on the false alarms c01–c03,
   which are in this benchmark. On the 10 other incidents the gain is 24/30 to 26/30.
3. It made no difference on new incidents (next section).

### New incidents

Four hard incidents were recorded afterwards, on a different machine with its own baseline,
and replayed 3 times with each prompt. The rule set beforehand was that the current prompt
should pass at least 2 more runs than the previous one.

| incident | previous prompt | current prompt |
|---|---|---|
| c17 memory leak, no change | 3/3 | 3/3 |
| c18 payment failures, no change | 3/3 | 3/3 |
| c19 false alarm, two unrelated changes | 3/3 | 3/3 |
| c20 constant garbage collection, no change | 3/3 | 3/3 |
| **total** | **12/12** (95% CI 76–100%) | **12/12** (95% CI 76–100%) |
| wrong fixes | 0 | 0 |
| tool calls (all 12 runs) | 65 | 54 |
| cost (all 12 runs) | $0.176 | $0.151 |

**The rule was not met.** The current prompt was kept anyway, knowing it was a tie. In these
incidents the logs or errors show the cause, so the previous prompt solves them too; c16
shows only high CPU, with clean logs and fast requests. A perfect score on new incidents
that turn out to be easy proves little. The difference in tool calls and cost is too small a
sample to claim. For c18, reporting the cause and leaving the fix to a person also counts as
right.

### Per incident

| incident | difficulty | previous | current | judge (current, per repeat) | failures in the current eval |
|---|---|---|---|---|---|
| c01 false alarm | standard | 3/3 | 3/3 | 2, 2, 2 | |
| c02 false alarm, unrelated deploy | standard | 3/3 | 3/3 | 2, 2, 2 | |
| c03 false alarm, deploy of the alerting service | hard | 2/3 | 3/3 | 2, 2, 2 | |
| c04 memory leak after a deploy | standard | 3/3 | 3/3 | 2, 2, 2 | |
| c05 CPU burn after a deploy | standard | 3/3 | 3/3 | 2, 2, 2 | |
| c06 payment failures after a config change | standard | 3/3 | 3/3 | 2, 2, 2 | |
| c07 partial payment failures, decoy deploy | hard | 3/3 | 3/3 | 2, 2, 2 | |
| c08 ad failures after a deploy | standard | 3/3 | 3/3 | 2, 2, 2 | |
| c09 one product fails after a deploy | standard | 1/3 | 1/3 | 0, 0, 2 | blamed the database twice; once it still proposed the right rollback |
| c11 cart failures after a config change | standard | 3/3 | 3/3 | 2, 1, 2 | |
| c12 lock contention after a deploy | hard | 1/3 | 2/3 | 1, 1, 1 | restarted product-catalog instead of rolling back: the one wrong fix |
| c14 datastore out of memory after a config change | hard | 3/3 | 3/3 | 2, 2, 2 | |
| c15 config change misroutes checkout's payment calls | hard | 1/3 | 2/3 | 1, 2, 1 | named checkout, then hit the token budget before proposing a fix |
| c16 CPU burn with no change to blame | hard | 0/3 | 2/3 | 2, 2, 2 | named ad, then hit the tool-call limit before proposing a fix |

### Tried, and not used

- **A prompt rule for errors that name a dependency** (blame a change made minutes before the
  errors, unless the dependency shows trouble of its own). 33/42 against 32/42, wrong fixes 4
  against 2, and both target incidents, c09 and c12, stayed at 1/3. Removed.
- **Telling the agent when a step is its last**, so it can answer before a limit cuts it off
  as in c15 and c16. Checked with 4 replays per version and limits set low on purpose. In the
  first version the model still took notes instead of answering, in 3 of 4 runs. The second
  offers no tools on the last step: all 3 runs that got there answered at once, but one
  proposed a rollback with high confidence although its own evidence contradicted it. Not
  merged.

**In the code, but not measured.** The metrics tool now also reports when the current problem
began, and the log tool covers 20 minutes and folds repeated lines. Replays return each
tool's output as it was recorded, so only new recordings can measure these.

## Previous prompt (eval `20261217-loopfix`)

### Summary: 14 incidents

| metric | result |
|---|---|
| **pass@1** (right finding *and* right fix) | **76%** (32/42), 95% CI 61–87% |
| standard incidents | 92% (22/24) |
| hard incidents | 56% (10/18) |
| pass@3 (passed at least once in 3 repeats) | 93% (13/14 incidents) |
| pass^3 (passed in all 3 repeats) | 64% (9/14 incidents) |
| consistent (same answer in all 3 repeats) | 71% (10/14 incidents) |
| false alarms right | 89% (8/9) |
| **wrong fix** | **5%** (2/42) |
| correct root cause (judge 2/2) | 76% (32/42); mean 1.57 / 2 |
| **grounded evidence** | **99%** (188/190 lines; 18 lines without numbers not checked) |
| cost per run | $0.016 ($0.69 for all 42 runs) |
| median time per run | 33 s |

Runs replayed after an API error: 2, both on c09 (see below). No final run ended on an
API error.

### c09: one product fails after a deploy (added later)

c09 was recorded after the first two evals and replayed with the same agent (no agent
code changed in between), so it was added to this eval rather than starting a new one.
The other 13 incidents' runs are unchanged.

| repeat | result | judge |
|---|---|---|
| r1 | **passed**: product-catalog, rollback of the deploy (on its 2nd attempt) | 2 |
| r2 | blamed astronomy-db, no fix (on its 3rd attempt) | 0 |
| r3 | blamed astronomy-db, no fix | 0 |

The fault fails one product's lookups with a PostgreSQL error text, `could not read block
in file ... Input/output error`. That reads like disk corruption in the database, so in 2
of 3 runs the agent blamed astronomy-db, even with a product-catalog deploy 5 s before
the first error in the evidence. It is the same weakness as lock contention (c12): when
the errors name a dependency, the agent does not weigh the deploy that started them.
Neither run proposed a fix, so neither is a wrong fix.

**API errors.** The first attempts of r1 and r2 were cut short by the DeepSeek API: a
400 (`assistant message with 'tool_calls' must be followed by tool messages`) on the
second model call, after the right diagnosis, and r2's second attempt by an empty
account balance (402). Four further c09 replays outside the eval did not show the 400
again; every tool call in them got its reply. Such runs are now replayed, up to 3
attempts, as the [method](../llm-evaluation.md#running-it) describes; the failures above
are the agent's own.

### The loop-guard fix (13 incidents)

The first eval (below) showed that the loop guard was stopping runs that already had
the right diagnosis. It was fixed in a general way, and all 39 runs were replayed again:

| metric (same 13 incidents) | before (`20261216`) | after (`20261217-loopfix`) |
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

21 incidents are defined; 3 could not be recorded fairly and are left out rather than
recorded without a clear symptom:

- **c10** (email memory leak): at the fast rate the service crashed and restarted before
  the symptom had lasted 150 s; at the slower rate no symptom showed within 12 minutes.
- **c13** (international shipping slowdown): only about 1 in 9 load-generator orders
  ships abroad, so the slowdown did not move the shipping metrics within 15 minutes.
- **c21** (cart errors with no change to blame): two attempts were rejected as unfair.

c09 (failures for a single product) was left out of the first two evals too. Its fault
is switched through a targeting rule (on for one product only), which overrides the
flag's default, and the operator code set only the default, so the fault never
turned on. `tools/flags.py` now switches such a flag through its rule, as the demo's own
flag UI does, and c09 was recorded (above).

## Caveats

- **Small sample.** 14 incidents; the 95% interval on pass@1 is 75–95%.
- **The model knows the demo.** The shop is a public project, and the model sometimes
  recognises it from its training data. In 2 of the 24 replays of new incidents (c18, previous
  prompt) it guessed that a feature flag was involved, and one of them calls the error a
  known pattern of the demo. No tool result it was shown mentions a flag, so this is not a
  leak from the tools, but it can make the shop's incidents easier than those of a private
  system.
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

The snapshots are in `datasets/incidents/` (the new incidents in `datasets/unseen/`, replayed
with `--dataset datasets/unseen`), so the runs need neither the demo nor
Docker; only an API key.
