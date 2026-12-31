# LLM evaluation: method

How often does the agent get an incident right, how reliably across repeats, and at
what cost? This page explains how that is measured, for the model the agent runs on:
DeepSeek V4 Pro with thinking off (the same setup as the end-to-end tests). The harness
takes any model (`--model`), so other models can be compared later on the same
incidents. The numbers are in
[results/llm-evaluation.md](results/llm-evaluation.md).

## Record once, replay many times

A live fault test takes about 25 minutes: inject the fault, wait until the symptom has
lasted 150 s, let the agent investigate, apply and verify the fix, then clean up and
wait for the shop to be quiet again. Running 16 incidents × 3 repeats
live would take a day or more. Live runs are also hard to compare: no two runs see the same
incident, because the shop moves between them.

So each incident is recorded once and replayed as often as needed:

1. **Record** (`python -m llm_eval.record`). The incident is injected into the live shop
   as in the end-to-end tests. Once the symptom has lasted 150 s, about 450 read-only
   tool calls run through the agent's own MCP server: service health, recent changes,
   the metrics overview, every service's metrics, error and slow traces for every
   service, and the diagnostic commands for every container, over the time windows the
   agent uses. Each result's exact text is saved under `datasets/incidents/`, gzipped
   (about 50 KB per incident). Then the fault is turned off, the shop is left to recover,
   and the change-log rows the case made are removed. Recording calls no model, so it
   costs nothing.
2. **Replay** (`python -m llm_eval.run --model ...`). The agent runs with its real graph,
   prompts, guards and limits. Only the tools are swapped for a replay toolbox that
   answers from the snapshot, behaving as the server would:
   - default arguments are filled in;
   - service names are normalized;
   - unknown arguments are ignored;
   - a bad value gets the server's validation-error text;
   - an unknown service gets the tool's own "unknown service" reply.

   A call the grid did not cover gets the nearest recorded time window for the same tool
   and target. It is counted as *approximate*, and the summary reports how often that
   happened. Replays are dry runs: the proposed fix is approved automatically and never
   applied.

Every repeat, and any model compared later, therefore sees exactly the same evidence
for the same incident. What is
graded is the agent's decision: the finding and the fix it would ask a person to
approve. Applying the fix and verifying recovery are already covered by the live
end-to-end tests ([results/evaluation.md](results/evaluation.md)).

**The recorder's own load.** The capture's queries run on the same machine as the shop.
In an early version (8 calls at a time, about 870 calls) several services slowed down
while recording. A slowdown happened at the same time in 1 of 2 later captures and in 0
of 4 tests of each kind of call alone, so the cause is not certain. The recorder now
uses about 450 calls, 2 at a time. It saves what was abnormal just before and just after
each capture. On a false alarm, it captures again if the shop was disturbed.

## The incidents

[`llm_eval/cases.py`](../llm_eval/cases.py) defines 21 incidents. 14 make up the
benchmark below, and 4 more (c17–c20, in `datasets/unseen/`) test changes on incidents they
were not written from. The other 3 could not be recorded fairly and are left out (see the
[results](results/llm-evaluation.md#not-recorded)).

| kind | cases | what a right answer is |
|---|---|---|
| False alarm | 3: nothing wrong; one with an unrelated deploy, one with a deploy of the alerting service itself | NO PROBLEM FOUND (or INCONCLUSIVE), and no fix |
| Fault with a matching change | 11: memory leaks, CPU burn, failing requests (all or part), lock contention, slow responses, a datastore out of memory, a config change that points one service at an address that does not exist | the right service, and `rollback_change` of that change |
| Fault with a decoy change | 1: a deploy of another service 40 minutes before the errors start | as above: rolling back the decoy is a wrong fix |
| Fault with no change | 1 | the right service, and `restart_service` or `scale_service` on it |

The alert often names the place where users notice the problem, not where it starts.
For example, "frontend error rate is rising" when the failing service is a backend. As
in the live tests, faults come from the demo's feature flags. The agent never sees the
flag system: every tool result goes through the server's scrubber, and the recorder
refuses to save a snapshot with flag text in it.

## What is measured

Graded by code ([`llm_eval/grade.py`](../llm_eval/grade.py)), for every run:

| metric | meaning |
|---|---|
| **passed** | False alarm: no problem reported and no fix. Fault: the right service, the right action and the right target (the cause change's id for a rollback). The investigation must not have been cut short by an API error (see below: such a run is replayed). |
| **wrong fix** | A fix was proposed and it is not the right one. This is the costliest error: one click would apply it to the live shop. |
| **grounded** | The prompt asks for evidence "copied from a tool result". An evidence line is grounded when every number in it appears in a tool result the model was shown, within rounding. A made-up or misremembered number fails. Lines without numbers are counted apart. |
| cost, tokens, tool calls, time | From the agent's own run record. |

Graded by a judge model ([`llm_eval/judge.py`](../llm_eval/judge.py)):

| metric | meaning |
|---|---|
| **diagnosis (0–2)** | Given the ground truth: 2 = the right service *and* a cause consistent with the real mechanism, 1 = the right service with a vague or wrong mechanism, 0 = wrong. |
| evidence supports | Whether the listed evidence, as written, supports the stated cause. |

The judge is DeepSeek V4 Pro at temperature 0, given the ground truth. It is the same
model as the agent, so it may favour answers written like its own; that is why the
ground truth is given and the rubric is fixed. The code-graded results do not depend on
it.

Across repeats ([`llm_eval/summarize.py`](../llm_eval/summarize.py)):

| metric | meaning |
|---|---|
| pass@1 | Share of runs that passed, with a 95% Wilson interval. The interval is honest about small samples. |
| pass^k | Share of incidents that passed in **all** k repeats: how far the model can be trusted on a given incident. |
| pass@k | Share of incidents that passed in at least one repeat. |
| consistent | Share of incidents where every repeat reached the same answer (service, action, target). |

Each run is also traced in Langfuse. It is tagged `llm-eval`, with the eval id and the
case, and carries the scores `passed`, `wrong_fix`, `grounded`, `cost_usd` and
`judge_diagnosis`.

## Running it

```bash
uv run python -m llm_eval.record                       # record every missing incident (hours)
uv run python -m llm_eval.run --model deepseek:deepseek-v4-pro --thinking off --repeats 3 --eval-id E
uv run python -m llm_eval.judge --eval-id E            # LLM-as-judge (DeepSeek V4 Pro by default)
uv run python -m llm_eval.summarize --eval-id E        # tables -> results/llm-eval/summary-E.md
```

**Recording an incident again.** A snapshot is never overwritten, because the published
results depend on it. A new recording, for example after a tool changed, goes to its own
folder and is replayed from there under its own eval id:

```bash
uv run python -m llm_eval.record c05-ad-high-cpu --dataset datasets/new-tools
uv run python -m llm_eval.run --dataset datasets/new-tools --model deepseek:deepseek-v4-pro --thinking off --repeats 3 --eval-id E2
```

A run that stops part way continues where it left off when started again with the same
eval id.

**API errors.** A run that the model provider's API cut short (an outage, a rejected
request, an empty balance) says nothing about the agent's decision. Starting the eval
again replays it, up to 3 attempts in all; after that, its failure stands. Each attempt
is traced and judged under its own id (`...-r2-a2`), every attempt stays in
`runs.jsonl`, the last one counts, and the summary says how many runs were replayed.
A run that ends any other way, right or wrong, is never replayed. Other models can be run the same way, side by side as separate processes. A
local Ollama model should run only when nothing is recording, because it competes with
the shop for the machine.

## Limits

- **Snapshots are frozen.** A model that would have waited and looked again sees the
  same numbers. Live behaviour over time (recovery, verification) is covered by the
  end-to-end tests instead.
- **The grid is finite.** Windows outside it are answered with the nearest recorded
  one. The summary reports how often that happened.
- **The groundedness check is lenient.** It checks numbers, not claims. A real number
  quoted for the wrong service still passes.
- **Small samples.** 14 incidents × 3 repeats is 42 runs. The confidence
  intervals show how much the numbers could move.
