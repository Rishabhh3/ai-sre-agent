# LLM evaluation smoke

| model | pass@1 (95% CI) | pass^k | pass@k | consistent | faults right | false alarms right | wrong fix | grounded | judge /2 | tool calls | tokens | cost/run | median time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-v4-pro-think-off | 100% (21%–100%) | 100% | 100% | 100% | – | 100% | 0% | 50% | – | 2.0 | 15,335 | $0.0041 | 13 s |

Runs per model: deepseek-v4-pro-think-off 1. k = repeats per case.

## Per case (passed / runs)

| case | difficulty | deepseek-v4-pro-think-off |
|---|---|---|
| c01-false-alarm | normal | 1/1 |
