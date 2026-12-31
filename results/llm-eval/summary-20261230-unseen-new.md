# LLM evaluation 20261230-unseen-new

| model | pass@1 (95% CI) | pass^k | pass@k | consistent | faults right | false alarms right | wrong fix | grounded | judge /2 | tool calls | tokens | cost/run | median time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-v4-pro-think-off | 100% (76%–100%) | 100% | 100% | 75% | 100% | 100% | 0% | 100% | 2.00 | 4.5 | 32,279 | $0.0126 | 21 s |

Runs per model: deepseek-v4-pro-think-off 12. k = repeats per case.

## Per case (passed / runs)

| case | difficulty | deepseek-v4-pro-think-off |
|---|---|---|
| c17-recommendation-memory-leak-no-change | hard | 3/3 |
| c18-payment-failure-no-change | hard | 3/3 |
| c19-false-alarm-two-changes | hard | 3/3 |
| c20-ad-gc-no-change | hard | 3/3 |
