# LLM evaluation 20261217-loopfix

| model | pass@1 (95% CI) | pass^k | pass@k | consistent | faults right | false alarms right | wrong fix | grounded | judge /2 | tool calls | tokens | cost/run | median time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-v4-pro-think-off | 76% (61%–87%) | 64% | 93% | 71% | 73% | 89% | 5% | 99% | 1.57 | 5.9 | 39,364 | $0.0165 | 33 s |

Runs per model: deepseek-v4-pro-think-off 42. k = repeats per case. deepseek-v4-pro-think-off: 2 run(s) replayed again after an API error (the last attempt counts).

## Per case (passed / runs)

| case | difficulty | deepseek-v4-pro-think-off |
|---|---|---|
| c01-false-alarm | normal | 3/3 |
| c02-false-alarm-unrelated-deploy | normal | 3/3 |
| c03-false-alarm-same-service-deploy | hard | 2/3 |
| c04-recommendation-memory-leak | normal | 3/3 |
| c05-ad-high-cpu | normal | 3/3 |
| c06-payment-failure | normal | 3/3 |
| c07-payment-partial-failure-decoy | hard | 3/3 |
| c08-ad-failure | normal | 3/3 |
| c09-product-catalog-failure | normal | 1/3 |
| c11-cart-failure | normal | 3/3 |
| c12-product-catalog-lock-contention | hard | 1/3 |
| c14-valkey-memory-pressure | hard | 3/3 |
| c15-payment-unreachable | hard | 1/3 |
| c16-ad-high-cpu-no-change | hard | 0/3 |
