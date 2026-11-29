# Prompt variants (exploratory control)

Paraphrased question and describe-first prompt on the models and plots of the few-shot and values-as-text controls (healthy + strongest severity; loss curves, reliability diagram, confusion matrix). Balanced 7-way accuracy, chance 0.14; B2 = image benchmark on the same items.

## paraphrase

- InternVL3-8B_variants (paraphrase): reader 0.143 vs B2 0.449, diff [-0.332, -0.281] ✓ below | no-answer 0/1200 (0%); counting no-answer as wrong: 0.143
- Qwen2.5-VL-32B-Instruct-AWQ_variants (paraphrase): reader 0.153 vs B2 0.449, diff [-0.325, -0.268] ✓ below | no-answer 0/1200 (0%); counting no-answer as wrong: 0.153
- Qwen2.5-VL-7B-Instruct_variants (paraphrase): reader 0.141 vs B2 0.449, diff [-0.334, -0.283] ✓ below | no-answer 0/1200 (0%); counting no-answer as wrong: 0.141

| reader | variant: answered | variant | plain prompt, same items |
|---|---|---|---|
| InternVL3-8B | 1200/1200 | 0.143 | 0.143 (760 items) |
| Qwen2.5-VL-32B-Instruct-AWQ | 1200/1200 | 0.153 | 0.156 (762 items) |
| Qwen2.5-VL-7B-Instruct | 1200/1200 | 0.141 | 0.143 (485 items) |

## describe-first

- InternVL3-8B_variants (describe_first): reader 0.136 vs B2 0.450, diff [-0.341, -0.284] ✓ below | no-answer 12/1200 (1%); counting no-answer as wrong: 0.135
- Qwen2.5-VL-32B-Instruct-AWQ_describe1500_variants (describe_first): reader 0.143 vs B2 0.454, diff [-0.345, -0.284] ✓ below | no-answer 0/1013 (0%); counting no-answer as wrong: 0.143
- Qwen2.5-VL-32B-Instruct-AWQ_variants (describe_first): reader 0.188 vs B2 0.406, diff [-0.295, -0.140] ✓ below | no-answer 1013/1200 (84%); counting no-answer as wrong: 0.032
- Qwen2.5-VL-7B-Instruct_variants (describe_first): reader 0.171 vs B2 0.450, diff [-0.310, -0.248] ✓ below | no-answer 15/1200 (1%); counting no-answer as wrong: 0.169

| reader | variant: answered | variant | plain prompt, same items |
|---|---|---|---|
| InternVL3-8B | 1188/1200 | 0.136 | 0.143 (760 items) |
| Qwen2.5-VL-32B-Instruct-AWQ_describe1500 | 1013/1013 | 0.143 | 0.150 (650 items) |
| Qwen2.5-VL-32B-Instruct-AWQ | 187/1200 | 0.188 | 0.156 (762 items) |
| Qwen2.5-VL-7B-Instruct | 1185/1200 | 0.171 | 0.143 (485 items) |

