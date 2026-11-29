# Secondary analyses

### No-plot baseline — confirm_synthetic

| reader | answer unchanged by seeing the plot | no-plot balanced acc | with-plot balanced acc |
|---|---|---|---|
| InternVL3-38B-AWQ_core | (no no-plot items in this set) | | |
| InternVL3-8B | 26% | 0.143 | 0.147 |
| Qwen2.5-VL-32B-Instruct-AWQ | 52% | 0.143 | 0.145 |
| Qwen2.5-VL-7B-Instruct | 42% | 0.143 | 0.144 |
| llava-onevision-qwen2-7b-ov-hf | 23% | 0.143 | 0.145 |

### Over-claiming and hedging — confirm_synthetic

| reader | items | over-claim index | confident where benchmark uncertain | cannot-tell rate | hedging AUC |
|---|---|---|---|---|---|
| InternVL3-38B-AWQ_core | 4249 | +0.43 | 35% | 20% | 0.71 |
| InternVL3-8B | 12396 | +0.46 | 27% | 9% | 0.36 |
| Qwen2.5-VL-32B-Instruct-AWQ | 13497 | +0.44 | 29% | 60% | 0.63 |
| Qwen2.5-VL-7B-Instruct | 10523 | +0.23 | 23% | 24% | 0.65 |
| llava-onevision-qwen2-7b-ov-hf | 11697 | +0.24 | 4% | 13% | 0.39 |

### Regression of reader correctness (logistic GEE, clustered by model run) — confirm_synthetic

52,362 reader answers, 1,765 model runs, 5 readers; within-run correlation -0.02. Log-odds of a correct answer; reference = loss curves, healthy model, first reader.

| term | log-odds | SE | 95% CI excludes 0 |
|---|---|---|---|
| Intercept | -0.50 | 0.05 | yes |
| C(plot)[T.cm] | +0.33 | 0.09 | yes |
| C(plot)[T.cm_norm] | +0.40 | 0.10 | yes |
| C(plot)[T.dist] | -0.34 | 0.07 | yes |
| C(plot)[T.lc_acc] | -0.13 | 0.02 | yes |
| C(plot)[T.pr] | +0.08 | 0.08 | no |
| C(plot)[T.rel] | -0.09 | 0.09 | no |
| C(plot)[T.rel_n] | +0.02 | 0.09 | no |
| C(plot)[T.roc] | +0.28 | 0.08 | yes |
| C(failure)[T.class_imbalance] | -2.28 | 0.04 | yes |
| C(failure)[T.data_leakage] | never correct (no estimate) | — | — |
| C(failure)[T.distribution_shift] | -1.89 | 0.03 | yes |
| C(failure)[T.label_noise] | -1.48 | 0.02 | yes |
| C(failure)[T.miscalibration] | -0.26 | 0.02 | yes |
| C(failure)[T.overfitting] | +0.09 | 0.01 | yes |
| C(reader)[T.InternVL3-8B] | -0.57 | 0.07 | yes |
| C(reader)[T.Qwen2.5-VL-32B-Instruct-AWQ] | -0.45 | 0.04 | yes |
| C(reader)[T.Qwen2.5-VL-7B-Instruct] | -0.21 | 0.04 | yes |
| C(reader)[T.llava-onevision-qwen2-7b-ov-hf] | -0.53 | 0.06 | yes |

### Mixed-effects logistic regression (lme4) — confirm_synthetic

correct ~ plot + failure + (1 | run) + (1 | reader); same 52,362 answers. Random-intercept SD: run 0.00, reader 0.25. Conditional log-odds; reference = loss curves, healthy model. Plot x failure interaction: χ²(48) = 15585.3, p < 0.001.

| term | log-odds | SE | 95% CI excludes 0 |
|---|---|---|---|
| (Intercept) | -0.79 | 0.12 | yes |
| plotcm | +0.32 | 0.05 | yes |
| plotcm_norm | +0.39 | 0.05 | yes |
| plotdist | -0.34 | 0.06 | yes |
| plotlc_acc | -0.13 | 0.05 | yes |
| plotpr | +0.08 | 0.05 | no |
| plotrel | -0.09 | 0.05 | no |
| plotrel_n | +0.02 | 0.05 | no |
| plotroc | +0.30 | 0.05 | yes |
| failureclass_imbalance | -2.32 | 0.06 | yes |
| failuredata_leakage | never correct (no estimate) | — | — |
| failuredistribution_shift | -2.04 | 0.06 | yes |
| failurelabel_noise | -1.60 | 0.05 | yes |
| failuremiscalibration | -0.36 | 0.04 | yes |
| failureoverfitting | +0.01 | 0.03 | no |

### Mixed-effects logistic regression with intervention condition (lme4) — confirm_synthetic

correct ~ plot + failure + condition + (1 | run) + (1 | reader) on the intervention items, each answered plain, with a badge, with a companion plot, and with both: 26,427 answers, 4 readers. Random-intercept SD: run 0.00, reader 0.23; reference condition = plain.

| term | log-odds | SE | 95% CI excludes 0 |
|---|---|---|---|
| (Intercept) | -1.18 | 0.13 | yes |
| plotcm | +0.37 | 0.06 | yes |
| plotdist | -0.16 | 0.06 | yes |
| plotrel | +0.02 | 0.06 | no |
| plotroc | +0.55 | 0.06 | yes |
| failureclass_imbalance | -1.47 | 0.07 | yes |
| failuredata_leakage | -5.45 | 0.45 | yes |
| failuredistribution_shift | -2.33 | 0.10 | yes |
| failurelabel_noise | -1.99 | 0.09 | yes |
| failuremiscalibration | -0.90 | 0.06 | yes |
| failureoverfitting | +0.94 | 0.05 | yes |
| conditionbadge | +0.16 | 0.06 | yes |
| conditionbadge_companion | -0.12 | 0.06 | yes |
| conditioncompanion | -0.12 | 0.06 | yes |

### No-plot baseline — confirm_magic

| reader | answer unchanged by seeing the plot | no-plot balanced acc | with-plot balanced acc |
|---|---|---|---|
| InternVL3-38B-AWQ_core | (no no-plot items in this set) | | |
| InternVL3-8B_core | (no no-plot items in this set) | | |
| Qwen2.5-VL-32B-Instruct-AWQ_core | (no no-plot items in this set) | | |
| Qwen2.5-VL-7B-Instruct_core | (no no-plot items in this set) | | |
| llava-onevision-qwen2-7b-ov-hf_core | (no no-plot items in this set) | | |

### Over-claiming and hedging — confirm_magic

| reader | items | over-claim index | confident where benchmark uncertain | cannot-tell rate | hedging AUC |
|---|---|---|---|---|---|
| InternVL3-38B-AWQ_core | 3896 | +0.36 | 32% | 20% | 0.64 |
| InternVL3-8B_core | 4214 | +0.38 | 17% | 6% | 0.26 |
| Qwen2.5-VL-32B-Instruct-AWQ_core | 4500 | +0.44 | 27% | 58% | 0.62 |
| Qwen2.5-VL-7B-Instruct_core | 3565 | +0.15 | 13% | 22% | 0.61 |
| llava-onevision-qwen2-7b-ov-hf_core | 3962 | +0.20 | 0% | 12% | 0.31 |

### Regression of reader correctness (logistic GEE, clustered by model run) — confirm_magic

20,137 reader answers, 900 model runs, 5 readers; within-run correlation -0.04. Log-odds of a correct answer; reference = loss curves, healthy model, first reader.

| term | log-odds | SE | 95% CI excludes 0 |
|---|---|---|---|
| Intercept | -0.42 | 0.05 | yes |
| C(plot)[T.cm] | +0.68 | 0.11 | yes |
| C(plot)[T.dist] | -0.62 | 0.10 | yes |
| C(plot)[T.rel] | +0.15 | 0.11 | no |
| C(plot)[T.roc] | +0.65 | 0.09 | yes |
| C(failure)[T.class_imbalance] | -2.86 | 0.09 | yes |
| C(failure)[T.data_leakage] | never correct (no estimate) | — | — |
| C(failure)[T.distribution_shift] | -1.90 | 0.08 | yes |
| C(failure)[T.label_noise] | -2.12 | 0.01 | yes |
| C(failure)[T.miscalibration] | -0.05 | 0.02 | yes |
| C(failure)[T.overfitting] | +0.03 | 0.02 | no |
| C(reader)[T.InternVL3-8B] | -1.23 | 0.11 | yes |
| C(reader)[T.Qwen2.5-VL-32B-Instruct-AWQ] | -0.71 | 0.05 | yes |
| C(reader)[T.Qwen2.5-VL-7B-Instruct] | -0.19 | 0.05 | yes |
| C(reader)[T.llava-onevision-qwen2-7b-ov-hf] | -0.96 | 0.08 | yes |

### Mixed-effects logistic regression (lme4) — confirm_magic

correct ~ plot + failure + (1 | run) + (1 | reader); same 20,137 answers. Random-intercept SD: run 0.00, reader 0.47. Conditional log-odds; reference = loss curves, healthy model. Plot x failure interaction: χ²(24) = 5078.5, p < 0.001.

| term | log-odds | SE | 95% CI excludes 0 |
|---|---|---|---|
| (Intercept) | -0.95 | 0.21 | yes |
| plotcm | +0.68 | 0.06 | yes |
| plotdist | -0.62 | 0.07 | yes |
| plotrel | +0.16 | 0.06 | yes |
| plotroc | +0.66 | 0.06 | yes |
| failureclass_imbalance | -2.89 | 0.13 | yes |
| failuredata_leakage | never correct (no estimate) | — | — |
| failuredistribution_shift | -2.36 | 0.10 | yes |
| failurelabel_noise | -2.44 | 0.11 | yes |
| failuremiscalibration | -0.31 | 0.06 | yes |
| failureoverfitting | -0.14 | 0.06 | yes |

