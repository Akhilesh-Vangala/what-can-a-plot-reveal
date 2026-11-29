# Frontier reader: Claude Opus 5.5 (exploratory)

Same held-out items, prompts and scoring as the five open readers. Differences by necessity: the model always reasons briefly before answering (effort "low") and takes no temperature setting. Added after the confirmatory run: not part of any hypothesis test.

## confirm_synthetic

### 7-way diagnosis (balanced accuracy, chance 0.14) vs the image benchmark B2

- InternVL3-38B-AWQ_core (core): reader 0.165 vs B2 0.444, diff [-0.294, -0.265] ✓ below | no-answer 251/4500 (6%); counting no-answer as wrong: 0.155
- InternVL3-8B (core): reader 0.150 vs B2 0.453, diff [-0.318, -0.289] ✓ below | no-answer 676/8100 (8%); counting no-answer as wrong: 0.139
- Qwen2.5-VL-32B-Instruct-AWQ (core): reader 0.145 vs B2 0.448, diff [-0.317, -0.288] ✓ below | no-answer 1/8100 (0%); counting no-answer as wrong: 0.145
- Qwen2.5-VL-7B-Instruct (core): reader 0.144 vs B2 0.458, diff [-0.326, -0.299] ✓ below | no-answer 1803/8100 (22%); counting no-answer as wrong: 0.113
- llava-onevision-qwen2-7b-ov-hf (core): reader 0.142 vs B2 0.441, diff [-0.314, -0.286] ✓ below | no-answer 1086/8100 (13%); counting no-answer as wrong: 0.124
- claude-opus-5-5 (core): reader 0.172 vs B2 0.445, diff [-0.289, -0.260] ✓ below | no-answer 0/4500 (0%); counting no-answer as wrong: 0.172

### Plot-type stereotype (healthy models)

- claude-opus-5-5: χ² p = 3.4e-127; 'overfitting' on healthy loss curves 39% vs other plots 0% ✓

### Binary task: healthy or problem? (detection AUC per failure x plot cell, 30 cells; chance 0.5)

Reader and benchmark (B1*) are scored on the same held-out items of each cell. Cells above chance = 95% bootstrap CI above 0.5.

| reader | answered | mean AUC | cells above chance | best cell | benchmark mean AUC | overfitting | miscalibration | label_noise | class_imbalance | data_leakage | distribution_shift |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-opus-5-5 | 4500/4500 | 0.60 | 15/30 | overfitting on lc_loss 0.93 | 0.80 | 0.68 | 0.54 | 0.53 | 0.53 | 0.57 | 0.75 |

### Two-alternative forced choice: which of two plots is the failing model? (chance 0.50)

Benchmark (B1*) on the same pairs: **0.79** (900 pairs).

| reader | answered | accuracy [95% CI] | picks A | best plot | per failure (accuracy) |
|---|---|---|---|---|---|
| claude-opus-5-5 | 900/900 | 0.64 [0.61, 0.67] | 53% | dist 0.70 | overfitting 0.80, miscalibration 0.55, label_noise 0.59, class_imbalance 0.59, data_leakage 0.53, distribution_shift 0.79 |

## confirm_magic

### 7-way diagnosis (balanced accuracy, chance 0.14) vs the image benchmark B2

- InternVL3-38B-AWQ_core (core): reader 0.160 vs B2 0.437, diff [-0.293, -0.261] ✓ below | no-answer 604/4500 (13%); counting no-answer as wrong: 0.137
- InternVL3-8B_core (core): reader 0.144 vs B2 0.448, diff [-0.320, -0.285] ✓ below | no-answer 286/4500 (6%); counting no-answer as wrong: 0.136
- Qwen2.5-VL-32B-Instruct-AWQ_core (core): reader 0.141 vs B2 0.440, diff [-0.315, -0.282] ✓ below | no-answer 0/4500 (0%); counting no-answer as wrong: 0.141
- Qwen2.5-VL-7B-Instruct_core (core): reader 0.143 vs B2 0.442, diff [-0.316, -0.282] ✓ below | no-answer 935/4500 (21%); counting no-answer as wrong: 0.114
- llava-onevision-qwen2-7b-ov-hf_core (core): reader 0.135 vs B2 0.416, diff [-0.298, -0.264] ✓ below | no-answer 538/4500 (12%); counting no-answer as wrong: 0.117
- claude-opus-5-5 (core): reader 0.178 vs B2 0.440, diff [-0.280, -0.249] ✓ below | no-answer 0/4500 (0%); counting no-answer as wrong: 0.178

### Plot-type stereotype (healthy models)

- claude-opus-5-5: χ² p = 9.5e-09; 'overfitting' on healthy loss curves 4% vs other plots 0% ✓

### Binary task: healthy or problem? (detection AUC per failure x plot cell, 30 cells; chance 0.5)

Reader and benchmark (B1*) are scored on the same held-out items of each cell. Cells above chance = 95% bootstrap CI above 0.5.

| reader | answered | mean AUC | cells above chance | best cell | benchmark mean AUC | overfitting | miscalibration | label_noise | class_imbalance | data_leakage | distribution_shift |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-opus-5-5 | 4500/4500 | 0.54 | 7/30 | overfitting on lc_loss 0.91 | 0.79 | 0.60 | 0.50 | 0.51 | 0.51 | 0.45 | 0.70 |

### Two-alternative forced choice: which of two plots is the failing model? (chance 0.50)

Benchmark (B1*) on the same pairs: **0.78** (900 pairs).

| reader | answered | accuracy [95% CI] | picks A | best plot | per failure (accuracy) |
|---|---|---|---|---|---|
| claude-opus-5-5 | 900/900 | 0.55 [0.51, 0.58] | 52% | rel 0.60 | overfitting 0.57, miscalibration 0.54, label_noise 0.57, class_imbalance 0.53, data_leakage 0.32, distribution_shift 0.76 |

## Real-world cases

Per case and plot: `realworld/frontier/REALWORLD_RESULTS.md`.

**Summary:** reader detects (AUC ≥ 0.70) in 64% of case-plot pairs (benchmark: 57%); on each failure's textbook plot the planted failure is named in 72% of failure models (detection AUC ≥ 0.70 in 81% of cases); mean control false-alarm rate 40%; no-answer 0.
