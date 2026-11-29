# Robustness checks: blind cells and simpler reader tasks

## confirm_synthetic

### What the blind cells are

Two-sample test detects a difference (Holm p < 0.05) in 44/54 cells.

B3 (ConvNeXt-Tiny, native resolution) over all 54 cells: mean AUC 0.781 (B2 ResNet-18 0.778; B1* 0.789). B3 exceeds B1* by more than 0.05 in 0 cells.

| failure | plot | B1* AUC | B3 AUC [95% CI] | two-sample p (Holm) | earlier grade | final |
|---|---|---|---|---|---|---|
| overfitting | cm | 0.60 | 0.59 [0.54, 0.63] | 0.027 | robust | **weak signal** |
| overfitting | cm_norm | 0.60 | 0.60 [0.55, 0.65] | 0.027 | robust | **weak signal** |
| overfitting | roc | 0.64 | 0.62 [0.58, 0.67] | 0.027 | robust | **weak signal** |
| overfitting | pr | 0.62 | 0.65 [0.60, 0.69] | 0.027 | robust | **weak signal** |
| miscalibration | lc_loss | 0.65 | 0.69 [0.64, 0.74] | 0.027 | robust | **weak signal** |
| miscalibration | lc_acc | 0.49 | 0.50 [0.45, 0.55] | 1 | certified | **identical in tested pairs** |
| miscalibration | cm | 0.48 | 0.52 [0.48, 0.55] | 0.83 | certified | **identical in tested pairs** |
| miscalibration | cm_norm | 0.53 | 0.53 [0.48, 0.58] | 0.83 | certified | **identical in tested pairs** |
| miscalibration | roc | 0.52 | 0.50 [0.45, 0.54] | 1 | robust | **no difference detected** |
| miscalibration | pr | 0.52 | 0.49 [0.44, 0.54] | 1 | robust | **no difference detected** |
| class_imbalance | lc_loss | 0.50 | 0.53 [0.48, 0.57] | 1 | robust | **no difference detected** |
| class_imbalance | lc_acc | 0.59 | 0.58 [0.53, 0.63] | 1 | robust | **no difference detected** |
| class_imbalance | rel | 0.64 | 0.59 [0.55, 0.64] | 0.027 | robust | **weak signal** |
| distribution_shift | lc_loss | 0.51 | 0.49 [0.44, 0.54] | 1 | certified | **identical in tested pairs** |
| distribution_shift | lc_acc | 0.51 | 0.52 [0.47, 0.57] | 1 | certified | **identical in tested pairs** |

Final: 5 identical in tested pairs, 4 no difference detected, 6 weak signal

### Is the 7-way task too hard?

### Binary task: healthy or problem? (detection AUC per failure x plot cell, 30 cells; chance 0.5)

Reader and benchmark (B1*) are scored on the same held-out items of each cell. Cells above chance = 95% bootstrap CI above 0.5.

| reader | answered | mean AUC | cells above chance | best cell | benchmark mean AUC | overfitting | miscalibration | label_noise | class_imbalance | data_leakage | distribution_shift |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B-Instruct | 4500/4500 | 0.54 | 11/30 | distribution_shift on rel 0.71 | 0.80 | 0.56 | 0.51 | 0.55 | 0.51 | 0.53 | 0.57 |
| InternVL3-8B | 4196/4500 | 0.50 | 4/30 | overfitting on lc_loss 0.62 | 0.80 | 0.51 | 0.51 | 0.48 | 0.49 | 0.51 | 0.49 |
| llava-onevision-qwen2-7b-ov-hf | 4500/4500 | 0.52 | 7/30 | overfitting on rel 0.71 | 0.80 | 0.52 | 0.51 | 0.53 | 0.49 | 0.53 | 0.53 |
| Qwen2.5-VL-32B-Instruct-AWQ | 4500/4500 | 0.53 | 11/30 | class_imbalance on cm 0.80 | 0.80 | 0.54 | 0.51 | 0.48 | 0.55 | 0.57 | 0.55 |
| InternVL3-38B-AWQ | 4500/4500 | 0.52 | 10/30 | overfitting on lc_loss 0.86 | 0.80 | 0.55 | 0.50 | 0.54 | 0.52 | 0.47 | 0.52 |

### Two-alternative forced choice: which of two plots is the failing model? (chance 0.50)

Benchmark (B1*) on the same pairs: **0.79** (900 pairs).

| reader | answered | accuracy [95% CI] | picks A | best plot | per failure (accuracy) |
|---|---|---|---|---|---|
| Qwen2.5-VL-7B-Instruct | 900/900 | 0.51 [0.48, 0.55] | 9% | rel 0.55 | overfitting 0.57, miscalibration 0.47, label_noise 0.52, class_imbalance 0.47, data_leakage 0.51, distribution_shift 0.54 |
| InternVL3-8B | 898/900 | 0.53 [0.49, 0.56] | 16% | rel 0.58 | overfitting 0.53, miscalibration 0.51, label_noise 0.49, class_imbalance 0.52, data_leakage 0.62, distribution_shift 0.49 |
| llava-onevision-qwen2-7b-ov-hf | 900/900 | 0.53 [0.49, 0.56] | 49% | rel 0.56 | overfitting 0.54, miscalibration 0.52, label_noise 0.48, class_imbalance 0.52, data_leakage 0.58, distribution_shift 0.51 |
| Qwen2.5-VL-32B-Instruct-AWQ | 900/900 | 0.52 [0.49, 0.55] | 23% | rel 0.55 | overfitting 0.60, miscalibration 0.49, label_noise 0.49, class_imbalance 0.44, data_leakage 0.49, distribution_shift 0.61 |
| InternVL3-38B-AWQ | 900/900 | 0.58 [0.55, 0.61] | 48% | lc_loss 0.62 | overfitting 0.65, miscalibration 0.61, label_noise 0.53, class_imbalance 0.50, data_leakage 0.55, distribution_shift 0.62 |

## confirm_magic

### What the blind cells are

Two-sample test detects a difference (Holm p < 0.05) in 41/54 cells.

B3 (ConvNeXt-Tiny, native resolution) over all 54 cells: mean AUC 0.758 (B2 ResNet-18 0.760; B1* 0.783). B3 exceeds B1* by more than 0.05 in 0 cells.

| failure | plot | B1* AUC | B3 AUC [95% CI] | two-sample p (Holm) | earlier grade | final |
|---|---|---|---|---|---|---|
| overfitting | cm | 0.55 | 0.54 [0.49, 0.58] | 0.052 | robust | **no difference detected** |
| overfitting | cm_norm | 0.56 | 0.54 [0.49, 0.59] | 0.066 | robust | **no difference detected** |
| overfitting | roc | 0.53 | 0.55 [0.50, 0.60] | 0.429 | robust | **no difference detected** |
| overfitting | pr | 0.57 | 0.51 [0.46, 0.55] | 0.882 | robust | **no difference detected** |
| miscalibration | lc_loss | 0.58 | 0.59 [0.55, 0.64] | 1 | robust | **no difference detected** |
| miscalibration | lc_acc | 0.50 | 0.47 [0.42, 0.51] | 1 | certified | **identical in tested pairs** |
| miscalibration | cm | 0.54 | 0.50 [0.45, 0.55] | 0.605 | certified | **identical in tested pairs** |
| miscalibration | cm_norm | 0.51 | 0.50 [0.45, 0.55] | 1 | certified | **identical in tested pairs** |
| miscalibration | roc | 0.53 | 0.48 [0.42, 0.53] | 1 | certified | **identical in tested pairs** |
| miscalibration | pr | 0.53 | 0.48 [0.43, 0.52] | 0.912 | certified | **identical in tested pairs** |
| label_noise | lc_acc | 0.70 | 0.50 [0.45, 0.55] | 0.027 | borderline | **weak signal** |
| label_noise | cm | 0.64 | 0.64 [0.60, 0.68] | 0.027 | robust | **weak signal** |
| label_noise | cm_norm | 0.67 | 0.63 [0.59, 0.67] | 0.027 | borderline | **weak signal** |
| class_imbalance | lc_loss | 0.58 | 0.54 [0.49, 0.58] | 0.027 | robust | **weak signal** |
| distribution_shift | lc_loss | 0.50 | 0.52 [0.47, 0.57] | 1 | certified | **identical in tested pairs** |
| distribution_shift | lc_acc | 0.49 | 0.48 [0.44, 0.53] | 1 | certified | **identical in tested pairs** |
| distribution_shift | pr | 0.67 | 0.72 [0.68, 0.76] | 0.027 | borderline | **revised (B3 detects)** |

Final: 7 identical in tested pairs, 5 no difference detected, 1 revised (B3 detects), 4 weak signal

### Is the 7-way task too hard?

### Binary task: healthy or problem? (detection AUC per failure x plot cell, 30 cells; chance 0.5)

Reader and benchmark (B1*) are scored on the same held-out items of each cell. Cells above chance = 95% bootstrap CI above 0.5.

| reader | answered | mean AUC | cells above chance | best cell | benchmark mean AUC | overfitting | miscalibration | label_noise | class_imbalance | data_leakage | distribution_shift |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B-Instruct | 4500/4500 | 0.52 | 7/30 | overfitting on lc_loss 0.69 | 0.79 | 0.57 | 0.52 | 0.49 | 0.46 | 0.51 | 0.54 |
| InternVL3-8B | 4211/4500 | 0.50 | 2/30 | data_leakage on cm 0.59 | 0.79 | 0.53 | 0.50 | 0.48 | 0.50 | 0.52 | 0.50 |
| llava-onevision-qwen2-7b-ov-hf | 4500/4500 | 0.50 | 6/30 | distribution_shift on rel 0.67 | 0.79 | 0.48 | 0.50 | 0.54 | 0.49 | 0.46 | 0.53 |
| Qwen2.5-VL-32B-Instruct-AWQ | 4500/4500 | 0.52 | 3/30 | class_imbalance on cm 0.85 | 0.79 | 0.50 | 0.50 | 0.51 | 0.57 | 0.47 | 0.54 |
| InternVL3-38B-AWQ | 4500/4500 | 0.51 | 5/30 | overfitting on lc_loss 0.75 | 0.79 | 0.57 | 0.51 | 0.50 | 0.49 | 0.51 | 0.50 |

### Two-alternative forced choice: which of two plots is the failing model? (chance 0.50)

Benchmark (B1*) on the same pairs: **0.78** (900 pairs).

| reader | answered | accuracy [95% CI] | picks A | best plot | per failure (accuracy) |
|---|---|---|---|---|---|
| Qwen2.5-VL-7B-Instruct | 900/900 | 0.50 [0.47, 0.53] | 5% | rel 0.51 | overfitting 0.49, miscalibration 0.50, label_noise 0.51, class_imbalance 0.51, data_leakage 0.49, distribution_shift 0.50 |
| InternVL3-8B | 896/900 | 0.51 [0.47, 0.54] | 14% | rel 0.53 | overfitting 0.47, miscalibration 0.49, label_noise 0.49, class_imbalance 0.53, data_leakage 0.51, distribution_shift 0.55 |
| llava-onevision-qwen2-7b-ov-hf | 900/900 | 0.50 [0.47, 0.53] | 40% | cm 0.50 | overfitting 0.45, miscalibration 0.49, label_noise 0.47, class_imbalance 0.53, data_leakage 0.54, distribution_shift 0.51 |
| Qwen2.5-VL-32B-Instruct-AWQ | 900/900 | 0.51 [0.48, 0.55] | 18% | dist 0.58 | overfitting 0.53, miscalibration 0.57, label_noise 0.49, class_imbalance 0.49, data_leakage 0.49, distribution_shift 0.51 |
| InternVL3-38B-AWQ | 900/900 | 0.52 [0.49, 0.55] | 43% | roc 0.57 | overfitting 0.55, miscalibration 0.49, label_noise 0.51, class_imbalance 0.51, data_leakage 0.49, distribution_shift 0.57 |

