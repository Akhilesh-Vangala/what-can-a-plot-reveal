# Does the plot guide hold on real failures?

The guide is built from synthetic and MagicTelescope models only. Here its advice is checked on the 26 verified real-world failures (17 datasets), with the synthetic-trained benchmark applied unchanged to the real plots (see `guide_check.py`). No participants; this is a check of the recommendations, not of how people use them.

## Summary

- **Recommended plot:** for the 21 cases whose failure has a diagnosing plot, the recommended plot detects the real failure and names it in 13 of 21 (proportion-based marks: 13 of 21).
- **"Cannot show" plots:** 2 of 70 case-plot pairs name the real failure; 15 of 70 still detect that something differs (the real mechanisms are compound, e.g. oversampling also changes the loss curves), but never which failure.
- **Usual dashboard** (loss curves + confusion matrix + ROC): detects and names the failure in 14 of 21 of the same cases. The guide predicts that the dashboard misses only miscalibration; on the 5 real miscalibration cases it names it in 1 of 5, although it shows that something changed (oversampling also moves predicted classes).
- Miscalibration has no diagnosing plot in the guide; the guide points to the strongest detector instead (judged on detection only in the table).

## Per case

| case | failure | guide recommends | holds? | AI readers that name it (of 5) | usual dashboard, best plot |
|---|---|---|---|---|---|
| elec_shift | distribution shift | reliability diagram + bin sizes: AUC 1.00, names 90% | yes | 0 | ROC curve: AUC 0.98, names 80% |
| bank_shift | distribution shift | reliability diagram + bin sizes: AUC 0.98, names 85% | yes | 0 | ROC curve: AUC 1.00, names 100% |
| mammo_imb | class imbalance | confusion matrix: AUC 1.00, names 100% | yes | 1 | confusion matrix: AUC 1.00, names 100% |
| ozone_imb | class imbalance | confusion matrix: AUC 1.00, names 100% | yes | 0 | confusion matrix: AUC 1.00, names 100% |
| pc1_imb | class imbalance | confusion matrix: AUC 1.00, names 100% | yes | 0 | confusion matrix: AUC 1.00, names 100% |
| kc1_miscal | miscalibration | reliability diagram + bin sizes: AUC 0.78, names 0% (detector) | detects | 0 | loss curves: AUC 1.00, names 0% |
| bank_miscal | miscalibration | reliability diagram + bin sizes: AUC 0.75, names 0% (detector) | detects | 0 | confusion matrix: AUC 0.95, names 0% |
| ozone_leak | data leakage | precision-recall curve: AUC 0.53, names 65% | no | 0 | confusion matrix: AUC 1.00, names 100% |
| elec_overfit | overfitting | loss curves: AUC 0.97, names 90% | yes | 1 | loss curves: AUC 0.97, names 90% |
| diabetes_overfit | overfitting | loss curves: AUC 0.95, names 90% | yes | 0 | loss curves: AUC 0.95, names 90% |
| eeg_shift | distribution shift | reliability diagram + bin sizes: AUC 1.00, names 100% | yes | 0 | confusion matrix: AUC 1.00, names 100% |
| airlines_shift | distribution shift | reliability diagram + bin sizes: AUC 0.27, names 90% | no | 0 | confusion matrix: AUC 0.82, names 100% |
| covtype_shift | distribution shift | reliability diagram + bin sizes: AUC 1.00, names 50% | yes | 0 | ROC curve: AUC 1.00, names 100% |
| wilt_imb | class imbalance | confusion matrix: AUC 1.00, names 100% | yes | 0 | confusion matrix: AUC 1.00, names 100% |
| coil_imb | class imbalance | confusion matrix: AUC 1.00, names 100% | yes | 0 | confusion matrix: AUC 1.00, names 100% |
| pc4_imb | class imbalance | confusion matrix: AUC 1.00, names 100% | yes | 0 | confusion matrix: AUC 1.00, names 100% |
| mammo_miscal | miscalibration | reliability diagram + bin sizes: AUC 0.94, names 0% (detector) | detects | 0 | ROC curve: AUC 0.50, names 5% |
| ozone_miscal | miscalibration | reliability diagram + bin sizes: AUC 0.99, names 0% (detector) | detects | 0 | loss curves: AUC 0.87, names 5% |
| coil_miscal | miscalibration | reliability diagram + bin sizes: AUC 0.70, names 0% (detector) | no | 0 | loss curves: AUC 0.92, names 80% |
| pc1_leak | data leakage | precision-recall curve: AUC 0.47, names 10% | no | 0 | ROC curve: AUC 0.98, names 0% |
| kc1_leak | data leakage | precision-recall curve: AUC 0.00, names 0% | no | 0 | ROC curve: AUC 0.89, names 0% |
| pc4_leak | data leakage | precision-recall curve: AUC 0.76, names 70% | yes | 0 | loss curves: AUC 0.12, names 15% |
| creditg_overfit | overfitting | loss curves: AUC 1.00, names 0% | no | 0 | loss curves: AUC 1.00, names 0% |
| blood_overfit | overfitting | loss curves: AUC 1.00, names 0% | no | 0 | loss curves: AUC 1.00, names 0% |
| qsar_overfit | overfitting | loss curves: AUC 1.00, names 5% | no | 0 | loss curves: AUC 1.00, names 5% |
| spam_overfit | overfitting | loss curves: AUC 0.45, names 0% | no | 0 | ROC curve: AUC 0.66, names 5% |

## "Cannot show" plots on real failures

| case | plot | AUC | names |
|---|---|---|---|
| elec_shift | loss curves | 0.42 | 0% |
| elec_shift | accuracy curves | 0.50 | 0% |
| bank_shift | loss curves | 0.38 | 0% |
| bank_shift | accuracy curves | 1.00 | 0% |
| mammo_imb | loss curves | 0.92 | 10% |
| ozone_imb | loss curves | 0.60 | 10% |
| pc1_imb | loss curves | 0.98 | 40% |
| kc1_miscal | loss curves | 1.00 | 0% |
| kc1_miscal | accuracy curves | 0.93 | 0% |
| kc1_miscal | confusion matrix | 1.00 | 0% |
| kc1_miscal | confusion matrix (row %) | 0.44 | 0% |
| kc1_miscal | ROC curve | 0.24 | 0% |
| kc1_miscal | precision-recall curve | 0.52 | 0% |
| bank_miscal | loss curves | 0.41 | 0% |
| bank_miscal | accuracy curves | 0.73 | 5% |
| bank_miscal | confusion matrix | 0.95 | 0% |
| bank_miscal | confusion matrix (row %) | 0.24 | 0% |
| bank_miscal | ROC curve | 0.63 | 0% |
| bank_miscal | precision-recall curve | 0.40 | 0% |
| elec_overfit | confusion matrix | 0.44 | 0% |
| elec_overfit | confusion matrix (row %) | 0.42 | 0% |
| elec_overfit | ROC curve | 0.52 | 0% |
| elec_overfit | precision-recall curve | 0.51 | 0% |
| diabetes_overfit | confusion matrix | 0.69 | 0% |
| diabetes_overfit | confusion matrix (row %) | 0.67 | 0% |
| diabetes_overfit | ROC curve | 0.54 | 0% |
| diabetes_overfit | precision-recall curve | 0.56 | 0% |
| eeg_shift | loss curves | 0.27 | 0% |
| eeg_shift | accuracy curves | 0.54 | 15% |
| airlines_shift | loss curves | 0.42 | 0% |
| airlines_shift | accuracy curves | 0.14 | 15% |
| covtype_shift | loss curves | 0.49 | 0% |
| covtype_shift | accuracy curves | 0.76 | 5% |
| wilt_imb | loss curves | 0.92 | 15% |
| coil_imb | loss curves | 0.33 | 70% |
| pc4_imb | loss curves | 0.64 | 15% |
| mammo_miscal | loss curves | 0.10 | 0% |
| mammo_miscal | accuracy curves | 0.35 | 0% |
| mammo_miscal | confusion matrix | 0.76 | 0% |
| mammo_miscal | confusion matrix (row %) | 0.00 | 0% |
| mammo_miscal | ROC curve | 0.50 | 5% |
| mammo_miscal | precision-recall curve | 0.53 | 0% |
| ozone_miscal | loss curves | 0.87 | 5% |
| ozone_miscal | accuracy curves | 0.73 | 5% |
| ozone_miscal | confusion matrix | 0.30 | 0% |
| ozone_miscal | confusion matrix (row %) | 0.22 | 0% |
| ozone_miscal | ROC curve | 0.57 | 0% |
| ozone_miscal | precision-recall curve | 0.45 | 0% |
| coil_miscal | loss curves | 0.92 | 80% |
| coil_miscal | accuracy curves | 0.69 | 35% |
| coil_miscal | confusion matrix | 0.98 | 0% |
| coil_miscal | confusion matrix (row %) | 0.46 | 0% |
| coil_miscal | ROC curve | 0.51 | 0% |
| coil_miscal | precision-recall curve | 0.54 | 0% |
| creditg_overfit | confusion matrix | 0.17 | 0% |
| creditg_overfit | confusion matrix (row %) | 0.09 | 0% |
| creditg_overfit | ROC curve | 0.40 | 0% |
| creditg_overfit | precision-recall curve | 0.55 | 0% |
| blood_overfit | confusion matrix | 0.27 | 0% |
| blood_overfit | confusion matrix (row %) | 0.10 | 0% |
| blood_overfit | ROC curve | 0.39 | 0% |
| blood_overfit | precision-recall curve | 0.39 | 0% |
| qsar_overfit | confusion matrix | 0.48 | 0% |
| qsar_overfit | confusion matrix (row %) | 0.46 | 0% |
| qsar_overfit | ROC curve | 0.60 | 5% |
| qsar_overfit | precision-recall curve | 0.57 | 0% |
| spam_overfit | confusion matrix | 0.70 | 0% |
| spam_overfit | confusion matrix (row %) | 0.70 | 0% |
| spam_overfit | ROC curve | 0.66 | 5% |
| spam_overfit | precision-recall curve | 0.60 | 0% |
