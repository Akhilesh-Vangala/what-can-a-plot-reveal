# Real-world check: cases and verification

| case | dataset | failure | mechanism | statistic | failure | control | verified |
|---|---|---|---|---|---|---|---|
| elec_shift | electricity | distribution_shift | train on the earliest half of the dates, test on the latest quarter | val_minus_test_acc | 0.085 | 0.007 | yes |
| bank_shift | bank-marketing | distribution_shift | rows are in time order: train on the first half, test on the last quarter | val_minus_test_acc | 0.225 | 0.004 | yes |
| mammo_imb | mammography | class_imbalance | natural 2.3% positive rate | pos_rate | 0.023 | 0.500 | yes |
| ozone_imb | ozone-level-8hr | class_imbalance | natural 6.3% positive rate | pos_rate | 0.063 | 0.516 | yes |
| pc1_imb | pc1 | class_imbalance | natural 6.9% positive rate (software defects) | pos_rate | 0.074 | 0.489 | yes |
| kc1_miscal | kc1 | miscalibration | minority class oversampled to 50% in training only | ece_excess | 0.180 | 0.012 | yes |
| bank_miscal | bank-marketing | miscalibration | minority class oversampled to 50% in training only | ece_excess | 0.114 | 0.005 | yes |
| ozone_leak | ozone-level-8hr | data_leakage | minority oversampled BEFORE the train/val/test split | test_minus_deploy_auc | 0.081 | 0.025 | yes |
| madelon_leak | madelon | data_leakage | top-20 features selected on ALL data (incl. test) before splitting | test_minus_deploy_auc | 0.012 | -0.003 | NO |
| elec_overfit | electricity | overfitting | 256-unit network, no regularization, 300 training rows | val_loss_rise | 0.951 | 0.000 | yes |
| diabetes_overfit | diabetes | overfitting | 256-unit network, no regularization, 400 training rows | val_loss_rise | 1.100 | 0.000 | yes |
| eeg_shift | eeg-eye-state | distribution_shift | one continuous EEG recording in time order: train on the first half, test on the last quarter | val_minus_test_acc | 0.426 | -0.004 | yes |
| airlines_shift | airlines | distribution_shift | flights in date order (about one month): train on the first half, test on the last quarter | val_minus_test_acc | 0.088 | 0.005 | yes |
| ozone_shift | ozone-level-8hr | distribution_shift | days in date order (1998-2004): train on the first half, test on the last quarter | val_minus_test_acc | -0.016 | 0.005 | NO |
| covtype_shift | covertype | distribution_shift | trained in one wilderness area (Rawah), deployed in another (Comanche Peak) | val_minus_test_acc | 0.175 | 0.006 | yes |
| wilt_imb | wilt | class_imbalance | natural 5.4% positive rate (diseased trees) | pos_rate | 0.055 | 0.500 | yes |
| coil_imb | coil2000 | class_imbalance | natural 6.0% positive rate (caravan insurance holders) | pos_rate | 0.060 | 0.507 | yes |
| pc4_imb | pc4 | class_imbalance | natural 12.2% positive rate (software defects) | pos_rate | 0.119 | 0.505 | yes |
| mammo_miscal | mammography | miscalibration | minority class oversampled to 50% in training only | ece_excess | 0.088 | 0.001 | yes |
| ozone_miscal | ozone-level-8hr | miscalibration | minority class oversampled to 50% in training only | ece_excess | 0.048 | 0.011 | yes |
| wilt_miscal | wilt | miscalibration | minority class oversampled to 50% in training only | ece_excess | 0.024 | 0.004 | NO |
| coil_miscal | coil2000 | miscalibration | minority class oversampled to 50% in training only | ece_excess | 0.098 | 0.052 | yes |
| mammo_leak | mammography | data_leakage | minority oversampled BEFORE the train/val/test split | test_minus_deploy_auc | -0.003 | -0.033 | NO |
| pc1_leak | pc1 | data_leakage | minority oversampled BEFORE the train/val/test split | test_minus_deploy_auc | 0.084 | -0.002 | yes |
| kc1_leak | kc1 | data_leakage | minority oversampled BEFORE the train/val/test split | test_minus_deploy_auc | 0.032 | -0.004 | yes |
| wilt_leak | wilt | data_leakage | minority oversampled BEFORE the train/val/test split | test_minus_deploy_auc | 0.000 | -0.001 | NO |
| pc4_leak | pc4 | data_leakage | minority oversampled BEFORE the train/val/test split | test_minus_deploy_auc | 0.050 | 0.019 | yes |
| creditg_overfit | credit-g | overfitting | 256-unit network, no regularization, 400 training rows | val_loss_rise | 1.413 | 0.003 | yes |
| blood_overfit | blood-transfusion-service-center | overfitting | 256-unit network, no regularization, 400 training rows | val_loss_rise | 0.132 | 0.000 | yes |
| qsar_overfit | qsar-biodeg | overfitting | 256-unit network, no regularization, 400 training rows | val_loss_rise | 0.704 | 0.000 | yes |
| spam_overfit | spambase | overfitting | 256-unit network, no regularization, 400 training rows | val_loss_rise | 0.654 | 0.000 | yes |

26/31 cases verified; 9360 reader items.
