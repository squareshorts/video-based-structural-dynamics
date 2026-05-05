# Validation Summary

- Dataset: 46 aggregated videos
- Best binary benchmark: `logistic_regression` with mean ROC-AUC 0.769
- Best multiclass benchmark: `gradient_boosting` with mean macro-F1 0.457
- Best binary ablation: `mean_strain` with mean ROC-AUC 0.749
- Best multiclass ablation: `all_three_plus_probe` with mean macro-F1 0.433

## Primary Validation

- Binary repeated CV ROC-AUC: 0.676 [0.000, 1.000]
- Multiclass repeated CV macro-F1: 0.425 [0.221, 0.634]
- Binary LOOCV F1: 0.043
- Multiclass LOOCV macro-F1: 0.565

## Probe Sensitivity Check

- Binary repeated CV ROC-AUC with probe included: 0.706
- Multiclass repeated CV macro-F1 with probe included: 0.433

