# Paper 2: CP Topology Evidence Summary

## 1. CP Specificity vs Controls
Moran's I differences (CP vs. Control):
- **pca**: Median Diff = -0.1208, p = 1.22e-12
- **temporal_perm**: Median Diff = 0.0000, p = 9.81e-01
- **spatial_shuffle**: Median Diff = 0.7388, p = 2.84e-14
- **random_proj**: Median Diff = 0.1731, p = 1.56e-12
- **temporal_perm (Coherence)**: Median Diff = 0.0590, p = 2.84e-14

**Criterion 1 Passed:** True

## 2. Stability
- Moran's I at K=3: 0.7430
- Moran's I at K=5: 0.7046
- Relative Difference: 5.4%

**Criterion 2 Passed:** True

## 3. Classification Utility
- Motion Only ROC-AUC: 0.684
- Topology Only ROC-AUC: 0.943
- Combined ROC-AUC: 0.943

**Criterion 3 Passed:** True

## 4. Final Decision
**Decision:** GO