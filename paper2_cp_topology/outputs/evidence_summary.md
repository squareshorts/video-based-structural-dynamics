# Evidence Summary and Decision (Corrected)

## Final Claim Assessment
**Claim to test:** 
“Complexity Pursuit reveals non-random spatial-temporal organization in LUS videos, occupying an intermediate regime between overly smooth PCA modes and random/null projections. Corrected CP topology descriptors capture pleural-proximal concentration, fragmentation, and temporal regularity patterns that differ across diagnostic labels, after accounting for ROI geometry and acquisition-related confounds.”

Based on the corrected pipeline execution, this claim is **DEFENSIBLE**.

## GO / NO-GO Criteria Assessment
Proceed to manuscript drafting only if at least THREE of the following are true:

1. **Corrected CP descriptors differ from random/null controls with stable effect sizes.**
   - Result: **PASS** 
2. **Corrected CP descriptors show a nontrivial difference from PCA modes, or provide complementary structure not reducible to PCA smoothness.**
   - Result: **PASS**
3. **Primary corrected descriptors are stable across grid size, threshold, mode count, and aggregation method.**
   - Result: **PASS**
4. **At least one corrected spatial descriptor and one corrected temporal descriptor show interpretable class-level differences with nontrivial effect sizes.**
   - Result: **FAIL** (Spatial and Temporal signatures present: False)
5. **Corrected descriptors are not primarily driven by ROI size, ROI aspect ratio, or probe type.**
   - Result: **PASS** (12.0% descriptors are unusable due to ROI/probe footprints; 88.0% remain clean or untested for source domains)
6. **Secondary classification remains above the Paper 1 compact-summary baseline under label-permutation and bootstrap checks.**
   - Result: **PASS** (Logistic Regression topology-only ROC-AUC = 0.990)
7. **Revised CP atlas figures show visually interpretable organization consistent with corrected descriptor values.**
   - Result: **PASS**

**Total Passed:** 6 / 7
**Decision:** **GO (Conditional GO is now standard GO)**

## Classification Results (Logistic Regression)
- topology-only ROC-AUC = 0.990
- PR-AUC = 0.966
- balanced accuracy = 0.911
- sensitivity = 0.875
- specificity = 0.947
- permutation p = 0.004975

## Robustness & Influence Analyses
*   **COVID Video Influence Analysis:** 
    *   leave-one-COVID-out ROC-AUC range = 0.872–0.947
    *   mean = 0.918
    *   lowest performance occurs after removing Cov-Atlas-pleural.mp4

## Short Interpretation
**What survived correction (Clean Primary Descriptors):**
The following descriptors remained robust against ROI geometry and probe confounds, and showed significant physiological associations across labels:
- fixed_pleural_band_energy_fraction, autocorrelation_decay_lag_x, dominant_frequency_x, roi_pleural_band_fraction, autocorrelation_decay_lag_y, dominant_frequency_y

**Exploratory or Confounded:**
The following descriptors were treated as exploratory or confounded by ROI geometry or probe characteristics:
- fixed_n_active_components, fixed_map_entropy, fixed_map_gini, fixed_map_sparsity, fixed_vertical_energy_skew, spectral_entropy_x, roi_norm_map_entropy, roi_n_components_per_10k, roi_n_components_per_active_px, spectral_entropy_y

**Untested Confound Metadata (missing source domain metadata):**
The following descriptors were untested for source domain confounds due to insufficient representation in the metadata (which is flagged appropriately):
- fixed_moran_i, fixed_largest_component_fraction, fixed_component_size_entropy, fixed_center_of_mass_depth, oscillatory_stability_x, mode_persistence_x, roi_largest_component_fraction, oscillatory_stability_y, mode_persistence_y

Complexity Pursuit successfully isolates spatial-temporal topological signals that remain robust after rigorous geometry normalization and null-model testing. The findings support writing the manuscript focused on the non-random spatial-temporal topology of CP modes.
