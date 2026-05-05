# Submission Reproducibility Checklist

Run all notebook-free artifacts:

```bash
python run_all.py
```

or:

```bash
make reproduce
```

## Mapping From Submission Requirement to Script

| Requirement | Script / artifact |
| --- | --- |
| Single reproducibility entry point | `run_all.py`; `Makefile` target `reproduce` |
| Dataset manifest with URLs, labels, probe, domain, exam ID, video metadata, inclusion status, checksum | `scripts/build_dataset_manifest.py`; output `dataset_manifest_audit.csv` |
| Compact CP biomarkers from raw videos | `scripts/run_pipeline.py`, called by `run_all.py` |
| Expanded raw-video features: appearance, motion, structural, temporal consistency, probe metadata | `scripts/run_structural_argument_suite.py`, called by `run_all.py` |
| Feature-family dictionary | `scripts/build_feature_dictionary.py`; outputs `feature_family_dictionary.csv/.json` |
| Kruskal-Wallis and pairwise Mann-Whitney U tests | `scripts/run_statistical_tests.py` |
| Binary and multiclass logistic-regression evaluation, bootstrap metrics, classwise metrics, ROC/PR/Brier, confidence intervals | `scripts/run_posthoc_clinical_validations.py` |
| Calibration, ECE/MCE, recalibration, calibration plots, probe-specific thresholds | `scripts/run_posthoc_clinical_validations.py` |
| Decision-curve analysis and manuscript decision-curve figure | `scripts/run_posthoc_clinical_validations.py`; output `posthoc_decision_curve_*.csv`; `scripts/regenerate_overleaf_figures.py`; output `fig_decision_curve.png` |
| Probe-transfer results | `scripts/run_posthoc_clinical_validations.py`; outputs `posthoc_probe_transfer_*.csv` |
| Pooled source-domain holdout, including `pooled_tiny`, `avi`, `combatting`, `h1n1`, `liftl`, `prospective`, `reg_image` | `scripts/run_posthoc_clinical_validations.py`; outputs `posthoc_source_failure_pooled_summary_*.csv` |
| Viral-collapse LOOCV probabilities and Table V fields | `scripts/run_posthoc_clinical_validations.py`; outputs `posthoc_multiclass_probabilities_*.csv` and `posthoc_viral_collapse_*.csv` |
| Class-weighted multiclass rerun | `scripts/run_posthoc_clinical_validations.py`; output `posthoc_class_weighted_multiclass_*.csv` |
| Permutation-test p-values and null distributions | `scripts/run_posthoc_clinical_validations.py`; outputs `posthoc_final_model_permutation_*.csv` and `posthoc_final_model_permutation_null_*.csv` |
| Perturbation robustness for crop shift, brightness, temporal resampling | `scripts/run_structural_argument_suite.py`; output `structural_robustness_*.csv` |
| Exam-level leakage check | `scripts/run_posthoc_clinical_validations.py`; outputs `posthoc_exam_groups_*.csv` and exam-level validation CSVs |
| Figure/table regeneration and ROC-AUC mismatch audit | `scripts/regenerate_overleaf_figures.py`; output `submission/overleaf_figures/figure_regeneration_audit.json` |
| Environment lock, package versions, OS note, seeds | `requirements.txt`, `ENVIRONMENT.md`, and `environment_lock.json` written by `run_all.py` |
| Audit artifacts | `reproducibility_summary.json` written by `run_all.py` lists the key generated CSV/JSON files |
| Abstract duplication | Checked in `manuscript_jbhi.tex` and `submission/jbhi_manuscript.tex`; the probe-transfer and permutation statements appear once in each abstract |

## Verified Figure ROC Source

`scripts/regenerate_overleaf_figures.py` now uses `posthoc_binary_predictions_*.csv`
for the binary ROC panel. The figure audit records ROC-AUC `0.924342105263158`,
matching the Table III binary metric rather than the multiclass COVID one-vs-rest
AUC (`0.944078947368421`).
