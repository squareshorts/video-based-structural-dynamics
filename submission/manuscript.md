# Complexity-Pursuit Structural Dynamics Features From Lung Ultrasound Videos: A Pilot Study for Low-Data Pulmonary Pattern Classification

**Authors:** [To be inserted before submission]

**Recommended venue:** IEEE Open Journal of Ultrasonics, Ferroelectrics, and Frequency Control

## Abstract

Lung ultrasound (LUS) is portable, radiation-free, and clinically useful for pneumonia assessment, but automated analysis often relies either on opaque deep models or on static appearance cues that may miss disease-relevant dynamics. This work studies whether structural-motion descriptors derived from ultrasound video provide complementary signal beyond appearance-only representations. We process LUS clips with temporal subsampling, robust region-of-interest extraction, analytic-envelope formation, principal component analysis, and Complexity Pursuit (CP) decomposition to obtain interpretable temporal modes, spatial mode shapes, dominant frequencies, and strain-like summaries. Using a recovered public 46-video cohort distributed across four classes (`covid`, `normal`, `pneumonia`, and `viral`) and two probe types, we performed a clean local rerun from raw videos with an explicit metadata manifest and expanded the evaluation to include matched feature-family comparisons, leave-one-source-domain-out validation, strict probe-transfer tests, bootstrap confidence intervals, binary calibration, decision-curve analysis, conservative exam-level grouping, classwise multiclass analysis, and covariate-adjusted comparisons. The best feature family was `motion_structural`, which achieved nested-cross-validation binary ROC-AUC `0.910` and multiclass macro-F1 `0.543`, outperforming appearance-only features by `+0.161` ROC-AUC and `+0.157` macro-F1 in point estimates. Bootstrap-over-video validation supported these gains, yielding binary ROC-AUC `0.930` (95% CI `0.705-1.000`) and multiclass macro-F1 `0.560` (95% CI `0.313-0.769`). Structural signatures were also temporally stable within clips, with mean three-window correlation `0.998`. However, clinical-transfer stress tests remained challenging: multiclass macro-F1 fell to `0.404` under leave-one-source-domain-out validation, and linear-to-convex probe transfer yielded macro-F1 `0.174`. Binary ranking was strong and moderately calibrated before recalibration (ROC-AUC `0.924`, Brier `0.091`, ECE `0.102`), whereas post-hoc sigmoid recalibration degraded discrimination in this small cohort. These results position structural-motion descriptors not merely as a small-data feasibility exercise, but as a complementary and interpretable representation whose main remaining bottlenecks are calibration, domain transfer, and minority-class robustness.

**Index Terms:** lung ultrasound, Complexity Pursuit, structural dynamics, interpretable machine learning, pneumonia, COVID-19, ultrasound video analysis

## 1. Introduction

Lung ultrasound has become an important bedside imaging modality for pneumonia and COVID-19 because it is portable, inexpensive, radiation-free, and practical in emergency and intensive-care settings. Recent reviews and meta-analyses continue to report strong diagnostic value for LUS in pneumonia assessment, reinforcing its role as an implementation-ready clinical tool rather than a niche modality [1], [2]. At the same time, automated analysis of LUS remains challenging because the modality is operator-dependent, artifact-rich, and often available only in small, heterogeneous video cohorts.

Most recent high-performing artificial-intelligence systems for LUS rely on frame-level or clip-level deep learning trained on much larger labeled datasets than are available in this repository [3], [4]. Those approaches have pushed reported performance very high, but they can be difficult to reproduce in low-data settings and may not offer clear physical interpretation of what video dynamics the models are exploiting. For smaller cohorts, interpretable feature engineering remains attractive, especially when the aim is to quantify motion, texture evolution, or dynamical signatures that map to pathology.

This study explores a structural-dynamics perspective on LUS video analysis. Instead of learning end-to-end image embeddings, we decompose temporal variation into low-dimensional modes and derive frequency- and strain-like summary features from the resulting spatial patterns. The central question is whether CP-based spatiotemporal descriptors can provide a transparent baseline for pulmonary pattern characterization when only modest data are available.

The contributions of this work are fourfold:

1. A local, non-Colab LUS video pipeline that extracts CP- and PCA-based structural-dynamics features and qualitative visualizations.
2. A per-video statistical analysis that avoids the pseudoreplication risk present in the original notebook workflow.
3. A matched feature-family comparison showing that motion-plus-structural descriptors outperform appearance-only features in both binary and multiclass settings.
4. A stronger informatics evaluation package including source-domain holdout, probe-transfer analysis, bootstrap confidence intervals, calibration, decision-curve analysis, classwise multiclass reporting, and covariate-adjusted comparisons.

## 2. Related Work and Positioning

Deep learning has achieved strong results in LUS-based COVID-19 assessment. La Salvia *et al.* reported residual-network performance on 2,908 frames from 450 hospitalized patients, with reported test F1 values above 98% in their four- and seven-class severity settings [3]. Espíndola *et al.* evaluated multiple pretrained networks on public LUS data and reported that InceptionV3 achieved average accuracy `89.1%`, balanced accuracy `89.3%`, and ROC-AUC `97.1%` for COVID-19 detection relative to bacterial pneumonia and healthy lungs under repeated `5 x 5` cross-validation [4]. More recently, Li *et al.* reported `96.4%` accuracy for binary-level and `87.4%` accuracy for four-level COVID-19 severity assessment using knowledge-fused latent representations at the exam level [5].

In parallel, unsupervised or weakly supervised approaches remain relevant where dataset size, labeling consistency, and deployment constraints limit deep-model training. Sagreiya *et al.* introduced the calculated lung ultrasound (CLU) index, an unsupervised technique that showed strong concordance with radiologist findings on 52 examinations without requiring large-scale supervised training [6]. This direction aligns more closely with the present study, which likewise emphasizes interpretability and lower data requirements.

Our repository-scale cohort is far smaller than the above deep-learning studies and therefore cannot support a direct like-for-like SOTA claim. Instead, this work should be understood as a pilot study that investigates whether structural-dynamics features extracted from LUS video can produce clinically meaningful separation and competitive low-data baselines. The direct scientific value is not replacing large LUS deep models, but establishing an interpretable and reproducible baseline that can be strengthened when larger clinically curated cohorts become available.

## 3. Materials and Methods

### 3.1 Repository Snapshot and Cohort Recovery

The exact study cohort was recovered from the public CLUST lung-ultrasound repository referenced by the legacy notebooks. A recovered manifest (`data/recovered_manifest.csv`) was built from the historical cohort table and used to define the final rerun cohort exactly. The resulting clean rerun table is `Results/rerun_manifest46/lung_cp_metrics_agg_per_video_20260418_172328.csv`, containing one aggregated row per video for 46 videos. The class distribution is 8 COVID, 17 normal, 16 pneumonia, and 5 viral videos; the probe distribution is 37 convex and 9 linear videos. The repository also contains one separate example video (`usg-15007-1.mp4`) that remains useful for smoke testing and qualitative demonstrations.

### 3.2 Local Non-Colab Pipeline

The original project relied on Google Colab and Google Drive. In this work the repository was refactored into a local Python pipeline:

- `scripts/run_pipeline.py`
- `src/video_based_structural_dynamics/pipeline.py`

The local workflow performs:

1. video loading and temporal subsampling;
2. robust region-of-interest extraction using the median frame, Gaussian smoothing, Otsu thresholding, and morphological closing;
3. analytic-envelope computation via the Hilbert transform;
4. PCA dimensionality reduction;
5. CP decomposition on whitened PCA scores;
6. extraction of dominant modal frequencies and spatial strain-like summaries;
7. per-video visualization of PSDs, spatial modes, strain maps, and fused heatmap overlays;
8. per-video aggregation, statistical analysis, machine learning, provenance export, and ZIP packaging.

### 3.3 Structural-Dynamics Feature Extraction

For each video, grayscale frames were downsampled spatially and temporally. The video tensor was converted into a pixel-time matrix, transformed into its analytic envelope, and projected into a PCA subspace. CP was then applied to whitened PCA scores to obtain sparse temporal modes. The associated spatial mode shapes were reconstructed in image space and differentiated with Sobel operators to derive strain-like measures.

Three scalar features were retained at the per-video level:

- mean strain
- max strain
- dominant frequency

These features were chosen because they are low-dimensional, interpretable, and compatible with very small cohorts.

### 3.4 Statistical Analysis

All statistical analyses in the revised pipeline were performed on per-video aggregated rows, not on per-mode rows. We used Kruskal-Wallis tests across labels for each feature and pairwise Mann-Whitney U tests for exploratory contrasts.

### 3.5 Validation, Benchmarks, and Ablations

To strengthen the manuscript, a second-stage script (`scripts/run_submission_strengthening.py`) was added and executed on the clean 46-video rerun table. The following analyses were performed:

- repeated stratified `5 x 5` cross-validation;
- leave-one-out cross-validation (LOOCV);
- benchmark comparisons across logistic regression, RBF SVM, k-nearest neighbors, decision tree, random forest, gradient boosting, and Gaussian naive Bayes;
- feature ablations over single features, feature pairs, all three features, and all three features plus probe type.

Binary experiments treated COVID versus non-COVID as the prediction target. Multiclass experiments used the four-label setting (`covid`, `normal`, `pneumonia`, `viral`).

### 3.6 Feature-Family, Transfer, and Clinical-Validation Analyses

To test the structural thesis more directly, a feature-family analysis script (`scripts/run_structural_argument_suite.py`) was run on the recovered cohort. This script extracted matched feature families from the same videos:

- `appearance_only`
- `motion_only`
- `structural_only`
- `appearance_motion`
- `appearance_structural`
- `motion_structural`
- `all_features`
- `all_plus_probe`

All family comparisons used the same nested repeated-stratified `5 x 5` design. This made it possible to test whether structural descriptors were redundant with appearance, whether they complemented motion, and whether probe metadata provided meaningful incremental value.

### 3.7 Posthoc Informatics Validation

A posthoc validation layer (`scripts/run_posthoc_clinical_validations.py`) was then applied to the exact feature table produced by the feature-family analysis. The final downstream model for these analyses was logistic regression on the best-performing family (`motion_structural`), chosen because it was the dominant selected model across the nested family runs and provides stable class probabilities. The posthoc analyses included:

- bootstrap-over-video confidence intervals for binary and multiclass performance;
- binary calibration before and after sigmoid recalibration, reporting Brier score, ECE, and MCE;
- decision-curve analysis for the binary task;
- strict probe-transfer experiments (`convex -> linear` and `linear -> convex`);
- leave-one-source-domain-out failure analysis with classwise recall;
- LOOCV classwise precision, recall, F1, and one-vs.-rest AUC for the multiclass task;
- a conservative exam-level regrouping analysis for filenames with explicit repeated clip/file patterns;
- subgroup descriptive statistics by label and probe;
- covariate-adjusted comparisons with probe and source domain as explicit nuisance covariates.

## 4. Results

### 4.1 Descriptive Cohort Statistics

Per-label means from the aggregated cohort showed the following patterns:

| Label | Mean strain | Max strain | Dominant frequency (Hz) |
| --- | ---: | ---: | ---: |
| covid | 0.0157 | 0.1414 | 4.4000 |
| normal | 0.0230 | 0.2366 | 3.4956 |
| pneumonia | 0.0174 | 0.2048 | 10.8630 |
| viral | 0.0274 | 0.2277 | 10.0804 |

Dominant frequency showed the clearest global separation across labels (`H=21.91`, `p=6.8e-05`). Mean strain trended toward significance (`H=6.77`, `p=0.0796`), and max strain showed weaker global separation (`H=5.54`, `p=0.1363`). Exploratory pairwise testing indicated especially strong dominant-frequency differences between normal and pneumonia (`p=2.1e-05`) and between COVID and pneumonia (`p=0.0024`).

### 4.2 Matched Feature-Family Comparison

The strongest new result is that structural-motion descriptors outperformed matched appearance-only features on the same recovered cohort. The best family was `motion_structural` in both tasks:

| Family | Binary ROC-AUC | Binary balanced accuracy | Multiclass macro-F1 | Multiclass macro OvR AUC |
| --- | ---: | ---: | ---: | ---: |
| motion_structural | 0.910 | 0.843 | 0.543 | 0.799 |
| motion_only | 0.890 | 0.745 | 0.410 | 0.784 |
| structural_only | 0.836 | 0.680 | 0.482 | 0.739 |
| appearance_only | 0.749 | 0.660 | 0.386 | 0.715 |
| appearance_structural | 0.831 | 0.631 | 0.475 | 0.744 |
| appearance_motion | 0.800 | 0.659 | 0.470 | 0.771 |
| all_features | 0.846 | 0.726 | 0.514 | 0.785 |
| all_plus_probe | 0.842 | 0.709 | 0.518 | 0.782 |

This comparison is central to the paper’s claim. Appearance-only features were the weakest nontrivial family, while adding structural descriptors to motion yielded the best discrimination in both tasks. In point estimates, `motion_structural` improved over `appearance_only` by `+0.161` ROC-AUC for binary classification and `+0.157` macro-F1 for multiclass classification. Bootstrap incremental-value analysis remained directionally favorable, with mean gains of `+0.173` ROC-AUC and `+0.158` macro-F1, although the confidence intervals were wide because of the cohort size.

### 4.3 Benchmark Classifier Comparison

#### Binary task: COVID vs. non-COVID

| Model | Mean ROC-AUC | Mean PR-AUC | Mean F1 | Mean balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Gaussian NB | 0.750 | 0.549 | 0.331 | 0.620 |
| Logistic regression | 0.704 | 0.491 | 0.301 | 0.598 |
| RBF SVM | 0.689 | 0.444 | 0.365 | 0.646 |
| Random forest | 0.674 | 0.575 | 0.379 | 0.658 |
| KNN | 0.642 | 0.315 | 0.073 | 0.519 |
| Gradient boosting | 0.624 | 0.472 | 0.387 | 0.671 |
| Decision tree | 0.610 | 0.338 | 0.299 | 0.610 |

Gaussian naive Bayes achieved the strongest binary ROC-AUC, while logistic regression remained competitive. This suggests that the CP-derived features preserve useful low-dimensional class structure even for simple probabilistic models.

#### Multiclass task

| Model | Mean macro-F1 | Mean weighted-F1 | Mean balanced accuracy | Mean macro OvR AUC |
| --- | ---: | ---: | ---: | ---: |
| Gradient boosting | 0.454 | 0.570 | 0.488 | 0.698 |
| Random forest | 0.425 | 0.554 | 0.446 | 0.720 |
| KNN | 0.370 | 0.522 | 0.424 | 0.689 |
| Logistic regression | 0.366 | 0.453 | 0.400 | 0.740 |
| Decision tree | 0.362 | 0.471 | 0.390 | 0.606 |
| RBF SVM | 0.348 | 0.443 | 0.398 | 0.711 |
| Gaussian NB | 0.253 | 0.305 | 0.326 | 0.726 |

The multiclass task is clearly harder. Gradient boosting produced the best macro-F1 (`0.457`) on the original three-feature benchmark, but the richer matched-family analysis showed that performance improved materially once motion and structural descriptors were combined.

### 4.4 Primary Validation of the Final Structural Family

For manuscript-facing transfer and calibration analyses, we treated logistic regression on `motion_structural` as the final structural family model.

#### Bootstrap confidence intervals over videos

Bootstrap-over-video validation supported the strength of the final family:

- Binary ROC-AUC: `0.930` with 95% bootstrap CI `[0.705, 1.000]`
- Binary PR-AUC: `0.827` with 95% bootstrap CI `[0.334, 1.000]`
- Binary balanced accuracy: `0.836` with 95% bootstrap CI `[0.500, 1.000]`
- Multiclass macro-F1: `0.560` with 95% bootstrap CI `[0.313, 0.769]`
- Multiclass macro OvR AUC: `0.794` with 95% bootstrap CI `[0.643, 0.965]`

These intervals remain wide, but they are centered substantially above the earlier three-feature baseline and support the view that the stronger family result is not a one-off split artifact.

#### Temporal-window stability and preprocessing robustness

Within-video stability was one of the strongest positive findings. The mean correlation between structural signatures extracted from three neighboring windows of the same clip was `0.998`, with mean signature coefficient of variation `0.166`. This indicates that the structural representation is not merely decomposition noise. Controlled preprocessing perturbations are likewise summarized in the final robustness tables, with dedicated tests for crop shift, temporal resampling, and brightness up/down perturbation.

#### Binary calibration and decision analysis

Before recalibration, the final binary model achieved LOOCV ROC-AUC `0.924`, PR-AUC `0.779`, Brier score `0.091`, ECE `0.102`, and MCE `0.269`. Sigmoid recalibration did not help in this small cohort; it reduced ROC-AUC to `0.852` and worsened Brier score to `0.118`, ECE to `0.147`, and MCE to `0.347`. This is an important negative result: calibration remains a limitation rather than an already-solved issue.

Decision-curve analysis showed positive net benefit for the model across low-to-moderate thresholds, exceeding the `treat all` strategy from approximately `0.05` through `0.40`, with the most favorable range around `0.20-0.25`.

### 4.5 Domain and Probe Transfer

Leave-one-source-domain-out validation was promoted to a primary analysis because the dataset is assembled from fragmented public sources. Under this stress test, average multiclass accuracy fell to `0.448`, mean macro-F1 to `0.404`, and mean macro OvR AUC to `0.688`. Failure was highly domain-specific. The model collapsed completely on the held-out `combatting`, `h1n1`, and `prospective` source subsets, and normal-class recall dropped sharply in the held-out `reg_image` and `avi` subsets.

Strict probe-transfer testing reinforced that probe dependence remains a major confound:

- train on convex, test on linear: binary ROC-AUC `0.929`, but binary sensitivity `0.000`; multiclass macro-F1 `0.317`
- train on linear, test on convex: binary ROC-AUC `0.833`; multiclass macro-F1 `0.174`

These results argue that ranking survives better than hard classification under probe shift, but clinically useful transfer is not yet established.

### 4.6 Classwise, Confusion-Matrix, and Exam-Level Analyses

Classwise LOOCV analysis showed that the multiclass model handled `pneumonia` and `covid` better than `viral` clips:

| Class | Precision | Recall | F1 | OvR AUC |
| --- | ---: | ---: | ---: | ---: |
| covid | 0.667 | 0.750 | 0.706 | 0.944 |
| normal | 0.769 | 0.588 | 0.667 | 0.905 |
| pneumonia | 0.812 | 0.812 | 0.812 | 0.919 |
| viral | 0.000 | 0.000 | 0.000 | 0.380 |

The confusion matrix confirmed that `viral` was the weakest class, being misclassified as `normal` or `pneumonia` in every held-out LOOCV case. Normal clips also showed leakage into the `viral` column, whereas pneumonia remained the most stable non-COVID class. This misclassification structure matters more clinically than macro-F1 alone because it reveals that minority viral clips are the dominant source of multiclass brittleness.

A conservative filename-based regrouping identified three multi-clip exams (`pneu_liftl_pneu_case3`, `vir_liftl_h1n1_case2`, and `vir_prospective`), leaving 42 inferred exams overall. Under group-aware validation, performance was similar to clip-level results: binary ROC-AUC `0.923` and multiclass macro-F1 `0.558`. This does not prove the absence of clip-level optimism, but it reduces concern that the main result is driven entirely by repeated clips.

### 4.7 Probe-Conditioned and Covariate-Adjusted Analyses

Subgroup descriptive statistics by label and probe showed that the dominant-frequency effect persisted clearly within convex clips (Kruskal-Wallis `H=20.00`, `p=1.69e-04`) but not within the much smaller linear subset (`p=0.281`). Mean-strain and max-strain effects remained weaker after conditioning on probe. This pattern is consistent with a real dominant-frequency signal, but also with limited power in the linear subgroup.

To test whether structural descriptors remained informative after explicit nuisance adjustment, we compared covariate-only models (probe + source) against covariate-plus-structural models. For the binary task, the mean bootstrap delta in ROC-AUC was approximately `-0.003`, indicating little additional value beyond source/probe covariates alone in this public dataset. For the multiclass task, adding structural features improved macro-F1 by `+0.046` on average, although the interval remained broad and crossed zero. This suggests that structural features contribute more clearly to multiclass disease-pattern separation than to binary COVID-vs.-non-COVID discrimination once nuisance source structure is encoded directly.

### 4.8 Ablation Studies

#### Binary ablation results

| Ablation | Mean ROC-AUC | Mean PR-AUC | Mean F1 |
| --- | ---: | ---: | ---: |
| mean_strain | 0.749 | 0.608 | 0.460 |
| strain_pair | 0.731 | 0.641 | 0.404 |
| all_three_plus_probe | 0.704 | 0.623 | 0.375 |
| max_strain | 0.690 | 0.480 | 0.243 |
| all_three | 0.674 | 0.575 | 0.379 |
| mean_plus_freq | 0.644 | 0.494 | 0.120 |
| max_plus_freq | 0.591 | 0.454 | 0.180 |
| dominant_freq | 0.405 | 0.243 | 0.027 |

The strongest binary signal came from `mean_strain` alone, while dominant frequency alone performed poorly for binary COVID detection. This indicates that strain-derived descriptors may contain the most useful coarse signal for the binary split.

#### Multiclass ablation results

| Ablation | Mean macro-F1 | Mean weighted-F1 | Mean macro OvR AUC |
| --- | ---: | ---: | ---: |
| all_three_plus_probe | 0.436 | 0.567 | 0.765 |
| max_plus_freq | 0.428 | 0.562 | 0.666 |
| all_three | 0.425 | 0.554 | 0.720 |
| mean_plus_freq | 0.390 | 0.518 | 0.697 |
| strain_pair | 0.362 | 0.439 | 0.716 |
| mean_strain | 0.349 | 0.401 | 0.659 |
| dominant_freq | 0.317 | 0.455 | 0.619 |
| max_strain | 0.296 | 0.374 | 0.611 |

Multiclass discrimination benefited from combining strain and frequency information, and benefited slightly further from including probe type.

### 4.9 Qualitative Case Study

Using the included example video, the local pipeline reproduced:

- CP and PCA power spectra,
- CP and PCA spatial mode maps,
- five CP strain maps,
- a fused pathology heatmap,
- a heatmap overlay on the median ultrasound frame.

These outputs are valuable for interpretability because they show *where* the modal features concentrate spatially, which is a useful complement to purely tabular classification scores.

## 5. Discussion

The main message of the revised study is no longer merely that structural features are feasible in low-data settings. The stronger result is that structural-motion descriptors outperform appearance-only representations on the same videos, remain extremely stable across neighboring temporal windows, and preserve useful discrimination under several controlled perturbations. That is a more persuasive structural claim than the original notebook-era story.

The feature-family comparison is especially important because it shows complementarity rather than redundancy. Appearance-only performance was consistently weakest among the meaningful families, while `motion_structural` was best in both binary and multiclass tasks. This suggests that the value of the structural block is not in replacing motion information, but in organizing and stabilizing it. The very high within-video temporal consistency strengthens that interpretation.

At the same time, the harder clinical-generalization tests are where the method remains fragile. Source-domain holdout performance deteriorated substantially, probe-transfer performance was poor in the multiclass setting, and minority viral clips were effectively not recovered by the final model. Binary calibration was acceptable before recalibration but not strong enough to claim deployment readiness, and attempted sigmoid recalibration actually worsened performance. These are not side observations; they are the central remaining barriers to a clinically persuasive paper.

The covariate-adjusted results sharpen the interpretation further. Once probe and source are modeled explicitly, structural features add little to binary COVID-vs.-non-COVID discrimination but still provide modest multiclass value. This is consistent with the idea that binary COVID detection in this public dataset is partly entangled with acquisition/source patterns, whereas structural descriptors are more useful for separating richer pulmonary phenotypes such as pneumonia versus normal motion regimes.

## 6. Limitations

This study has several important limitations.

First, the benchmark cohort contains only 46 videos, which is small for a four-class machine-learning study and leads to wide confidence intervals. Second, although the cohort was recovered and rerun locally, it is still sourced from a public web-curated dataset rather than a prospectively assembled clinical cohort. Third, the probe imbalance (37 convex vs. 9 linear) and fragmented source composition create real nuisance structure that materially affects transfer estimates. Fourth, the conservative exam-level regrouping is filename-based rather than clinically validated subject linkage. Fifth, the present repo still lacks a matched pretrained deep-embedding comparator and any clinician-scored biological anchoring subset. Sixth, very large per-video output trees make archive packaging cumbersome, so reproducibility is best anchored on the manifest, scripts, and regenerated tables rather than a monolithic ZIP artifact.

Accordingly, the manuscript is now stronger as an informatics study of complementary structural-motion representation, but it should still be presented as a transfer-limited pilot until larger, explicitly curated, and preferably multi-site cohorts are assembled.

## 7. Conclusion

This work refactors a notebook-centric LUS structural-dynamics repository into a local Python pipeline and strengthens it with matched feature-family comparison, transfer analysis, calibration assessment, bootstrap uncertainty quantification, and covariate-aware validation on a recovered 46-video cohort rerun from raw videos. The strongest result is that combined motion-structural descriptors outperform appearance-only representations and remain temporally stable within clips. The main remaining weaknesses are calibration robustness, probe/domain transfer, and minority-class recovery, especially for viral clips. The method therefore now stands as a more credible informatics baseline for interpretable ultrasound video modeling, while still requiring larger curated cohorts, clinician-anchored analysis, and matched deep-embedding comparators before strong clinical generalization claims would be justified.

## Data and Code Availability

The code used in this study is contained in the repository. The final rerun-backed cohort artifact is stored as `Results/rerun_manifest46/lung_cp_metrics_agg_per_video_20260418_172328.csv`, and the exact cohort definition is stored as `data/recovered_manifest.csv`. The repository also includes one example raw video for qualitative verification; the broader cohort is recoverable from the public CLUST source referenced by the legacy notebooks.

## References

[1] D. Desai *et al.*, “Lung Ultrasonography Accuracy for Diagnosis of Adult Pneumonia: Systematic Review and Meta-Analysis,” *Advances in Respiratory Medicine*, vol. 92, no. 3, pp. 241-253, 2024. DOI: 10.3390/arm92030024.

[2] B. Kok, P. R. Tuinman, and M. E. Haaksma, “Lung ultrasound in pneumonia: a guide for effective implementation,” *Internal and Emergency Medicine*, vol. 20, no. 2, pp. 357-367, 2025. DOI: 10.1007/s11739-024-03807-0.

[3] M. La Salvia *et al.*, “Deep learning and lung ultrasound for Covid-19 pneumonia detection and severity classification,” *Computers in Biology and Medicine*, vol. 136, p. 104742, 2021. DOI: 10.1016/j.compbiomed.2021.104742.

[4] D. B. Espíndola *et al.*, “Deep-learning based detection of COVID-19 using lung ultrasound imagery,” *PLOS ONE*, vol. 16, no. 8, e0255886, 2021. PMID/PMC summary accessed via PubMed Central.

[5] Z. Li *et al.*, “Knowledge fused latent representation from lung ultrasound examination for COVID-19 pneumonia severity assessment,” *Ultrasonics*, vol. 143, p. 107409, 2024. DOI: 10.1016/j.ultras.2024.107409.

[6] H. Sagreiya, M. A. Jacobs, and A. Akhbardeh, “Automated Lung Ultrasound Pulmonary Disease Quantification Using an Unsupervised Machine Learning Technique for COVID-19,” *Diagnostics*, vol. 13, no. 16, p. 2692, 2023. DOI: 10.3390/diagnostics13162692.
