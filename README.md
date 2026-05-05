# Video-Based Structural Dynamics for Lung Ultrasound

This repository studies whether spatiotemporal structural dynamics extracted from lung ultrasound videos can provide low-data, interpretable features for pulmonary pattern characterization. The original work lived in Colab notebooks; the repository now includes a local Python pipeline, a validation/ablation script, an archival export of the notebook code, and an IEEE-oriented manuscript draft.

## What Is Here

- `src/video_based_structural_dynamics/`: local, non-Colab analysis pipeline.
- `scripts/run_pipeline.py`: end-to-end local feature extraction and reporting.
- `run_all.py`: single notebook-free reproducibility entry point for the submission artifacts.
- `scripts/run_submission_strengthening.py`: repeated cross-validation, ablations, and benchmark comparisons on an aggregated cohort table.
- `scripts/build_dataset_manifest.py`: per-video manifest audit with source URL, probe, domain, exam ID, video metadata, and SHA-256 checksum.
- `scripts/build_feature_dictionary.py`: feature-family dictionary for appearance, motion, structural, temporal-consistency, and probe columns.
- `scripts/run_statistical_tests.py`: machine-readable Kruskal-Wallis and pairwise Mann-Whitney U outputs for the compact CP biomarkers.
- `legacy_colab/`: archival exports of the original notebook logic.
- `Results/`: historical cohort outputs plus the new validation and ablation tables.
- `submission/`: manuscript draft and journal-targeting notes.
- `docs/REPO_REVIEW.md`: review findings, fixes, and remaining risks.

## Local Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the local pipeline on one video or a directory of `.mp4` files:

```bash
python scripts/run_pipeline.py --input-root usg-15007-1.mp4 --results-root Results
```

Provide a metadata manifest to avoid filename-based label inference:

```bash
python scripts/run_pipeline.py --input-root path/to/videos --metadata-csv data/metadata_template.csv --results-root Results --recursive
```

Run the manuscript-strengthening analyses on the 46-video cohort table already present in the repo:

```bash
python scripts/run_submission_strengthening.py --agg-csv Results/lung_cp_metrics_agg_per_video_20250811_194520.csv --output-dir Results --n-repeats 5
```

Run the full notebook-free reproducibility pipeline from the fixed recovered manifest:

```bash
python run_all.py --submission
```

For a smoke audit that reuses the checked 46-video feature artifacts but still regenerates
manifests, statistics, posthoc predictions, permutation-null outputs, and figures:

```bash
python run_all.py --reuse-existing-results Results/rerun_manifest46 --output-dir Results/reproducibility_smoke --bootstrap 20 --permutations 20
```

Where GNU Make is available, `make reproduce` runs `python run_all.py --submission`.

Submission mode is fail-closed: it verifies raw videos against the frozen SHA-256
checksum manifest in `data/recovered_manifest_checksums.csv`, requires at least
300 bootstrap draw attempts and 200 permutations, regenerates Overleaf figures,
compiles the manuscript PDF, audits the compiled PDF against the canonical metrics
and figure hashes, and writes the active `Results/submission_results.json` pointer.

## Current Best Evidence in Repo

- Exact 46-video rerun table: `Results/rerun_manifest46/lung_cp_metrics_agg_per_video_20260418_172328.csv`
- Final validation summary: `Results/rerun_manifest46/validation_summary_20260418_175054.json`
- Final binary benchmark table: `Results/rerun_manifest46/benchmark_binary_20260418_175054.csv`
- Final multiclass benchmark table: `Results/rerun_manifest46/benchmark_multiclass_20260418_175054.csv`
- Final binary ablations: `Results/rerun_manifest46/ablation_binary_20260418_175054.csv`
- Final multiclass ablations: `Results/rerun_manifest46/ablation_multiclass_20260418_175054.csv`
- Recovered cohort manifest: `data/recovered_manifest.csv`

## Submission Audit Outputs

The reproducibility entry point writes the following CSV/JSON artifacts into its output directory:

- `dataset_manifest_audit.csv` with video ID, source URL, label, probe, source domain, exam ID, frame count, FPS, resolution, inclusion status, and SHA-256 checksum.
- `raw_video_verification.json` confirming local raw videos match the frozen SHA-256 checksums before feature extraction.
- `feature_family_dictionary.csv` and `.json` defining `appearance_only`, `motion_only`, `structural_only`, `motion_structural`, `all_features`, and `all_plus_probe`.
- Compact CP feature tables, expanded structural-argument feature tables, statistical-test CSVs, model predictions, bootstrap summaries, calibration values, decision-curve outputs, permutation summaries plus null distributions, viral-collapse probabilities, probe-transfer results, pooled source-domain holdout results, robustness results, and `figure_regeneration_audit.json`.
- `submission_results.json`, `figure_sync_audit.json`, `tex_submission_audit.json`, and `compiled_pdf_audit.json` locking the manuscript, figures, PDF, and table-driving metrics to one canonical result state.

## Practical Caveats

- The public raw cohort is now recoverable from the CLUST repository, but it is cloned into `.tmp/clust_data` rather than vendored into this repository.
- Historical labels followed filename conventions. The final rerun in `Results/rerun_manifest46` uses the explicit manifest in `data/recovered_manifest.csv`.
- ZIP packaging for very large per-video result trees is not a good default on this machine; the analysis outputs themselves are the authoritative artifacts.
- The current manuscript should be treated as a strong draft for submission packaging, not a substitute for a final author pass on authorship, ethics, and dataset provenance details.
