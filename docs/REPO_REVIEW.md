# Repository Review

## Scope

This review covers the original notebook-based workflow, the historical result artifacts, and the new local refactor added in this pass. I could not directly compare against the exact old message sent to the student because that text is not present in the repository, so I checked for the kinds of improvements that message likely aimed for: reproducibility, organization, validation depth, and submission readiness.

## Findings

1. High: The original repo depended directly on Colab and Google Drive.
   Evidence: [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:8), [ultrasound_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/ultrasound_colab.py:23), [lung_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/lung_1_colab.py:12)
   Status: fixed for the supported workflow by [run_pipeline.py](/C:/work/video_based_structural_dynamics/scripts/run_pipeline.py:1) and [pipeline.py](/C:/work/video_based_structural_dynamics/src/video_based_structural_dynamics/pipeline.py:71).

2. High: The strongest legacy notebook performed statistical tests on per-mode rows before aggregating to one row per video, which inflates the nominal sample size and risks pseudoreplication.
   Evidence: [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:338), [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:340), [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:362)
   Status: fixed in the local pipeline, which aggregates before statistics and records that choice in provenance: [pipeline.py](/C:/work/video_based_structural_dynamics/src/video_based_structural_dynamics/pipeline.py:530), [pipeline.py](/C:/work/video_based_structural_dynamics/src/video_based_structural_dynamics/pipeline.py:585), [pipeline.py](/C:/work/video_based_structural_dynamics/src/video_based_structural_dynamics/pipeline.py:939).

3. High: Full cohort reruns were not reproducible from raw repository contents at the start of this pass because only one raw example video was present locally.
   Evidence: [README.md](/C:/work/video_based_structural_dynamics/README.md:1), [data/README.md](/C:/work/video_based_structural_dynamics/data/README.md:1)
   Status: materially mitigated. The full 46-video cohort was recovered from the public CLUST repository and rerun through the local pipeline using [recovered_manifest.csv](/C:/work/video_based_structural_dynamics/data/recovered_manifest.csv:1). The authoritative rerun outputs now live in [Results/rerun_manifest46](/C:/work/video_based_structural_dynamics/Results/rerun_manifest46).

4. Medium: Legacy labels and probe types were inferred from filenames rather than a dedicated metadata manifest.
   Evidence: [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:92), [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:99)
   Status: mitigated, not fully closed. The new pipeline supports `metadata_csv` with explicit `video,label,probe` columns, but historical outputs remain based on the older convention: [pipeline.py](/C:/work/video_based_structural_dynamics/src/video_based_structural_dynamics/pipeline.py:42), [pipeline.py](/C:/work/video_based_structural_dynamics/src/video_based_structural_dynamics/pipeline.py:184), [pipeline.py](/C:/work/video_based_structural_dynamics/src/video_based_structural_dynamics/pipeline.py:918).

5. Medium: The original repo lacked manuscript-oriented validation, ablation, and benchmark comparison outputs.
   Evidence: no dedicated validation tables existed before this pass.
   Status: addressed with [run_submission_strengthening.py](/C:/work/video_based_structural_dynamics/scripts/run_submission_strengthening.py:1) and the generated outputs in `Results/benchmark_*`, `Results/ablation_*`, and `Results/validation_summary_*`.

6. Medium: The repo lacked a clear top-level narrative and organized entry points.
   Evidence: no top-level README or review/manuscript files were present.
   Status: addressed with [README.md](/C:/work/video_based_structural_dynamics/README.md:1), [submission/manuscript.md](/C:/work/video_based_structural_dynamics/submission/manuscript.md:1), and [submission/JOURNAL_TARGET.md](/C:/work/video_based_structural_dynamics/submission/JOURNAL_TARGET.md:1).

## Suggestions Already Partly Accommodated Before This Pass

These improvements were already present in `analysis_1.ipynb` and survived into the archival export:

- More robust ROI extraction via Gaussian blur, Otsu thresholding, and morphological closing.
- Per-video figure generation for CP/PCA spectra, spatial modes, strain maps, and heatmap overlays.
- Per-video aggregation before machine learning.
- Adaptive train/test split handling and confusion matrix export.
- A methods/provenance JSON artifact.

Evidence: [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:105), [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:228), [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:362), [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:373), [analysis_1_colab.py](/C:/work/video_based_structural_dynamics/legacy_colab/analysis_1_colab.py:438)

## Suggestions Not Accommodated Before This Pass

- Local execution without Colab.
- A stable code layout outside notebooks.
- Reviewable manuscript and submission notes.
- Validation, ablations, and benchmark comparisons targeted at publication defense.
- A path for explicit metadata-backed labels.

## Remaining Risks Before Real Submission

- Confirm that the recovered 46-video manifest exactly matches the intended study cohort and that no licensing restrictions are violated by redistribution language.
- Consider disabling default ZIP packaging for large reruns to avoid disk-space failures.
- Confirm authorship, IRB/ethics language, and data-origin licensing before journal submission.
- Treat the current SOTA discussion as indirect unless the same datasets and protocols are reproduced.
