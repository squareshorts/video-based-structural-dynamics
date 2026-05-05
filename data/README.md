# Data Notes

The repository currently includes:

- `usg-15007-1.mp4`: a single example lung ultrasound video used for smoke testing and qualitative visualization.
- `Results/lung_cp_metrics_agg_per_video_20250811_194520.csv`: the strongest historical cohort-level table available in the repo.
- `data/recovered_manifest.csv`: the exact 46-video manifest recovered from the historical cohort table and used for the clean local rerun.

The full multi-video cohort is recoverable from the public CLUST repository referenced by the legacy notebooks, but it is not stored directly in this repository. The exact 46-video rerun performed in this pass uses the recovered manifest plus a local clone of that public dataset tree.

Use `data/metadata_template.csv` as a schema reference when building a manifest for local reruns.
