from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from video_based_structural_dynamics import PipelineConfig, run_pipeline  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run local lung ultrasound structural dynamics analysis without Colab."
    )
    parser.add_argument(
        "--input-root",
        default=".",
        help="Directory containing .mp4 files, or a single .mp4 path.",
    )
    parser.add_argument(
        "--results-root",
        default="Results",
        help="Directory where timestamped outputs should be written.",
    )
    parser.add_argument(
        "--metadata-csv",
        default=None,
        help="Optional CSV with columns: video,label,probe.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively discover .mp4 files under --input-root.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--spatial-scale", type=float, default=0.5)
    parser.add_argument("--temporal-stride", type=int, default=2)
    parser.add_argument("--video-fs", type=float, default=240.0)
    parser.add_argument("--max-pca", type=int, default=50)
    parser.add_argument("--n-cp", type=int, default=5)
    parser.add_argument("--roi-blur-ksize", type=int, default=5)
    parser.add_argument("--morph-kernel", type=int, default=5)
    parser.add_argument("--min-roi-area-frac", type=float, default=0.02)
    parser.add_argument("--welch-max-nperseg", type=int, default=256)
    parser.add_argument("--modes-to-plot", type=int, default=5)
    parser.add_argument("--heatmap-topk", type=int, default=3)
    parser.add_argument("--heatmap-pct", type=float, default=95.0)
    parser.add_argument(
        "--skip-per-video-figs",
        action="store_true",
        help="Skip per-video figures and only emit tabular/model outputs.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config = PipelineConfig(
        input_root=Path(args.input_root),
        results_root=Path(args.results_root),
        metadata_csv=Path(args.metadata_csv) if args.metadata_csv else None,
        seed=args.seed,
        spatial_scale=args.spatial_scale,
        temporal_stride=args.temporal_stride,
        video_fs=args.video_fs,
        max_pca=args.max_pca,
        n_cp=args.n_cp,
        roi_blur_ksize=args.roi_blur_ksize,
        morph_kernel=args.morph_kernel,
        min_roi_area_frac=args.min_roi_area_frac,
        welch_max_nperseg=args.welch_max_nperseg,
        per_video_figs=not args.skip_per_video_figs,
        modes_to_plot=args.modes_to_plot,
        heatmap_topk=args.heatmap_topk,
        heatmap_pct=args.heatmap_pct,
        recursive=args.recursive,
    )
    outputs = run_pipeline(config)
    print(json.dumps(outputs, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
