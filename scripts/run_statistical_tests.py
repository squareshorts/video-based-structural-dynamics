from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import kruskal, mannwhitneyu


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "Results" / "rerun_manifest46"
FEATURES = ["mean_strain", "max_strain", "dominant_freq"]


def latest_agg_table(results_dir: Path) -> Path:
    matches = sorted(results_dir.glob("lung_cp_metrics_agg_per_video_*.csv"))
    if not matches:
        raise FileNotFoundError(f"No lung_cp_metrics_agg_per_video_*.csv found in {results_dir}")
    return matches[-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate Kruskal-Wallis and pairwise Mann-Whitney U statistics for compact CP biomarkers."
    )
    parser.add_argument("--agg-csv", default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_RESULTS))
    return parser.parse_args()


def run_global_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in FEATURES:
        groups = []
        group_sizes: dict[str, int] = {}
        for label, group in df.groupby("label"):
            values = group[feature].dropna().to_numpy()
            groups.append(values)
            group_sizes[str(label)] = int(len(values))
        stat, pvalue = kruskal(*groups)
        rows.append(
            {
                "feature": feature,
                "test": "Kruskal-Wallis",
                "statistic_h": float(stat),
                "pvalue": float(pvalue),
                "n_videos": int(len(df)),
                "group_sizes": json.dumps(group_sizes, sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def run_pairwise_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels = sorted(df["label"].dropna().unique())
    for feature in FEATURES:
        for left, right in combinations(labels, 2):
            left_values = df.loc[df["label"] == left, feature].dropna().to_numpy()
            right_values = df.loc[df["label"] == right, feature].dropna().to_numpy()
            stat, pvalue = mannwhitneyu(left_values, right_values, alternative="two-sided")
            rows.append(
                {
                    "feature": feature,
                    "test": "Mann-Whitney U",
                    "label_left": left,
                    "label_right": right,
                    "u_statistic": float(stat),
                    "pvalue": float(pvalue),
                    "n_left": int(len(left_values)),
                    "n_right": int(len(right_values)),
                    "median_left": float(pd.Series(left_values).median()),
                    "median_right": float(pd.Series(right_values).median()),
                }
            )
    return pd.DataFrame(rows)


def run_label_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("label")[FEATURES]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .reset_index()
    )


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    agg_csv = Path(args.agg_csv) if args.agg_csv else latest_agg_table(output_dir)
    df = pd.read_csv(agg_csv)
    missing = set(FEATURES + ["label"]).difference(df.columns)
    if missing:
        raise ValueError(f"Aggregate CSV missing columns: {sorted(missing)}")

    ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    global_path = output_dir / f"statistical_global_tests_{ts}.csv"
    pairwise_path = output_dir / f"statistical_pairwise_mannwhitney_{ts}.csv"
    summary_path = output_dir / f"statistical_label_summary_{ts}.csv"
    run_global_tests(df).to_csv(global_path, index=False)
    run_pairwise_tests(df).to_csv(pairwise_path, index=False)
    run_label_summary(df).to_csv(summary_path, index=False)
    print(
        json.dumps(
            {
                "global_tests": str(global_path),
                "pairwise_tests": str(pairwise_path),
                "label_summary": str(summary_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
