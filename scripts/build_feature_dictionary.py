from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "Results" / "rerun_manifest46"


def latest_feature_table(results_dir: Path) -> Path:
    matches = sorted(results_dir.glob("structural_argument_features_*.csv"))
    if not matches:
        raise FileNotFoundError(f"No structural_argument_features_*.csv found in {results_dir}")
    return matches[-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a machine-readable dictionary of feature families used in the manuscript analyses."
    )
    parser.add_argument("--features-csv", default=None)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    return parser.parse_args()


def family_definitions(df: pd.DataFrame) -> dict[str, list[str]]:
    appearance = [col for col in df.columns if col.startswith("appearance_")]
    motion = [col for col in df.columns if col.startswith("motion_")]
    structural = [col for col in df.columns if col.startswith("struct_")]
    temporal = [col for col in df.columns if col.startswith("temporal_")]
    probe = ["probe_is_linear"] if "probe_is_linear" in df.columns else []
    return {
        "appearance_only": appearance,
        "motion_only": motion,
        "structural_only": structural,
        "temporal_consistency": temporal,
        "motion_structural": motion + structural,
        "all_features": appearance + motion + structural,
        "all_plus_probe": appearance + motion + structural + probe,
        "probe_metadata": probe,
    }


def source_rule(column: str) -> str:
    if column.startswith("appearance_"):
        return "appearance_ prefix from median ROI frame and regional intensity/gradient summaries"
    if column.startswith("motion_"):
        return "motion_ prefix from frame differences, temporal variance, and optical-flow magnitude"
    if column.startswith("struct_"):
        return "struct_ prefix from CP/PCA structural dynamics, strain, dominant frequency, and reconstructed regions"
    if column.startswith("temporal_"):
        return "temporal_ prefix from within-clip structural signature consistency"
    if column == "probe_is_linear":
        return "binary probe metadata indicator, 1 for linear and 0 for convex"
    return "non-model metadata"


def build_dictionary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    definitions = family_definitions(df)
    rows: list[dict[str, object]] = []
    model_families = {
        "appearance_only",
        "motion_only",
        "structural_only",
        "motion_structural",
        "all_features",
        "all_plus_probe",
    }
    for family, columns in definitions.items():
        for order, column in enumerate(columns, start=1):
            rows.append(
                {
                    "family": family,
                    "column": column,
                    "order": order,
                    "source_rule": source_rule(column),
                    "used_as_model_family": family in model_families,
                }
            )
    payload = {
        "families": definitions,
        "counts": {family: len(columns) for family, columns in definitions.items()},
        "notes": {
            "all_features": "Matches the modeling scripts: appearance + motion + structural columns only.",
            "temporal_consistency": "Kept as stability/audit descriptors, not included in all_features unless explicitly modeled.",
        },
    }
    return pd.DataFrame(rows), payload


def main() -> int:
    args = parse_args()
    results_dir = Path(args.results_dir)
    features_csv = Path(args.features_csv) if args.features_csv else latest_feature_table(results_dir)
    output_csv = (
        Path(args.output_csv)
        if args.output_csv
        else features_csv.with_name("feature_family_dictionary.csv")
    )
    output_json = (
        Path(args.output_json)
        if args.output_json
        else features_csv.with_name("feature_family_dictionary.json")
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(features_csv)
    dictionary_df, payload = build_dictionary(df)
    payload["features_csv"] = str(features_csv)
    dictionary_df.to_csv(output_csv, index=False)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"dictionary_csv": str(output_csv), "dictionary_json": str(output_json)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
