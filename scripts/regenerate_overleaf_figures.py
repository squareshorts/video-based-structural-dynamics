from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "Results" / "rerun_manifest46"
DEFAULT_OUT_DIR = ROOT / "submission" / "overleaf_figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate manuscript figures from the same prediction artifacts used for tables."
    )
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--agg-csv", default=None)
    parser.add_argument("--family-binary-csv", default=None)
    parser.add_argument("--family-multiclass-csv", default=None)
    parser.add_argument("--binary-predictions-csv", default=None)
    parser.add_argument("--multiclass-predictions-csv", default=None)
    parser.add_argument("--multiclass-probabilities-csv", default=None)
    parser.add_argument("--calibration-bins-csv", default=None)
    parser.add_argument("--decision-curve-csv", default=None)
    parser.add_argument("--robustness-csv", default=None)
    return parser.parse_args()


def load_latest(results_dir: Path, pattern: str) -> Path:
    matches = sorted(results_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matched {pattern} in {results_dir}")
    return matches[-1]


def ensure_output_dir(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)


def save_boxplot(
    df: pd.DataFrame,
    value_col: str,
    ylabel: str,
    out_dir: Path,
    output_name: str,
) -> None:
    labels = ["covid", "normal", "pneumonia", "viral"]
    probes = ["convex", "linear"]
    colors = {"convex": "#1b6ca8", "linear": "#d95f02"}

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    box_data = [df.loc[df["label"] == label, value_col].to_numpy() for label in labels]
    ax.boxplot(box_data, tick_labels=labels, widths=0.5, patch_artist=True, boxprops={"facecolor": "#f1f5f9"})

    rng = np.random.default_rng(42)
    for idx, label in enumerate(labels, start=1):
        for probe in probes:
            subset = df[(df["label"] == label) & (df["probe"] == probe)][value_col].to_numpy()
            if subset.size == 0:
                continue
            jitter = rng.uniform(-0.12, 0.12, size=subset.size)
            ax.scatter(
                np.full(subset.size, idx) + jitter,
                subset,
                s=28,
                alpha=0.9,
                color=colors[probe],
                label=probe if idx == 1 else None,
                edgecolors="white",
                linewidths=0.4,
            )

    ax.set_xlabel("Label")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / output_name, dpi=300)
    plt.close(fig)


def save_family_barplot(
    csv_path: Path,
    metric_col: str,
    xlabel: str,
    out_dir: Path,
    output_name: str,
) -> None:
    df = pd.read_csv(csv_path).copy()
    df = df.sort_values(metric_col, ascending=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.barh(df["family"], df[metric_col], color="#1b6ca8")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / output_name, dpi=300)
    plt.close(fig)


def save_binary_roc(binary_pred_path: Path, out_dir: Path, output_name: str) -> float:
    pred_df = pd.read_csv(binary_pred_path)
    if {"true_binary", "prob_covid"}.issubset(pred_df.columns):
        y_true = pred_df["true_binary"].to_numpy(dtype=int)
        y_prob = pred_df["prob_covid"].to_numpy(dtype=float)
    elif {"label", "prob_covid"}.issubset(pred_df.columns):
        y_true = (pred_df["label"] == "covid").astype(int).to_numpy()
        y_prob = pred_df["prob_covid"].to_numpy(dtype=float)
    else:
        raise ValueError(
            f"{binary_pred_path} must contain true_binary/prob_covid or label/prob_covid columns."
        )
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    ax.plot(fpr, tpr, linewidth=2, color="#1b6ca8", label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / output_name, dpi=300)
    plt.close(fig)
    return float(roc_auc)


def save_calibration(calib_bins_path: Path, out_dir: Path, output_name: str) -> None:
    df = pd.read_csv(calib_bins_path)
    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    for stage, stage_df in df.groupby("stage"):
        label = "Before recalibration" if "before" in stage else "After recalibration"
        ax.plot(stage_df["pred_mean"], stage_df["true_mean"], marker="o", linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / output_name, dpi=300)
    plt.close(fig)


def save_decision_curve(decision_curve_path: Path, out_dir: Path, output_name: str) -> dict[str, float]:
    df = pd.read_csv(decision_curve_path)
    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    ax.plot(
        df["threshold"],
        df["model_net_benefit"],
        linewidth=2,
        color="#1b6ca8",
        label="Model",
    )
    ax.plot(
        df["threshold"],
        df["treat_all_net_benefit"],
        linewidth=1.6,
        color="#d95f02",
        linestyle="--",
        label="Treat all",
    )
    ax.plot(
        df["threshold"],
        df["treat_none_net_benefit"],
        linewidth=1.4,
        color="#333333",
        linestyle=":",
        label="Treat none",
    )
    ax.axhline(0, color="#333333", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_ylim(-0.2, 0.16)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / output_name, dpi=300)
    plt.close(fig)

    positive = df[df["model_net_benefit"] > 0]
    if positive.empty:
        return {"positive_threshold_min": float("nan"), "positive_threshold_max": float("nan")}
    return {
        "source_csv": str(decision_curve_path),
        "positive_threshold_min": float(positive["threshold"].min()),
        "positive_threshold_max": float(positive["threshold"].max()),
        "net_benefit_at_0_25": float(df.loc[(df["threshold"] - 0.25).abs().idxmin(), "model_net_benefit"]),
    }


def save_multiclass_roc(pred_path: Path, prob_path: Path, out_dir: Path, output_name: str) -> dict[str, float]:
    pred_df = pd.read_csv(pred_path)
    prob_df = pd.read_csv(prob_path)
    merged = pred_df.merge(prob_df, on="video", how="inner")
    labels = ["covid", "normal", "pneumonia", "viral"]
    colors = {
        "covid": "#1b6ca8",
        "normal": "#2ca02c",
        "pneumonia": "#d95f02",
        "viral": "#9467bd",
    }

    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    aucs: dict[str, float] = {}
    for label in labels:
        y_true = (merged["true_label"] == label).astype(int).to_numpy()
        y_prob = merged[f"prob_{label}"].to_numpy(dtype=float)
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        aucs[label] = float(roc_auc)
        ax.plot(fpr, tpr, linewidth=2, color=colors[label], label=f"{label} (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / output_name, dpi=300)
    plt.close(fig)
    return aucs


def save_robustness(csv_path: Path, out_dir: Path, output_name: str) -> None:
    df = pd.read_csv(csv_path)
    corr_df = df[df["metric"] == "corr"].copy()
    families = [
        "appearance",
        "motion",
        "structural",
        "structsignature",
    ]
    corr_df = corr_df[corr_df["family"].isin(families)]
    pivot = corr_df.pivot(index="perturbation", columns="family", values="mean")
    ordered = [item for item in ["brightness_down", "brightness_up", "crop_shift", "temporal_resample"] if item in pivot.index]
    pivot = pivot.loc[ordered]

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for family in pivot.columns:
        pretty = {
            "appearance": "appearance",
            "motion": "motion",
            "structural": "structural",
            "structsignature": "structural signature",
        }.get(family, family)
        ax.plot(pivot.index, pivot[family], marker="o", linewidth=2, label=pretty)
    ax.set_ylabel("Correlation with original features")
    ax.set_xlabel("Perturbation")
    ax.set_ylim(0.75, 1.01)
    ax.grid(alpha=0.2)
    if len(pivot.columns) > 0:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / output_name, dpi=300)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.output_dir)
    ensure_output_dir(out_dir)

    agg_path = Path(args.agg_csv) if args.agg_csv else load_latest(results_dir, "lung_cp_metrics_agg_per_video_*.csv")
    family_binary_path = (
        Path(args.family_binary_csv)
        if args.family_binary_csv
        else load_latest(results_dir, "structural_family_binary_*.csv")
    )
    family_multi_path = (
        Path(args.family_multiclass_csv)
        if args.family_multiclass_csv
        else load_latest(results_dir, "structural_family_multiclass_*.csv")
    )
    binary_pred_path = (
        Path(args.binary_predictions_csv)
        if args.binary_predictions_csv
        else load_latest(results_dir, "posthoc_binary_predictions_*.csv")
    )
    pred_path = (
        Path(args.multiclass_predictions_csv)
        if args.multiclass_predictions_csv
        else load_latest(results_dir, "posthoc_multiclass_predictions_*.csv")
    )
    prob_path = (
        Path(args.multiclass_probabilities_csv)
        if args.multiclass_probabilities_csv
        else load_latest(results_dir, "posthoc_multiclass_probabilities_*.csv")
    )
    calib_bins_path = (
        Path(args.calibration_bins_csv)
        if args.calibration_bins_csv
        else load_latest(results_dir, "posthoc_calibration_bins_*.csv")
    )
    decision_curve_path = (
        Path(args.decision_curve_csv)
        if args.decision_curve_csv
        else load_latest(results_dir, "posthoc_decision_curve_*.csv")
    )
    robustness_path = (
        Path(args.robustness_csv)
        if args.robustness_csv
        else load_latest(results_dir, "structural_robustness_*.csv")
    )

    agg_df = pd.read_csv(agg_path)
    save_boxplot(agg_df, "dominant_freq", "Dominant frequency (Hz)", out_dir, "fig_box_dominant_freq.png")
    save_boxplot(agg_df, "mean_strain", "Mean strain", out_dir, "fig_box_mean_strain.png")

    save_family_barplot(family_binary_path, "roc_auc_mean", "Mean ROC-AUC", out_dir, "fig_family_binary_auc.png")
    save_family_barplot(family_multi_path, "macro_f1_mean", "Mean macro-F1", out_dir, "fig_family_multiclass_macro_f1.png")

    binary_auc = save_binary_roc(binary_pred_path, out_dir, "fig_binary_roc.png")
    save_calibration(calib_bins_path, out_dir, "fig_binary_calibration.png")
    decision_summary = save_decision_curve(decision_curve_path, out_dir, "fig_decision_curve.png")
    multiclass_aucs = save_multiclass_roc(pred_path, prob_path, out_dir, "fig_multiclass_ovr_roc.png")
    save_robustness(robustness_path, out_dir, "fig_robustness.png")

    audit = {
        "fig_binary_roc": {
            "source_csv": str(binary_pred_path),
            "roc_auc": binary_auc,
            "note": "Uses binary LOOCV probabilities from posthoc_binary_predictions, matching Table III calibration metrics.",
        },
        "fig_multiclass_ovr_roc": {
            "prediction_csv": str(pred_path),
            "probability_csv": str(prob_path),
            "class_auc": multiclass_aucs,
        },
        "fig_decision_curve": decision_summary,
    }
    audit_path = out_dir / "figure_regeneration_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(out_dir), "audit": str(audit_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
