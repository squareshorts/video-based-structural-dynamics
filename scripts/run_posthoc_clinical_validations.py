from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut, RepeatedStratifiedKFold, permutation_test_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run posthoc clinical validation analyses on structural features.")
    parser.add_argument("--features-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--outer-repeats", type=int, default=5)
    parser.add_argument(
        "--submission",
        action="store_true",
        help="Fail closed unless posthoc validation is run with manuscript-grade resampling counts.",
    )
    parser.add_argument("--min-submission-bootstrap", type=int, default=300)
    parser.add_argument("--min-submission-permutations", type=int, default=200)
    parser.add_argument("--max-submission-pvalue", type=float, default=0.01)
    return parser.parse_args()


def build_estimator() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=4000, class_weight="balanced")),
        ]
    )


def build_multiclass_weighted_estimator(class_weight: str | None = "balanced") -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=4000, class_weight=class_weight, multi_class="auto")),
        ]
    )


def family_columns(df: pd.DataFrame, family: str) -> list[str]:
    appearance = [col for col in df.columns if col.startswith("appearance_")]
    motion = [col for col in df.columns if col.startswith("motion_")]
    structural = [col for col in df.columns if col.startswith("struct_")]
    source_covariates = [col for col in df.columns if col.startswith("source_") and col != "source_domain"]

    groups = {
        "appearance_only": appearance,
        "motion_only": motion,
        "structural_only": structural,
        "appearance_motion": appearance + motion,
        "appearance_structural": appearance + structural,
        "motion_structural": motion + structural,
        "all_features": appearance + motion + structural,
        "all_plus_probe": appearance + motion + structural + ["probe_is_linear"],
        "covariates_only": ["probe_is_linear"] + source_covariates,
        "covariates_plus_structural": structural + ["probe_is_linear"] + source_covariates,
    }
    if family not in groups:
        raise ValueError(f"Unknown family: {family}")
    return groups[family]


def compute_ece_mce(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float, pd.DataFrame]:
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    bins = pd.qcut(y_prob, q=min(n_bins, len(np.unique(y_prob))), duplicates="drop")
    frame = pd.DataFrame({"y": y_true, "prob": y_prob, "bin": bins})
    grouped = frame.groupby("bin", observed=True)
    rows = []
    ece = 0.0
    mce = 0.0
    total = len(frame)
    for interval, group in grouped:
        pred_mean = float(group["prob"].mean())
        true_mean = float(group["y"].mean())
        gap = abs(pred_mean - true_mean)
        weight = len(group) / total
        ece += weight * gap
        mce = max(mce, gap)
        rows.append(
            {
                "bin": str(interval),
                "count": int(len(group)),
                "pred_mean": pred_mean,
                "true_mean": true_mean,
                "abs_gap": gap,
            }
        )
    bin_df = pd.DataFrame(rows)
    return float(ece), float(mce), bin_df


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else math.nan,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else math.nan,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else math.nan,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else math.nan,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }


def binary_metrics_with_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray
) -> dict[str, float]:
    y_pred = (y_prob >= thresholds).astype(int)
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else math.nan,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else math.nan,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else math.nan,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else math.nan,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    one_hot = np.zeros((len(y_true), len(labels)))
    for idx, value in enumerate(y_true):
        one_hot[idx, value] = 1.0
    valid = np.where(one_hot.sum(axis=0) > 0)[0]
    metrics["macro_ovr_auc"] = (
        float(roc_auc_score(one_hot[:, valid], y_prob[:, valid], multi_class="ovr", average="macro"))
        if len(valid) >= 2
        else math.nan
    )
    return metrics


def aligned_predict_proba(model: Pipeline, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    raw = model.predict_proba(X)
    aligned = np.zeros((len(X), len(labels)), dtype=float)
    model_classes = getattr(model, "classes_", None)
    if model_classes is None:
        model_classes = getattr(model[-1], "classes_", None)
    if model_classes is None:
        raise RuntimeError("Model does not expose classes_ for probability alignment.")
    for src_idx, class_value in enumerate(model_classes):
        aligned[:, int(class_value)] = raw[:, src_idx]
    return aligned


def bootstrap_ci(rows: list[dict[str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    out = []
    for column in frame.columns:
        arr = frame[column].dropna().to_numpy(dtype=float)
        out.append(
            {
                "metric": column,
                "mean": float(arr.mean()) if arr.size else math.nan,
                "ci_low": float(np.percentile(arr, 2.5)) if arr.size else math.nan,
                "ci_high": float(np.percentile(arr, 97.5)) if arr.size else math.nan,
                "n": int(arr.size),
            }
        )
    return pd.DataFrame(out)


def enforce_submission_inputs(args: argparse.Namespace) -> None:
    if not args.submission:
        return
    if args.bootstrap < args.min_submission_bootstrap:
        raise ValueError(
            f"Submission mode requires at least {args.min_submission_bootstrap} bootstrap draw attempts; "
            f"got {args.bootstrap}."
        )
    if args.permutations < args.min_submission_permutations:
        raise ValueError(
            f"Submission mode requires at least {args.min_submission_permutations} permutations; "
            f"got {args.permutations}."
        )


def enforce_submission_outputs(
    args: argparse.Namespace,
    binary_bootstrap: pd.DataFrame,
    multiclass_bootstrap: pd.DataFrame,
    permutation_df: pd.DataFrame,
) -> None:
    if not args.submission:
        return
    if binary_bootstrap["n"].min() <= 0:
        raise ValueError("Submission mode produced no valid binary bootstrap evaluations.")
    if multiclass_bootstrap["n"].min() <= 0:
        raise ValueError("Submission mode produced no valid multiclass bootstrap evaluations.")
    if "n_permutations" not in permutation_df.columns:
        raise ValueError("Submission mode requires permutation outputs to record n_permutations.")
    if int(permutation_df["n_permutations"].min()) < args.min_submission_permutations:
        raise ValueError(
            "Submission mode permutation output does not match the requested manuscript-grade count."
        )
    failed = permutation_df[permutation_df["pvalue"] >= args.max_submission_pvalue]
    if not failed.empty:
        rows = failed[["task", "metric", "pvalue"]].to_dict(orient="records")
        raise ValueError(
            f"Submission mode requires p < {args.max_submission_pvalue}; failed rows: {rows}"
        )


def pick_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    candidates = np.unique(np.clip(y_prob, 0.0, 1.0))
    if len(candidates) == 0:
        return 0.5
    best_threshold = 0.5
    best_score = -np.inf
    for threshold in candidates:
        y_pred = (y_prob >= threshold).astype(int)
        score = balanced_accuracy_score(y_true, y_pred)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def make_source_covariates(df: pd.DataFrame) -> pd.DataFrame:
    source_dummies = pd.get_dummies(df["source_domain"], prefix="source", drop_first=False)
    return pd.concat([df.copy(), source_dummies], axis=1)


def safe_calibrator(estimator: Pipeline) -> CalibratedClassifierCV:
    try:
        return CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3)
    except TypeError:
        return CalibratedClassifierCV(base_estimator=estimator, method="sigmoid", cv=3)


def repeated_binary_calibration(
    X: np.ndarray, y: np.ndarray, seed: int, outer_splits: int, outer_repeats: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = RepeatedStratifiedKFold(n_splits=outer_splits, n_repeats=outer_repeats, random_state=seed)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y), start=1):
        base = build_estimator()
        base.fit(X[train_idx], y[train_idx])
        raw_prob = base.predict_proba(X[test_idx])[:, 1]

        calibrated = safe_calibrator(build_estimator())
        calibrated.fit(X[train_idx], y[train_idx])
        cal_prob = calibrated.predict_proba(X[test_idx])[:, 1]

        fold_row = {"fold": fold}
        fold_row.update({f"raw_{k}": v for k, v in binary_metrics(y[test_idx], raw_prob).items()})
        fold_row.update({f"cal_{k}": v for k, v in binary_metrics(y[test_idx], cal_prob).items()})
        rows.append(fold_row)
    fold_df = pd.DataFrame(rows)

    base_full = build_estimator()
    loo = LeaveOneOut()
    raw_probs = np.zeros(len(y), dtype=float)
    cal_probs = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in loo.split(X, y):
        base_full.fit(X[train_idx], y[train_idx])
        raw_probs[test_idx[0]] = base_full.predict_proba(X[test_idx])[:, 1][0]
        calibrated = safe_calibrator(build_estimator())
        calibrated.fit(X[train_idx], y[train_idx])
        cal_probs[test_idx[0]] = calibrated.predict_proba(X[test_idx])[:, 1][0]

    raw_ece, raw_mce, raw_bins = compute_ece_mce(y, raw_probs)
    cal_ece, cal_mce, cal_bins = compute_ece_mce(y, cal_probs)
    summary = pd.DataFrame(
        [
            {
                "stage": "before_recalibration",
                **binary_metrics(y, raw_probs),
                "ece": raw_ece,
                "mce": raw_mce,
            },
            {
                "stage": "after_recalibration",
                **binary_metrics(y, cal_probs),
                "ece": cal_ece,
                "mce": cal_mce,
            },
        ]
    )
    bins = pd.concat(
        [
            raw_bins.assign(stage="before_recalibration"),
            cal_bins.assign(stage="after_recalibration"),
        ],
        ignore_index=True,
    )
    return summary, bins


def bootstrap_binary_performance(X: np.ndarray, y: np.ndarray, n_bootstrap: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_bootstrap):
        train_idx = rng.integers(0, len(y), len(y))
        mask = np.ones(len(y), dtype=bool)
        mask[np.unique(train_idx)] = False
        test_idx = np.where(mask)[0]
        if len(test_idx) < 4 or len(np.unique(y[test_idx])) < 2 or len(np.unique(y[train_idx])) < 2:
            continue
        model = build_estimator()
        model.fit(X[train_idx], y[train_idx])
        prob = model.predict_proba(X[test_idx])[:, 1]
        rows.append(binary_metrics(y[test_idx], prob))
    return bootstrap_ci(rows)


def bootstrap_multiclass_performance(
    X: np.ndarray, y: np.ndarray, labels: np.ndarray, n_bootstrap: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_bootstrap):
        train_idx = rng.integers(0, len(y), len(y))
        mask = np.ones(len(y), dtype=bool)
        mask[np.unique(train_idx)] = False
        test_idx = np.where(mask)[0]
        if len(test_idx) < 4 or len(np.unique(y[test_idx])) < 2 or len(np.unique(y[train_idx])) < 2:
            continue
        model = build_estimator()
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        prob = aligned_predict_proba(model, X[test_idx], labels)
        rows.append(multiclass_metrics(y[test_idx], pred, prob, labels))
    return bootstrap_ci(rows)


def probe_transfer_analysis(df: pd.DataFrame, feature_cols: list[str], label_encoder: LabelEncoder) -> tuple[pd.DataFrame, pd.DataFrame]:
    binary_rows = []
    multi_rows = []
    for train_probe, test_probe in [("convex", "linear"), ("linear", "convex")]:
        train_df = df[df["probe"] == train_probe]
        test_df = df[df["probe"] == test_probe]
        X_train = train_df[feature_cols].to_numpy(dtype=float)
        X_test = test_df[feature_cols].to_numpy(dtype=float)

        y_train_bin = (train_df["label"] == "covid").astype(int).to_numpy()
        y_test_bin = (test_df["label"] == "covid").astype(int).to_numpy()
        if len(np.unique(y_train_bin)) > 1 and len(np.unique(y_test_bin)) > 1:
            model = build_estimator()
            model.fit(X_train, y_train_bin)
            prob = model.predict_proba(X_test)[:, 1]
            binary_rows.append({"train_probe": train_probe, "test_probe": test_probe, **binary_metrics(y_test_bin, prob)})

        y_train_multi = label_encoder.transform(train_df["label"])
        y_test_multi = label_encoder.transform(test_df["label"])
        if len(np.unique(y_train_multi)) > 1:
            model = build_estimator()
            model.fit(X_train, y_train_multi)
            pred = model.predict(X_test)
            prob = aligned_predict_proba(model, X_test, np.arange(len(label_encoder.classes_)))
            multi_rows.append(
                {"train_probe": train_probe, "test_probe": test_probe, **multiclass_metrics(y_test_multi, pred, prob, np.arange(len(label_encoder.classes_)))}
            )
    return pd.DataFrame(binary_rows), pd.DataFrame(multi_rows)


def probe_specific_threshold_analysis(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    rows = []
    for probe in sorted(df["probe"].unique()):
        subset = df[df["probe"] == probe].reset_index(drop=True)
        X = subset[feature_cols].to_numpy(dtype=float)
        y = (subset["label"] == "covid").astype(int).to_numpy()
        if len(subset) < 4 or len(np.unique(y)) < 2:
            continue
        loo = LeaveOneOut()
        probs = np.zeros(len(subset), dtype=float)
        thresholds = np.zeros(len(subset), dtype=float)
        for train_idx, test_idx in loo.split(X, y):
            model = build_estimator()
            model.fit(X[train_idx], y[train_idx])
            train_prob = model.predict_proba(X[train_idx])[:, 1]
            thresholds[test_idx[0]] = pick_best_threshold(y[train_idx], train_prob)
            probs[test_idx[0]] = model.predict_proba(X[test_idx])[:, 1][0]
        row = {"probe": probe, "mean_threshold": float(np.mean(thresholds))}
        row.update(binary_metrics_with_thresholds(y, probs, thresholds))
        rows.append(row)
    return pd.DataFrame(rows)


def decision_curve(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    prevalence = float(np.mean(y_true))
    rows = []
    for threshold in np.arange(0.05, 0.96, 0.05):
        y_pred = (y_prob >= threshold).astype(int)
        tp = float(np.sum((y_true == 1) & (y_pred == 1)))
        fp = float(np.sum((y_true == 0) & (y_pred == 1)))
        net_benefit = tp / len(y_true) - fp / len(y_true) * (threshold / (1.0 - threshold))
        treat_all = prevalence - (1.0 - prevalence) * (threshold / (1.0 - threshold))
        rows.append(
            {
                "threshold": threshold,
                "model_net_benefit": net_benefit,
                "treat_all_net_benefit": treat_all,
                "treat_none_net_benefit": 0.0,
            }
        )
    return pd.DataFrame(rows)


def conservative_exam_group(video: str) -> str:
    stem = Path(video).stem.lower()
    stem = re.sub(r"(_trimmed|_crop)$", "", stem)
    stem = re.sub(r"_clip\d+$", "", stem)
    stem = re.sub(r"_file\d+$", "", stem)
    return stem


def group_level_validation(
    df: pd.DataFrame, feature_cols: list[str], label_encoder: LabelEncoder
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = df["exam_group"].to_numpy()
    logo = LeaveOneGroupOut()

    binary_truth = []
    binary_prob = []
    multi_truth = []
    multi_pred = []
    multi_prob = []

    X = df[feature_cols].to_numpy(dtype=float)
    y_bin = (df["label"] == "covid").astype(int).to_numpy()
    y_multi = label_encoder.transform(df["label"])

    for train_idx, test_idx in logo.split(X, y_multi, groups):
        if len(np.unique(groups[test_idx])) != 1:
            continue
        if len(np.unique(y_bin[train_idx])) > 1:
            binary_model = build_estimator()
            binary_model.fit(X[train_idx], y_bin[train_idx])
            binary_truth.append(int(np.round(np.mean(y_bin[test_idx]))))
            binary_prob.append(float(np.mean(binary_model.predict_proba(X[test_idx])[:, 1])))

        if len(np.unique(y_multi[train_idx])) > 1:
            multi_model = build_estimator()
            multi_model.fit(X[train_idx], y_multi[train_idx])
            probs = aligned_predict_proba(multi_model, X[test_idx], np.arange(len(label_encoder.classes_)))
            avg_prob = np.mean(probs, axis=0)
            multi_truth.append(int(pd.Series(y_multi[test_idx]).mode().iloc[0]))
            multi_pred.append(int(np.argmax(avg_prob)))
            multi_prob.append(avg_prob)

    exam_counts = df.groupby("exam_group").size().reset_index(name="n_clips")
    binary_df = pd.DataFrame([binary_metrics(np.asarray(binary_truth), np.asarray(binary_prob))]) if len(binary_truth) >= 4 and len(np.unique(binary_truth)) > 1 else pd.DataFrame()
    if multi_truth:
        multi_prob_arr = np.stack(multi_prob, axis=0)
        multi_df = pd.DataFrame(
            [multiclass_metrics(np.asarray(multi_truth), np.asarray(multi_pred), multi_prob_arr, np.arange(len(label_encoder.classes_)))]
        )
    else:
        multi_df = pd.DataFrame()
    return exam_counts, binary_df, multi_df


def source_failure_analysis(
    df: pd.DataFrame, feature_cols: list[str], label_encoder: LabelEncoder
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    class_rows = []
    for domain in sorted(df["source_domain"].unique()):
        train_df = df[df["source_domain"] != domain]
        test_df = df[df["source_domain"] == domain]
        X_train = train_df[feature_cols].to_numpy(dtype=float)
        X_test = test_df[feature_cols].to_numpy(dtype=float)

        y_train_bin = (train_df["label"] == "covid").astype(int).to_numpy()
        y_test_bin = (test_df["label"] == "covid").astype(int).to_numpy()
        if len(np.unique(y_train_bin)) > 1:
            model = build_estimator()
            model.fit(X_train, y_train_bin)
            prob = model.predict_proba(X_test)[:, 1]
            row = {"heldout_domain": domain, "task": "binary", "n_test": int(len(test_df))}
            row.update(binary_metrics(y_test_bin, prob))
            rows.append(row)

        y_train_multi = label_encoder.transform(train_df["label"])
        y_test_multi = label_encoder.transform(test_df["label"])
        if len(np.unique(y_train_multi)) > 1:
            model = build_estimator()
            model.fit(X_train, y_train_multi)
            pred = model.predict(X_test)
            prob = aligned_predict_proba(model, X_test, np.arange(len(label_encoder.classes_)))
            row = {"heldout_domain": domain, "task": "multiclass", "n_test": int(len(test_df))}
            row.update(multiclass_metrics(y_test_multi, pred, prob, np.arange(len(label_encoder.classes_))))
            rows.append(row)

            precision, recall, _, support = precision_recall_fscore_support(
                y_test_multi, pred, labels=np.arange(len(label_encoder.classes_)), zero_division=0
            )
            for idx, class_name in enumerate(label_encoder.classes_):
                class_rows.append(
                    {
                        "heldout_domain": domain,
                        "label": class_name,
                        "support": int(support[idx]),
                        "precision": float(precision[idx]),
                        "recall": float(recall[idx]),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(class_rows)


def pooled_domain_mapping(series: pd.Series, min_count: int = 3) -> pd.Series:
    counts = series.value_counts()
    small = set(counts[counts < min_count].index)
    return series.map(lambda value: "pooled_tiny" if value in small else value)


def source_failure_analysis_with_groups(
    df: pd.DataFrame, feature_cols: list[str], label_encoder: LabelEncoder, domain_series: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tmp = df.copy()
    tmp["eval_domain"] = domain_series.to_numpy()
    rows = []
    class_rows = []
    for domain in sorted(tmp["eval_domain"].unique()):
        train_df = tmp[tmp["eval_domain"] != domain]
        test_df = tmp[tmp["eval_domain"] == domain]
        X_train = train_df[feature_cols].to_numpy(dtype=float)
        X_test = test_df[feature_cols].to_numpy(dtype=float)
        y_train_bin = (train_df["label"] == "covid").astype(int).to_numpy()
        y_test_bin = (test_df["label"] == "covid").astype(int).to_numpy()
        if len(np.unique(y_train_bin)) > 1 and len(np.unique(y_test_bin)) > 1:
            model = build_estimator()
            model.fit(X_train, y_train_bin)
            prob = model.predict_proba(X_test)[:, 1]
            row = {"heldout_domain": domain, "task": "binary", "n_test": int(len(test_df))}
            row.update(binary_metrics(y_test_bin, prob))
            rows.append(row)
        y_train_multi = label_encoder.transform(train_df["label"])
        y_test_multi = label_encoder.transform(test_df["label"])
        if len(np.unique(y_train_multi)) > 1:
            model = build_estimator()
            model.fit(X_train, y_train_multi)
            pred = model.predict(X_test)
            prob = aligned_predict_proba(model, X_test, np.arange(len(label_encoder.classes_)))
            row = {"heldout_domain": domain, "task": "multiclass", "n_test": int(len(test_df))}
            row.update(multiclass_metrics(y_test_multi, pred, prob, np.arange(len(label_encoder.classes_))))
            rows.append(row)
            precision, recall, _, support = precision_recall_fscore_support(
                y_test_multi, pred, labels=np.arange(len(label_encoder.classes_)), zero_division=0
            )
            for idx, class_name in enumerate(label_encoder.classes_):
                class_rows.append(
                    {
                        "heldout_domain": domain,
                        "label": class_name,
                        "support": int(support[idx]),
                        "precision": float(precision[idx]),
                        "recall": float(recall[idx]),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(class_rows)


def multiclass_loocv_analysis(
    df: pd.DataFrame, feature_cols: list[str], label_encoder: LabelEncoder
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X = df[feature_cols].to_numpy(dtype=float)
    y = label_encoder.transform(df["label"])
    loo = LeaveOneOut()
    preds = np.zeros(len(df), dtype=int)
    probs = np.zeros((len(df), len(label_encoder.classes_)), dtype=float)
    for train_idx, test_idx in loo.split(X, y):
        model = build_estimator()
        model.fit(X[train_idx], y[train_idx])
        preds[test_idx[0]] = model.predict(X[test_idx])[0]
        probs[test_idx[0], :] = aligned_predict_proba(model, X[test_idx], np.arange(len(label_encoder.classes_)))[0]

    precision, recall, f1, support = precision_recall_fscore_support(
        y, preds, labels=np.arange(len(label_encoder.classes_)), zero_division=0
    )
    class_rows = []
    for idx, class_name in enumerate(label_encoder.classes_):
        truth = (y == idx).astype(int)
        class_rows.append(
            {
                "label": class_name,
                "support": int(support[idx]),
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "ovr_auc": float(roc_auc_score(truth, probs[:, idx])) if len(np.unique(truth)) > 1 else math.nan,
            }
        )
    cm = confusion_matrix(y, preds, labels=np.arange(len(label_encoder.classes_)))
    cm_df = pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_)
    pred_rows = pd.DataFrame(
        {
            "video": df["video"],
            "true_label": df["label"],
            "predicted_label": label_encoder.inverse_transform(preds),
            "correct": df["label"].to_numpy() == label_encoder.inverse_transform(preds),
        }
    )
    return pd.DataFrame(class_rows), cm_df, pred_rows


def viral_collapse_analysis(pred_df: pd.DataFrame, prob_df: pd.DataFrame) -> pd.DataFrame:
    merged = pred_df.merge(prob_df, on="video", how="left")
    viral = merged[merged["true_label"] == "viral"].copy()
    if viral.empty:
        return pd.DataFrame()
    competitor_cols = [col for col in viral.columns if col.startswith("prob_") and col != "prob_viral"]
    viral["max_nonviral_prob"] = viral[competitor_cols].max(axis=1)
    viral["viral_gap"] = viral["prob_viral"] - viral["max_nonviral_prob"]
    return viral[
        ["video", "true_label", "predicted_label", "correct", "prob_viral", "max_nonviral_prob", "viral_gap"] + competitor_cols
    ].sort_values("viral_gap")


def paired_incremental_bootstrap(
    df: pd.DataFrame,
    left_cols: list[str],
    right_cols: list[str],
    task: str,
    labels: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y_bin = (df["label"] == "covid").astype(int).to_numpy()
    y_multi = labels
    rows = []
    for _ in range(n_bootstrap):
        train_idx = rng.integers(0, len(df), len(df))
        mask = np.ones(len(df), dtype=bool)
        mask[np.unique(train_idx)] = False
        test_idx = np.where(mask)[0]
        if len(test_idx) < 4:
            continue
        if task == "binary":
            y_train = y_bin[train_idx]
            y_test = y_bin[test_idx]
            if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
                continue
            left_model = build_estimator()
            right_model = build_estimator()
            left_model.fit(df.iloc[train_idx][left_cols], y_train)
            right_model.fit(df.iloc[train_idx][right_cols], y_train)
            left_prob = left_model.predict_proba(df.iloc[test_idx][left_cols])[:, 1]
            right_prob = right_model.predict_proba(df.iloc[test_idx][right_cols])[:, 1]
            rows.append(
                {
                    "delta_roc_auc": float(roc_auc_score(y_test, right_prob) - roc_auc_score(y_test, left_prob)),
                    "delta_pr_auc": float(average_precision_score(y_test, right_prob) - average_precision_score(y_test, left_prob)),
                }
            )
        else:
            y_train = y_multi[train_idx]
            y_test = y_multi[test_idx]
            if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
                continue
            left_model = build_estimator()
            right_model = build_estimator()
            left_model.fit(df.iloc[train_idx][left_cols], y_train)
            right_model.fit(df.iloc[train_idx][right_cols], y_train)
            left_pred = left_model.predict(df.iloc[test_idx][left_cols])
            right_pred = right_model.predict(df.iloc[test_idx][right_cols])
            rows.append(
                {
                    "delta_macro_f1": float(
                        f1_score(y_test, right_pred, average="macro", zero_division=0)
                        - f1_score(y_test, left_pred, average="macro", zero_division=0)
                    )
                }
            )
    return bootstrap_ci(rows)


def final_model_permutation_tests(
    X_binary: np.ndarray,
    y_binary: np.ndarray,
    X_multi: np.ndarray,
    y_multi: np.ndarray,
    seed: int,
    n_permutations: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    binary_estimator = build_estimator()
    binary_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    binary_score, binary_null, binary_p = permutation_test_score(
        binary_estimator,
        X_binary,
        y_binary,
        scoring="roc_auc",
        cv=binary_cv,
        n_permutations=n_permutations,
        random_state=seed,
        n_jobs=1,
    )
    multi_estimator = build_multiclass_weighted_estimator(class_weight="balanced")
    multi_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    multi_score, multi_null, multi_p = permutation_test_score(
        multi_estimator,
        X_multi,
        y_multi,
        scoring="f1_macro",
        cv=multi_cv,
        n_permutations=n_permutations,
        random_state=seed,
        n_jobs=1,
    )
    summary = pd.DataFrame(
        [
            {
                "task": "binary",
                "metric": "roc_auc",
                "score": float(binary_score),
                "pvalue": float(binary_p),
                "n_permutations": int(n_permutations),
                "seed": int(seed),
                "cv": "RepeatedStratifiedKFold(n_splits=5,n_repeats=5)",
            },
            {
                "task": "multiclass",
                "metric": "macro_f1",
                "score": float(multi_score),
                "pvalue": float(multi_p),
                "n_permutations": int(n_permutations),
                "seed": int(seed),
                "cv": "RepeatedStratifiedKFold(n_splits=5,n_repeats=5)",
            },
        ]
    )
    null_rows = []
    for idx, value in enumerate(binary_null, start=1):
        null_rows.append(
            {
                "task": "binary",
                "metric": "roc_auc",
                "permutation_index": idx,
                "null_score": float(value),
                "seed": int(seed),
            }
        )
    for idx, value in enumerate(multi_null, start=1):
        null_rows.append(
            {
                "task": "multiclass",
                "metric": "macro_f1",
                "permutation_index": idx,
                "null_score": float(value),
                "seed": int(seed),
            }
        )
    return summary, pd.DataFrame(null_rows)


def feature_level_stability(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in ["struct_mean_strain", "struct_max_strain", "struct_dominant_freq_mean"]:
        values = df[feature].to_numpy(dtype=float)
        signature_cv = df["temporal_window_signature_cv"].to_numpy(dtype=float)
        window_corr = df["temporal_window_corr_mean"].to_numpy(dtype=float)
        approx_agreement = 1.0 - np.clip(signature_cv, 0.0, 1.0)
        rows.append(
            {
                "feature": feature,
                "global_cv": float(np.std(values) / (np.abs(np.mean(values)) + 1e-12)),
                "mean_window_agreement_proxy": float(np.nanmean(approx_agreement)),
                "mean_signature_corr_context": float(np.nanmean(window_corr)),
            }
        )
    return pd.DataFrame(rows)


def class_weighted_multiclass_rerun(df: pd.DataFrame, feature_cols: list[str], label_encoder: LabelEncoder) -> pd.DataFrame:
    X = df[feature_cols].to_numpy(dtype=float)
    y = label_encoder.transform(df["label"])
    loo = LeaveOneOut()
    preds = np.zeros(len(df), dtype=int)
    probs = np.zeros((len(df), len(label_encoder.classes_)), dtype=float)
    for train_idx, test_idx in loo.split(X, y):
        model = build_multiclass_weighted_estimator(class_weight="balanced")
        model.fit(X[train_idx], y[train_idx])
        preds[test_idx[0]] = model.predict(X[test_idx])[0]
        probs[test_idx[0], :] = aligned_predict_proba(model, X[test_idx], np.arange(len(label_encoder.classes_)))[0]
    return pd.DataFrame(
        [multiclass_metrics(y, preds, probs, np.arange(len(label_encoder.classes_)))]
    )


def probe_conditioned_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = (
        df.groupby(["probe", "label"])[["struct_mean_strain", "struct_max_strain", "struct_dominant_freq_mean"]]
        .agg(["count", "mean", "std"])
        .reset_index()
    )

    rows = []
    for probe in sorted(df["probe"].unique()):
        subset = df[df["probe"] == probe]
        for feature in ["struct_mean_strain", "struct_max_strain", "struct_dominant_freq_mean"]:
            groups = [grp[feature].to_numpy() for _, grp in subset.groupby("label") if len(grp) > 0]
            if len(groups) >= 2:
                stat, pvalue = kruskal(*groups)
                rows.append({"probe": probe, "feature": feature, "kruskal_h": float(stat), "pvalue": float(pvalue)})
    return summary, pd.DataFrame(rows)


def save_calibration_plot(bin_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(6, 6))
    for stage, stage_df in bin_df.groupby("stage"):
        plt.plot(stage_df["pred_mean"], stage_df["true_mean"], marker="o", linewidth=2, label=stage)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title("Binary calibration before and after recalibration")
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_decision_curve(curve_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(7, 5))
    plt.plot(curve_df["threshold"], curve_df["model_net_benefit"], label="Model", linewidth=2)
    plt.plot(curve_df["threshold"], curve_df["treat_all_net_benefit"], label="Treat all", linestyle="--")
    plt.plot(curve_df["threshold"], curve_df["treat_none_net_benefit"], label="Treat none", linestyle=":")
    plt.xlabel("Threshold probability")
    plt.ylabel("Net benefit")
    plt.title("Decision-curve analysis")
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_binary_roc_plot(y_true: np.ndarray, y_prob: np.ndarray, out_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f"Final binary model (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Binary ROC curve for final motion-structural model")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> int:
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    args = parse_args()
    enforce_submission_inputs(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.features_csv)
    df = make_source_covariates(df)
    df["exam_group"] = df["video"].map(conservative_exam_group)

    label_encoder = LabelEncoder()
    label_encoder.fit(df["label"])
    multiclass_y = label_encoder.transform(df["label"])

    best_family = "motion_structural"
    X_binary = df[family_columns(df, best_family)].to_numpy(dtype=float)
    y_binary = (df["label"] == "covid").astype(int).to_numpy()
    X_multi = X_binary

    calibration_summary, calibration_bins = repeated_binary_calibration(
        X_binary, y_binary, seed=args.seed, outer_splits=args.outer_splits, outer_repeats=args.outer_repeats
    )
    binary_bootstrap = bootstrap_binary_performance(X_binary, y_binary, n_bootstrap=args.bootstrap, seed=args.seed)
    multiclass_bootstrap = bootstrap_multiclass_performance(
        X_multi, multiclass_y, np.arange(len(label_encoder.classes_)), n_bootstrap=args.bootstrap, seed=args.seed
    )
    probe_binary, probe_multi = probe_transfer_analysis(df, family_columns(df, best_family), label_encoder)
    exam_counts, exam_binary, exam_multi = group_level_validation(df, family_columns(df, best_family), label_encoder)
    source_summary, source_class = source_failure_analysis(df, family_columns(df, best_family), label_encoder)
    classwise, cm_df, pred_df = multiclass_loocv_analysis(df, family_columns(df, best_family), label_encoder)
    prob_columns = [f"prob_{label}" for label in label_encoder.classes_]
    X_loocv = df[family_columns(df, best_family)].to_numpy(dtype=float)
    y_loocv = label_encoder.transform(df["label"])
    loo_probs = np.zeros((len(df), len(label_encoder.classes_)), dtype=float)
    for train_idx, test_idx in LeaveOneOut().split(X_loocv, y_loocv):
        loocv_model = build_estimator()
        loocv_model.fit(X_loocv[train_idx], y_loocv[train_idx])
        loo_probs[test_idx[0], :] = aligned_predict_proba(loocv_model, X_loocv[test_idx], np.arange(len(label_encoder.classes_)))[0]
    prob_df = pd.DataFrame(loo_probs, columns=prob_columns)
    prob_df.insert(0, "video", df["video"].to_numpy())
    viral_collapse = viral_collapse_analysis(pred_df, prob_df)

    increment_binary = paired_incremental_bootstrap(
        df,
        family_columns(df, "appearance_only"),
        family_columns(df, "motion_structural"),
        task="binary",
        labels=multiclass_y,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )
    increment_multiclass = paired_incremental_bootstrap(
        df,
        family_columns(df, "appearance_only"),
        family_columns(df, "motion_structural"),
        task="multiclass",
        labels=multiclass_y,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )

    covariate_binary = paired_incremental_bootstrap(
        df,
        family_columns(df, "covariates_only"),
        family_columns(df, "covariates_plus_structural"),
        task="binary",
        labels=multiclass_y,
        n_bootstrap=args.bootstrap,
        seed=args.seed + 17,
    )
    covariate_multiclass = paired_incremental_bootstrap(
        df,
        family_columns(df, "covariates_only"),
        family_columns(df, "covariates_plus_structural"),
        task="multiclass",
        labels=multiclass_y,
        n_bootstrap=args.bootstrap,
        seed=args.seed + 17,
    )

    subgroup_summary, subgroup_stats = probe_conditioned_stats(df)
    probe_thresholds = probe_specific_threshold_analysis(df, family_columns(df, best_family))
    pooled_domains = pooled_domain_mapping(df["source_domain"], min_count=3)
    pooled_source_summary, pooled_source_class = source_failure_analysis_with_groups(
        df, family_columns(df, best_family), label_encoder, pooled_domains
    )
    permutation_df, permutation_null_df = final_model_permutation_tests(
        X_binary,
        y_binary,
        X_multi,
        multiclass_y,
        seed=args.seed,
        n_permutations=args.permutations,
    )
    enforce_submission_outputs(args, binary_bootstrap, multiclass_bootstrap, permutation_df)
    feature_stability_df = feature_level_stability(df)
    weighted_multi_df = class_weighted_multiclass_rerun(df, family_columns(df, best_family), label_encoder)

    loo = LeaveOneOut()
    raw_probs = np.zeros(len(y_binary), dtype=float)
    cal_probs = np.zeros(len(y_binary), dtype=float)
    for train_idx, test_idx in loo.split(X_binary, y_binary):
        raw_model = build_estimator()
        raw_model.fit(X_binary[train_idx], y_binary[train_idx])
        raw_probs[test_idx[0]] = raw_model.predict_proba(X_binary[test_idx])[:, 1][0]
        cal_model = safe_calibrator(build_estimator())
        cal_model.fit(X_binary[train_idx], y_binary[train_idx])
        cal_probs[test_idx[0]] = cal_model.predict_proba(X_binary[test_idx])[:, 1][0]
    binary_pred_df = df[["video", "label", "probe", "source_domain", "exam_group"]].copy()
    binary_pred_df["true_binary"] = y_binary
    binary_pred_df["prob_covid"] = raw_probs
    binary_pred_df["calibrated_prob_covid"] = cal_probs
    binary_pred_df["pred_binary"] = (raw_probs >= 0.5).astype(int)
    binary_pred_df["calibrated_pred_binary"] = (cal_probs >= 0.5).astype(int)
    binary_pred_df["correct"] = binary_pred_df["true_binary"] == binary_pred_df["pred_binary"]
    decision_df = decision_curve(y_binary, cal_probs)

    ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    calibration_summary_path = out_dir / f"posthoc_calibration_summary_{ts}.csv"
    calibration_bins_path = out_dir / f"posthoc_calibration_bins_{ts}.csv"
    calibration_png_path = out_dir / f"posthoc_calibration_{ts}.png"
    binary_bootstrap_path = out_dir / f"posthoc_binary_bootstrap_{ts}.csv"
    multiclass_bootstrap_path = out_dir / f"posthoc_multiclass_bootstrap_{ts}.csv"
    probe_binary_path = out_dir / f"posthoc_probe_transfer_binary_{ts}.csv"
    probe_multi_path = out_dir / f"posthoc_probe_transfer_multiclass_{ts}.csv"
    exam_counts_path = out_dir / f"posthoc_exam_groups_{ts}.csv"
    exam_binary_path = out_dir / f"posthoc_exam_level_binary_{ts}.csv"
    exam_multi_path = out_dir / f"posthoc_exam_level_multiclass_{ts}.csv"
    source_summary_path = out_dir / f"posthoc_source_failure_summary_{ts}.csv"
    source_class_path = out_dir / f"posthoc_source_failure_classwise_{ts}.csv"
    pooled_source_summary_path = out_dir / f"posthoc_source_failure_pooled_summary_{ts}.csv"
    pooled_source_class_path = out_dir / f"posthoc_source_failure_pooled_classwise_{ts}.csv"
    classwise_path = out_dir / f"posthoc_classwise_multiclass_{ts}.csv"
    cm_path = out_dir / f"posthoc_confusion_matrix_{ts}.csv"
    pred_path = out_dir / f"posthoc_multiclass_predictions_{ts}.csv"
    prob_path = out_dir / f"posthoc_multiclass_probabilities_{ts}.csv"
    binary_pred_path = out_dir / f"posthoc_binary_predictions_{ts}.csv"
    viral_collapse_path = out_dir / f"posthoc_viral_collapse_{ts}.csv"
    increment_binary_path = out_dir / f"posthoc_increment_binary_{ts}.csv"
    increment_multi_path = out_dir / f"posthoc_increment_multiclass_{ts}.csv"
    covariate_binary_path = out_dir / f"posthoc_covariate_binary_{ts}.csv"
    covariate_multi_path = out_dir / f"posthoc_covariate_multiclass_{ts}.csv"
    subgroup_summary_path = out_dir / f"posthoc_probe_label_summary_{ts}.csv"
    subgroup_stats_path = out_dir / f"posthoc_probe_conditioned_stats_{ts}.csv"
    probe_thresholds_path = out_dir / f"posthoc_probe_thresholds_{ts}.csv"
    permutation_path = out_dir / f"posthoc_final_model_permutation_{ts}.csv"
    permutation_null_path = out_dir / f"posthoc_final_model_permutation_null_{ts}.csv"
    feature_stability_path = out_dir / f"posthoc_feature_stability_{ts}.csv"
    weighted_multi_path = out_dir / f"posthoc_class_weighted_multiclass_{ts}.csv"
    decision_path = out_dir / f"posthoc_decision_curve_{ts}.csv"
    decision_png_path = out_dir / f"posthoc_decision_curve_{ts}.png"
    binary_roc_png_path = out_dir / f"posthoc_binary_roc_{ts}.png"
    summary_json_path = out_dir / f"posthoc_summary_{ts}.json"

    calibration_summary.to_csv(calibration_summary_path, index=False)
    calibration_bins.to_csv(calibration_bins_path, index=False)
    binary_bootstrap.to_csv(binary_bootstrap_path, index=False)
    multiclass_bootstrap.to_csv(multiclass_bootstrap_path, index=False)
    probe_binary.to_csv(probe_binary_path, index=False)
    probe_multi.to_csv(probe_multi_path, index=False)
    exam_counts.to_csv(exam_counts_path, index=False)
    exam_binary.to_csv(exam_binary_path, index=False)
    exam_multi.to_csv(exam_multi_path, index=False)
    source_summary.to_csv(source_summary_path, index=False)
    source_class.to_csv(source_class_path, index=False)
    pooled_source_summary.to_csv(pooled_source_summary_path, index=False)
    pooled_source_class.to_csv(pooled_source_class_path, index=False)
    classwise.to_csv(classwise_path, index=False)
    cm_df.to_csv(cm_path)
    pred_df.to_csv(pred_path, index=False)
    prob_df.to_csv(prob_path, index=False)
    binary_pred_df.to_csv(binary_pred_path, index=False)
    viral_collapse.to_csv(viral_collapse_path, index=False)
    increment_binary.to_csv(increment_binary_path, index=False)
    increment_multiclass.to_csv(increment_multi_path, index=False)
    covariate_binary.to_csv(covariate_binary_path, index=False)
    covariate_multiclass.to_csv(covariate_multi_path, index=False)
    subgroup_summary.to_csv(subgroup_summary_path, index=False)
    subgroup_stats.to_csv(subgroup_stats_path, index=False)
    probe_thresholds.to_csv(probe_thresholds_path, index=False)
    permutation_df.to_csv(permutation_path, index=False)
    permutation_null_df.to_csv(permutation_null_path, index=False)
    feature_stability_df.to_csv(feature_stability_path, index=False)
    weighted_multi_df.to_csv(weighted_multi_path, index=False)
    decision_df.to_csv(decision_path, index=False)

    save_calibration_plot(calibration_bins, calibration_png_path)
    save_decision_curve(decision_df, decision_png_path)
    save_binary_roc_plot(y_binary, raw_probs, binary_roc_png_path)

    summary = {
        "run_mode": "submission" if args.submission else "analysis",
        "best_family": best_family,
        "requested_bootstrap_draws": int(args.bootstrap),
        "requested_permutations": int(args.permutations),
        "valid_bootstrap_evaluations": {
            "binary_min_metric_n": int(binary_bootstrap["n"].min()),
            "binary_max_metric_n": int(binary_bootstrap["n"].max()),
            "multiclass_min_metric_n": int(multiclass_bootstrap["n"].min()),
            "multiclass_max_metric_n": int(multiclass_bootstrap["n"].max()),
            "note": (
                "n records valid out-of-bag bootstrap evaluations after impossible small-cohort "
                "resamples were skipped; requested_bootstrap_draws records the manuscript draw count."
            ),
        },
        "calibration": calibration_summary.to_dict(orient="records"),
        "binary_bootstrap": binary_bootstrap.to_dict(orient="records"),
        "multiclass_bootstrap": multiclass_bootstrap.to_dict(orient="records"),
        "probe_transfer_binary": probe_binary.to_dict(orient="records"),
        "probe_transfer_multiclass": probe_multi.to_dict(orient="records"),
        "probe_specific_thresholds": probe_thresholds.to_dict(orient="records"),
        "exam_group_count": int(exam_counts["exam_group"].nunique()),
        "multi_clip_exam_count": int((exam_counts["n_clips"] > 1).sum()),
        "classwise_multiclass": classwise.to_dict(orient="records"),
        "viral_collapse": viral_collapse.to_dict(orient="records"),
        "pooled_source_failure": pooled_source_summary.to_dict(orient="records"),
        "final_model_permutation": permutation_df.to_dict(orient="records"),
        "final_model_permutation_null": permutation_null_path.name,
        "feature_level_stability": feature_stability_df.to_dict(orient="records"),
        "class_weighted_multiclass": weighted_multi_df.to_dict(orient="records"),
        "binary_predictions": binary_pred_path.name,
        "binary_roc_figure": binary_roc_png_path.name,
    }
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "calibration_summary": str(calibration_summary_path),
                "binary_bootstrap": str(binary_bootstrap_path),
                "multiclass_bootstrap": str(multiclass_bootstrap_path),
                "probe_transfer_binary": str(probe_binary_path),
                "probe_transfer_multiclass": str(probe_multi_path),
                "exam_level_binary": str(exam_binary_path),
                "exam_level_multiclass": str(exam_multi_path),
                "source_failure_summary": str(source_summary_path),
                "source_failure_pooled_summary": str(pooled_source_summary_path),
                "classwise_multiclass": str(classwise_path),
                "confusion_matrix": str(cm_path),
                "binary_predictions": str(binary_pred_path),
                "viral_collapse": str(viral_collapse_path),
                "increment_binary": str(increment_binary_path),
                "increment_multiclass": str(increment_multi_path),
                "covariate_binary": str(covariate_binary_path),
                "covariate_multiclass": str(covariate_multi_path),
                "probe_thresholds": str(probe_thresholds_path),
                "final_model_permutation": str(permutation_path),
                "final_model_permutation_null": str(permutation_null_path),
                "feature_level_stability": str(feature_stability_path),
                "class_weighted_multiclass": str(weighted_multi_path),
                "decision_curve": str(decision_path),
                "binary_roc_figure": str(binary_roc_png_path),
                "summary": str(summary_json_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
