from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    LeaveOneGroupOut,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    permutation_test_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


FEATURES = ["mean_strain", "max_strain", "dominant_freq"]


@dataclass
class NestedResult:
    summary: dict
    fold_table: pd.DataFrame
    selected_models: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run informatics-grade validation on the per-video cohort table."
    )
    parser.add_argument("--agg-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--outer-repeats", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--permutations", type=int, default=200)
    return parser.parse_args()


def build_binary_models(seed: int) -> dict[str, object]:
    return {
        "gaussian_nb": Pipeline(
            [("scaler", StandardScaler()), ("clf", GaussianNB())]
        ),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, class_weight="balanced", random_state=seed
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
    }


def build_multiclass_models(seed: int) -> dict[str, object]:
    return {
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, class_weight="balanced", random_state=seed
        ),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
            ]
        ),
    }


def derive_source_domain(video_name: str) -> str:
    name = video_name.lower()
    rules = [
        (r"atlas", "atlas"),
        (r"combatting", "combatting"),
        (r"_avi_|avi_", "avi"),
        (r"litfl", "litfl"),
        (r"rippey", "rippey"),
        (r"radiopaeda", "radiopaeda"),
        (r"prospective", "prospective"),
        (r"h1n1|whitelung", "h1n1_family"),
        (r"reg_image", "reg_image"),
        (r"liftl", "liftl"),
        (r"normallungs", "normallungs"),
    ]
    for pattern, domain in rules:
        if re.search(pattern, name):
            return domain
    return "other"


def flatten_summary(metric_map: dict[str, list[float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, values in metric_map.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            out[f"{key}_mean"] = math.nan
            out[f"{key}_std"] = math.nan
            out[f"{key}_ci_low"] = math.nan
            out[f"{key}_ci_high"] = math.nan
            out[f"{key}_n"] = 0
            continue
        out[f"{key}_mean"] = float(arr.mean())
        out[f"{key}_std"] = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        out[f"{key}_ci_low"] = float(np.percentile(arr, 2.5))
        out[f"{key}_ci_high"] = float(np.percentile(arr, 97.5))
        out[f"{key}_n"] = int(arr.size)
    return out


def evaluate_binary_fold(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "sensitivity": tp / (tp + fn) if (tp + fn) else math.nan,
        "specificity": tn / (tn + fp) if (tn + fp) else math.nan,
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    else:
        out["roc_auc"] = math.nan
        out["pr_auc"] = math.nan
    return out


def evaluate_multiclass_fold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
    n_classes: int,
) -> dict[str, float]:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    if y_score is None:
        out["macro_ovr_auc"] = math.nan
        return out
    y_one_hot = np.zeros((len(y_true), n_classes))
    for idx, value in enumerate(y_true):
        y_one_hot[idx, value] = 1.0
    valid_classes = np.where(y_one_hot.sum(axis=0) > 0)[0]
    if len(valid_classes) < 2:
        out["macro_ovr_auc"] = math.nan
        return out
    out["macro_ovr_auc"] = roc_auc_score(
        y_one_hot[:, valid_classes],
        y_score[:, valid_classes],
        average="macro",
        multi_class="ovr",
    )
    return out


def nested_cv_selection(
    X: np.ndarray,
    y: np.ndarray,
    models: dict[str, object],
    task: str,
    seed: int,
    outer_splits: int,
    outer_repeats: int,
    inner_splits: int,
    n_classes: int | None = None,
) -> NestedResult:
    outer = RepeatedStratifiedKFold(
        n_splits=outer_splits, n_repeats=outer_repeats, random_state=seed
    )
    fold_rows: list[dict] = []
    selected = Counter()
    metric_map: dict[str, list[float]] = {}

    for fold_idx, (train_idx, test_idx) in enumerate(outer.split(X, y), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed + fold_idx)

        best_name = None
        best_score = -np.inf
        for model_name, model in models.items():
            inner_scores: list[float] = []
            for inner_train_idx, inner_val_idx in inner.split(X_train, y_train):
                X_inner_train, X_inner_val = X_train[inner_train_idx], X_train[inner_val_idx]
                y_inner_train, y_inner_val = y_train[inner_train_idx], y_train[inner_val_idx]
                estimator = clone(model)
                estimator.fit(X_inner_train, y_inner_train)
                if task == "binary":
                    if hasattr(estimator, "predict_proba"):
                        y_inner_score = estimator.predict_proba(X_inner_val)[:, 1]
                        score = roc_auc_score(y_inner_val, y_inner_score)
                    else:
                        y_inner_pred = estimator.predict(X_inner_val)
                        score = f1_score(y_inner_val, y_inner_pred, zero_division=0)
                else:
                    y_inner_pred = estimator.predict(X_inner_val)
                    score = f1_score(y_inner_val, y_inner_pred, average="macro", zero_division=0)
                inner_scores.append(score)
            mean_inner = float(np.mean(inner_scores))
            if mean_inner > best_score:
                best_score = mean_inner
                best_name = model_name

        assert best_name is not None
        selected[best_name] += 1
        best_model = clone(models[best_name])
        best_model.fit(X_train, y_train)
        y_pred = best_model.predict(X_test)

        row = {"fold": fold_idx, "selected_model": best_name, "inner_score": best_score}
        if task == "binary":
            if hasattr(best_model, "predict_proba"):
                y_score = best_model.predict_proba(X_test)[:, 1]
            else:
                y_score = y_pred.astype(float)
            row.update(evaluate_binary_fold(y_test, y_pred, y_score))
        else:
            y_score = best_model.predict_proba(X_test) if hasattr(best_model, "predict_proba") else None
            row.update(evaluate_multiclass_fold(y_test, y_pred, y_score, n_classes or 0))
        fold_rows.append(row)

    fold_df = pd.DataFrame(fold_rows)
    metric_cols = [
        c
        for c in fold_df.columns
        if c not in {"fold", "selected_model", "inner_score"}
    ]
    for col in metric_cols:
        metric_map[col] = fold_df[col].tolist()
    summary = flatten_summary(metric_map)
    return NestedResult(summary=summary, fold_table=fold_df, selected_models=dict(selected))


def source_domain_holdout(
    X: np.ndarray,
    y_binary: np.ndarray,
    y_multi: np.ndarray,
    groups: np.ndarray,
    binary_model,
    multiclass_model,
    n_classes: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    logo = LeaveOneGroupOut()
    binary_rows: list[dict] = []
    multi_rows: list[dict] = []
    for train_idx, test_idx in logo.split(X, y_binary, groups=groups):
        test_group = str(groups[test_idx[0]])
        X_train, X_test = X[train_idx], X[test_idx]

        # binary
        b_model = clone(binary_model)
        b_model.fit(X_train, y_binary[train_idx])
        b_pred = b_model.predict(X_test)
        b_score = (
            b_model.predict_proba(X_test)[:, 1]
            if hasattr(b_model, "predict_proba")
            else b_pred.astype(float)
        )
        b_metrics = evaluate_binary_fold(y_binary[test_idx], b_pred, b_score)
        b_metrics["heldout_domain"] = test_group
        b_metrics["n_test"] = int(len(test_idx))
        binary_rows.append(b_metrics)

        # multiclass
        m_model = clone(multiclass_model)
        m_model.fit(X_train, y_multi[train_idx])
        m_pred = m_model.predict(X_test)
        m_score = m_model.predict_proba(X_test) if hasattr(m_model, "predict_proba") else None
        m_metrics = evaluate_multiclass_fold(y_multi[test_idx], m_pred, m_score, n_classes=n_classes)
        m_metrics["heldout_domain"] = test_group
        m_metrics["n_test"] = int(len(test_idx))
        multi_rows.append(m_metrics)

    return pd.DataFrame(binary_rows), pd.DataFrame(multi_rows)


def calibration_analysis(
    X: np.ndarray,
    y: np.ndarray,
    model,
    seed: int,
    n_splits: int = 5,
) -> tuple[dict[str, float], pd.DataFrame]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_prob = np.zeros_like(y, dtype=float)
    for train_idx, test_idx in splitter.split(X, y):
        estimator = clone(model)
        estimator.fit(X[train_idx], y[train_idx])
        y_prob[test_idx] = estimator.predict_proba(X[test_idx])[:, 1]

    brier = brier_score_loss(y, y_prob)
    prob_true, prob_pred = calibration_curve(y, y_prob, n_bins=10, strategy="quantile")

    # ECE
    bins = np.quantile(y_prob, np.linspace(0, 1, 11))
    bins[0] = 0.0
    bins[-1] = 1.0
    ece = 0.0
    rows = []
    for i in range(10):
        left, right = bins[i], bins[i + 1]
        if i < 9:
            idx = (y_prob >= left) & (y_prob < right)
        else:
            idx = (y_prob >= left) & (y_prob <= right)
        if not np.any(idx):
            continue
        obs = float(np.mean(y[idx]))
        conf = float(np.mean(y_prob[idx]))
        weight = float(np.mean(idx))
        ece += abs(obs - conf) * weight
        rows.append(
            {
                "bin_left": left,
                "bin_right": right,
                "observed_rate": obs,
                "mean_predicted": conf,
                "count": int(np.sum(idx)),
            }
        )
    calib_df = pd.DataFrame(rows)
    summary = {"brier_score": float(brier), "ece": float(ece)}
    return summary, calib_df


def save_reliability_plot(calib_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    plt.plot(
        calib_df["mean_predicted"],
        calib_df["observed_rate"],
        marker="o",
        linewidth=2,
        color="#1d4ed8",
        label="Model",
    )
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed event rate")
    plt.title("Calibration curve (binary)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

    df = pd.read_csv(args.agg_csv)
    df = df.copy()
    df["source_domain"] = df["video"].map(derive_source_domain)
    X = df[FEATURES].to_numpy(dtype=float)
    y_binary = (df["label"] == "covid").astype(int).to_numpy()
    encoder = LabelEncoder()
    y_multi = encoder.fit_transform(df["label"])

    binary_models = build_binary_models(args.seed)
    multi_models = build_multiclass_models(args.seed)

    nested_binary = nested_cv_selection(
        X=X,
        y=y_binary,
        models=binary_models,
        task="binary",
        seed=args.seed,
        outer_splits=args.outer_splits,
        outer_repeats=args.outer_repeats,
        inner_splits=args.inner_splits,
    )
    nested_multi = nested_cv_selection(
        X=X,
        y=y_multi,
        models=multi_models,
        task="multiclass",
        seed=args.seed,
        outer_splits=args.outer_splits,
        outer_repeats=args.outer_repeats,
        inner_splits=args.inner_splits,
        n_classes=len(encoder.classes_),
    )

    best_binary_name = max(nested_binary.selected_models, key=nested_binary.selected_models.get)
    best_multi_name = max(nested_multi.selected_models, key=nested_multi.selected_models.get)
    best_binary_model = binary_models[best_binary_name]
    best_multi_model = multi_models[best_multi_name]

    domain_binary, domain_multi = source_domain_holdout(
        X=X,
        y_binary=y_binary,
        y_multi=y_multi,
        groups=df["source_domain"].to_numpy(),
        binary_model=best_binary_model,
        multiclass_model=best_multi_model,
        n_classes=len(encoder.classes_),
    )

    # permutation significance
    perm_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    binary_score, _, binary_p = permutation_test_score(
        clone(best_binary_model),
        X,
        y_binary,
        scoring="roc_auc",
        cv=perm_cv,
        n_permutations=args.permutations,
        random_state=args.seed,
        n_jobs=1,
    )
    multi_score, _, multi_p = permutation_test_score(
        clone(best_multi_model),
        X,
        y_multi,
        scoring="f1_macro",
        cv=perm_cv,
        n_permutations=args.permutations,
        random_state=args.seed + 1,
        n_jobs=1,
    )

    calibration_summary, calibration_bins = calibration_analysis(
        X=X,
        y=y_binary,
        model=clone(best_binary_model),
        seed=args.seed,
    )

    # write artifacts
    nested_binary_fold_path = out_dir / f"informatics_nested_binary_folds_{ts}.csv"
    nested_multi_fold_path = out_dir / f"informatics_nested_multiclass_folds_{ts}.csv"
    domain_binary_path = out_dir / f"informatics_domain_holdout_binary_{ts}.csv"
    domain_multi_path = out_dir / f"informatics_domain_holdout_multiclass_{ts}.csv"
    calibration_bins_path = out_dir / f"informatics_calibration_bins_{ts}.csv"
    calibration_png_path = out_dir / f"informatics_calibration_curve_{ts}.png"
    summary_json_path = out_dir / f"informatics_summary_{ts}.json"
    summary_md_path = out_dir / f"informatics_summary_{ts}.md"

    nested_binary.fold_table.to_csv(nested_binary_fold_path, index=False)
    nested_multi.fold_table.to_csv(nested_multi_fold_path, index=False)
    domain_binary.to_csv(domain_binary_path, index=False)
    domain_multi.to_csv(domain_multi_path, index=False)
    calibration_bins.to_csv(calibration_bins_path, index=False)
    save_reliability_plot(calibration_bins, calibration_png_path)

    summary = {
        "dataset": {
            "n_videos": int(len(df)),
            "labels": df["label"].value_counts().sort_index().to_dict(),
            "source_domains": df["source_domain"].value_counts().sort_index().to_dict(),
        },
        "nested_cv_binary": {
            "selected_model_counts": nested_binary.selected_models,
            **nested_binary.summary,
        },
        "nested_cv_multiclass": {
            "selected_model_counts": nested_multi.selected_models,
            **nested_multi.summary,
        },
        "source_holdout_binary": flatten_summary(
            {
                c: domain_binary[c].tolist()
                for c in domain_binary.columns
                if c not in {"heldout_domain", "n_test"}
            }
        ),
        "source_holdout_multiclass": flatten_summary(
            {
                c: domain_multi[c].tolist()
                for c in domain_multi.columns
                if c not in {"heldout_domain", "n_test"}
            }
        ),
        "permutation_tests": {
            "binary_model": best_binary_name,
            "binary_score": float(binary_score),
            "binary_pvalue": float(binary_p),
            "multiclass_model": best_multi_name,
            "multiclass_score": float(multi_score),
            "multiclass_pvalue": float(multi_p),
            "n_permutations": int(args.permutations),
        },
        "binary_calibration": {
            "model": best_binary_name,
            **calibration_summary,
        },
    }
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Informatics Evaluation Summary",
        "",
        f"- Dataset videos: {summary['dataset']['n_videos']}",
        f"- Nested CV binary selected model: `{best_binary_name}`",
        f"- Nested CV binary ROC-AUC mean: {summary['nested_cv_binary']['roc_auc_mean']:.3f}",
        f"- Nested CV multiclass selected model: `{best_multi_name}`",
        f"- Nested CV multiclass macro-F1 mean: {summary['nested_cv_multiclass']['macro_f1_mean']:.3f}",
        f"- Domain holdout binary ROC-AUC mean: {summary['source_holdout_binary']['roc_auc_mean']:.3f}",
        f"- Domain holdout multiclass macro-F1 mean: {summary['source_holdout_multiclass']['macro_f1_mean']:.3f}",
        f"- Permutation p-value (binary): {summary['permutation_tests']['binary_pvalue']:.4f}",
        f"- Permutation p-value (multiclass): {summary['permutation_tests']['multiclass_pvalue']:.4f}",
        f"- Binary calibration Brier score: {summary['binary_calibration']['brier_score']:.4f}",
        f"- Binary calibration ECE: {summary['binary_calibration']['ece']:.4f}",
        "",
    ]
    summary_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    outputs = {
        "summary_json": str(summary_json_path),
        "summary_md": str(summary_md_path),
        "nested_binary_folds": str(nested_binary_fold_path),
        "nested_multiclass_folds": str(nested_multi_fold_path),
        "domain_binary": str(domain_binary_path),
        "domain_multiclass": str(domain_multi_path),
        "calibration_bins": str(calibration_bins_path),
        "calibration_curve": str(calibration_png_path),
    }
    print(json.dumps(outputs, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
