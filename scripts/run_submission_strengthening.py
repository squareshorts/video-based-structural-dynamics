from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


DEFAULT_AGG_CSV = Path("Results/lung_cp_metrics_agg_per_video_20250811_194520.csv")
PRIMARY_FEATURES = ["mean_strain", "max_strain", "dominant_freq"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run validation, ablation, and benchmark analyses for manuscript strengthening."
    )
    parser.add_argument("--agg-csv", default=str(DEFAULT_AGG_CSV))
    parser.add_argument("--output-dir", default="Results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=5)
    return parser


def main() -> int:
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    args = build_parser().parse_args()
    df = pd.read_csv(args.agg_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

    binary_y = (df["label"] == "covid").astype(int).to_numpy()
    multiclass_encoder = LabelEncoder()
    multiclass_y = multiclass_encoder.fit_transform(df["label"])

    binary_models = build_binary_models(args.seed)
    multiclass_models = build_multiclass_models(args.seed)

    binary_bench = evaluate_model_family(
        df=df,
        y=binary_y,
        models=binary_models,
        feature_names=PRIMARY_FEATURES,
        include_probe=False,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        task="binary",
        seed=args.seed,
        class_names=None,
    )
    multiclass_bench = evaluate_model_family(
        df=df,
        y=multiclass_y,
        models=multiclass_models,
        feature_names=PRIMARY_FEATURES,
        include_probe=False,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        task="multiclass",
        seed=args.seed,
        class_names=list(multiclass_encoder.classes_),
    )

    binary_ablations = evaluate_ablations(
        df=df,
        y=binary_y,
        task="binary",
        seed=args.seed,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        class_names=None,
    )
    multiclass_ablations = evaluate_ablations(
        df=df,
        y=multiclass_y,
        task="multiclass",
        seed=args.seed,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        class_names=list(multiclass_encoder.classes_),
    )

    validation_summary = run_primary_validations(
        df=df,
        binary_y=binary_y,
        multiclass_y=multiclass_y,
        multiclass_classes=list(multiclass_encoder.classes_),
        seed=args.seed,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
    )

    binary_bench_path = out_dir / f"benchmark_binary_{timestamp}.csv"
    multiclass_bench_path = out_dir / f"benchmark_multiclass_{timestamp}.csv"
    binary_abl_path = out_dir / f"ablation_binary_{timestamp}.csv"
    multiclass_abl_path = out_dir / f"ablation_multiclass_{timestamp}.csv"
    summary_json_path = out_dir / f"validation_summary_{timestamp}.json"
    summary_md_path = out_dir / f"validation_summary_{timestamp}.md"

    binary_bench.to_csv(binary_bench_path, index=False)
    multiclass_bench.to_csv(multiclass_bench_path, index=False)
    binary_ablations.to_csv(binary_abl_path, index=False)
    multiclass_ablations.to_csv(multiclass_abl_path, index=False)
    summary_json_path.write_text(json.dumps(validation_summary, indent=2), encoding="utf-8")
    summary_md_path.write_text(
        render_markdown_summary(
            binary_bench=binary_bench,
            multiclass_bench=multiclass_bench,
            binary_ablations=binary_ablations,
            multiclass_ablations=multiclass_ablations,
            validation_summary=validation_summary,
        ),
        encoding="utf-8",
    )

    plot_ranked_metric(
        binary_bench,
        label_col="model",
        metric_col="roc_auc_mean",
        title="Binary benchmark comparison (ROC-AUC)",
        out_path=out_dir / f"benchmark_binary_auc_{timestamp}.png",
    )
    plot_ranked_metric(
        multiclass_bench,
        label_col="model",
        metric_col="macro_f1_mean",
        title="Multiclass benchmark comparison (macro-F1)",
        out_path=out_dir / f"benchmark_multiclass_macro_f1_{timestamp}.png",
    )
    plot_ranked_metric(
        binary_ablations,
        label_col="ablation",
        metric_col="roc_auc_mean",
        title="Binary ablation study (ROC-AUC)",
        out_path=out_dir / f"ablation_binary_auc_{timestamp}.png",
    )
    plot_ranked_metric(
        multiclass_ablations,
        label_col="ablation",
        metric_col="macro_f1_mean",
        title="Multiclass ablation study (macro-F1)",
        out_path=out_dir / f"ablation_multiclass_macro_f1_{timestamp}.png",
    )

    outputs = {
        "binary_benchmark": str(binary_bench_path),
        "multiclass_benchmark": str(multiclass_bench_path),
        "binary_ablation": str(binary_abl_path),
        "multiclass_ablation": str(multiclass_abl_path),
        "validation_summary_json": str(summary_json_path),
        "validation_summary_md": str(summary_md_path),
    }
    print(json.dumps(outputs, indent=2))
    return 0


def build_binary_models(seed: int) -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "rbf_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=False, class_weight="balanced", random_state=seed)),
            ]
        ),
        "knn": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=6, class_weight="balanced", random_state=seed
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
        "gaussian_nb": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GaussianNB()),
            ]
        ),
    }


def build_multiclass_models(seed: int) -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "rbf_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=False, class_weight="balanced", random_state=seed)),
            ]
        ),
        "knn": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=6, class_weight="balanced", random_state=seed
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
        "gaussian_nb": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GaussianNB()),
            ]
        ),
    }


def evaluate_model_family(
    df: pd.DataFrame,
    y: np.ndarray,
    models: dict[str, object],
    feature_names: list[str],
    include_probe: bool,
    n_splits: int,
    n_repeats: int,
    task: str,
    seed: int,
    class_names: list[str] | None,
) -> pd.DataFrame:
    rows = []
    X = design_matrix(df, feature_names, include_probe=include_probe)
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for name, model in models.items():
        metrics = evaluate_splits(
            model=model,
            X=X,
            y=y,
            splitter=splitter.split(X, y),
            task=task,
            class_names=class_names,
        )
        row = {"model": name, "features": "+".join(feature_names), "include_probe": include_probe}
        row.update(flatten_metric_summary(metrics))
        rows.append(row)
    sort_col = "roc_auc_mean" if task == "binary" else "macro_f1_mean"
    return pd.DataFrame(rows).sort_values(sort_col, ascending=False).reset_index(drop=True)


def evaluate_ablations(
    df: pd.DataFrame,
    y: np.ndarray,
    task: str,
    seed: int,
    n_splits: int,
    n_repeats: int,
    class_names: list[str] | None,
) -> pd.DataFrame:
    feature_sets = [
        (["mean_strain"], False, "mean_strain"),
        (["max_strain"], False, "max_strain"),
        (["dominant_freq"], False, "dominant_freq"),
        (["mean_strain", "max_strain"], False, "strain_pair"),
        (["mean_strain", "dominant_freq"], False, "mean_plus_freq"),
        (["max_strain", "dominant_freq"], False, "max_plus_freq"),
        (["mean_strain", "max_strain", "dominant_freq"], False, "all_three"),
        (["mean_strain", "max_strain", "dominant_freq"], True, "all_three_plus_probe"),
    ]
    base_model = (
        RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=seed)
        if task == "binary"
        else RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=seed)
    )
    rows = []
    for features, include_probe, label in feature_sets:
        X = design_matrix(df, features, include_probe=include_probe)
        splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
        metrics = evaluate_splits(
            model=base_model,
            X=X,
            y=y,
            splitter=splitter.split(X, y),
            task=task,
            class_names=class_names,
        )
        row = {"ablation": label, "features": "+".join(features), "include_probe": include_probe}
        row.update(flatten_metric_summary(metrics))
        rows.append(row)
    sort_col = "roc_auc_mean" if task == "binary" else "macro_f1_mean"
    return pd.DataFrame(rows).sort_values(sort_col, ascending=False).reset_index(drop=True)


def run_primary_validations(
    df: pd.DataFrame,
    binary_y: np.ndarray,
    multiclass_y: np.ndarray,
    multiclass_classes: list[str],
    seed: int,
    n_splits: int,
    n_repeats: int,
) -> dict:
    X = design_matrix(df, PRIMARY_FEATURES, include_probe=False)
    X_probe = design_matrix(df, PRIMARY_FEATURES, include_probe=True)
    binary_model = RandomForestClassifier(
        n_estimators=100, max_depth=6, class_weight="balanced", random_state=seed
    )
    multiclass_model = RandomForestClassifier(
        n_estimators=100, max_depth=6, class_weight="balanced", random_state=seed
    )

    repeated_binary = evaluate_splits(
        model=binary_model,
        X=X,
        y=binary_y,
        splitter=RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=seed
        ).split(X, binary_y),
        task="binary",
        class_names=None,
    )
    repeated_multiclass = evaluate_splits(
        model=multiclass_model,
        X=X,
        y=multiclass_y,
        splitter=RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=seed
        ).split(X, multiclass_y),
        task="multiclass",
        class_names=multiclass_classes,
    )
    probe_binary = evaluate_splits(
        model=binary_model,
        X=X_probe,
        y=binary_y,
        splitter=RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=seed
        ).split(X_probe, binary_y),
        task="binary",
        class_names=None,
    )
    probe_multiclass = evaluate_splits(
        model=multiclass_model,
        X=X_probe,
        y=multiclass_y,
        splitter=RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=seed
        ).split(X_probe, multiclass_y),
        task="multiclass",
        class_names=multiclass_classes,
    )
    loocv_binary = evaluate_splits(
        model=binary_model,
        X=X,
        y=binary_y,
        splitter=LeaveOneOut().split(X, binary_y),
        task="binary",
        class_names=None,
    )
    loocv_multiclass = evaluate_splits(
        model=multiclass_model,
        X=X,
        y=multiclass_y,
        splitter=LeaveOneOut().split(X, multiclass_y),
        task="multiclass",
        class_names=multiclass_classes,
    )
    return {
        "dataset": {
            "n_videos": int(len(df)),
            "labels": df["label"].value_counts().sort_index().to_dict(),
            "probes": df["probe"].value_counts().sort_index().to_dict(),
        },
        "binary_random_forest_repeated_cv": repeated_binary,
        "multiclass_random_forest_repeated_cv": repeated_multiclass,
        "binary_random_forest_with_probe_repeated_cv": probe_binary,
        "multiclass_random_forest_with_probe_repeated_cv": probe_multiclass,
        "binary_random_forest_loocv": loocv_binary,
        "multiclass_random_forest_loocv": loocv_multiclass,
    }


def design_matrix(df: pd.DataFrame, feature_names: list[str], include_probe: bool) -> pd.DataFrame:
    X = df[feature_names].copy()
    if include_probe:
        probe_dummies = pd.get_dummies(df["probe"], prefix="probe")
        X = pd.concat([X, probe_dummies], axis=1)
    return X.reset_index(drop=True)


def evaluate_splits(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    splitter,
    task: str,
    class_names: list[str] | None,
) -> dict[str, dict[str, float]]:
    collected: dict[str, list[float]] = {
        "accuracy": [],
        "balanced_accuracy": [],
    }
    if task == "binary":
        collected.update(
            {
                "f1": [],
                "roc_auc": [],
                "pr_auc": [],
                "sensitivity": [],
                "specificity": [],
            }
        )
    else:
        collected.update(
            {
                "macro_f1": [],
                "weighted_f1": [],
                "macro_ovr_auc": [],
            }
        )

    for train_idx, test_idx in splitter:
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        if len(np.unique(y_train)) < 2:
            continue

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        scores = get_scores(model, X_test)

        collected["accuracy"].append(accuracy_score(y_test, y_pred))
        collected["balanced_accuracy"].append(balanced_accuracy_score(y_test, y_pred))

        if task == "binary":
            collected["f1"].append(f1_score(y_test, y_pred, zero_division=0))
            score_vector = normalize_binary_scores(scores)
            if score_vector is not None and len(np.unique(y_test)) > 1:
                collected["roc_auc"].append(roc_auc_score(y_test, score_vector))
                collected["pr_auc"].append(average_precision_score(y_test, score_vector))
            else:
                collected["roc_auc"].append(math.nan)
                collected["pr_auc"].append(math.nan)
            sensitivity, specificity = sensitivity_specificity(y_test, y_pred)
            collected["sensitivity"].append(sensitivity)
            collected["specificity"].append(specificity)
        else:
            collected["macro_f1"].append(f1_score(y_test, y_pred, average="macro", zero_division=0))
            collected["weighted_f1"].append(f1_score(y_test, y_pred, average="weighted", zero_division=0))
            if (
                scores is not None
                and len(np.unique(y_test)) > 1
                and class_names is not None
            ):
                collected["macro_ovr_auc"].append(multiclass_auc(y_test, scores, len(class_names)))
            else:
                collected["macro_ovr_auc"].append(math.nan)

    return {metric: summarize(values) for metric, values in collected.items()}


def get_scores(model, X_test: pd.DataFrame):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)
    if hasattr(model, "decision_function"):
        return model.decision_function(X_test)
    return None


def normalize_binary_scores(scores):
    if scores is None:
        return None
    scores = np.asarray(scores)
    if scores.ndim == 2 and scores.shape[1] >= 2:
        return scores[:, 1]
    if scores.ndim == 1:
        return scores
    return None


def multiclass_auc(y_true: np.ndarray, scores, n_classes: int) -> float:
    scores = np.asarray(scores)
    if scores.ndim == 1:
        return math.nan
    y_true_bin = np.zeros((len(y_true), n_classes))
    for idx, value in enumerate(y_true):
        y_true_bin[idx, value] = 1
    valid_columns = np.where(y_true_bin.sum(axis=0) > 0)[0]
    if len(valid_columns) < 2:
        return math.nan
    return float(
        roc_auc_score(
            y_true_bin[:, valid_columns],
            scores[:, valid_columns],
            average="macro",
            multi_class="ovr",
        )
    )


def sensitivity_specificity(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    sensitivity = tp / (tp + fn) if (tp + fn) else math.nan
    specificity = tn / (tn + fp) if (tn + fp) else math.nan
    return sensitivity, specificity


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {
            "mean": math.nan,
            "std": math.nan,
            "ci_lower": math.nan,
            "ci_upper": math.nan,
            "n": 0,
        }
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "ci_lower": float(np.percentile(arr, 2.5)),
        "ci_upper": float(np.percentile(arr, 97.5)),
        "n": int(arr.size),
    }


def flatten_metric_summary(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    flat = {}
    for metric_name, summary in metrics.items():
        flat[f"{metric_name}_mean"] = summary["mean"]
        flat[f"{metric_name}_std"] = summary["std"]
        flat[f"{metric_name}_ci_lower"] = summary["ci_lower"]
        flat[f"{metric_name}_ci_upper"] = summary["ci_upper"]
        flat[f"{metric_name}_n"] = summary["n"]
    return flat


def render_markdown_summary(
    binary_bench: pd.DataFrame,
    multiclass_bench: pd.DataFrame,
    binary_ablations: pd.DataFrame,
    multiclass_ablations: pd.DataFrame,
    validation_summary: dict,
) -> str:
    best_binary = binary_bench.iloc[0]
    best_multi = multiclass_bench.iloc[0]
    best_binary_ablation = binary_ablations.iloc[0]
    best_multi_ablation = multiclass_ablations.iloc[0]
    lines = [
        "# Validation Summary",
        "",
        f"- Dataset: {validation_summary['dataset']['n_videos']} aggregated videos",
        f"- Best binary benchmark: `{best_binary['model']}` with mean ROC-AUC {best_binary['roc_auc_mean']:.3f}",
        f"- Best multiclass benchmark: `{best_multi['model']}` with mean macro-F1 {best_multi['macro_f1_mean']:.3f}",
        f"- Best binary ablation: `{best_binary_ablation['ablation']}` with mean ROC-AUC {best_binary_ablation['roc_auc_mean']:.3f}",
        f"- Best multiclass ablation: `{best_multi_ablation['ablation']}` with mean macro-F1 {best_multi_ablation['macro_f1_mean']:.3f}",
        "",
        "## Primary Validation",
        "",
        f"- Binary repeated CV ROC-AUC: {validation_summary['binary_random_forest_repeated_cv']['roc_auc']['mean']:.3f} "
        f"[{validation_summary['binary_random_forest_repeated_cv']['roc_auc']['ci_lower']:.3f}, "
        f"{validation_summary['binary_random_forest_repeated_cv']['roc_auc']['ci_upper']:.3f}]",
        f"- Multiclass repeated CV macro-F1: {validation_summary['multiclass_random_forest_repeated_cv']['macro_f1']['mean']:.3f} "
        f"[{validation_summary['multiclass_random_forest_repeated_cv']['macro_f1']['ci_lower']:.3f}, "
        f"{validation_summary['multiclass_random_forest_repeated_cv']['macro_f1']['ci_upper']:.3f}]",
        f"- Binary LOOCV F1: {validation_summary['binary_random_forest_loocv']['f1']['mean']:.3f}",
        f"- Multiclass LOOCV macro-F1: {validation_summary['multiclass_random_forest_loocv']['macro_f1']['mean']:.3f}",
        "",
        "## Probe Sensitivity Check",
        "",
        f"- Binary repeated CV ROC-AUC with probe included: {validation_summary['binary_random_forest_with_probe_repeated_cv']['roc_auc']['mean']:.3f}",
        f"- Multiclass repeated CV macro-F1 with probe included: {validation_summary['multiclass_random_forest_with_probe_repeated_cv']['macro_f1']['mean']:.3f}",
        "",
    ]
    return "\n".join(lines) + "\n"


def plot_ranked_metric(
    df: pd.DataFrame,
    label_col: str,
    metric_col: str,
    title: str,
    out_path: Path,
) -> None:
    plot_df = df.sort_values(metric_col, ascending=True)
    plt.figure(figsize=(8, max(4, 0.45 * len(plot_df))))
    plt.barh(plot_df[label_col], plot_df[metric_col], color="#1d4ed8")
    plt.xlabel(metric_col.replace("_", " "))
    plt.title(title)
    plt.grid(True, axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


if __name__ == "__main__":
    raise SystemExit(main())
