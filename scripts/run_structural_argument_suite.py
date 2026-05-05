from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import sobel
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut, LeaveOneGroupOut, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from video_based_structural_dynamics.pipeline import (  # noqa: E402
    PipelineConfig,
    complexity_pursuit,
    extract_dominant_freqs,
    fit_pca,
    load_and_crop,
    make_envelope,
)


@dataclass
class EvaluationResult:
    summary: dict[str, float]
    folds: pd.DataFrame
    selections: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run structural-argument analyses on the recovered lung ultrasound cohort."
    )
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--outer-repeats", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--spatial-scale", type=float, default=0.5)
    parser.add_argument("--temporal-stride", type=int, default=2)
    parser.add_argument("--video-fs", type=float, default=240.0)
    parser.add_argument("--max-pca", type=int, default=50)
    parser.add_argument("--n-cp", type=int, default=5)
    return parser.parse_args()


def load_manifest(input_root: Path, manifest_csv: Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_csv).copy()
    required = {"video", "label", "probe"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    discovered = {path.name.lower(): path for path in input_root.rglob("*.mp4")}
    manifest["path"] = manifest["video"].str.lower().map(discovered)
    missing_files = manifest[manifest["path"].isna()]["video"].tolist()
    if missing_files:
        preview = ", ".join(missing_files[:5])
        suffix = "..." if len(missing_files) > 5 else ""
        raise RuntimeError(f"Manifest videos not found under {input_root}: {preview}{suffix}")
    return manifest


def build_models(seed: int) -> dict[str, object]:
    return {
        "gaussian_nb": Pipeline([("scaler", StandardScaler()), ("clf", GaussianNB())]),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=4000, class_weight="balanced")),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=seed,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
    }


def source_domain(video_name: str) -> str:
    lower = video_name.lower()
    rules = [
        ("atlas", "atlas"),
        ("combatting", "combatting"),
        ("_avi_", "avi"),
        ("rippey", "rippey"),
        ("litfl", "litfl"),
        ("radiopaeda", "radiopaeda"),
        ("prospective", "prospective"),
        ("h1n1", "h1n1"),
        ("whitelung", "h1n1"),
        ("reg_image", "reg_image"),
        ("liftl", "liftl"),
        ("normallungs", "normallungs"),
    ]
    for token, label in rules:
        if token in lower:
            return label
    return "other"


def entropy_from_hist(image: np.ndarray, bins: int = 32) -> float:
    hist, _ = np.histogram(image.ravel(), bins=bins, range=(0, 255), density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist)))


def regional_grid_stats(image: np.ndarray, rows: int = 2, cols: int = 3) -> dict[str, float]:
    row_splits = np.array_split(image, rows, axis=0)
    region_means: list[float] = []
    for row_block in row_splits:
        for region in np.array_split(row_block, cols, axis=1):
            region_means.append(float(np.mean(region)))
    region_arr = np.asarray(region_means, dtype=float)
    left_mean = float(np.mean(region_arr[[0, 3]]))
    center_mean = float(np.mean(region_arr[[1, 4]]))
    right_mean = float(np.mean(region_arr[[2, 5]]))
    top_mean = float(np.mean(region_arr[:3]))
    bottom_mean = float(np.mean(region_arr[3:]))
    return {
        "region_mean": float(region_arr.mean()),
        "region_std": float(region_arr.std()),
        "region_cv": float(region_arr.std() / (region_arr.mean() + 1e-12)),
        "region_focal_ratio": float(region_arr.max() / (region_arr.mean() + 1e-12)),
        "lr_asymmetry": abs(left_mean - right_mean),
        "center_to_edge_ratio": float(center_mean / ((left_mean + right_mean) / 2.0 + 1e-12)),
        "tb_asymmetry": abs(top_mean - bottom_mean),
    }


def appearance_features(video: np.ndarray, median_frame: np.ndarray) -> dict[str, float]:
    laplacian = cv2.Laplacian(median_frame, cv2.CV_64F)
    grad_x = sobel(median_frame.astype(float), axis=1)
    grad_y = sobel(median_frame.astype(float), axis=0)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    percentiles = np.percentile(median_frame, [10, 25, 50, 75, 90])
    framewise_means = video.reshape(video.shape[0], -1).mean(axis=1)
    framewise_stds = video.reshape(video.shape[0], -1).std(axis=1)
    out = {
        "appearance_intensity_mean": float(median_frame.mean()),
        "appearance_intensity_std": float(median_frame.std()),
        "appearance_p10": float(percentiles[0]),
        "appearance_p25": float(percentiles[1]),
        "appearance_p50": float(percentiles[2]),
        "appearance_p75": float(percentiles[3]),
        "appearance_p90": float(percentiles[4]),
        "appearance_entropy": entropy_from_hist(median_frame),
        "appearance_laplacian_var": float(laplacian.var()),
        "appearance_gradient_mean": float(grad_mag.mean()),
        "appearance_gradient_std": float(grad_mag.std()),
        "appearance_frame_mean_std": float(framewise_means.std()),
        "appearance_frame_std_mean": float(framewise_stds.mean()),
    }
    out.update({f"appearance_{key}": value for key, value in regional_grid_stats(median_frame).items()})
    return out


def motion_features(video: np.ndarray) -> dict[str, float]:
    float_video = video.astype(np.float32)
    diffs = np.diff(float_video, axis=0)
    absdiff = np.abs(diffs)
    temporal_var = float_video.var(axis=0)
    flow_means: list[float] = []
    flow_stds: list[float] = []
    step = max(1, len(video) // 12)
    for idx in range(0, len(video) - 1, step):
        prev_frame = video[idx]
        next_frame = video[min(idx + 1, len(video) - 1)]
        flow = cv2.calcOpticalFlowFarneback(
            prev_frame,
            next_frame,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0,
        )
        magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        flow_means.append(float(magnitude.mean()))
        flow_stds.append(float(magnitude.std()))
    return {
        "motion_absdiff_mean": float(absdiff.mean()) if len(absdiff) else 0.0,
        "motion_absdiff_std": float(absdiff.std()) if len(absdiff) else 0.0,
        "motion_temporal_var_mean": float(temporal_var.mean()),
        "motion_temporal_var_std": float(temporal_var.std()),
        "motion_flow_mean": float(np.mean(flow_means)) if flow_means else 0.0,
        "motion_flow_std": float(np.mean(flow_stds)) if flow_stds else 0.0,
    }


def structural_signature(video: np.ndarray, config: PipelineConfig) -> tuple[dict[str, float], np.ndarray]:
    Xenv, height, width = make_envelope(video)
    pca_scores, pca = fit_pca(Xenv, max_pca=config.max_pca, seed=config.seed)
    cp_sources, cp_mix = complexity_pursuit(pca_scores, n_cp=config.n_cp)
    spatial_cp = cp_mix.T @ pca.components_
    fs_eff = config.video_fs / config.temporal_stride
    dominant = extract_dominant_freqs(cp_sources, fs_eff=fs_eff, max_nperseg=256)

    mean_strains: list[float] = []
    max_strains: list[float] = []
    all_strains: list[np.ndarray] = []
    for idx in range(spatial_cp.shape[0]):
        mode = spatial_cp[idx].reshape(height, width)
        grad_x = sobel(mode, axis=1)
        grad_y = sobel(mode, axis=0)
        strain = np.sqrt(grad_x**2 + grad_y**2)
        all_strains.append(strain)
        mean_strains.append(float(np.mean(strain)))
        max_strains.append(float(np.max(strain)))

    top_strains = np.stack(all_strains[: min(3, len(all_strains))], axis=0)
    fused = top_strains.mean(axis=0)
    fused = (fused - fused.min()) / (fused.max() - fused.min() + 1e-12)
    region = regional_grid_stats(fused)

    out = {
        "struct_mean_strain": float(np.mean(mean_strains)),
        "struct_max_strain": float(np.mean(max_strains)),
        "struct_dominant_freq_mean": float(np.mean(dominant)),
        "struct_dominant_freq_std": float(np.std(dominant)),
        "struct_dominant_freq_max": float(np.max(dominant)),
        "struct_cp_source_std_mean": float(np.std(cp_sources, axis=0).mean()),
        "struct_cp_source_abs_mean": float(np.abs(cp_sources).mean()),
        "struct_mode_count": float(spatial_cp.shape[0]),
        "struct_frames": float(video.shape[0]),
    }
    out.update({f"struct_{key}": value for key, value in region.items()})
    signature = np.array(
        [
            out["struct_mean_strain"],
            out["struct_max_strain"],
            out["struct_dominant_freq_mean"],
            out["struct_region_cv"],
            out["struct_region_focal_ratio"],
            out["struct_lr_asymmetry"],
            out["struct_tb_asymmetry"],
        ],
        dtype=float,
    )
    return out, signature


def windowed_temporal_consistency(video: np.ndarray, config: PipelineConfig) -> dict[str, float]:
    windows = [chunk for chunk in np.array_split(video, 3) if len(chunk) >= 8]
    signatures: list[np.ndarray] = []
    for window in windows:
        _, signature = structural_signature(window, config)
        signatures.append(signature)
    if len(signatures) < 2:
        return {
            "temporal_window_corr_mean": math.nan,
            "temporal_window_signature_cv": math.nan,
            "temporal_window_count": float(len(signatures)),
        }
    pairwise: list[float] = []
    stacked = np.stack(signatures, axis=0)
    for left in range(len(signatures)):
        for right in range(left + 1, len(signatures)):
            corr = np.corrcoef(signatures[left], signatures[right])[0, 1]
            pairwise.append(float(corr))
    feature_cv = float(np.mean(np.std(stacked, axis=0) / (np.abs(np.mean(stacked, axis=0)) + 1e-12)))
    return {
        "temporal_window_corr_mean": float(np.mean(pairwise)),
        "temporal_window_signature_cv": feature_cv,
        "temporal_window_count": float(len(signatures)),
    }


def perturb_video(video: np.ndarray, name: str) -> np.ndarray:
    if name == "brightness_up":
        return np.clip(video.astype(np.float32) * 1.15, 0, 255).astype(np.uint8)
    if name == "brightness_down":
        return np.clip(video.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    if name == "temporal_resample":
        return video[::2] if len(video) > 12 else video
    if name == "crop_shift":
        frames, height, width = video.shape
        crop_h = max(12, int(height * 0.9))
        crop_w = max(12, int(width * 0.9))
        top = min(max(0, int(height * 0.05)), height - crop_h)
        left = min(max(0, int(width * 0.05)), width - crop_w)
        cropped = video[:, top : top + crop_h, left : left + crop_w]
        restored = [
            cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
            for frame in cropped
        ]
        return np.stack(restored, axis=0)
    raise ValueError(f"Unknown perturbation: {name}")


def collect_video_features(path: Path, label: str, probe: str, config: PipelineConfig) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    video, median_frame = load_and_crop(path, config)
    feature_row = {
        "video": path.name,
        "label": label,
        "probe": probe,
        "source_domain": source_domain(path.name),
    }
    feature_row.update(appearance_features(video, median_frame))
    feature_row.update(motion_features(video))
    structural, original_signature = structural_signature(video, config)
    feature_row.update(structural)
    feature_row.update(windowed_temporal_consistency(video, config))

    robustness: dict[str, dict[str, float]] = {}
    family_vectors = {
        "appearance": np.array([value for key, value in feature_row.items() if key.startswith("appearance_")], dtype=float),
        "motion": np.array([value for key, value in feature_row.items() if key.startswith("motion_")], dtype=float),
        "structural": np.array([value for key, value in feature_row.items() if key.startswith("struct_")], dtype=float),
    }
    for perturb_name in ["brightness_up", "brightness_down", "temporal_resample", "crop_shift"]:
        perturbed = perturb_video(video, perturb_name)
        pert_median = np.median(perturbed, axis=0).astype(np.uint8)
        pert_appearance = appearance_features(perturbed, pert_median)
        pert_motion = motion_features(perturbed)
        pert_structural, pert_signature = structural_signature(perturbed, config)
        pert_family_vectors = {
            "appearance": np.array(list(pert_appearance.values()), dtype=float),
            "motion": np.array(list(pert_motion.values()), dtype=float),
            "structural": np.array(list(pert_structural.values()), dtype=float),
        }
        robustness[perturb_name] = {}
        for family_name, original_vector in family_vectors.items():
            pert_vector = pert_family_vectors[family_name]
            corr = pearson_like(original_vector, pert_vector)
            delta = float(np.mean(np.abs(original_vector - pert_vector)))
            robustness[perturb_name][f"{family_name}_corr"] = corr
            robustness[perturb_name][f"{family_name}_mad"] = delta
        robustness[perturb_name]["struct_signature_corr"] = pearson_like(original_signature, pert_signature)
    return feature_row, robustness


def pearson_like(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 or right.size == 0:
        return math.nan
    if np.allclose(left, left[0]) or np.allclose(right, right[0]):
        return math.nan
    return float(pearsonr(left, right)[0])


def flatten_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": math.nan, "std": math.nan, "ci_low": math.nan, "ci_high": math.nan, "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "n": int(arr.size),
    }


def family_columns(df: pd.DataFrame, family: str) -> list[str]:
    if family == "probe_only":
        return ["probe_is_linear"]
    groups = {
        "appearance_only": [col for col in df.columns if col.startswith("appearance_")],
        "motion_only": [col for col in df.columns if col.startswith("motion_")],
        "structural_only": [col for col in df.columns if col.startswith("struct_")],
    }
    if family == "appearance_motion":
        return groups["appearance_only"] + groups["motion_only"]
    if family == "appearance_structural":
        return groups["appearance_only"] + groups["structural_only"]
    if family == "motion_structural":
        return groups["motion_only"] + groups["structural_only"]
    if family == "all_features":
        return groups["appearance_only"] + groups["motion_only"] + groups["structural_only"]
    if family == "all_plus_probe":
        return groups["appearance_only"] + groups["motion_only"] + groups["structural_only"] + ["probe_is_linear"]
    return groups[family]


def nested_family_eval(
    df: pd.DataFrame,
    y: np.ndarray,
    families: list[str],
    models: dict[str, object],
    task: str,
    seed: int,
    outer_splits: int,
    outer_repeats: int,
    inner_splits: int,
    n_classes: int | None = None,
) -> pd.DataFrame:
    rows: list[dict] = []
    outer = RepeatedStratifiedKFold(
        n_splits=outer_splits, n_repeats=outer_repeats, random_state=seed
    )
    for family in families:
        features = family_columns(df, family)
        X = df[features].to_numpy(dtype=float)
        selections = Counter()
        fold_rows: list[dict] = []
        for fold_idx, (train_idx, test_idx) in enumerate(outer.split(X, y), start=1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed + fold_idx)
            best_name = None
            best_score = -np.inf
            for model_name, model in models.items():
                inner_scores: list[float] = []
                for inner_train_idx, inner_val_idx in inner.split(X_train, y_train):
                    estimator = clone(model)
                    estimator.fit(X_train[inner_train_idx], y_train[inner_train_idx])
                    y_pred = estimator.predict(X_train[inner_val_idx])
                    if task == "binary":
                        if hasattr(estimator, "predict_proba"):
                            y_score = estimator.predict_proba(X_train[inner_val_idx])[:, 1]
                            score = roc_auc_score(y_train[inner_val_idx], y_score)
                        else:
                            score = f1_score(y_train[inner_val_idx], y_pred, zero_division=0)
                    else:
                        score = f1_score(y_train[inner_val_idx], y_pred, average="macro", zero_division=0)
                    inner_scores.append(score)
                mean_score = float(np.mean(inner_scores))
                if mean_score > best_score:
                    best_score = mean_score
                    best_name = model_name
            assert best_name is not None
            selections[best_name] += 1
            estimator = clone(models[best_name])
            estimator.fit(X_train, y_train)
            y_pred = estimator.predict(X_test)
            fold_row = {"family": family, "fold": fold_idx, "model": best_name}
            if task == "binary":
                y_score = estimator.predict_proba(X_test)[:, 1] if hasattr(estimator, "predict_proba") else y_pred.astype(float)
                fold_row.update(
                    {
                        "accuracy": accuracy_score(y_test, y_pred),
                        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                        "f1": f1_score(y_test, y_pred, zero_division=0),
                        "roc_auc": roc_auc_score(y_test, y_score) if len(np.unique(y_test)) > 1 else math.nan,
                    }
                )
            else:
                y_score = estimator.predict_proba(X_test) if hasattr(estimator, "predict_proba") else None
                fold_row.update(
                    {
                        "accuracy": accuracy_score(y_test, y_pred),
                        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                        "macro_f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
                        "macro_ovr_auc": multiclass_auc(y_test, y_score, n_classes or 0),
                    }
                )
            fold_rows.append(fold_row)
        fold_df = pd.DataFrame(fold_rows)
        metric_columns = [col for col in fold_df.columns if col not in {"family", "fold", "model"}]
        summary = {"family": family, "selected_models": json.dumps(dict(selections), sort_keys=True)}
        for metric in metric_columns:
            stats = flatten_stats(fold_df[metric].tolist())
            for key, value in stats.items():
                summary[f"{metric}_{key}"] = value
        rows.append(summary)
    metric_key = "roc_auc_mean" if task == "binary" else "macro_f1_mean"
    return pd.DataFrame(rows).sort_values(metric_key, ascending=False).reset_index(drop=True)


def multiclass_auc(y_true: np.ndarray, y_score: np.ndarray | None, n_classes: int) -> float:
    if y_score is None or len(np.unique(y_true)) < 2:
        return math.nan
    one_hot = np.zeros((len(y_true), n_classes))
    for idx, value in enumerate(y_true):
        one_hot[idx, value] = 1.0
    valid = np.where(one_hot.sum(axis=0) > 0)[0]
    if len(valid) < 2:
        return math.nan
    return float(
        roc_auc_score(
            one_hot[:, valid],
            y_score[:, valid],
            average="macro",
            multi_class="ovr",
        )
    )


def source_holdout_family_eval(
    df: pd.DataFrame,
    y: np.ndarray,
    families: list[str],
    models: dict[str, object],
    task: str,
    seed: int,
    inner_splits: int,
    n_classes: int | None = None,
) -> pd.DataFrame:
    rows: list[dict] = []
    logo = LeaveOneGroupOut()
    groups = df["source_domain"].to_numpy()
    for family in families:
        features = family_columns(df, family)
        X = df[features].to_numpy(dtype=float)
        metrics: dict[str, list[float]] = {}
        for train_idx, test_idx in logo.split(X, y, groups):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            inner = StratifiedKFold(n_splits=min(inner_splits, np.bincount(y_train).min()), shuffle=True, random_state=seed)
            best_name = None
            best_score = -np.inf
            for model_name, model in models.items():
                scores: list[float] = []
                for inner_train_idx, inner_val_idx in inner.split(X_train, y_train):
                    estimator = clone(model)
                    estimator.fit(X_train[inner_train_idx], y_train[inner_train_idx])
                    y_pred = estimator.predict(X_train[inner_val_idx])
                    if task == "binary":
                        y_score = estimator.predict_proba(X_train[inner_val_idx])[:, 1] if hasattr(estimator, "predict_proba") else y_pred.astype(float)
                        score = roc_auc_score(y_train[inner_val_idx], y_score)
                    else:
                        score = f1_score(y_train[inner_val_idx], y_pred, average="macro", zero_division=0)
                    scores.append(score)
                mean_score = float(np.mean(scores))
                if mean_score > best_score:
                    best_score = mean_score
                    best_name = model_name
            estimator = clone(models[best_name])
            estimator.fit(X_train, y_train)
            y_pred = estimator.predict(X_test)
            row = {"family": family, "heldout_domain": str(groups[test_idx[0]]), "model": best_name}
            if task == "binary":
                y_score = estimator.predict_proba(X_test)[:, 1] if hasattr(estimator, "predict_proba") else y_pred.astype(float)
                row.update(
                    {
                        "roc_auc": roc_auc_score(y_test, y_score) if len(np.unique(y_test)) > 1 else math.nan,
                        "f1": f1_score(y_test, y_pred, zero_division=0),
                        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                    }
                )
            else:
                y_score = estimator.predict_proba(X_test) if hasattr(estimator, "predict_proba") else None
                row.update(
                    {
                        "macro_f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
                        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                        "macro_ovr_auc": multiclass_auc(y_test, y_score, n_classes or 0),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def loocv_failure_modes(
    df: pd.DataFrame,
    y: np.ndarray,
    family: str,
    model,
    task: str,
    class_names: list[str],
) -> pd.DataFrame:
    X = df[family_columns(df, family)].to_numpy(dtype=float)
    loo = LeaveOneOut()
    rows: list[dict] = []
    for train_idx, test_idx in loo.split(X, y):
        estimator = clone(model)
        estimator.fit(X[train_idx], y[train_idx])
        y_pred = estimator.predict(X[test_idx])[0]
        row = {
            "video": df.iloc[test_idx[0]]["video"],
            "label": df.iloc[test_idx[0]]["label"],
            "predicted_label": class_names[int(y_pred)],
        }
        if hasattr(estimator, "predict_proba"):
            probs = estimator.predict_proba(X[test_idx])[0]
            row["predicted_probability"] = float(np.max(probs))
            sorted_probs = np.sort(probs)
            row["margin"] = float(sorted_probs[-1] - sorted_probs[-2]) if len(sorted_probs) > 1 else float(sorted_probs[-1])
        else:
            row["predicted_probability"] = math.nan
            row["margin"] = math.nan
        row["correct"] = row["label"] == row["predicted_label"]
        rows.append(row)
    failure_df = pd.DataFrame(rows)
    return failure_df.sort_values(["correct", "margin"], ascending=[True, True]).reset_index(drop=True)


def save_family_plot(df: pd.DataFrame, metric: str, title: str, out_path: Path) -> None:
    plot_df = df.sort_values(metric, ascending=True)
    plt.figure(figsize=(8, max(4, 0.4 * len(plot_df))))
    plt.barh(plot_df["family"], plot_df[metric], color="#0f766e")
    plt.xlabel(metric.replace("_", " "))
    plt.title(title)
    plt.grid(True, axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_robustness_plot(df: pd.DataFrame, metric: str, out_path: Path) -> None:
    pivot = df.pivot(index="perturbation", columns="family", values=metric)
    plt.figure(figsize=(8, 5))
    for family in pivot.columns:
        plt.plot(pivot.index, pivot[family], marker="o", linewidth=2, label=family)
    plt.ylabel(metric.replace("_", " "))
    plt.title("Feature-family robustness")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(Path(args.input_root), Path(args.manifest_csv))

    config = PipelineConfig(
        input_root=Path(args.input_root),
        results_root=output_dir,
        metadata_csv=Path(args.manifest_csv),
        seed=args.seed,
        spatial_scale=args.spatial_scale,
        temporal_stride=args.temporal_stride,
        video_fs=args.video_fs,
        max_pca=args.max_pca,
        n_cp=args.n_cp,
        per_video_figs=False,
    )

    feature_rows: list[dict[str, float]] = []
    robustness_rows: list[dict[str, float]] = []
    for _, item in manifest.iterrows():
        feature_row, robustness = collect_video_features(
            path=Path(item["path"]),
            label=str(item["label"]),
            probe=str(item["probe"]),
            config=config,
        )
        feature_rows.append(feature_row)
        for perturbation, values in robustness.items():
            for key, value in values.items():
                family = key.replace("_corr", "").replace("_mad", "").replace("_signature", "signature")
                metric = "corr" if key.endswith("_corr") else "mad"
                robustness_rows.append(
                    {
                        "video": feature_row["video"],
                        "perturbation": perturbation,
                        "family": family,
                        "metric": metric,
                        "value": value,
                    }
                )

    features_df = pd.DataFrame(feature_rows)
    features_df["probe_is_linear"] = (features_df["probe"] == "linear").astype(float)
    binary_y = (features_df["label"] == "covid").astype(int).to_numpy()
    encoder = LabelEncoder()
    multiclass_y = encoder.fit_transform(features_df["label"])

    families = [
        "probe_only",
        "appearance_only",
        "motion_only",
        "structural_only",
        "appearance_motion",
        "appearance_structural",
        "motion_structural",
        "all_features",
        "all_plus_probe",
    ]
    models = build_models(args.seed)

    binary_compare = nested_family_eval(
        df=features_df,
        y=binary_y,
        families=families,
        models=models,
        task="binary",
        seed=args.seed,
        outer_splits=args.outer_splits,
        outer_repeats=args.outer_repeats,
        inner_splits=args.inner_splits,
    )
    multiclass_compare = nested_family_eval(
        df=features_df,
        y=multiclass_y,
        families=families,
        models=models,
        task="multiclass",
        seed=args.seed,
        outer_splits=args.outer_splits,
        outer_repeats=args.outer_repeats,
        inner_splits=args.inner_splits,
        n_classes=len(encoder.classes_),
    )

    domain_binary = source_holdout_family_eval(
        df=features_df,
        y=binary_y,
        families=families,
        models=models,
        task="binary",
        seed=args.seed,
        inner_splits=args.inner_splits,
    )
    domain_multiclass = source_holdout_family_eval(
        df=features_df,
        y=multiclass_y,
        families=families,
        models=models,
        task="multiclass",
        seed=args.seed,
        inner_splits=args.inner_splits,
        n_classes=len(encoder.classes_),
    )

    best_binary_family = str(binary_compare.iloc[0]["family"])
    best_multi_family = str(multiclass_compare.iloc[0]["family"])
    best_binary_model_name = Counter(json.loads(binary_compare.iloc[0]["selected_models"])).most_common(1)[0][0]
    best_multi_model_name = Counter(json.loads(multiclass_compare.iloc[0]["selected_models"])).most_common(1)[0][0]
    failure_binary = loocv_failure_modes(
        df=features_df,
        y=binary_y,
        family=best_binary_family,
        model=models[best_binary_model_name],
        task="binary",
        class_names=["non-covid", "covid"],
    )
    failure_multi = loocv_failure_modes(
        df=features_df,
        y=multiclass_y,
        family=best_multi_family,
        model=models[best_multi_model_name],
        task="multiclass",
        class_names=list(encoder.classes_),
    )

    temporal_summary = {
        "temporal_window_corr_mean": flatten_stats(features_df["temporal_window_corr_mean"].tolist()),
        "temporal_window_signature_cv": flatten_stats(features_df["temporal_window_signature_cv"].tolist()),
    }

    robustness_long = pd.DataFrame(robustness_rows)
    robustness_summary_rows: list[dict[str, float]] = []
    for (perturbation, family, metric), group in robustness_long.groupby(["perturbation", "family", "metric"]):
        stats = flatten_stats(group["value"].tolist())
        robustness_summary_rows.append(
            {
                "perturbation": perturbation,
                "family": family,
                "metric": metric,
                "mean": stats["mean"],
                "std": stats["std"],
                "ci_low": stats["ci_low"],
                "ci_high": stats["ci_high"],
                "n": stats["n"],
            }
        )
    robustness_summary = pd.DataFrame(robustness_summary_rows)

    ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    features_path = output_dir / f"structural_argument_features_{ts}.csv"
    binary_path = output_dir / f"structural_family_binary_{ts}.csv"
    multi_path = output_dir / f"structural_family_multiclass_{ts}.csv"
    domain_binary_path = output_dir / f"structural_domain_binary_{ts}.csv"
    domain_multi_path = output_dir / f"structural_domain_multiclass_{ts}.csv"
    robustness_path = output_dir / f"structural_robustness_{ts}.csv"
    failure_binary_path = output_dir / f"structural_failure_binary_{ts}.csv"
    failure_multi_path = output_dir / f"structural_failure_multiclass_{ts}.csv"
    summary_json_path = output_dir / f"structural_argument_summary_{ts}.json"

    features_df.to_csv(features_path, index=False)
    binary_compare.to_csv(binary_path, index=False)
    multiclass_compare.to_csv(multi_path, index=False)
    domain_binary.to_csv(domain_binary_path, index=False)
    domain_multiclass.to_csv(domain_multi_path, index=False)
    robustness_summary.to_csv(robustness_path, index=False)
    failure_binary.to_csv(failure_binary_path, index=False)
    failure_multi.to_csv(failure_multi_path, index=False)

    save_family_plot(
        binary_compare,
        metric="roc_auc_mean",
        title="Binary family comparison",
        out_path=output_dir / f"structural_family_binary_{ts}.png",
    )
    save_family_plot(
        multiclass_compare,
        metric="macro_f1_mean",
        title="Multiclass family comparison",
        out_path=output_dir / f"structural_family_multiclass_{ts}.png",
    )
    corr_only = robustness_summary[robustness_summary["metric"] == "corr"].copy()
    if not corr_only.empty:
        save_robustness_plot(
            corr_only,
            metric="mean",
            out_path=output_dir / f"structural_robustness_{ts}.png",
        )

    summary = {
        "dataset": {
            "n_videos": int(len(features_df)),
            "labels": features_df["label"].value_counts().sort_index().to_dict(),
            "source_domains": features_df["source_domain"].value_counts().sort_index().to_dict(),
        },
        "best_binary_family": best_binary_family,
        "best_multiclass_family": best_multi_family,
        "binary_family_table": binary_path.name,
        "multiclass_family_table": multi_path.name,
        "temporal_consistency": temporal_summary,
        "key_binary_gain": {
            "structural_vs_appearance_roc_auc": float(
                binary_compare.loc[binary_compare["family"] == "structural_only", "roc_auc_mean"].iloc[0]
                - binary_compare.loc[binary_compare["family"] == "appearance_only", "roc_auc_mean"].iloc[0]
            ),
            "appearance_plus_structural_vs_appearance_roc_auc": float(
                binary_compare.loc[binary_compare["family"] == "appearance_structural", "roc_auc_mean"].iloc[0]
                - binary_compare.loc[binary_compare["family"] == "appearance_only", "roc_auc_mean"].iloc[0]
            ),
        },
        "key_multiclass_gain": {
            "structural_vs_appearance_macro_f1": float(
                multiclass_compare.loc[multiclass_compare["family"] == "structural_only", "macro_f1_mean"].iloc[0]
                - multiclass_compare.loc[multiclass_compare["family"] == "appearance_only", "macro_f1_mean"].iloc[0]
            ),
            "appearance_plus_structural_vs_appearance_macro_f1": float(
                multiclass_compare.loc[multiclass_compare["family"] == "appearance_structural", "macro_f1_mean"].iloc[0]
                - multiclass_compare.loc[multiclass_compare["family"] == "appearance_only", "macro_f1_mean"].iloc[0]
            ),
        },
    }
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "features": str(features_path),
                "binary_compare": str(binary_path),
                "multiclass_compare": str(multi_path),
                "domain_binary": str(domain_binary_path),
                "domain_multiclass": str(domain_multi_path),
                "robustness": str(robustness_path),
                "failure_binary": str(failure_binary_path),
                "failure_multiclass": str(failure_multi_path),
                "summary": str(summary_json_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
