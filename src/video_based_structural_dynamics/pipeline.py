from __future__ import annotations

import datetime as dt
import json
import math
import os
import pickle
import random
import zipfile
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import sobel
from scipy.signal import find_peaks, hilbert, welch
from scipy.stats import kruskal, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import LabelEncoder, label_binarize


DEFAULT_RF_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [4, 6, None],
    "min_samples_split": [2],
    "class_weight": ["balanced"],
}


@dataclass(slots=True)
class PipelineConfig:
    input_root: Path
    results_root: Path
    metadata_csv: Path | None = None
    seed: int = 42
    spatial_scale: float = 0.5
    temporal_stride: int = 2
    video_fs: float = 240.0
    max_pca: int = 50
    n_cp: int = 5
    roi_blur_ksize: int = 5
    morph_kernel: int = 5
    min_roi_area_frac: float = 0.02
    welch_max_nperseg: int = 256
    per_video_figs: bool = True
    modes_to_plot: int = 5
    heatmap_topk: int = 3
    heatmap_pct: float = 95.0
    recursive: bool = False
    rf_grid: dict | None = None

    def __post_init__(self) -> None:
        self.input_root = Path(self.input_root)
        self.results_root = Path(self.results_root)
        if self.metadata_csv is not None:
            self.metadata_csv = Path(self.metadata_csv)
        if self.temporal_stride < 1:
            raise ValueError("temporal_stride must be >= 1")
        if self.max_pca < 1:
            raise ValueError("max_pca must be >= 1")
        if self.n_cp < 1:
            raise ValueError("n_cp must be >= 1")
        if self.rf_grid is None:
            self.rf_grid = DEFAULT_RF_GRID


def run_pipeline(config: PipelineConfig) -> dict[str, str]:
    seed_everything(config.seed)
    ensure_dir(config.results_root)
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    metadata = load_metadata(config.metadata_csv)
    video_paths = discover_videos(
        config.input_root,
        recursive=config.recursive,
        metadata=metadata,
    )
    if not video_paths:
        raise RuntimeError(f"No .mp4 files found under {config.input_root}")

    all_rows: list[dict] = []
    for path in video_paths:
        print(f"[INFO] Processing {path.name}")
        try:
            rows = process_video(path, config, metadata, timestamp)
            all_rows.extend(rows)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Skipping {path}: {exc}")

    if not all_rows:
        raise RuntimeError("No videos were processed successfully.")

    per_mode_df = pd.DataFrame(all_rows)
    per_mode_csv = config.results_root / f"lung_cp_metrics_{timestamp}.csv"
    per_mode_df.to_csv(per_mode_csv, index=False)

    agg_df = aggregate_per_video(per_mode_df)
    agg_csv = config.results_root / f"lung_cp_metrics_agg_per_video_{timestamp}.csv"
    agg_df.to_csv(agg_csv, index=False)

    dataset_plot_paths = save_dataset_figures(agg_df, config.results_root, timestamp)
    stats_path = save_stats(agg_df, config.results_root, timestamp)
    ml_outputs = run_ml(agg_df, config, timestamp)
    provenance_path = save_provenance(
        config=config,
        timestamp=timestamp,
        video_paths=video_paths,
        metadata_used=metadata is not None,
    )
    zip_path = pack_run_artifacts(config.results_root, timestamp)

    return {
        "timestamp": timestamp,
        "per_mode_csv": str(per_mode_csv),
        "agg_csv": str(agg_csv),
        "stats_path": str(stats_path),
        "provenance_path": str(provenance_path),
        "zip_path": str(zip_path),
        **dataset_plot_paths,
        **ml_outputs,
    }


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_metadata(path: Path | None) -> dict[str, dict[str, str]] | None:
    if path is None:
        return None
    df = pd.read_csv(path)
    required = {"video", "label", "probe"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Metadata CSV missing required columns: {sorted(missing)}")
    lookup: dict[str, dict[str, str]] = {}
    for row in df.to_dict(orient="records"):
        lookup[str(row["video"]).lower()] = {
            "label": str(row["label"]).strip(),
            "probe": str(row["probe"]).strip(),
        }
    return lookup


def discover_videos(
    input_root: Path,
    recursive: bool = False,
    metadata: dict[str, dict[str, str]] | None = None,
) -> list[Path]:
    if input_root.is_file() and input_root.suffix.lower() == ".mp4":
        return [input_root]
    if metadata:
        discovered = {
            path.name.lower(): path
            for path in input_root.glob("**/*.mp4" if recursive else "*.mp4")
        }
        missing = sorted(name for name in metadata if name not in discovered)
        if missing:
            preview = ", ".join(missing[:5])
            suffix = "..." if len(missing) > 5 else ""
            raise RuntimeError(
                f"Metadata manifest lists videos not found under {input_root}: {preview}{suffix}"
            )
        return [discovered[name] for name in sorted(metadata)]
    pattern = "**/*.mp4" if recursive else "*.mp4"
    return sorted(input_root.glob(pattern))


def parse_label(filename: str) -> str:
    lower = filename.lower()
    if "cov" in lower:
        return "covid"
    if "pneu" in lower:
        return "pneumonia"
    if "reg" in lower or "norm" in lower:
        return "normal"
    if "vir" in lower:
        return "viral"
    return "unknown"


def parse_probe(path: Path) -> str:
    lower = str(path).lower().replace("\\", "/")
    name = path.name.lower()
    if "lin" in name or "linear" in name or "/linear/" in lower:
        return "linear"
    if "conv" in name or "convex" in name or "/convex/" in lower:
        return "convex"
    return "unknown"


def resolve_label_probe(
    path: Path,
    metadata: dict[str, dict[str, str]] | None,
) -> tuple[str, str, str]:
    key = path.name.lower()
    if metadata and key in metadata:
        row = metadata[key]
        return row["label"], row["probe"], "metadata_csv"
    return parse_label(path.name), parse_probe(path), "filename_heuristic"


def robust_auto_roi(
    video_stack: np.ndarray,
    blur_ksize: int = 5,
    morph_kernel: int = 5,
    min_area_frac: float = 0.02,
) -> tuple[int, int, int, int]:
    median_frame = np.median(video_stack, axis=0).astype(np.uint8)
    if blur_ksize > 1:
        median_frame = cv2.GaussianBlur(median_frame, (blur_ksize, blur_ksize), 0)
    _, thresholded = cv2.threshold(
        median_frame, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if morph_kernel > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel)
        )
        thresholded = cv2.morphologyEx(
            thresholded, cv2.MORPH_CLOSE, kernel, iterations=1
        )
    x, y, width, height = cv2.boundingRect(thresholded)
    full_height, full_width = median_frame.shape
    if width * height < min_area_frac * full_height * full_width or width == 0 or height == 0:
        return 0, 0, full_width, full_height
    return x, y, width, height


def load_and_crop(path: Path, config: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {path}")
    frames: list[np.ndarray] = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % config.temporal_stride == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if config.spatial_scale < 1.0:
                gray = cv2.resize(
                    gray,
                    (0, 0),
                    fx=config.spatial_scale,
                    fy=config.spatial_scale,
                    interpolation=cv2.INTER_AREA,
                )
            frames.append(gray)
        index += 1
    cap.release()
    if not frames:
        raise ValueError("No frames were read from the video.")
    video = np.stack(frames, axis=0)
    x, y, width, height = robust_auto_roi(
        video,
        blur_ksize=config.roi_blur_ksize,
        morph_kernel=config.morph_kernel,
        min_area_frac=config.min_roi_area_frac,
    )
    cropped = video[:, y : y + height, x : x + width]
    median_frame = np.median(cropped, axis=0).astype(np.uint8)
    return cropped, median_frame


def make_envelope(video: np.ndarray) -> tuple[np.ndarray, int, int]:
    timepoints, height, width = video.shape
    reshaped = video.reshape(timepoints, -1).astype(np.float32)
    analytic = hilbert(reshaped, axis=0)
    return np.abs(analytic), height, width


def fit_pca(Xenv: np.ndarray, max_pca: int, seed: int) -> tuple[np.ndarray, PCA]:
    n_samples = Xenv.shape[0]
    n_components = max(1, min(max_pca, n_samples - 1))
    pca = PCA(n_components=n_components, svd_solver="auto", random_state=seed)
    scores = pca.fit_transform(Xenv)
    return scores, pca


def whiten(X: np.ndarray) -> np.ndarray:
    centered = X - X.mean(axis=0, keepdims=True)
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    whitening = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    return centered @ whitening


def orthonormalize_columns(weights: np.ndarray) -> np.ndarray:
    orthonormal, _ = np.linalg.qr(weights)
    return orthonormal


def complexity_pursuit(
    pca_scores: np.ndarray,
    n_cp: int,
    max_iter: int = 500,
    tol: float = 1e-6,
    alpha: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    whitened = whiten(pca_scores)
    _, n_components = whitened.shape
    n_modes = max(1, min(n_cp, n_components))
    weights = np.zeros((n_components, n_modes))
    for idx in range(n_modes):
        vector = np.zeros(n_components)
        vector[min(idx, n_components - 1)] = 1.0
        vector /= np.linalg.norm(vector) + 1e-12
        for _ in range(max_iter):
            source = whitened @ vector
            gradient = (whitened.T @ np.sign(source)) + alpha * (
                whitened.T @ np.roll(source, 1)
            )
            if idx > 0:
                previous = weights[:, :idx]
                gradient -= previous @ (previous.T @ gradient)
            updated = gradient / (np.linalg.norm(gradient) + 1e-12)
            if 1 - abs(float(np.dot(updated, vector))) < tol:
                vector = updated
                break
            vector = updated
        weights[:, idx] = vector
        weights[:, : idx + 1] = orthonormalize_columns(weights[:, : idx + 1])
    sources = whitened @ weights
    return sources, weights


def extract_dominant_freqs(
    cp_sources: np.ndarray,
    fs_eff: float,
    max_nperseg: int,
) -> list[float]:
    freqs: list[float] = []
    n_timepoints = cp_sources.shape[0]
    nperseg = min(max_nperseg, n_timepoints) if max_nperseg else n_timepoints
    for mode_idx in range(cp_sources.shape[1]):
        spectrum_freq, spectrum_power = welch(
            cp_sources[:, mode_idx], fs=fs_eff, nperseg=nperseg
        )
        if len(spectrum_power) == 0:
            freqs.append(0.0)
            continue
        peaks, _ = find_peaks(spectrum_power)
        if len(peaks) == 0:
            centroid = float(
                np.sum(spectrum_freq * spectrum_power)
                / (np.sum(spectrum_power) + 1e-12)
            )
            freqs.append(centroid)
            continue
        freqs.append(float(spectrum_freq[peaks[np.argmax(spectrum_power[peaks])]]))
    return freqs


def process_video(
    path: Path,
    config: PipelineConfig,
    metadata: dict[str, dict[str, str]] | None,
    timestamp: str,
) -> list[dict]:
    label, probe, label_source = resolve_label_probe(path, metadata)
    video, median_frame = load_and_crop(path, config)
    Xenv, height, width = make_envelope(video)
    pca_scores, pca = fit_pca(Xenv, max_pca=config.max_pca, seed=config.seed)
    cp_sources, cp_mix = complexity_pursuit(pca_scores, n_cp=config.n_cp)
    spatial_cp = cp_mix.T @ pca.components_
    fs_eff = config.video_fs / config.temporal_stride
    dominant_freqs = extract_dominant_freqs(
        cp_sources, fs_eff=fs_eff, max_nperseg=config.welch_max_nperseg
    )

    if config.per_video_figs:
        per_video_dir = config.results_root / "per_video" / path.stem
        ensure_dir(per_video_dir)
        save_per_video_figures(
            cp_sources=cp_sources,
            pca_scores=pca_scores,
            spatial_cp=spatial_cp,
            pca_components=pca.components_,
            height=height,
            width=width,
            median_frame=median_frame,
            fs_eff=fs_eff,
            config=config,
            out_dir=per_video_dir,
        )

    rows: list[dict] = []
    for idx in range(min(spatial_cp.shape[0], len(dominant_freqs))):
        mode_image = spatial_cp[idx].reshape(height, width)
        grad_x = sobel(mode_image, axis=1)
        grad_y = sobel(mode_image, axis=0)
        strain = np.sqrt(grad_x**2 + grad_y**2)
        rows.append(
            {
                "video": path.name,
                "mode": idx + 1,
                "mean_strain": float(np.mean(strain)),
                "max_strain": float(np.max(strain)),
                "dominant_freq": float(dominant_freqs[idx]),
                "label": label,
                "probe": probe,
                "label_source": label_source,
                "frames": int(video.shape[0]),
                "height": int(height),
                "width": int(width),
                "fs_eff": float(fs_eff),
                "run_timestamp": timestamp,
            }
        )
    return rows


def save_per_video_figures(
    cp_sources: np.ndarray,
    pca_scores: np.ndarray,
    spatial_cp: np.ndarray,
    pca_components: np.ndarray,
    height: int,
    width: int,
    median_frame: np.ndarray,
    fs_eff: float,
    config: PipelineConfig,
    out_dir: Path,
) -> None:
    n_modes = min(config.modes_to_plot, cp_sources.shape[1], pca_components.shape[0])
    plot_mode_psd(cp_sources[:, :n_modes], fs_eff, "CP Mode Frequency Spectra", out_dir / "cp_psd.png")
    plot_mode_psd(pca_scores[:, :n_modes], fs_eff, "PCA Mode Frequency Spectra", out_dir / "pca_psd.png")
    save_spatial_modes(spatial_cp[:n_modes], height, width, out_dir, "spatial_cp_mode")
    save_spatial_modes(pca_components[:n_modes], height, width, out_dir, "pca_mode_shape")
    strain_maps = save_strain_maps(spatial_cp[:n_modes], height, width, out_dir, "strain_cp")
    heatmap = make_pathology_heatmap(strain_maps, topk=config.heatmap_topk)
    save_heatmap(heatmap, out_dir / "heatmap_fused.png")
    overlay_heatmap_on_frame(
        heatmap=heatmap,
        frame=median_frame,
        pct=config.heatmap_pct,
        out_path=out_dir / "overlay_heatmap_on_median.png",
    )


def savefig(path: Path, dpi: int = 300) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=dpi)
    plt.close()


def plot_mode_psd(S: np.ndarray, fs: float, title: str, out_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    for idx in range(S.shape[1]):
        nperseg = min(256, len(S[:, idx]))
        freqs, power = welch(S[:, idx], fs=fs, nperseg=nperseg)
        plt.semilogy(freqs, power, label=f"Mode {idx + 1}")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    savefig(out_path)


def save_spatial_modes(
    modes: np.ndarray,
    height: int,
    width: int,
    out_dir: Path,
    prefix: str,
) -> None:
    for idx, mode in enumerate(modes, start=1):
        plt.figure(figsize=(5, 5))
        plt.imshow(mode.reshape(height, width), cmap="seismic")
        plt.colorbar()
        plt.title(prefix.replace("_", " ").title() + f" {idx}")
        savefig(out_dir / f"{prefix}_{idx}.png")


def save_strain_maps(
    modes: np.ndarray,
    height: int,
    width: int,
    out_dir: Path,
    prefix: str,
) -> list[np.ndarray]:
    strain_maps: list[np.ndarray] = []
    for idx, mode in enumerate(modes, start=1):
        image = mode.reshape(height, width)
        dx = sobel(image, axis=1)
        dy = sobel(image, axis=0)
        strain = np.sqrt(dx**2 + dy**2)
        strain_maps.append(strain)
        plt.figure(figsize=(5, 5))
        plt.imshow(strain, cmap="hot")
        plt.colorbar()
        plt.title(f"Strain Map Mode {idx}")
        savefig(out_dir / f"{prefix}_{idx}.png")
    return strain_maps


def make_pathology_heatmap(strain_maps: list[np.ndarray], topk: int = 3) -> np.ndarray:
    standardized: list[np.ndarray] = []
    for strain in strain_maps[: max(1, topk)]:
        mean_value = np.mean(strain)
        std_value = np.std(strain) + 1e-12
        standardized.append((strain - mean_value) / std_value)
    heatmap = np.mean(np.stack(standardized, axis=0), axis=0)
    return (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-12)


def save_heatmap(heatmap: np.ndarray, out_path: Path) -> None:
    plt.figure(figsize=(5, 5))
    plt.imshow(heatmap, cmap="inferno")
    plt.colorbar()
    plt.title("Pathology Heatmap (fused)")
    savefig(out_path)


def overlay_heatmap_on_frame(
    heatmap: np.ndarray,
    frame: np.ndarray,
    pct: float,
    out_path: Path,
) -> None:
    threshold = np.percentile(heatmap, pct)
    mask = heatmap >= threshold
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    overlay = rgb_frame.copy()
    overlay[mask] = (0, 0, 255)
    blended = cv2.addWeighted(rgb_frame, 0.7, overlay, 0.3, 0)
    plt.figure(figsize=(6, 5))
    plt.imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
    plt.title(f"Heatmap >= {pct:.0f}th percentile")
    plt.axis("off")
    savefig(out_path)


def aggregate_per_video(per_mode_df: pd.DataFrame) -> pd.DataFrame:
    agg_df = (
        per_mode_df.groupby(["video", "label", "probe", "label_source"], as_index=False)
        .agg(
            {
                "mean_strain": "mean",
                "max_strain": "mean",
                "dominant_freq": "mean",
                "fs_eff": "first",
                "frames": "first",
                "height": "first",
                "width": "first",
            }
        )
        .copy()
    )
    agg_df["binary_label"] = agg_df["label"].apply(
        lambda value: "covid" if value == "covid" else "non-covid"
    )
    return agg_df


def save_dataset_figures(
    agg_df: pd.DataFrame,
    results_root: Path,
    timestamp: str,
) -> dict[str, str]:
    strain_path = results_root / f"box_mean_strain_{timestamp}.png"
    freq_path = results_root / f"box_dominant_freq_{timestamp}.png"
    plot_grouped_boxplot(
        agg_df,
        value_col="mean_strain",
        title="Per-video Mean Strain by Label and Probe",
        ylabel="Mean strain",
        out_path=strain_path,
    )
    plot_grouped_boxplot(
        agg_df,
        value_col="dominant_freq",
        title="Per-video Dominant Frequency by Label and Probe",
        ylabel="Dominant frequency (Hz)",
        out_path=freq_path,
    )
    return {"strain_plot": str(strain_path), "freq_plot": str(freq_path)}


def plot_grouped_boxplot(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    labels = sorted(df["label"].unique())
    probes = sorted(df["probe"].unique())
    width = 0.35
    x_positions = np.arange(len(labels))
    plt.figure(figsize=(11, 5))
    for probe_idx, probe in enumerate(probes):
        grouped = []
        for label in labels:
            values = df[(df["label"] == label) & (df["probe"] == probe)][value_col].values
            grouped.append(values if len(values) else np.array([math.nan]))
        positions = x_positions + (probe_idx - (len(probes) - 1) / 2) * width
        box = plt.boxplot(
            grouped,
            positions=positions,
            widths=width * 0.85,
            patch_artist=True,
            manage_ticks=False,
        )
        color = "#2b6cb0" if probe == "linear" else "#d97706"
        for patch in box["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.45)
        for median in box["medians"]:
            median.set_color("#111827")
    plt.xticks(x_positions, labels)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, axis="y", alpha=0.25)
    handles = [
        plt.Line2D([0], [0], color="#2b6cb0", lw=8, alpha=0.45, label="linear"),
        plt.Line2D([0], [0], color="#d97706", lw=8, alpha=0.45, label="convex"),
    ]
    plt.legend(handles=handles, title="Probe")
    savefig(out_path)


def save_stats(agg_df: pd.DataFrame, results_root: Path, timestamp: str) -> Path:
    lines = [
        "Kruskal-Wallis across labels",
        "Analysis unit: aggregated per video",
        f"n_videos = {len(agg_df)}",
        "",
        "Videos by label:",
    ]
    lines.extend(
        f"  {label}: {count}"
        for label, count in agg_df["label"].value_counts().sort_index().items()
    )
    lines.append("")
    for feature in ["mean_strain", "max_strain", "dominant_freq"]:
        groups = [group[feature].values for _, group in agg_df.groupby("label")]
        if len(groups) > 1 and all(len(group) > 0 for group in groups):
            stat, p_value = kruskal(*groups)
            lines.append(f"{feature}: H={stat:.4f}, p={p_value:.4g}")
        else:
            lines.append(f"{feature}: insufficient groups")
    lines.append("")
    lines.append("Pairwise Mann-Whitney U (two-sided)")
    labels = sorted(agg_df["label"].unique())
    for feature in ["mean_strain", "max_strain", "dominant_freq"]:
        lines.append("")
        lines.append(f"Feature: {feature}")
        for left, right in combinations(labels, 2):
            left_values = agg_df.loc[agg_df["label"] == left, feature]
            right_values = agg_df.loc[agg_df["label"] == right, feature]
            stat, p_value = mannwhitneyu(left_values, right_values, alternative="two-sided")
            lines.append(f"  {left} vs {right}: U={stat:.2f}, p={p_value:.4g}")
    stats_path = results_root / f"stats_nonparametric_{timestamp}.txt"
    stats_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return stats_path


def run_ml(agg_df: pd.DataFrame, config: PipelineConfig, timestamp: str) -> dict[str, str]:
    outputs: dict[str, str] = {}
    X = agg_df[["mean_strain", "max_strain", "dominant_freq"]]
    y_multi = agg_df["label"]
    y_binary = agg_df["binary_label"]

    enough_multi = len(y_multi) >= 4 and y_multi.nunique() >= 2
    enough_bin = len(y_binary) >= 4 and y_binary.nunique() >= 2
    if not (enough_multi or enough_bin):
        skip_path = write_skip(
            config.results_root,
            timestamp,
            f"Not enough aggregated videos for ML. n={len(agg_df)}, "
            f"classes_multi={y_multi.nunique()}, classes_bin={y_binary.nunique()}.",
        )
        outputs["ml_skip"] = str(skip_path)
        return outputs

    test_size_multi = max(0.2, min(0.3, min_test_size(y_multi)))
    test_size_binary = max(0.2, min(0.3, min_test_size(y_binary)))
    stratify_multi = y_multi if can_stratify(y_multi) else None
    stratify_binary = y_binary if can_stratify(y_binary) else None

    if enough_multi:
        X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
            X,
            y_multi,
            test_size=test_size_multi,
            random_state=config.seed,
            stratify=stratify_multi,
        )
        outputs.update(
            run_multiclass_ml(
                X=X,
                y=y_multi,
                X_train=X_train_m,
                X_test=X_test_m,
                y_train=y_train_m,
                y_test=y_test_m,
                config=config,
                timestamp=timestamp,
            )
        )

    if enough_bin:
        X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
            X,
            y_binary,
            test_size=test_size_binary,
            random_state=config.seed,
            stratify=stratify_binary,
        )
        outputs.update(
            run_binary_ml(
                X_train=X_train_b,
                X_test=X_test_b,
                y_train=y_train_b,
                y_test=y_test_b,
                feature_names=list(X.columns),
                config=config,
                timestamp=timestamp,
            )
        )

    return outputs


def can_stratify(y: pd.Series) -> bool:
    counts = y.value_counts()
    return len(counts) >= 2 and bool((counts >= 2).all())


def min_test_size(y: pd.Series) -> float:
    n_rows = len(y)
    n_classes = y.nunique()
    return max(1, n_classes) / n_rows if n_rows else 0.3


def write_skip(results_root: Path, timestamp: str, reason: str) -> Path:
    path = results_root / f"SKIPPED_ML_REASON_{timestamp}.txt"
    path.write_text(reason.strip() + "\n", encoding="utf-8")
    return path


def build_cv(y_train: pd.Series, seed: int):
    if can_stratify(y_train):
        return StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    return KFold(n_splits=min(3, len(y_train)), shuffle=True, random_state=seed)


def run_multiclass_ml(
    X: pd.DataFrame,
    y: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    config: PipelineConfig,
    timestamp: str,
) -> dict[str, str]:
    if y_train.nunique() < 2 or not set(y_train.unique()) & set(y_test.unique()):
        skip_path = write_skip(
            config.results_root,
            timestamp,
            "Multiclass ML not run (insufficient split or classes).",
        )
        return {"multiclass_skip": str(skip_path)}
    grid = GridSearchCV(
        RandomForestClassifier(random_state=config.seed),
        config.rf_grid,
        cv=build_cv(y_train, config.seed),
        scoring="f1_weighted",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    estimator = grid.best_estimator_
    report_text = classification_report(y_test, estimator.predict(X_test), zero_division=0)
    report_path = config.results_root / f"classification_report_multiclass_{timestamp}.txt"
    report_path.write_text(
        "Best params: " + json.dumps(grid.best_params_) + "\n\n" + report_text,
        encoding="utf-8",
    )

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    classes = encoder.classes_
    Y = label_binarize(y_encoded, classes=np.arange(len(classes)))
    X_train_mc, X_test_mc, Y_train_mc, Y_test_mc = train_test_split(
        X,
        Y,
        test_size=max(0.2, min(0.3, min_test_size(y))),
        random_state=config.seed,
        stratify=(y if can_stratify(y) else None),
    )
    classifier = OneVsRestClassifier(estimator)
    y_score = classifier.fit(X_train_mc, Y_train_mc).predict_proba(X_test_mc)
    roc_path = config.results_root / f"roc_multiclass_{timestamp}.png"
    plt.figure(figsize=(8, 6))
    for idx, label in enumerate(classes):
        fpr, tpr, _ = roc_curve(Y_test_mc[:, idx], y_score[:, idx])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC - Multiclass (one-vs-rest)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    savefig(roc_path)

    cm = confusion_matrix(y_test, estimator.predict(X_test), labels=classes)
    cm_path = config.results_root / f"cm_multiclass_{timestamp}.csv"
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(cm_path)

    model_path = config.results_root / f"best_multiclass_classifier_{timestamp}.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(estimator, handle)

    return {
        "multiclass_report": str(report_path),
        "multiclass_roc": str(roc_path),
        "multiclass_cm": str(cm_path),
        "multiclass_model": str(model_path),
    }


def run_binary_ml(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_names: list[str],
    config: PipelineConfig,
    timestamp: str,
) -> dict[str, str]:
    if y_train.nunique() < 2 or not set(y_train.unique()) & set(y_test.unique()):
        skip_path = write_skip(
            config.results_root,
            timestamp,
            "Binary ML not run (insufficient split or classes).",
        )
        return {"binary_skip": str(skip_path)}
    grid = GridSearchCV(
        RandomForestClassifier(random_state=config.seed),
        config.rf_grid,
        cv=build_cv(y_train, config.seed),
        scoring="f1_weighted",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    estimator = grid.best_estimator_

    report_text = classification_report(y_test, estimator.predict(X_test), zero_division=0)
    report_path = config.results_root / f"classification_report_binary_{timestamp}.txt"
    report_path.write_text(
        "Best params: " + json.dumps(grid.best_params_) + "\n\n" + report_text,
        encoding="utf-8",
    )

    binary_truth = y_test.map({"non-covid": 0, "covid": 1})
    y_score = estimator.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(binary_truth, y_score)
    roc_auc = auc(fpr, tpr)
    roc_path = config.results_root / f"roc_binary_{timestamp}.png"
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC - Binary")
    plt.grid(True, alpha=0.3)
    plt.legend()
    savefig(roc_path)

    importance_path = config.results_root / f"feature_importance_binary_{timestamp}.png"
    plot_feature_importance(estimator.feature_importances_, feature_names, importance_path)

    cm = confusion_matrix(y_test, estimator.predict(X_test), labels=["non-covid", "covid"])
    cm_path = config.results_root / f"cm_binary_{timestamp}.csv"
    pd.DataFrame(
        cm,
        index=["non-covid", "covid"],
        columns=["non-covid", "covid"],
    ).to_csv(cm_path)

    model_path = config.results_root / f"best_binary_classifier_{timestamp}.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(estimator, handle)

    return {
        "binary_report": str(report_path),
        "binary_roc": str(roc_path),
        "binary_cm": str(cm_path),
        "binary_model": str(model_path),
        "binary_importance": str(importance_path),
    }


def plot_feature_importance(
    importances: Iterable[float],
    feature_names: list[str],
    out_path: Path,
) -> None:
    values = np.asarray(list(importances))
    order = np.argsort(values)
    plt.figure(figsize=(7, 4))
    plt.barh(np.asarray(feature_names)[order], values[order], color="#0f766e")
    plt.xlabel("Importance")
    plt.title("Feature Importance - Binary Random Forest")
    savefig(out_path)


def save_provenance(
    config: PipelineConfig,
    timestamp: str,
    video_paths: list[Path],
    metadata_used: bool,
) -> Path:
    provenance = {
        "timestamp": timestamp,
        "seed": config.seed,
        "input_root": str(config.input_root),
        "results_root": str(config.results_root),
        "video_count": len(video_paths),
        "metadata_csv": str(config.metadata_csv) if config.metadata_csv else None,
        "label_source": "metadata_csv" if metadata_used else "filename_heuristic",
        "video_processing": {
            "spatial_scale": config.spatial_scale,
            "temporal_stride": config.temporal_stride,
            "video_fs_nominal": config.video_fs,
            "effective_fs_definition": "video_fs / temporal_stride",
            "roi": {
                "type": "median->Gaussian(Otsu)->morph-close",
                "blur_ksize": config.roi_blur_ksize,
                "morph_kernel": config.morph_kernel,
                "min_roi_area_frac": config.min_roi_area_frac,
            },
        },
        "features": [
            "Complexity Pursuit temporal modes on whitened PCA scores",
            "Dominant frequency via Welch PSD peak",
            "Spatial gradient-derived mean and max strain",
        ],
        "model_selection": {
            "rf_grid": config.rf_grid,
            "adaptive_split": True,
            "notes": "Statistics and plots use aggregated per-video rows to avoid per-mode pseudoreplication.",
        },
    }
    out_path = config.results_root / f"METHODS_AND_PROVENANCE_{timestamp}.json"
    out_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return out_path


def pack_run_artifacts(results_root: Path, timestamp: str) -> Path:
    zip_path = results_root / f"covid_ultrasound_results_{timestamp}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in results_root.iterdir():
            if path.is_file() and f"_{timestamp}" in path.name:
                archive.write(path, arcname=path.name)
        per_video_root = results_root / "per_video"
        if per_video_root.exists():
            for path in per_video_root.rglob("*"):
                if path.is_file():
                    archive.write(path, arcname=str(path.relative_to(results_root)))
    return zip_path
