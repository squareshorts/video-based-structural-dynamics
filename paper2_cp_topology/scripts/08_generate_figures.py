import sys
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Adjust matplotlib settings for publication quality
plt.rcParams.update({'font.size': 12, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
GRAY_PALETTE = ["#252525", "#737373", "#bdbdbd", "#969696"]

def plot_atlas(cache_dir, config, figures_dir):
    # Select 4 representative videos
    reps = {
        "coherent": "Reg_Avi_Video_001",
        "fragmented": "Pneu_Avi_Video_001",
        "pleural_proximal": "Cov-Atlas-pleural",
        "diffuse": "Pneu_Basal-pneumonia-RUQ_crop"
    }
    
    fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(10, 12))
    
    for i, (name, vid) in enumerate(reps.items()):
        fpath = cache_dir / f"{vid}.mp4.npz"
        if not fpath.exists():
            continue
        
        data = np.load(fpath)
        # Select mode 0 (dominant) for atlas
        s_t = data["cp_temporal_modes"][0]
        s_map = np.abs(data["cp_spatial_maps"][0])
        
        # Plot over frame index to represent true duration without physical-Hz scaling anomalies
        t = np.arange(len(s_t))
        
        # Top: temporal waveform
        ax_t = axes[i, 0]
        ax_t.plot(t, s_t, color='blue', linewidth=1.5, drawstyle='steps-post')
        ax_t.set_xlabel("Frame Index (Subsampled)")
        ax_t.set_ylabel("Amplitude")
        ax_t.grid(True, alpha=0.3)
        
        # Bottom/Right: spatial map
        ax_m = axes[i, 1]
        im = ax_m.imshow(s_map, cmap='magma', aspect='auto')
        ax_m.axis('off')
        
    plt.tight_layout()
    plt.savefig(figures_dir / "Fig1_CP_Atlas.pdf", format="pdf")
    plt.savefig(figures_dir / "Fig1_CP_Atlas.png", dpi=300)
    plt.close()

def plot_specificity(tables_dir, figures_dir):
    df = pd.read_csv(tables_dir / "topology_descriptors_controls_video_level.csv")
    df_cp_fixed = pd.read_csv(tables_dir / "fixedgrid_topology_descriptors_video_level.csv")
    df_cp_norm = pd.read_csv(tables_dir / "normalized_topology_descriptors_video_level.csv")
    df_cp = pd.merge(df_cp_fixed, df_cp_norm, on=["video_id", "label", "probe_type", "source_domain", "aggregation_method"])
    df_cp = df_cp.loc[:,~df_cp.columns.duplicated()].copy()
    df_cp["control_type"] = "cp"
    
    common_cols = [c for c in df.columns if c in df_cp.columns]
    df_all = pd.concat([df_cp[common_cols], df[common_cols]], ignore_index=True)
    
    # Clean CP-specificity comparisons only. These panels support the statement
    # that CP is less smooth than PCA but more organized than random/shuffled controls.
    keys = [
        "fixed_moran_i",
        "fixed_n_active_components",
        "fixed_map_entropy",
        "fixed_pleural_band_energy_fraction",
    ]
    labels = ["Moran's I", "Active components", "Map entropy", "Pleural-band energy"]
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    
    order = ["cp", "pca", "spatial_shuffle", "random_proj"]
    
    for i, (k, l) in enumerate(zip(keys, labels)):
        if k in df_all.columns:
            sns.boxplot(data=df_all, x="control_type", y=k, order=order, ax=axes[i], palette=GRAY_PALETTE)
            axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=45, ha='right')
            axes[i].set_xlabel("")
            axes[i].set_ylabel(l)
            axes[i].grid(axis="y", alpha=0.25)
            
    plt.tight_layout()
    plt.savefig(figures_dir / "Fig2_CP_Specificity.pdf", format="pdf")
    plt.savefig(figures_dir / "Fig2_CP_Specificity.svg", format="svg")
    plt.savefig(figures_dir / "Fig2_CP_Specificity.png", dpi=300)
    plt.close()

def plot_sensitivity(tables_dir, figures_dir):
    df_thresh = pd.read_csv(tables_dir / "sensitivity_threshold.csv")
    
    keys = ["fixed_moran_i", "roi_n_components_per_10k", "roi_pleural_band_fraction"]
    labels = ["Moran's I", "Component Density", "Pleural Fraction"]
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    for i, (k, l) in enumerate(zip(keys, labels)):
        if k in df_thresh.columns:
            sns.lineplot(data=df_thresh, x="threshold", y=k, estimator="mean", errorbar="ci", ax=axes[i], marker="o")
            
    plt.tight_layout()
    plt.savefig(figures_dir / "Fig3_Stability.pdf", format="pdf")
    plt.savefig(figures_dir / "Fig3_Stability.png", dpi=300)
    plt.close()

def plot_label_associations(tables_dir, figures_dir):
    df_fixed = pd.read_csv(tables_dir / "fixedgrid_topology_descriptors_video_level.csv")
    df_norm = pd.read_csv(tables_dir / "normalized_topology_descriptors_video_level.csv")
    df_desc = pd.merge(df_fixed, df_norm, on=["video_id", "label", "probe_type", "source_domain", "aggregation_method"])
    df_desc = df_desc.loc[:,~df_desc.columns.duplicated()].copy()
    
    primary = [
        ("fixed_pleural_band_energy_fraction", "Fixed pleural-band energy"),
        ("roi_pleural_band_fraction", "ROI pleural-band fraction"),
        ("autocorrelation_decay_lag_x", "Autocorrelation decay lag"),
        ("dominant_frequency_x", "Dominant frequency"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
    for i, (col, label) in enumerate(primary):
        if col not in df_desc.columns:
            axes[i].axis("off")
            continue
        sns.boxplot(data=df_desc, x="label", y=col, ax=axes[i], palette="Greys")
        # Add sample sizes to xticks
        counts = df_desc["label"].value_counts()
        labels = [f"{lbl}\n(N={counts.get(lbl, 0)})" for lbl in [t.get_text() for t in axes[i].get_xticklabels()]]
        axes[i].set_xticklabels(labels)
        axes[i].set_xlabel("")
        axes[i].set_ylabel(label)
        axes[i].grid(axis="y", alpha=0.25)
        
    plt.tight_layout()
    plt.savefig(figures_dir / "Fig4_Label_Associations.pdf", format="pdf")
    plt.savefig(figures_dir / "Fig4_Label_Associations.svg", format="svg")
    plt.savefig(figures_dir / "Fig4_Label_Associations.png", dpi=300)
    plt.close()

def plot_classification(tables_dir, figures_dir):
    df = pd.read_csv(tables_dir / "classification.csv")
    
    # Filter to Logistic Regression for simplicity
    df_lr = df[df["model"] == "LogisticRegression"].copy()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    y_pos = np.arange(len(df_lr))
    aucs = df_lr["roc_auc"].values
    ci_lower = df_lr["roc_auc_ci_lower"].values
    ci_upper = df_lr["roc_auc_ci_upper"].values
    
    err_lower = aucs - ci_lower
    err_upper = ci_upper - aucs
    
    ax.barh(y_pos, aucs, xerr=[err_lower, err_upper], align='center', color='skyblue')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_lr["feature_set"])
    ax.invert_yaxis()  # labels read top-to-bottom
    ax.set_xlabel('LOVO ROC-AUC')
    ax.set_xlim(0.4, 1.0)
    
    # Annotate permutation p-values
    for i, pval in enumerate(df_lr["permutation_p_value"].values):
        ax.text(aucs[i] + 0.05, i, f"p_perm = {pval:.3f}", va='center')
        
    plt.tight_layout()
    plt.savefig(figures_dir / "Fig5_Classification.pdf", format="pdf")
    plt.savefig(figures_dir / "Fig5_Classification.png", dpi=300)
    plt.close()

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    cache_dir = Path("paper2_cp_topology/outputs/cp_cache")
    tables_dir = Path("paper2_cp_topology/tables")
    figures_dir = Path("paper2_cp_topology/figures")
    
    plot_atlas(cache_dir, config_data, figures_dir)
    plot_specificity(tables_dir, figures_dir)
    plot_sensitivity(tables_dir, figures_dir)
    plot_label_associations(tables_dir, figures_dir)
    plot_classification(tables_dir, figures_dir)
    
    print("Figures generated successfully.")

if __name__ == "__main__":
    main()
