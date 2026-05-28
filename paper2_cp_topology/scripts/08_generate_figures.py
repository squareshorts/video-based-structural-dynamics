import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    tables_dir = Path("paper2_cp_topology/tables")
    figures_dir = Path("paper2_cp_topology/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    sns.set_theme(style="whitegrid")
    
    # Figure 2: Atlas of Spatial Maps (Example)
    # We will pick the first Normal and first COVID video from the cache
    cache_dir = Path(config_data["output_dir"]) / "cp_cache"
    normal_npz = None
    covid_npz = None
    for fpath in cache_dir.glob("*.npz"):
        data = np.load(fpath)
        lbl = str(data["label"]).lower()
        if lbl == "normal" and normal_npz is None:
            normal_npz = fpath
        elif lbl == "covid" and covid_npz is None:
            covid_npz = fpath
        if normal_npz and covid_npz:
            break
            
    if normal_npz and covid_npz:
        fig, axes = plt.subplots(2, 3, figsize=(12, 6))
        for i, path in enumerate([normal_npz, covid_npz]):
            data = np.load(path)
            smap = data["cp_spatial_maps"][:3]
            for j in range(3):
                ax = axes[i, j]
                im = ax.imshow(np.abs(smap[j]), cmap="magma")
                ax.set_title(f"Mode {j+1}")
                ax.axis("off")
        axes[0, 0].set_ylabel("Normal", size='large')
        axes[1, 0].set_ylabel("COVID", size='large')
        plt.tight_layout()
        plt.savefig(figures_dir / "Fig2_CP_Atlas.png", dpi=300)
        plt.close()

    # Figure 3: Controls Comparison
    df_controls = pd.read_csv(tables_dir / "topology_descriptors_controls_video_level.csv")
    df_cp = pd.read_csv(tables_dir / "topology_descriptors_video_level.csv")
    df_cp["control_type"] = "cp"
    df_all = pd.concat([df_cp, df_controls], ignore_index=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    sns.boxplot(data=df_all, x="control_type", y="moran_i_abs", ax=axes[0])
    axes[0].set_title("Spatial Regularity (Moran's I)")
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(data=df_all, x="control_type", y="spectral_entropy", ax=axes[1])
    axes[1].set_title("Temporal Complexity (Spectral Entropy)")
    axes[1].tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(figures_dir / "Fig3_Specificity_Controls.png", dpi=300)
    plt.close()
    
    # Figure 4: Sensitivity (Map Threshold)
    df_thresh = pd.read_csv(tables_dir / "sensitivity_threshold.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.boxplot(data=df_thresh, x="threshold", y="n_active_components", ax=ax)
    ax.set_title("Sensitivity to Map Threshold")
    plt.tight_layout()
    plt.savefig(figures_dir / "Fig4_Sensitivity.png", dpi=300)
    plt.close()
    
    # Figure 5: Label Associations
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    sns.boxplot(data=df_cp, x="label", y="moran_i_abs", ax=axes[0])
    axes[0].set_title("Moran's I by Label")
    
    sns.boxplot(data=df_cp, x="label", y="n_active_components", ax=axes[1])
    axes[1].set_title("Fragmentation by Label")
    plt.tight_layout()
    plt.savefig(figures_dir / "Fig5_Label_Associations.png", dpi=300)
    plt.close()
    
    # Figure 6: Classification Performance
    df_clf = pd.read_csv(tables_dir / "classification_performance_covid.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df_clf, y="feature_set", x="roc_auc_mean", ax=ax, capsize=.2)
    ax.errorbar(df_clf["roc_auc_mean"], range(len(df_clf)), xerr=df_clf["roc_auc_std"], fmt='none', c='black')
    ax.set_title("Classification ROC-AUC (COVID vs non-COVID)")
    ax.set_xlim([0, 1.0])
    plt.tight_layout()
    plt.savefig(figures_dir / "Fig6_Classification.png", dpi=300)
    plt.close()

    print("Figures generated successfully.")

if __name__ == "__main__":
    main()
