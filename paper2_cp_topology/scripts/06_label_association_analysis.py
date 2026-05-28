import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import kruskal, mannwhitneyu
import statsmodels.stats.multitest as smm
import warnings

def cliffs_delta(x, y):
    m, n = len(x), len(y)
    mat = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            if x[i] > y[j]: mat[i, j] = 1
            elif x[i] < y[j]: mat[i, j] = -1
    return np.mean(mat)

def bootstrap_cliffs_delta(x, y, num_bootstraps=1000, ci=95):
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan
    boot_deltas = []
    x, y = np.array(x), np.array(y)
    n_x, n_y = len(x), len(y)
    for _ in range(num_bootstraps):
        sx = np.random.choice(x, size=n_x, replace=True)
        sy = np.random.choice(y, size=n_y, replace=True)
        boot_deltas.append(cliffs_delta(sx, sy))
    lower = np.percentile(boot_deltas, (100 - ci) / 2)
    upper = np.percentile(boot_deltas, 100 - (100 - ci) / 2)
    return lower, upper

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    tables_dir = Path("paper2_cp_topology/tables")
    
    # 1. Load Descriptors
    df_fixed = pd.read_csv(tables_dir / "fixedgrid_topology_descriptors_video_level.csv")
    df_norm = pd.read_csv(tables_dir / "normalized_topology_descriptors_video_level.csv")
    
    df_desc = pd.merge(df_fixed, df_norm, on=["video_id", "label", "probe_type", "source_domain", "aggregation_method"])
    df_desc = df_desc.loc[:,~df_desc.columns.duplicated()].copy()
    
    # 2. Load Confounds to identify descriptors to keep
    df_conf = pd.read_csv(tables_dir / "confounds_all.csv")
    
    # Filter to only usable descriptors (clean, possible_source_confound is okay if no domain generalisation)
    # Exclude ROI geometry and probe type confounds as requested
    usable_descriptors = df_conf[df_conf["confound_status"] != "unusable_for_physiological_interpretation"]["descriptor"].tolist()
    
    # Actually, the instructions say "Use only corrected, stable, non-confounded descriptors."
    # We will compute for all, but annotate. The filtering will be done later for classification.
    
    exclude_cols = ["video_id", "label", "probe_type", "source_domain", "aggregation_method"]
    desc_cols = [c for c in df_desc.columns if c not in exclude_cols]
    
    # Global Kruskal-Wallis
    global_results = []
    for col in desc_cols:
        groups = [grp[col].values for name, grp in df_desc.groupby("label")]
        if len(groups) > 1:
            stat, p = kruskal(*groups)
            global_results.append({
                "descriptor": col,
                "kruskal_stat": stat,
                "p_value": p
            })
            
    df_global = pd.DataFrame(global_results)
    
    # FDR Correction within usable family
    df_global_usable = df_global[df_global["descriptor"].isin(usable_descriptors)].copy()
    if len(df_global_usable) > 0:
        _, p_adj, _, _ = smm.multipletests(df_global_usable["p_value"], method='fdr_bh')
        df_global_usable["p_value_fdr"] = p_adj
    else:
        df_global_usable["p_value_fdr"] = []
        
    df_global = pd.merge(df_global, df_global_usable[["descriptor", "p_value_fdr"]], on="descriptor", how="left")
    
    # Merge confound status
    df_global = pd.merge(df_global, df_conf[["descriptor", "confound_status"]], on="descriptor", how="left")
    
    # Pairwise Tests
    pairwise_results = []
    labels = df_desc["label"].unique()
    
    # Only run pairwise for those that pass global FDR < 0.05
    sig_descriptors = df_global[df_global["p_value_fdr"] < 0.05]["descriptor"].tolist()
    
    for col in sig_descriptors:
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                lbl1, lbl2 = labels[i], labels[j]
                
                x = df_desc[df_desc["label"] == lbl1][col].values
                y = df_desc[df_desc["label"] == lbl2][col].values
                
                try:
                    stat, p = mannwhitneyu(x, y, alternative="two-sided")
                except:
                    stat, p = np.nan, np.nan
                    
                delta = cliffs_delta(x, y)
                ci_l, ci_u = bootstrap_cliffs_delta(x, y)
                
                pairwise_results.append({
                    "descriptor": col,
                    "comparison": f"{lbl1} vs {lbl2}",
                    "group1": lbl1,
                    "group2": lbl2,
                    "mwu_stat": stat,
                    "p_value": p,
                    "cliffs_delta": delta,
                    "ci_lower": ci_l,
                    "ci_upper": ci_u
                })
                
    df_pairwise = pd.DataFrame(pairwise_results)
    
    # FDR for pairwise (optional, but good practice. We group by descriptor)
    if len(df_pairwise) > 0:
        p_adjs = []
        for desc, grp in df_pairwise.groupby("descriptor"):
            _, p_adj, _, _ = smm.multipletests(grp["p_value"], method='fdr_bh')
            grp_p_adj = grp.copy()
            grp_p_adj["p_value_fdr"] = p_adj
            p_adjs.append(grp_p_adj)
        df_pairwise = pd.concat(p_adjs, ignore_index=True)
        
    df_global.to_csv(tables_dir / "label_association.csv", index=False)
    df_pairwise.to_csv(tables_dir / "pairwise_label_effects.csv", index=False)
    
    print("Label association analysis complete.")

if __name__ == "__main__":
    main()
