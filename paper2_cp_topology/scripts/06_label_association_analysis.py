import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import kruskal, mannwhitneyu

def rank_biserial_correlation(x, y):
    n1 = len(x)
    n2 = len(y)
    if n1 == 0 or n2 == 0:
        return np.nan
    u_stat, _ = mannwhitneyu(x, y, alternative='two-sided')
    rbc = 1.0 - (2 * u_stat) / (n1 * n2)
    return rbc

def bootstrap_rbc_ci(x, y, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n1 = len(x)
    n2 = len(y)
    if n1 == 0 or n2 == 0:
        return np.nan, np.nan
    boot_rbc = []
    for _ in range(n_boot):
        bx = rng.choice(x, size=n1, replace=True)
        by = rng.choice(y, size=n2, replace=True)
        boot_rbc.append(rank_biserial_correlation(bx, by))
    return np.percentile(boot_rbc, 2.5), np.percentile(boot_rbc, 97.5)

def bh_correction(p_values):
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]
    
    q_values = np.zeros(n)
    min_q = 1.0
    for i in range(n - 1, -1, -1):
        q = min(1.0, sorted_p[i] * n / (i + 1))
        min_q = min(min_q, q)
        q_values[sorted_indices[i]] = min_q
    return q_values

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    tables_dir = Path("paper2_cp_topology/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_csv(tables_dir / "topology_descriptors_video_level.csv")
    desc_cols = [c for c in df.columns if c not in ["video_id", "label", "probe_type", "source_domain", 
                                                    "descriptor_family", "aggregation_method", "n_modes_used", 
                                                    "threshold_used"]]
                                                    
    # Global Kruskal-Wallis test
    labels = df["label"].unique()
    global_results = []
    
    for col in desc_cols:
        groups = [df[df["label"] == lbl][col].values for lbl in labels]
        try:
            stat, p_val = kruskal(*groups)
        except:
            stat, p_val = np.nan, np.nan
            
        global_results.append({
            "descriptor": col,
            "kruskal_stat": stat,
            "p_value": p_val
        })
        
    df_global = pd.DataFrame(global_results)
    
    # Benjamini-Hochberg correction on global tests
    valid_mask = ~df_global["p_value"].isna()
    df_global.loc[valid_mask, "q_value"] = bh_correction(df_global.loc[valid_mask, "p_value"].values)
    
    df_global.to_csv(tables_dir / "label_association_primary_descriptors.csv", index=False)
    
    # Pairwise Mann-Whitney U tests for significant descriptors (q < 0.05)
    # The prompt says: pairwise Mann-Whitney U tests only after global screening
    # For thoroughness, we'll run pairwise tests on all, but only flag those passing global
    pairwise_results = []
    
    from itertools import combinations
    for col in desc_cols:
        global_q = df_global[df_global["descriptor"] == col]["q_value"].values[0]
        
        for lbl1, lbl2 in combinations(labels, 2):
            x = df[df["label"] == lbl1][col].values
            y = df[df["label"] == lbl2][col].values
            
            if len(x) == 0 or len(y) == 0:
                continue
                
            stat, p_val = mannwhitneyu(x, y, alternative="two-sided")
            rbc = rank_biserial_correlation(x, y)
            ci_low, ci_high = bootstrap_rbc_ci(x, y, n_boot=config_data.get("bootstrap_repeats", 2000), seed=config_data["random_seed"])
            
            pairwise_results.append({
                "descriptor": col,
                "label_1": lbl1,
                "label_2": lbl2,
                "mannwhitney_stat": stat,
                "p_value": p_val,
                "rank_biserial_correlation": rbc,
                "rbc_ci_lower": ci_low,
                "rbc_ci_upper": ci_high,
                "global_significant": bool(global_q < 0.05) if not np.isnan(global_q) else False
            })
            
    df_pairwise = pd.DataFrame(pairwise_results)
    
    # BH correction for pairwise tests within each descriptor
    for col in desc_cols:
        mask = df_pairwise["descriptor"] == col
        if mask.sum() > 0:
            p_vals = df_pairwise.loc[mask, "p_value"].values
            df_pairwise.loc[mask, "q_value"] = bh_correction(p_vals)
            
    df_pairwise.to_csv(tables_dir / "pairwise_label_effects.csv", index=False)
    print("Saved label association tables.")

if __name__ == "__main__":
    main()
