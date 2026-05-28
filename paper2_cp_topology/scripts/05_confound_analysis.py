import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import kruskal, mannwhitneyu, spearmanr

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    cache_dir = Path(config_data["output_dir"]) / "cp_cache"
    tables_dir = Path("paper2_cp_topology/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_csv(tables_dir / "topology_descriptors_video_level.csv")
    
    # Load ROI geometries
    roi_info = []
    for fpath in cache_dir.glob("*.npz"):
        data = np.load(fpath)
        h, w = data["roi_shape"]
        roi_info.append({
            "video_id": str(data["video_id"]),
            "roi_size": h * w,
            "roi_aspect_ratio": w / float(h)
        })
        
    df_roi = pd.DataFrame(roi_info)
    df = df.merge(df_roi, on="video_id")
    
    desc_cols = [c for c in df.columns if c not in ["video_id", "label", "probe_type", "source_domain", 
                                                    "descriptor_family", "aggregation_method", "n_modes_used", 
                                                    "threshold_used", "roi_size", "roi_aspect_ratio"]]
                                                    
    # 1. Probe type comparison (convex vs linear)
    probe_results = []
    probes = df["probe_type"].unique()
    for col in desc_cols:
        groups = [df[df["probe_type"] == p][col].values for p in probes]
        if len(groups) == 2:
            stat, p_val = mannwhitneyu(groups[0], groups[1], alternative="two-sided")
        else:
            stat, p_val = np.nan, np.nan
        probe_results.append({
            "descriptor": col,
            "mannwhitney_stat": stat,
            "p_value": p_val
        })
        
    pd.DataFrame(probe_results).to_csv(tables_dir / "probe_confound_analysis.csv", index=False)
    
    # 2. Source domain comparison
    sdom_results = []
    sdoms = df["source_domain"].unique()
    for col in desc_cols:
        groups = [df[df["source_domain"] == d][col].values for d in sdoms if len(df[df["source_domain"] == d]) >= 3]
        if len(groups) > 1:
            try:
                stat, p_val = kruskal(*groups)
            except:
                stat, p_val = np.nan, np.nan
        else:
            stat, p_val = np.nan, np.nan
            
        sdom_results.append({
            "descriptor": col,
            "kruskal_stat": stat,
            "p_value": p_val,
            "domains_compared": len(groups)
        })
        
    pd.DataFrame(sdom_results).to_csv(tables_dir / "source_domain_confound_analysis.csv", index=False)
    
    # 3. ROI geometry correlation
    roi_results = []
    for col in desc_cols:
        r_size, p_size = spearmanr(df[col].values, df["roi_size"].values)
        r_ar, p_ar = spearmanr(df[col].values, df["roi_aspect_ratio"].values)
        roi_results.append({
            "descriptor": col,
            "spearman_r_size": r_size,
            "p_value_size": p_size,
            "spearman_r_aspect": r_ar,
            "p_value_aspect": p_ar
        })
        
    pd.DataFrame(roi_results).to_csv(tables_dir / "roi_geometry_confound_analysis.csv", index=False)
    
    print("Saved confound analysis tables.")

if __name__ == "__main__":
    main()
