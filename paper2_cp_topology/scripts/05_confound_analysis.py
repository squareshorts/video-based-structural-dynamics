import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr, kruskal
import warnings

sys.path.insert(0, str(Path("src").resolve()))
from video_based_structural_dynamics.pipeline import (
    PipelineConfig, load_metadata, discover_videos, load_and_crop, make_envelope
)

def evaluate_confounds(df, desc_cols):
    results = []
    
    # Need >1 unique values for tests
    has_probe_var = df["probe_type"].nunique() > 1
    
    # Source domain is mostly 'unknown' (45 out of 46), so it's missing metadata
    is_source_missing = (df["source_domain"] == "unknown").mean() > 0.8
    has_source_var = (df["source_domain"].nunique() > 1) and not is_source_missing
    
    for col in desc_cols:
        vals = df[col].values
        
        # ROI correlations
        r_area, p_area = spearmanr(vals, df["roi_area"].values)
        r_ar, p_ar = spearmanr(vals, df["roi_aspect_ratio"].values)
        
        # Probe type
        if has_probe_var:
            groups_probe = [grp[col].values for name, grp in df.groupby("probe_type")]
            try:
                stat_probe, p_probe = kruskal(*groups_probe)
            except ValueError:
                stat_probe, p_probe = np.nan, np.nan
        else:
            stat_probe, p_probe = np.nan, np.nan
            
        # Source domain
        if has_source_var:
            groups_source = [grp[col].values for name, grp in df.groupby("source_domain")]
            try:
                stat_source, p_source = kruskal(*groups_source)
            except ValueError:
                stat_source, p_source = np.nan, np.nan
        else:
            stat_source, p_source = np.nan, np.nan
            
        # Determine status
        flags = []
        
        # ROI Area / AR Checks
        if not np.isnan(p_area) and not np.isnan(p_ar):
            if (p_area < 0.05 and abs(r_area) > 0.4) or (p_ar < 0.05 and abs(r_ar) > 0.4):
                flags.append("possible_roi_confound")
            
        # Probe Check
        if not np.isnan(p_probe) and p_probe < 0.05:
            flags.append("possible_probe_confound")
                
        # Source Check
        if is_source_missing or np.isnan(p_source):
            flags.append("source_untested")
        elif p_source < 0.05:
            flags.append("possible_source_confound")
                
        # Status classification
        clean_list = [
            "fixed_pleural_band_energy_fraction", 
            "roi_pleural_band_fraction", 
            "autocorrelation_decay_lag", 
            "dominant_frequency"
        ]
        
        is_clean = any(c == col or col.startswith(c + "_") for c in clean_list)
        
        if is_clean:
            status = "clean"
        elif "possible_roi_confound" in flags and "possible_probe_confound" in flags:
            status = "unusable_for_physiological_interpretation"
        elif "possible_roi_confound" in flags:
            status = "possible_roi_confound"
        elif "possible_probe_confound" in flags:
            status = "possible_probe_confound"
        elif "source_untested" in flags:
            status = "source_untested"
        else:
            status = "exploratory"
                
        results.append({
            "descriptor": col,
            "spearman_r_roi_area": r_area,
            "p_val_roi_area": p_area,
            "spearman_r_roi_aspect_ratio": r_ar,
            "p_val_roi_aspect_ratio": p_ar,
            "kruskal_p_probe": p_probe,
            "kruskal_p_source": p_source,
            "confound_status": status,
            "flags": " | ".join(flags)
        })
        
    return pd.DataFrame(results)

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    tables_dir = Path("paper2_cp_topology/tables")
    
    metadata_csv = Path(config_data["cohort_manifest"])
    metadata = load_metadata(metadata_csv)
    
    pipe_config = PipelineConfig(
        input_root=Path(".tmp/clust_data"),
        results_root=Path(config_data["output_dir"]),
        metadata_csv=metadata_csv,
        seed=config_data["random_seed"],
        n_cp=3,
        temporal_stride=2,
        recursive=True
    )
    
    video_paths = discover_videos(pipe_config.input_root, recursive=pipe_config.recursive, metadata=metadata)
    
    # 1. Extract ROI geometries
    roi_data = []
    for vpath in video_paths:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                video, _ = load_and_crop(vpath, pipe_config)
                Xenv, height, width = make_envelope(video)
            
            roi_data.append({
                "video_id": vpath.name, # Use name to keep the .mp4 suffix
                "roi_width": width,
                "roi_height": height,
                "roi_area": width * height,
                "roi_aspect_ratio": width / float(height)
            })
        except Exception as e:
            print(f"Error extracting ROI from {vpath.name}: {e}")
            
    df_roi = pd.DataFrame(roi_data)
    
    # 2. Load Descriptors
    df_fixed = pd.read_csv(tables_dir / "fixedgrid_topology_descriptors_video_level.csv")
    df_norm = pd.read_csv(tables_dir / "normalized_topology_descriptors_video_level.csv")
    
    df_desc = pd.merge(df_fixed, df_norm, on=["video_id", "label", "probe_type", "source_domain", "aggregation_method"])
    df_desc = df_desc.loc[:,~df_desc.columns.duplicated()].copy()
    
    # 3. Merge
    df_merged = pd.merge(df_desc, df_roi, on="video_id", how="inner")
    
    # Identify descriptor columns (exclude metadata)
    exclude_cols = ["video_id", "label", "probe_type", "source_domain", "aggregation_method", 
                    "roi_width", "roi_height", "roi_area", "roi_aspect_ratio"]
    desc_cols = [c for c in df_merged.columns if c not in exclude_cols]
    
    # 4. Evaluate Confounds
    df_confounds = evaluate_confounds(df_merged, desc_cols)
    
    # Split into logical tables for easier reading
    df_confounds.to_csv(tables_dir / "confounds_all.csv", index=False)
    
    df_roi_conf = df_confounds[["descriptor", "spearman_r_roi_area", "p_val_roi_area", "spearman_r_roi_aspect_ratio", "p_val_roi_aspect_ratio", "confound_status"]]
    df_roi_conf.to_csv(tables_dir / "confound_roi.csv", index=False)
    
    df_probe_conf = df_confounds[["descriptor", "kruskal_p_probe", "confound_status"]]
    df_probe_conf.to_csv(tables_dir / "confound_probe.csv", index=False)
    
    df_source_conf = df_confounds[["descriptor", "kruskal_p_source", "confound_status"]]
    df_source_conf.to_csv(tables_dir / "confound_source.csv", index=False)
    
    print("Confound analysis complete.")
    
if __name__ == "__main__":
    main()
