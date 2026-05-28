import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from topology_utils import (
    compute_morans_i_fixed, compute_spatial_concentration_fixed,
    compute_fragmentation_fixed, compute_pleural_concentration_fixed,
    compute_normalized_spatial_descriptors, compute_temporal_descriptors
)

def process_file(file_path, config_data):
    data = np.load(file_path)
    video_id = str(data["video_id"])
    label_val = str(data["label"])
    probe_type = str(data["probe_type"])
    source_domain = str(data["source_domain"])
    fs_eff = float(data["effective_sampling_rate"])
    
    K_target = config_data.get("primary_n_modes", 3)
    threshold = config_data.get("primary_threshold", 0.10)
    band_frac = config_data.get("pleural_band_fraction", 0.20)
    grid_size = config_data.get("primary_grid_size", 128)
    target_shape = (grid_size, grid_size)
    
    cp_spatial = data["cp_spatial_maps"][:K_target]
    cp_temporal = data["cp_temporal_modes"][:K_target]
    cp_energy = data["cp_mode_energy"][:K_target]
    
    fixed_mode_rows = []
    norm_mode_rows = []
    
    for k in range(K_target):
        smap_abs = np.abs(cp_spatial[k])
        s_t = cp_temporal[k]
        
        # Temporal (same for both)
        spec_ent, decay_lag, dom_freq, dom_freq_stab, osc_stab, persist = compute_temporal_descriptors(s_t, fs_eff)
        
        # --- FIXED GRID ---
        f_moran_i = compute_morans_i_fixed(smap_abs, target_shape)
        f_n_comp, f_max_comp_frac, f_comp_entropy = compute_fragmentation_fixed(smap_abs, target_shape, threshold)
        f_map_ent, f_map_gini, f_map_spars = compute_spatial_concentration_fixed(smap_abs, target_shape)
        f_pl_frac, f_com_depth, f_v_skew = compute_pleural_concentration_fixed(smap_abs, target_shape, band_frac)
        
        fixed_mode_rows.append({
            "video_id": video_id, "label": label_val, "probe_type": probe_type, "source_domain": source_domain,
            "mode_idx": k, "mode_energy": cp_energy[k],
            "fixed_moran_i": f_moran_i, "fixed_n_active_components": f_n_comp,
            "fixed_largest_component_fraction": f_max_comp_frac, "fixed_component_size_entropy": f_comp_entropy,
            "fixed_map_entropy": f_map_ent, "fixed_map_gini": f_map_gini, "fixed_map_sparsity": f_map_spars,
            "fixed_pleural_band_energy_fraction": f_pl_frac, "fixed_center_of_mass_depth": f_com_depth,
            "fixed_vertical_energy_skew": f_v_skew,
            "spectral_entropy": spec_ent, "autocorrelation_decay_lag": decay_lag,
            "dominant_frequency": dom_freq, "oscillatory_stability": osc_stab, "mode_persistence": persist
        })
        
        # --- ROI NORMALIZED ---
        norm_metrics = compute_normalized_spatial_descriptors(smap_abs, threshold)
        
        norm_mode_rows.append({
            "video_id": video_id, "label": label_val, "probe_type": probe_type, "source_domain": source_domain,
            "mode_idx": k, "mode_energy": cp_energy[k],
            "roi_norm_map_entropy": norm_metrics["roi_norm_map_entropy"],
            "roi_n_components_per_10k": norm_metrics["roi_n_components_per_10k"],
            "roi_n_components_per_active_px": norm_metrics["roi_n_components_per_active_px"],
            "roi_largest_component_fraction": norm_metrics["roi_largest_component_fraction"],
            "roi_pleural_band_fraction": norm_metrics["roi_pleural_band_fraction"],
            "spectral_entropy": spec_ent, "autocorrelation_decay_lag": decay_lag,
            "dominant_frequency": dom_freq, "oscillatory_stability": osc_stab, "mode_persistence": persist
        })
        
    return fixed_mode_rows, norm_mode_rows

def aggregate_to_video(df_mode, dominant_mode_cols):
    video_rows = []
    desc_cols = [c for c in df_mode.columns if c not in ["video_id", "label", "probe_type", "source_domain", "mode_idx", "mode_energy"]]
    
    for (vid, lbl, probe, sdom), grp in df_mode.groupby(["video_id", "label", "probe_type", "source_domain"]):
        energies = grp["mode_energy"].values
        weights = energies / (np.sum(energies) + 1e-12)
        dom_idx = np.argmax(energies)
        
        # Energy weighted mean
        row_mean = {"video_id": vid, "label": lbl, "probe_type": probe, "source_domain": sdom, "aggregation_method": "energy_weighted_mean"}
        # Dominant mode
        row_dom = {"video_id": vid, "label": lbl, "probe_type": probe, "source_domain": sdom, "aggregation_method": "dominant_mode"}
        # Median across modes
        row_med = {"video_id": vid, "label": lbl, "probe_type": probe, "source_domain": sdom, "aggregation_method": "median"}
        
        for col in desc_cols:
            vals = grp[col].values
            row_mean[col] = np.sum(vals * weights)
            row_dom[col] = vals[dom_idx]
            row_med[col] = np.median(vals)
            
        video_rows.extend([row_mean, row_dom, row_med])
        
    df_video = pd.DataFrame(video_rows)
    
    # We create a single 'primary' view by mixing according to rules
    primary_rows = []
    for vid, grp in df_video.groupby("video_id"):
        mean_row = grp[grp["aggregation_method"] == "energy_weighted_mean"].iloc[0].to_dict()
        dom_row = grp[grp["aggregation_method"] == "dominant_mode"].iloc[0].to_dict()
        
        primary_row = mean_row.copy()
        primary_row["aggregation_method"] = "primary_mixed"
        for col in dominant_mode_cols:
            if col in dom_row:
                primary_row[col] = dom_row[col]
        primary_rows.append(primary_row)
        
    df_primary = pd.DataFrame(primary_rows)
    
    return df_video, df_primary

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    cache_dir = Path("paper2_cp_topology/outputs/cp_cache")
    tables_dir = Path("paper2_cp_topology/tables")
    
    all_fixed_modes = []
    all_norm_modes = []
    
    for fpath in cache_dir.glob("*.npz"):
        try:
            fixed_rows, norm_rows = process_file(fpath, config_data)
            all_fixed_modes.extend(fixed_rows)
            all_norm_modes.extend(norm_rows)
        except Exception as e:
            print(f"Error processing {fpath.name}: {e}")
            
    df_fixed_mode = pd.DataFrame(all_fixed_modes)
    df_norm_mode = pd.DataFrame(all_norm_modes)
    
    dominant_cols_fixed = [
        "fixed_pleural_band_energy_fraction", "dominant_frequency", "spectral_entropy", "fixed_largest_component_fraction"
    ]
    dominant_cols_norm = [
        "roi_pleural_band_fraction", "dominant_frequency", "spectral_entropy", "roi_largest_component_fraction"
    ]
    
    df_fixed_all_aggs, df_fixed_primary = aggregate_to_video(df_fixed_mode, dominant_cols_fixed)
    df_norm_all_aggs, df_norm_primary = aggregate_to_video(df_norm_mode, dominant_cols_norm)
    
    df_fixed_mode.to_csv(tables_dir / "fixedgrid_topology_descriptors_mode_level.csv", index=False)
    df_norm_mode.to_csv(tables_dir / "normalized_topology_descriptors_mode_level.csv", index=False)
    
    df_fixed_all_aggs.to_csv(tables_dir / "fixedgrid_topology_descriptors_all_aggs.csv", index=False)
    df_norm_all_aggs.to_csv(tables_dir / "normalized_topology_descriptors_all_aggs.csv", index=False)
    
    df_fixed_primary.to_csv(tables_dir / "fixedgrid_topology_descriptors_video_level.csv", index=False)
    df_norm_primary.to_csv(tables_dir / "normalized_topology_descriptors_video_level.csv", index=False)
    
    print(f"Extracted corrected descriptors for {len(df_fixed_primary)} videos.")

if __name__ == "__main__":
    main()
