import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
import warnings

# Import the refactored utils
sys.path.insert(0, str(Path("paper2_cp_topology/scripts").resolve()))
from topology_utils import (
    compute_morans_i_fixed, compute_spatial_concentration_fixed,
    compute_fragmentation_fixed, compute_pleural_concentration_fixed,
    compute_normalized_spatial_descriptors, compute_temporal_descriptors
)

def compute_video_descriptors(data, config, K, threshold, grid_size, fs_eff):
    cp_spatial = data["cp_spatial_maps"][:K]
    cp_temporal = data["cp_temporal_modes"][:K]
    cp_energy = data["cp_mode_energy"][:K]
    
    target_shape = (grid_size, grid_size)
    band_frac = config.get("pleural_band_fraction", 0.20)
    
    mode_rows = []
    
    for k in range(K):
        smap_abs = np.abs(cp_spatial[k])
        s_t = cp_temporal[k]
        
        spec_ent, decay_lag, dom_freq, dom_freq_stab, osc_stab, persist = compute_temporal_descriptors(s_t, fs_eff)
        
        f_moran_i = compute_morans_i_fixed(smap_abs, target_shape)
        f_n_comp, f_max_comp_frac, f_comp_entropy = compute_fragmentation_fixed(smap_abs, target_shape, threshold)
        f_map_ent, f_map_gini, f_map_spars = compute_spatial_concentration_fixed(smap_abs, target_shape)
        f_pl_frac, f_com_depth, f_v_skew = compute_pleural_concentration_fixed(smap_abs, target_shape, band_frac)
        
        norm_metrics = compute_normalized_spatial_descriptors(smap_abs, threshold)
        
        mode_rows.append({
            "mode_idx": k, "mode_energy": cp_energy[k],
            "fixed_moran_i": f_moran_i, "fixed_n_active_components": f_n_comp,
            "fixed_largest_component_fraction": f_max_comp_frac, "fixed_component_size_entropy": f_comp_entropy,
            "fixed_map_entropy": f_map_ent, "fixed_map_gini": f_map_gini, "fixed_map_sparsity": f_map_spars,
            "fixed_pleural_band_energy_fraction": f_pl_frac, "fixed_center_of_mass_depth": f_com_depth,
            "fixed_vertical_energy_skew": f_v_skew,
            "roi_norm_map_entropy": norm_metrics["roi_norm_map_entropy"],
            "roi_n_components_per_10k": norm_metrics["roi_n_components_per_10k"],
            "roi_n_components_per_active_px": norm_metrics["roi_n_components_per_active_px"],
            "roi_largest_component_fraction": norm_metrics["roi_largest_component_fraction"],
            "roi_pleural_band_fraction": norm_metrics["roi_pleural_band_fraction"],
            "spectral_entropy": spec_ent, "autocorrelation_decay_lag": decay_lag,
            "dominant_frequency": dom_freq, "oscillatory_stability": osc_stab, "mode_persistence": persist
        })
        
    df_mode = pd.DataFrame(mode_rows)
    energies = df_mode["mode_energy"].values
    weights = energies / (np.sum(energies) + 1e-12)
    dom_idx = np.argmax(energies)
    
    dominant_cols = [
        "fixed_pleural_band_energy_fraction", "roi_pleural_band_fraction", 
        "dominant_frequency", "spectral_entropy", 
        "fixed_largest_component_fraction", "roi_largest_component_fraction"
    ]
    
    desc_cols = [c for c in df_mode.columns if c not in ["mode_idx", "mode_energy"]]
    
    row_agg = {
        "video_id": str(data["video_id"]),
        "K": K,
        "threshold": threshold,
        "grid_size": grid_size
    }
    
    for col in desc_cols:
        if col in dominant_cols:
            row_agg[col] = df_mode[col].values[dom_idx]
        else:
            row_agg[col] = np.sum(df_mode[col].values * weights)
            
    return row_agg


def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    cache_dir = Path("paper2_cp_topology/outputs/cp_cache")
    tables_dir = Path("paper2_cp_topology/tables")
    
    # Primary defaults
    K_prim = config_data.get("primary_n_modes", 3)
    thresh_prim = config_data.get("primary_threshold", 0.10)
    grid_prim = config_data.get("primary_grid_size", 128)
    
    # Grid sensitivity
    grid_sizes = [96, 128, 160]
    grid_rows = []
    
    # Threshold sensitivity
    thresholds = [0.05, 0.10, 0.20]
    thresh_rows = []
    
    # Mode count sensitivity
    mode_counts = [1, 3, 5]
    mode_rows = []
    
    for fpath in cache_dir.glob("*.npz"):
        try:
            data = np.load(fpath)
            fs_eff = float(data["effective_sampling_rate"])
            
            # Grid
            for gs in grid_sizes:
                grid_rows.append(compute_video_descriptors(data, config_data, K_prim, thresh_prim, gs, fs_eff))
                
            # Threshold
            for th in thresholds:
                thresh_rows.append(compute_video_descriptors(data, config_data, K_prim, th, grid_prim, fs_eff))
                
            # Mode Count
            for mc in mode_counts:
                # Ensure we have enough modes available
                max_avail = min(mc, len(data["cp_mode_energy"]))
                mode_rows.append(compute_video_descriptors(data, config_data, max_avail, thresh_prim, grid_prim, fs_eff))
                
        except Exception as e:
            print(f"Error processing {fpath.name}: {e}")
            
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(tables_dir / "sensitivity_grid.csv", index=False)
    
    df_thresh = pd.DataFrame(thresh_rows)
    df_thresh.to_csv(tables_dir / "sensitivity_threshold.csv", index=False)
    
    df_mode = pd.DataFrame(mode_rows)
    df_mode.to_csv(tables_dir / "sensitivity_mode_count.csv", index=False)
    
    print("Saved sensitivity sweep tables.")

if __name__ == "__main__":
    main()
