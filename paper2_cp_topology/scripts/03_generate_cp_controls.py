import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import ortho_group, wilcoxon

sys.path.insert(0, str(Path("src").resolve()))
from video_based_structural_dynamics.pipeline import (
    PipelineConfig, load_metadata, discover_videos, load_and_crop, make_envelope, fit_pca, whiten
)

# Import the refactored utils
sys.path.insert(0, str(Path("paper2_cp_topology/scripts").resolve()))
from topology_utils import (
    compute_morans_i_fixed, compute_spatial_concentration_fixed,
    compute_fragmentation_fixed, compute_pleural_concentration_fixed,
    compute_normalized_spatial_descriptors, compute_temporal_descriptors
)

def compute_all_descriptors(smap_abs, s_t, energy, video_id, label_val, probe_type, sdom, mode_idx, control_type, config_data, fs_eff):
    threshold = config_data.get("primary_threshold", 0.10)
    band_frac = config_data.get("pleural_band_fraction", 0.20)
    grid_size = config_data.get("primary_grid_size", 128)
    target_shape = (grid_size, grid_size)
    
    # Temporal
    spec_ent, decay_lag, dom_freq, dom_freq_stab, osc_stab, persist = compute_temporal_descriptors(s_t, fs_eff)
    
    # --- FIXED GRID ---
    f_moran_i = compute_morans_i_fixed(smap_abs, target_shape)
    f_n_comp, f_max_comp_frac, f_comp_entropy = compute_fragmentation_fixed(smap_abs, target_shape, threshold)
    f_map_ent, f_map_gini, f_map_spars = compute_spatial_concentration_fixed(smap_abs, target_shape)
    f_pl_frac, f_com_depth, f_v_skew = compute_pleural_concentration_fixed(smap_abs, target_shape, band_frac)
    
    # --- ROI NORMALIZED ---
    norm_metrics = compute_normalized_spatial_descriptors(smap_abs, threshold)
    
    return {
        "video_id": video_id, "label": label_val, "probe_type": probe_type, "source_domain": sdom,
        "control_type": control_type, "mode_idx": mode_idx, "mode_energy": energy,
        # Fixed
        "fixed_moran_i": f_moran_i, "fixed_n_active_components": f_n_comp,
        "fixed_largest_component_fraction": f_max_comp_frac, "fixed_component_size_entropy": f_comp_entropy,
        "fixed_map_entropy": f_map_ent, "fixed_map_gini": f_map_gini, "fixed_map_sparsity": f_map_spars,
        "fixed_pleural_band_energy_fraction": f_pl_frac, "fixed_center_of_mass_depth": f_com_depth,
        "fixed_vertical_energy_skew": f_v_skew,
        # ROI Norm
        "roi_norm_map_entropy": norm_metrics["roi_norm_map_entropy"],
        "roi_n_components_per_10k": norm_metrics["roi_n_components_per_10k"],
        "roi_n_components_per_active_px": norm_metrics["roi_n_components_per_active_px"],
        "roi_largest_component_fraction": norm_metrics["roi_largest_component_fraction"],
        "roi_pleural_band_fraction": norm_metrics["roi_pleural_band_fraction"],
        # Temporal
        "spectral_entropy": spec_ent, "autocorrelation_decay_lag": decay_lag,
        "dominant_frequency": dom_freq, "oscillatory_stability": osc_stab, "mode_persistence": persist
    }

def process_video_controls(file_path, video_path, pipe_config, config_data):
    # Load cache
    data = np.load(file_path)
    video_id = str(data["video_id"])
    label_val = str(data["label"])
    probe_type = str(data["probe_type"])
    sdom = str(data["source_domain"])
    fs_eff = float(data["effective_sampling_rate"])
    
    K = config_data.get("primary_n_modes", 3)
    
    cp_spatial = data["cp_spatial_maps"][:K]
    cp_temporal = data["cp_temporal_modes"][:K]
    cp_energy = data["cp_mode_energy"][:K]
    
    pca_spatial = data["pca_spatial_maps"][:K]
    pca_temporal = data["pca_temporal_modes"][:K]
    pca_energy = data["pca_mode_energy"][:K]
    
    rows = []
    
    # 1. PCA Control
    for k in range(K):
        row = compute_all_descriptors(np.abs(pca_spatial[k]), pca_temporal[k], pca_energy[k],
                                      video_id, label_val, probe_type, sdom, k, "pca", config_data, fs_eff)
        rows.append(row)
        
    # 2. Temporal Permutation
    for k in range(K):
        s_t_shuffled = np.random.permutation(cp_temporal[k])
        row = compute_all_descriptors(np.abs(cp_spatial[k]), s_t_shuffled, cp_energy[k],
                                      video_id, label_val, probe_type, sdom, k, "temporal_perm", config_data, fs_eff)
        rows.append(row)
        
    # 3. Spatial Shuffle
    for k in range(K):
        smap_flat = cp_spatial[k].flatten()
        smap_shuffled = np.random.permutation(smap_flat).reshape(cp_spatial[k].shape)
        row = compute_all_descriptors(np.abs(smap_shuffled), cp_temporal[k], cp_energy[k],
                                      video_id, label_val, probe_type, sdom, k, "spatial_shuffle", config_data, fs_eff)
        rows.append(row)
        
    # 4. Random Orthogonal Projection
    video, median_frame = load_and_crop(video_path, pipe_config)
    Xenv, height, width = make_envelope(video)
    pca_scores, pca = fit_pca(Xenv, max_pca=pipe_config.max_pca, seed=pipe_config.seed)
    
    whitened = whiten(pca_scores)
    max_pca = whitened.shape[1]
    
    Q = ortho_group.rvs(max_pca, random_state=pipe_config.seed)
    Q_K = Q[:, :K]
    
    rand_temporal = (whitened @ Q_K).T
    rand_spatial = (Q_K.T @ pca.components_).reshape(K, height, width)
    rand_energy = np.sum(rand_spatial**2, axis=(1,2))
    
    for k in range(K):
        row = compute_all_descriptors(np.abs(rand_spatial[k]), rand_temporal[k], rand_energy[k],
                                      video_id, label_val, probe_type, sdom, k, "random_proj", config_data, fs_eff)
        rows.append(row)
        
    return rows

def bootstrap_ci(x, y, num_bootstraps=1000, ci=95):
    diff = x - y
    n = len(diff)
    if n == 0:
        return np.nan, np.nan
    boot_diffs = []
    for _ in range(num_bootstraps):
        sample = np.random.choice(diff, size=n, replace=True)
        boot_diffs.append(np.median(sample))
    lower = np.percentile(boot_diffs, (100-ci)/2)
    upper = np.percentile(boot_diffs, 100 - (100-ci)/2)
    return lower, upper

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    cache_dir = Path("paper2_cp_topology/outputs/cp_cache")
    tables_dir = Path("paper2_cp_topology/tables")
    
    metadata_csv = Path(config_data["cohort_manifest"])
    metadata = load_metadata(metadata_csv)
    
    pipe_config = PipelineConfig(
        input_root=Path(".tmp/clust_data"),
        results_root=Path(config_data["output_dir"]),
        metadata_csv=metadata_csv,
        seed=config_data["random_seed"],
        n_cp=config_data.get("primary_n_modes", 3),
        temporal_stride=2,
        recursive=True
    )
    
    video_paths = discover_videos(pipe_config.input_root, recursive=pipe_config.recursive, metadata=metadata)
    path_dict = {p.name: p for p in video_paths}
    
    all_mode_rows = []
    for fpath in cache_dir.glob("*.npz"):
        video_id = fpath.stem
        try:
            vpath = path_dict[video_id]
            rows = process_video_controls(fpath, vpath, pipe_config, config_data)
            all_mode_rows.extend(rows)
        except Exception as e:
            print(f"Error processing {fpath.name}: {e}")
            
    df_mode = pd.DataFrame(all_mode_rows)
    
    # Aggregation (Primary Mixed)
    dominant_cols = [
        "fixed_pleural_band_energy_fraction", "roi_pleural_band_fraction", 
        "dominant_frequency", "spectral_entropy", 
        "fixed_largest_component_fraction", "roi_largest_component_fraction"
    ]
    
    desc_cols = [c for c in df_mode.columns if c not in ["video_id", "label", "probe_type", "source_domain", "control_type", "mode_idx", "mode_energy"]]
    
    video_rows = []
    for (vid, lbl, probe, sdom, ctype), grp in df_mode.groupby(["video_id", "label", "probe_type", "source_domain", "control_type"]):
        energies = grp["mode_energy"].values
        weights = energies / (np.sum(energies) + 1e-12)
        dom_idx = np.argmax(energies)
        
        row_agg = {
            "video_id": vid, "label": lbl, "probe_type": probe, "source_domain": sdom, "control_type": ctype,
        }
        
        for col in desc_cols:
            if col in dominant_cols:
                row_agg[col] = grp[col].values[dom_idx]
            else:
                row_agg[col] = np.sum(grp[col].values * weights)
                
        video_rows.append(row_agg)
        
    df_video = pd.DataFrame(video_rows)
    df_video.to_csv(tables_dir / "topology_descriptors_controls_video_level.csv", index=False)
    
    # Load primary CP descriptors
    df_cp_fixed = pd.read_csv(tables_dir / "fixedgrid_topology_descriptors_video_level.csv")
    df_cp_norm = pd.read_csv(tables_dir / "normalized_topology_descriptors_video_level.csv")
    
    # Merge CP fixed and norm to get a unified CP dataframe
    df_cp = pd.merge(df_cp_fixed, df_cp_norm, on=["video_id", "label", "probe_type", "source_domain", "aggregation_method"])
    # Some temporal cols are in both, remove suffixes
    df_cp = df_cp.loc[:,~df_cp.columns.duplicated()].copy()
    df_cp["control_type"] = "cp"
    
    # Align columns between df_cp and df_video
    common_cols = [c for c in df_video.columns if c in df_cp.columns]
    
    test_results = []
    for ctype in ["pca", "temporal_perm", "spatial_shuffle", "random_proj"]:
        df_c = df_video[df_video["control_type"] == ctype].sort_values("video_id").reset_index(drop=True)
        df_t = df_cp[df_cp["control_type"] == "cp"].sort_values("video_id").reset_index(drop=True)
        
        # Ensure alignment
        assert all(df_c["video_id"] == df_t["video_id"]), "Mismatch in video IDs"
        
        for col in [c for c in common_cols if c not in ["video_id", "label", "probe_type", "source_domain", "control_type", "aggregation_method", "n_modes_used", "threshold_used"]]:
            x = df_t[col].values
            y = df_c[col].values
            
            diff = x - y
            if np.all(diff == 0):
                w, p = 0.0, 1.0
                ci_l, ci_u = 0.0, 0.0
            else:
                try:
                    w, p = wilcoxon(x, y, zero_method="zsplit")
                    ci_l, ci_u = bootstrap_ci(x, y)
                except:
                    w, p = np.nan, np.nan
                    ci_l, ci_u = np.nan, np.nan
            
            test_results.append({
                "control": ctype,
                "descriptor": col,
                "median_diff": np.median(diff),
                "ci_lower": ci_l,
                "ci_upper": ci_u,
                "wilcoxon_stat": w,
                "p_value": p
            })
            
    df_tests = pd.DataFrame(test_results)
    df_tests.to_csv(tables_dir / "cp_specificity_tests.csv", index=False)
    print("Saved cp_specificity_tests.csv")

if __name__ == "__main__":
    main()
