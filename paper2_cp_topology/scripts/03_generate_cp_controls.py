import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import ortho_group

sys.path.insert(0, str(Path("src").resolve()))
from video_based_structural_dynamics.pipeline import (
    PipelineConfig,
    load_metadata,
    discover_videos,
    load_and_crop,
    make_envelope,
    fit_pca,
    whiten,
)

# Import the refactored utils
sys.path.insert(0, str(Path("paper2_cp_topology/scripts").resolve()))
from topology_utils import (
    compute_morans_i,
    compute_fragmentation,
    compute_spatial_concentration,
    compute_pleural_concentration,
    compute_temporal_descriptors
)

def compute_all_descriptors(smap_abs, s_t, energy, video_id, label_val, probe_type, sdom, mode_idx, control_type, config_data, fs_eff):
    threshold = config_data["primary_threshold"]
    band_frac = config_data["pleural_band_fraction"]
    
    moran_i = compute_morans_i(smap_abs)
    n_comp, max_comp_frac, comp_entropy = compute_fragmentation(smap_abs, threshold)
    map_ent, map_gini, map_spars = compute_spatial_concentration(smap_abs)
    pl_frac, com_depth, v_skew = compute_pleural_concentration(smap_abs, band_frac)
    
    spec_ent, decay_lag, dom_freq, dom_freq_stab, osc_stab, persist = compute_temporal_descriptors(s_t, fs_eff)
    
    coh_temp_reg = moran_i / (1.0 + spec_ent)
    frag_temp_irreg = n_comp * spec_ent
    pl_reg_act = pl_frac / (1.0 + spec_ent)
    
    return {
        "video_id": video_id,
        "label": label_val,
        "probe_type": probe_type,
        "source_domain": sdom,
        "control_type": control_type,
        "mode_idx": mode_idx,
        "mode_energy": energy,
        
        "moran_i_abs": moran_i,
        "n_active_components": n_comp,
        "largest_component_fraction": max_comp_frac,
        "component_size_entropy": comp_entropy,
        "map_entropy": map_ent,
        "map_gini": map_gini,
        "map_sparsity": map_spars,
        "pleural_band_energy_fraction": pl_frac,
        "center_of_mass_depth": com_depth,
        "vertical_energy_skew": v_skew,
        
        "spectral_entropy": spec_ent,
        "autocorrelation_decay_lag": decay_lag,
        "dominant_frequency": dom_freq,
        "dominant_frequency_stability": dom_freq_stab,
        "oscillatory_stability": osc_stab,
        "mode_persistence": persist,
        
        "coherence_temporal_regular_coupling": coh_temp_reg,
        "fragmentation_temporal_irregularity_coupling": frag_temp_irreg,
        "pleural_regular_activity_index": pl_reg_act
    }

def process_video_controls(file_path, video_path, pipe_config, config_data, metadata):
    # Load cache
    data = np.load(file_path)
    video_id = str(data["video_id"])
    label_val = str(data["label"])
    probe_type = str(data["probe_type"])
    sdom = str(data["source_domain"])
    fs_eff = float(data["effective_sampling_rate"])
    
    K = config_data["primary_n_modes"]
    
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
    # We need to load video to get full PCA
    video, median_frame = load_and_crop(video_path, pipe_config)
    Xenv, height, width = make_envelope(video)
    pca_scores, pca = fit_pca(Xenv, max_pca=pipe_config.max_pca, seed=pipe_config.seed)
    
    whitened = whiten(pca_scores)
    max_pca = whitened.shape[1]
    
    # Generate random orthogonal matrix (max_pca x max_pca)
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

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    cache_dir = Path(config_data["output_dir"]) / "cp_cache"
    tables_dir = Path("paper2_cp_topology/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    metadata_csv = Path(config_data["cohort_manifest"])
    metadata = load_metadata(metadata_csv)
    
    pipe_config = PipelineConfig(
        input_root=Path(".tmp/clust_data"),
        results_root=Path(config_data["output_dir"]),
        metadata_csv=metadata_csv,
        seed=config_data["random_seed"],
        n_cp=config_data["primary_n_modes"],
        temporal_stride=2,
        recursive=True
    )
    
    video_paths = discover_videos(
        pipe_config.input_root,
        recursive=pipe_config.recursive,
        metadata=metadata,
    )
    path_dict = {p.name: p for p in video_paths}
    
    all_mode_rows = []
    
    for fpath in cache_dir.glob("*.npz"):
        video_id = fpath.stem
        try:
            vpath = path_dict[video_id]
            rows = process_video_controls(fpath, vpath, pipe_config, config_data, metadata)
            all_mode_rows.extend(rows)
            print(f"Processed controls for {video_id}")
        except Exception as e:
            print(f"Error processing {fpath.name}: {e}")
            
    df_mode = pd.DataFrame(all_mode_rows)
    
    # Aggregation
    desc_cols = [c for c in df_mode.columns if c not in ["video_id", "label", "probe_type", "source_domain", "control_type", "mode_idx", "mode_energy"]]
    
    video_rows = []
    for (vid, lbl, probe, sdom, ctype), grp in df_mode.groupby(["video_id", "label", "probe_type", "source_domain", "control_type"]):
        energies = grp["mode_energy"].values
        weights = energies / (np.sum(energies) + 1e-12)
        
        row_agg = {
            "video_id": vid,
            "label": lbl,
            "probe_type": probe,
            "source_domain": sdom,
            "control_type": ctype,
            "descriptor_family": "cp_topology_controls",
            "aggregation_method": "energy_weighted_mean",
            "n_modes_used": len(grp),
            "threshold_used": config_data["primary_threshold"]
        }
        
        for col in desc_cols:
            vals = grp[col].values
            row_agg[col] = np.sum(vals * weights)
            
        video_rows.append(row_agg)
        
    df_video = pd.DataFrame(video_rows)
    df_video.to_csv(tables_dir / "topology_descriptors_controls_video_level.csv", index=False)
    
    # Also run paired statistical tests (Wilcoxon signed-rank)
    from scipy.stats import wilcoxon
    
    # Load primary CP descriptors
    df_cp = pd.read_csv(tables_dir / "topology_descriptors_video_level.csv")
    df_cp["control_type"] = "cp"
    
    df_all = pd.concat([df_cp, df_video], ignore_index=True)
    
    test_results = []
    for ctype in ["pca", "temporal_perm", "spatial_shuffle", "random_proj"]:
        df_c = df_all[df_all["control_type"] == ctype].sort_values("video_id")
        df_t = df_all[df_all["control_type"] == "cp"].sort_values("video_id")
        
        for col in desc_cols:
            x = df_t[col].values
            y = df_c[col].values
            
            diff = x - y
            if np.all(diff == 0):
                w, p = 0.0, 1.0
            else:
                try:
                    w, p = wilcoxon(x, y, zero_method="zsplit")
                except:
                    w, p = np.nan, np.nan
            
            test_results.append({
                "control": ctype,
                "descriptor": col,
                "median_diff": np.median(diff),
                "wilcoxon_stat": w,
                "p_value": p
            })
            
    df_tests = pd.DataFrame(test_results)
    df_tests.to_csv(tables_dir / "cp_specificity_tests.csv", index=False)
    print("Saved cp_specificity_tests.csv")

if __name__ == "__main__":
    main()
