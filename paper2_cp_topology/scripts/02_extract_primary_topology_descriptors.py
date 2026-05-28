import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.ndimage import label, center_of_mass, convolve
from scipy.signal import welch, correlate
from scipy.stats import entropy, skew

def compute_morans_i(image_abs):
    # Mean centered
    z = image_abs - np.mean(image_abs)
    # 3x3 adjacency (8-connectivity)
    kernel = np.ones((3, 3))
    kernel[1, 1] = 0
    # sum of weights
    W = convolve(np.ones_like(image_abs), kernel, mode='constant', cval=0.0)
    W_total = np.sum(W)
    
    # local sum of neighbors
    lz = convolve(z, kernel, mode='constant', cval=0.0)
    
    numerator = np.sum(z * lz)
    denominator = np.sum(z**2)
    
    N = z.size
    if denominator == 0 or W_total == 0:
        return 0.0
    return (N / W_total) * (numerator / denominator)

def compute_spatial_concentration(image_abs):
    # Entropy
    p = image_abs / (np.sum(image_abs) + 1e-12)
    p_flat = p.flatten()
    map_entropy = entropy(p_flat + 1e-12)
    
    # Gini
    sorted_p = np.sort(p_flat)
    n = len(sorted_p)
    index = np.arange(1, n + 1)
    gini = (np.sum((2 * index - n - 1) * sorted_p)) / (n * np.sum(sorted_p) + 1e-12)
    
    # Sparsity: L1/L2 ratio normalized
    l1 = np.sum(image_abs)
    l2 = np.sqrt(np.sum(image_abs**2))
    map_sparsity = 1.0 - (l1 / l2) / np.sqrt(n)
    
    return map_entropy, gini, map_sparsity

def compute_fragmentation(image_abs, threshold_frac=0.10):
    thresh_val = np.percentile(image_abs, 100 * (1 - threshold_frac))
    mask = image_abs >= thresh_val
    labeled, num_features = label(mask)
    
    if num_features == 0:
        return 0, 0.0, 0.0
    
    sizes = np.bincount(labeled.ravel())[1:] # exclude background
    largest_fraction = np.max(sizes) / np.sum(sizes)
    
    p_sizes = sizes / np.sum(sizes)
    size_entropy = entropy(p_sizes + 1e-12)
    
    return num_features, largest_fraction, size_entropy

def compute_pleural_concentration(image_abs, pleural_band_fraction=0.20):
    H, W = image_abs.shape
    band_h = int(H * pleural_band_fraction)
    band_energy = np.sum(image_abs[:band_h, :])
    total_energy = np.sum(image_abs) + 1e-12
    pleural_frac = band_energy / total_energy
    
    y_idx = np.arange(H)
    y_profile = np.sum(image_abs, axis=1)
    y_profile_norm = y_profile / total_energy
    com_depth = np.sum(y_idx * y_profile_norm) / H
    
    v_skew = skew(y_profile)
    
    return pleural_frac, com_depth, v_skew

def compute_temporal_descriptors(s, fs):
    nperseg = min(256, len(s))
    freqs, Pxx = welch(s, fs=fs, nperseg=nperseg)
    Pxx_norm = Pxx / (np.sum(Pxx) + 1e-12)
    spec_entropy = entropy(Pxx_norm + 1e-12)
    
    dom_idx = np.argmax(Pxx)
    dom_freq = freqs[dom_idx]
    osc_stability = Pxx[dom_idx] / (np.sum(Pxx) + 1e-12)
    
    # Autocorrelation decay (lag to 1/e)
    s_centered = s - np.mean(s)
    autocorr = correlate(s_centered, s_centered, mode='full')
    autocorr = autocorr[len(s)-1:] / (autocorr[len(s)-1] + 1e-12)
    
    decay_lag = len(autocorr)
    thresh = np.exp(-1)
    for i, val in enumerate(autocorr):
        if val < thresh:
            decay_lag = i
            break
            
    # Simple stability: std of amplitude
    mode_persistence = np.std(np.abs(s))
    dom_freq_stability = 0.0 # Placeholder unless short-time FFT is used
    
    return spec_entropy, decay_lag / fs, dom_freq, dom_freq_stability, osc_stability, mode_persistence

def process_file(file_path, config_data):
    data = np.load(file_path)
    video_id = str(data["video_id"])
    label_val = str(data["label"])
    probe_type = str(data["probe_type"])
    source_domain = str(data["source_domain"])
    fs_eff = float(data["effective_sampling_rate"])
    
    K_target = config_data["primary_n_modes"]
    threshold = config_data["primary_threshold"]
    band_frac = config_data["pleural_band_fraction"]
    
    cp_spatial = data["cp_spatial_maps"][:K_target]
    cp_temporal = data["cp_temporal_modes"][:K_target]
    cp_energy = data["cp_mode_energy"][:K_target]
    
    mode_rows = []
    
    for k in range(K_target):
        smap_abs = np.abs(cp_spatial[k])
        s_t = cp_temporal[k]
        
        # Spatial
        moran_i = compute_morans_i(smap_abs)
        n_comp, max_comp_frac, comp_entropy = compute_fragmentation(smap_abs, threshold)
        map_ent, map_gini, map_spars = compute_spatial_concentration(smap_abs)
        pl_frac, com_depth, v_skew = compute_pleural_concentration(smap_abs, band_frac)
        
        # Temporal
        spec_ent, decay_lag, dom_freq, dom_freq_stab, osc_stab, persist = compute_temporal_descriptors(s_t, fs_eff)
        
        # Spatiotemporal
        coh_temp_reg = moran_i / (1.0 + spec_ent)
        frag_temp_irreg = n_comp * spec_ent
        pl_reg_act = pl_frac / (1.0 + spec_ent)
        
        mode_rows.append({
            "video_id": video_id,
            "label": label_val,
            "probe_type": probe_type,
            "source_domain": source_domain,
            "mode_idx": k,
            "mode_energy": cp_energy[k],
            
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
        })
        
    return mode_rows

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    cache_dir = Path(config_data["output_dir"]) / "cp_cache"
    tables_dir = Path("paper2_cp_topology/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    all_mode_rows = []
    
    for fpath in cache_dir.glob("*.npz"):
        try:
            rows = process_file(fpath, config_data)
            all_mode_rows.extend(rows)
        except Exception as e:
            print(f"Error processing {fpath.name}: {e}")
            
    df_mode = pd.DataFrame(all_mode_rows)
    df_mode.to_csv(tables_dir / "topology_descriptors_mode_level.csv", index=False)
    
    # Aggregation to video level
    # Primary: energy-weighted mean
    # We group by video_id, label, probe_type, source_domain
    
    # Exclude non-numeric for weighted average
    desc_cols = [c for c in df_mode.columns if c not in ["video_id", "label", "probe_type", "source_domain", "mode_idx", "mode_energy"]]
    
    video_rows = []
    for (vid, lbl, probe, sdom), grp in df_mode.groupby(["video_id", "label", "probe_type", "source_domain"]):
        energies = grp["mode_energy"].values
        # Normalize weights
        weights = energies / (np.sum(energies) + 1e-12)
        
        row_agg = {
            "video_id": vid,
            "label": lbl,
            "probe_type": probe,
            "source_domain": sdom,
            "descriptor_family": "cp_topology",
            "aggregation_method": "energy_weighted_mean",
            "n_modes_used": len(grp),
            "threshold_used": config_data["primary_threshold"]
        }
        
        for col in desc_cols:
            vals = grp[col].values
            row_agg[col] = np.sum(vals * weights)
            
        video_rows.append(row_agg)
        
    df_video = pd.DataFrame(video_rows)
    df_video.to_csv(tables_dir / "topology_descriptors_video_level.csv", index=False)
    
    print(f"Extracted descriptors for {len(df_video)} videos.")

if __name__ == "__main__":
    main()
