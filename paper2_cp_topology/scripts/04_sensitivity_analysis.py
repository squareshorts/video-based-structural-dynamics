import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

# Add src and scripts to path
sys.path.insert(0, str(Path("src").resolve()))
sys.path.insert(0, str(Path("paper2_cp_topology/scripts").resolve()))

from video_based_structural_dynamics.pipeline import complexity_pursuit
from topology_utils import (
    compute_morans_i,
    compute_fragmentation,
    compute_spatial_concentration,
    compute_pleural_concentration,
    compute_temporal_descriptors
)

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    cache_dir = Path(config_data["output_dir"]) / "cp_cache"
    tables_dir = Path("paper2_cp_topology/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Mode count and Aggregation method sensitivity
    # We can load the mode-level descriptors
    mode_df = pd.read_csv(tables_dir / "topology_descriptors_mode_level.csv")
    desc_cols = [c for c in mode_df.columns if c not in ["video_id", "label", "probe_type", "source_domain", "mode_idx", "mode_energy"]]
    
    # Mode count (K=1, 3, 5) using energy-weighted mean
    # Aggregation (median, dominant) using K=5
    
    sens_mode_rows = []
    sens_agg_rows = []
    
    for (vid, lbl, probe, sdom), grp in mode_df.groupby(["video_id", "label", "probe_type", "source_domain"]):
        grp = grp.sort_values("mode_idx") # ordered 0 to K-1
        
        for k in [1, 3, 5]:
            sub_grp = grp.head(k)
            energies = sub_grp["mode_energy"].values
            weights = energies / (np.sum(energies) + 1e-12)
            
            row = {"video_id": vid, "label": lbl, "k_modes": k}
            for col in desc_cols:
                row[col] = np.sum(sub_grp[col].values * weights)
            sens_mode_rows.append(row)
            
        # Aggregation sensitivity (K=5)
        # Median
        row_median = {"video_id": vid, "label": lbl, "agg_method": "median"}
        for col in desc_cols:
            row_median[col] = np.median(grp[col].values)
        sens_agg_rows.append(row_median)
        
        # Dominant mode (highest energy)
        dom_idx = grp["mode_energy"].idxmax()
        row_dom = {"video_id": vid, "label": lbl, "agg_method": "dominant_mode"}
        for col in desc_cols:
            row_dom[col] = grp.loc[dom_idx, col]
        sens_agg_rows.append(row_dom)
        
    pd.DataFrame(sens_mode_rows).to_csv(tables_dir / "sensitivity_mode_count.csv", index=False)
    pd.DataFrame(sens_agg_rows).to_csv(tables_dir / "sensitivity_aggregation.csv", index=False)
    
    # 2. Map threshold sensitivity
    thresholds = config_data.get("map_thresholds", [0.05, 0.10, 0.20])
    sens_thresh_rows = []
    
    for fpath in cache_dir.glob("*.npz"):
        data = np.load(fpath)
        vid = str(data["video_id"])
        K = 5
        cp_spatial = data["cp_spatial_maps"][:K]
        cp_energy = data["cp_mode_energy"][:K]
        weights = cp_energy / (np.sum(cp_energy) + 1e-12)
        
        for thresh in thresholds:
            row = {"video_id": vid, "threshold": thresh}
            
            n_comps = []
            max_fracs = []
            comp_ents = []
            
            for k in range(K):
                smap_abs = np.abs(cp_spatial[k])
                n_c, max_f, c_e = compute_fragmentation(smap_abs, thresh)
                n_comps.append(n_c)
                max_fracs.append(max_f)
                comp_ents.append(c_e)
                
            row["n_active_components"] = np.sum(np.array(n_comps) * weights)
            row["largest_component_fraction"] = np.sum(np.array(max_fracs) * weights)
            row["component_size_entropy"] = np.sum(np.array(comp_ents) * weights)
            
            sens_thresh_rows.append(row)
            
    pd.DataFrame(sens_thresh_rows).to_csv(tables_dir / "sensitivity_threshold.csv", index=False)
    
    # 3. ROI perturbation (crop by 5 pixels on all sides)
    sens_roi_rows = []
    for fpath in cache_dir.glob("*.npz"):
        data = np.load(fpath)
        vid = str(data["video_id"])
        K = 5
        cp_spatial = data["cp_spatial_maps"][:K]
        cp_energy = data["cp_mode_energy"][:K]
        weights = cp_energy / (np.sum(cp_energy) + 1e-12)
        
        row = {"video_id": vid, "perturbation": "crop_5px"}
        morans = []
        map_ents = []
        for k in range(K):
            smap_abs = np.abs(cp_spatial[k])
            # crop 5 px
            smap_crop = smap_abs[5:-5, 5:-5]
            if smap_crop.size > 0:
                morans.append(compute_morans_i(smap_crop))
                m_ent, _, _ = compute_spatial_concentration(smap_crop)
                map_ents.append(m_ent)
            else:
                morans.append(0)
                map_ents.append(0)
                
        row["moran_i_abs"] = np.sum(np.array(morans) * weights)
        row["map_entropy"] = np.sum(np.array(map_ents) * weights)
        sens_roi_rows.append(row)
        
    pd.DataFrame(sens_roi_rows).to_csv(tables_dir / "sensitivity_roi_perturbation.csv", index=False)
    
    print("Saved sensitivity analysis tables.")

if __name__ == "__main__":
    main()
