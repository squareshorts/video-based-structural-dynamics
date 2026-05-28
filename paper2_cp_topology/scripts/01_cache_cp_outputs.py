import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to path to import pipeline
sys.path.insert(0, str(Path("src").resolve()))
from video_based_structural_dynamics.pipeline import (
    PipelineConfig,
    load_metadata,
    discover_videos,
    load_and_crop,
    make_envelope,
    fit_pca,
    complexity_pursuit,
)

def get_source_domain(filename: str) -> str:
    # Heuristic for source domain from filename if available, otherwise unknown
    lower = filename.lower()
    if "pocus" in lower: return "pocus"
    if "iclas" in lower: return "iclas"
    if "butterfly" in lower: return "butterfly"
    if "litfl" in lower: return "litfl"
    if "grepmed" in lower: return "grepmed"
    return "unknown"

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    out_dir = Path(config_data["output_dir"]) / "cp_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    metadata_csv = Path(config_data["cohort_manifest"])
    metadata = load_metadata(metadata_csv)
    
    # Base config for pipeline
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
    
    qc_rows = []
    
    for path in video_paths:
        print(f"Processing {path.name}...")
        video_id = path.name
        label = metadata[video_id.lower()]["label"]
        probe = metadata[video_id.lower()]["probe"]
        source_domain = get_source_domain(video_id)
        
        video, median_frame = load_and_crop(path, pipe_config)
        Xenv, height, width = make_envelope(video)
        
        pca_scores, pca = fit_pca(Xenv, max_pca=pipe_config.max_pca, seed=pipe_config.seed)
        
        cp_sources, cp_mix = complexity_pursuit(pca_scores, n_cp=pipe_config.n_cp)
        spatial_cp = cp_mix.T @ pca.components_
        
        fs_eff = pipe_config.video_fs / pipe_config.temporal_stride
        
        K = pipe_config.n_cp
        cp_temporal_modes = cp_sources.T
        cp_spatial_maps = spatial_cp.reshape(K, height, width)
        
        pca_temporal_modes = pca_scores[:, :K].T
        pca_spatial_maps = pca.components_[:K, :].reshape(K, height, width)
        
        # Energy definitions
        # PCA energy = variance of scores
        pca_mode_energy = np.var(pca_temporal_modes, axis=1)
        # CP mode energy = spatial norm squared (since temporal modes have unit variance approximately after whitening)
        cp_mode_energy = np.sum(spatial_cp**2, axis=1)
        
        out_file = out_dir / f"{video_id}.npz"
        np.savez_compressed(
            out_file,
            video_id=video_id,
            label=label,
            probe_type=probe,
            source_domain=source_domain,
            roi_shape=np.array([height, width]),
            roi_mask=np.ones((height, width), dtype=bool), # Cropped ROI is fully active
            cp_temporal_modes=cp_temporal_modes,
            cp_spatial_maps=cp_spatial_maps,
            pca_temporal_modes=pca_temporal_modes,
            pca_spatial_maps=pca_spatial_maps,
            cp_mode_energy=cp_mode_energy,
            pca_mode_energy=pca_mode_energy,
            effective_sampling_rate=fs_eff
        )
        
        qc_rows.append({
            "video_id": video_id,
            "label": label,
            "probe_type": probe,
            "source_domain": source_domain,
            "frames": cp_temporal_modes.shape[1],
            "roi_height": height,
            "roi_width": width,
            "n_cp_modes": K,
            "fs_eff": fs_eff,
            "status": "OK"
        })
        
    qc_df = pd.DataFrame(qc_rows)
    tables_dir = Path("paper2_cp_topology/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    qc_df.to_csv(tables_dir / "cp_cache_qc.csv", index=False)
    print(f"Processed {len(qc_df)} videos. QC table saved to {tables_dir / 'cp_cache_qc.csv'}.")

if __name__ == "__main__":
    main()
