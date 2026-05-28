import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, make_scorer

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    tables_dir = Path("paper2_cp_topology/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    # Load new CP topology descriptors
    df_new = pd.read_csv(tables_dir / "topology_descriptors_video_level.csv")
    new_desc_cols = [c for c in df_new.columns if c not in ["video_id", "label", "probe_type", "source_domain", 
                                                    "descriptor_family", "aggregation_method", "n_modes_used", 
                                                    "threshold_used"]]
                                                    
    # Load old CP metrics (Motion)
    old_results_dir = Path("Results/rerun_manifest46")
    old_metrics_file = list(old_results_dir.glob("lung_cp_metrics_agg_per_video_*.csv"))[0]
    df_old = pd.read_csv(old_metrics_file)
    # The old file has video_id with or without .mp4? 
    # Usually it's just the filename. Let's merge on video_id.
    
    # If old file has "video" instead of "video_id"
    if "video" in df_old.columns:
        df_old = df_old.rename(columns={"video": "video_id"})
    
    old_desc_cols = ["mean_strain", "max_strain", "dominant_freq"]
    
    df_merged = df_new.merge(df_old[["video_id"] + old_desc_cols], on="video_id", how="inner")
    
    # Binary classification: COVID vs non-COVID
    df_merged["is_covid"] = (df_merged["label"].str.lower() == "covid").astype(int)
    
    y = df_merged["is_covid"].values
    
    feature_sets = {
        "1_old_cp_summaries": old_desc_cols,
        "2_new_topology_only": new_desc_cols,
        "3_motion_plus_topology": old_desc_cols + new_desc_cols
    }
    
    # Add probe indicator if needed
    if "probe_type" in df_merged.columns:
        df_merged["is_convex"] = (df_merged["probe_type"].str.lower() == "convex").astype(int)
        feature_sets["4_topology_plus_probe"] = new_desc_cols + ["is_convex"]
        feature_sets["5_motion_topology_probe"] = old_desc_cols + new_desc_cols + ["is_convex"]
        
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config_data["random_seed"])
    
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": make_scorer(average_precision_score, response_method='predict_proba'),
        "macro_f1": make_scorer(f1_score, average="macro")
    }
    
    results = []
    
    for set_name, cols in feature_sets.items():
        X = df_merged[cols].values
        
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(random_state=config_data["random_seed"], max_iter=1000, class_weight="balanced"))
        ])
        
        cv_res = cross_validate(clf, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        
        results.append({
            "feature_set": set_name,
            "roc_auc_mean": np.mean(cv_res["test_roc_auc"]),
            "roc_auc_std": np.std(cv_res["test_roc_auc"]),
            "pr_auc_mean": np.mean(cv_res["test_pr_auc"]),
            "pr_auc_std": np.std(cv_res["test_pr_auc"]),
            "macro_f1_mean": np.mean(cv_res["test_macro_f1"]),
            "macro_f1_std": np.std(cv_res["test_macro_f1"])
        })
        
    df_results = pd.DataFrame(results)
    df_results.to_csv(tables_dir / "classification_performance_covid.csv", index=False)
    
    # Leave-source-domain-out analysis for the best feature set
    # Let's say motion_topology_probe is the best
    best_set = "3_motion_plus_topology"
    X = df_merged[feature_sets[best_set]].values
    domains = df_merged["source_domain"].values
    
    logo = LeaveOneGroupOut()
    logo_res = cross_validate(clf, X, y, groups=domains, cv=logo, scoring=scoring, n_jobs=-1)
    
    logo_summary = {
        "feature_set": best_set,
        "validation_strategy": "leave_one_domain_out",
        "roc_auc_mean": np.mean(logo_res["test_roc_auc"]),
        "roc_auc_std": np.std(logo_res["test_roc_auc"]),
        "pr_auc_mean": np.mean(logo_res["test_pr_auc"]),
        "macro_f1_mean": np.mean(logo_res["test_macro_f1"])
    }
    pd.DataFrame([logo_summary]).to_csv(tables_dir / "classification_logo_domain.csv", index=False)
    print("Saved classification tables.")

if __name__ == "__main__":
    main()
