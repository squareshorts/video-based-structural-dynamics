import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    f1_score, confusion_matrix
)
import warnings

def compute_metrics(y_true, y_pred, y_prob):
    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except:
        roc_auc = np.nan
    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except:
        pr_auc = np.nan
        
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "sensitivity": sensitivity,
        "specificity": specificity
    }

def bootstrap_metric_ci(y_true, y_pred, y_prob, num_bootstraps=1000, ci=95):
    n = len(y_true)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)
    
    boot_metrics = []
    for _ in range(num_bootstraps):
        idx = np.random.choice(n, n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = compute_metrics(y_true[idx], y_pred[idx], y_prob[idx])
        boot_metrics.append(m)
        
    res_ci = {}
    if len(boot_metrics) > 0:
        for k in boot_metrics[0].keys():
            vals = [bm[k] for bm in boot_metrics if not np.isnan(bm[k])]
            if len(vals) > 0:
                res_ci[f"{k}_ci_lower"] = np.percentile(vals, (100 - ci) / 2)
                res_ci[f"{k}_ci_upper"] = np.percentile(vals, 100 - (100 - ci) / 2)
            else:
                res_ci[f"{k}_ci_lower"] = np.nan
                res_ci[f"{k}_ci_upper"] = np.nan
    return res_ci

def run_lovo(clf, X, y):
    loo = LeaveOneOut()
    y_pred = np.zeros_like(y)
    y_prob = np.zeros_like(y, dtype=float)
    
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        clf.fit(X_train, y_train)
        y_pred[test_idx] = clf.predict(X_test)
        if hasattr(clf, "predict_proba"):
            y_prob[test_idx] = clf.predict_proba(X_test)[:, 1]
        else:
            y_prob[test_idx] = clf.decision_function(X_test)
            
    return y_pred, y_prob

def permutation_test_roc_auc(clf, X, y, n_perms=200):
    true_pred, true_prob = run_lovo(clf, X, y)
    true_auc = roc_auc_score(y, true_prob)
    
    better_count = 0
    valid_perms = 0
    for _ in range(n_perms):
        y_perm = np.random.permutation(y)
        _, perm_prob = run_lovo(clf, X, y_perm)
        try:
            perm_auc = roc_auc_score(y_perm, perm_prob)
            if perm_auc >= true_auc:
                better_count += 1
            valid_perms += 1
        except:
            pass
            
    p_val = (better_count + 1) / (valid_perms + 1) if valid_perms > 0 else np.nan
    return p_val

def run_influence_analysis(clf, X, y, df_merged, feature_cols):
    covid_indices = np.where(y == 1)[0]
    influence_results = []
    
    for idx in covid_indices:
        vid_id = df_merged.iloc[idx]["video_id"]
        # Remove this single COVID case
        X_sub = np.delete(X, idx, axis=0)
        y_sub = np.delete(y, idx)
        
        _, sub_prob = run_lovo(clf, X_sub, y_sub)
        sub_auc = roc_auc_score(y_sub, sub_prob)
        influence_results.append({
            "removed_covid_video": vid_id,
            "sub_roc_auc": sub_auc
        })
        
    return pd.DataFrame(influence_results)

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    tables_dir = Path("paper2_cp_topology/tables")
    
    df_fixed = pd.read_csv(tables_dir / "fixedgrid_topology_descriptors_video_level.csv")
    df_norm = pd.read_csv(tables_dir / "normalized_topology_descriptors_video_level.csv")
    df_desc = pd.merge(df_fixed, df_norm, on=["video_id", "label", "probe_type", "source_domain", "aggregation_method"])
    df_desc = df_desc.loc[:,~df_desc.columns.duplicated()].copy()
    
    # Load Confound Results
    df_conf = pd.read_csv(tables_dir / "confounds_all.csv")
    usable_descriptors = df_conf[df_conf["confound_status"] != "unusable_for_physiological_interpretation"]["descriptor"].tolist()
    
    old_results_dir = Path("Results/rerun_manifest46")
    old_metrics_file = list(old_results_dir.glob("lung_cp_metrics_agg_per_video_*.csv"))[0]
    df_old = pd.read_csv(old_metrics_file)
    if "video" in df_old.columns:
        df_old = df_old.rename(columns={"video": "video_id"})
        
    old_desc_cols = ["mean_strain", "max_strain", "dominant_freq"]
    
    df_merged = df_desc.merge(df_old[["video_id"] + old_desc_cols], on="video_id", how="inner")
    df_merged["is_covid"] = (df_merged["label"].str.lower() == "covid").astype(int)
    
    if "probe_type" in df_merged.columns:
        df_merged["is_convex"] = (df_merged["probe_type"].str.lower() == "convex").astype(int)
    else:
        df_merged["is_convex"] = 0
        
    y = df_merged["is_covid"].values
    
    # Define feature sets
    feature_sets = {
        "1_motion_only": old_desc_cols,
        "2_corrected_topology_only": usable_descriptors,
        "3_motion_plus_topology": old_desc_cols + usable_descriptors,
        "4_topology_plus_probe": usable_descriptors + ["is_convex"],
        "5_motion_topology_probe": old_desc_cols + usable_descriptors + ["is_convex"]
    }
    
    # Models: LR is Primary
    models = {
        "LogisticRegression": LogisticRegression(random_state=config_data["random_seed"], max_iter=2000, class_weight="balanced"),
        "LinearSVM": SVC(kernel="linear", probability=True, random_state=config_data["random_seed"], class_weight="balanced"),
        "GaussianNB": GaussianNB()
    }
    
    results = []
    influence_list = []
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for set_name, cols in feature_sets.items():
            X = df_merged[cols].values
            
            for mod_name, mod in models.items():
                clf = Pipeline([("scaler", StandardScaler()), ("clf", mod)])
                
                y_pred, y_prob = run_lovo(clf, X, y)
                metrics = compute_metrics(y, y_pred, y_prob)
                ci_metrics = bootstrap_metric_ci(y, y_pred, y_prob, num_bootstraps=1000)
                
                # Permutation checks run for Logistic Regression (Primary) AND Linear SVM
                if mod_name in ["LogisticRegression", "LinearSVM"]:
                    p_val = permutation_test_roc_auc(clf, X, y, n_perms=200)
                else:
                    p_val = np.nan
                    
                row = {
                    "feature_set": set_name,
                    "model": mod_name,
                    **metrics,
                    **ci_metrics,
                    "permutation_p_value": p_val
                }
                results.append(row)
                
                # If primary model (LogisticRegression) and using the headline combined feature set: run COVID influence check
                if mod_name == "LogisticRegression" and set_name == "5_motion_topology_probe":
                    df_influence = run_influence_analysis(clf, X, y, df_merged, cols)
                    df_influence["feature_set"] = set_name
                    influence_list.append(df_influence)
                    
    df_results = pd.DataFrame(results)
    df_results.to_csv(tables_dir / "classification.csv", index=False)
    
    if len(influence_list) > 0:
        df_influence_all = pd.concat(influence_list, ignore_index=True)
        df_influence_all.to_csv(tables_dir / "classification_covid_influence.csv", index=False)
        print("Saved influence analysis table.")
        
    print("Secondary classification complete.")

if __name__ == "__main__":
    main()
