import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

def main():
    config_path = Path("paper2_cp_topology/configs/topology_config.yaml")
    with open(config_path) as f:
        config_data = yaml.safe_load(f)
        
    tables_dir = Path("paper2_cp_topology/tables")
    outputs_dir = Path("paper2_cp_topology/outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    
    out_lines = []
    out_lines.append("# Paper 2: CP Topology Evidence Summary")
    out_lines.append("")
    
    # Criterion 1: CP Specificity
    out_lines.append("## 1. CP Specificity vs Controls")
    df_spec = pd.read_csv(tables_dir / "cp_specificity_tests.csv")
    moran_tests = df_spec[df_spec["descriptor"] == "moran_i_abs"]
    
    out_lines.append("Moran's I differences (CP vs. Control):")
    passed_specificity = True
    for _, row in moran_tests.iterrows():
        out_lines.append(f"- **{row['control']}**: Median Diff = {row['median_diff']:.4f}, p = {row['p_value']:.2e}")
        if row['control'] in ["spatial_shuffle", "random_proj"]:
            if row['median_diff'] <= 0 or row['p_value'] >= 0.05:
                passed_specificity = False
                
    # Check temporal perm using temporal metric
    temp_tests = df_spec[df_spec["descriptor"] == "coherence_temporal_regular_coupling"]
    for _, row in temp_tests.iterrows():
        if row['control'] == "temporal_perm":
            out_lines.append(f"- **temporal_perm (Coherence)**: Median Diff = {row['median_diff']:.4f}, p = {row['p_value']:.2e}")
            if row['median_diff'] <= 0 or row['p_value'] >= 0.05:
                passed_specificity = False
            
    out_lines.append(f"\n**Criterion 1 Passed:** {passed_specificity}")
    out_lines.append("")
    
    # Criterion 2: Stability
    out_lines.append("## 2. Stability")
    df_mode_sens = pd.read_csv(tables_dir / "sensitivity_mode_count.csv")
    k3 = df_mode_sens[df_mode_sens["k_modes"] == 3]["moran_i_abs"].mean()
    k5 = df_mode_sens[df_mode_sens["k_modes"] == 5]["moran_i_abs"].mean()
    diff_pct = abs(k3 - k5) / k5 * 100
    
    out_lines.append(f"- Moran's I at K=3: {k3:.4f}")
    out_lines.append(f"- Moran's I at K=5: {k5:.4f}")
    out_lines.append(f"- Relative Difference: {diff_pct:.1f}%")
    
    passed_stability = diff_pct < 10.0
    out_lines.append(f"\n**Criterion 2 Passed:** {passed_stability}")
    out_lines.append("")
    
    # Criterion 3: Classification
    out_lines.append("## 3. Classification Utility")
    df_clf = pd.read_csv(tables_dir / "classification_performance_covid.csv")
    
    old_perf = df_clf[df_clf["feature_set"] == "1_old_cp_summaries"]["roc_auc_mean"].values[0]
    new_perf = df_clf[df_clf["feature_set"] == "2_new_topology_only"]["roc_auc_mean"].values[0]
    combined_perf = df_clf[df_clf["feature_set"] == "3_motion_plus_topology"]["roc_auc_mean"].values[0]
    
    out_lines.append(f"- Motion Only ROC-AUC: {old_perf:.3f}")
    out_lines.append(f"- Topology Only ROC-AUC: {new_perf:.3f}")
    out_lines.append(f"- Combined ROC-AUC: {combined_perf:.3f}")
    
    passed_clf = (new_perf >= old_perf - 0.05) or (combined_perf > old_perf)
    out_lines.append(f"\n**Criterion 3 Passed:** {passed_clf}")
    out_lines.append("")
    
    # Final Go/No-Go
    final_decision = "GO" if (passed_specificity and passed_stability and passed_clf) else "NO-GO"
    out_lines.append("## 4. Final Decision")
    out_lines.append(f"**Decision:** {final_decision}")
    
    with open(outputs_dir / "evidence_summary.md", "w") as f:
        f.write("\n".join(out_lines))
        
    print(f"Evidence summary saved. Decision: {final_decision}")

if __name__ == "__main__":
    main()
