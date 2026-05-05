from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "Results" / "submission_results.json"
DEFAULT_FIGURE_AUDIT = ROOT / "submission" / "overleaf_figures" / "figure_regeneration_audit.json"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone verification of the manuscript submission state."
    )
    parser.add_argument("--canonical-results-json", default=str(DEFAULT_RESULTS))
    parser.add_argument("--figure-audit-json", default=str(DEFAULT_FIGURE_AUDIT))
    return parser.parse_args()

def resolve_recorded_path(value: str, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (root / path).resolve()

def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))

def main() -> int:
    args = parse_args()
    results_path = Path(args.canonical_results_json)
    figure_audit_path = Path(args.figure_audit_json)
    
    if not results_path.exists():
        print(f"FAIL: Canonical results not found: {results_path}")
        return 1
        
    if not figure_audit_path.exists():
        print(f"FAIL: Figure audit not found: {figure_audit_path}")
        return 1
        
    results = load_json(results_path)
    figure_audit = load_json(figure_audit_path)
    
    failures = []
    
    print("--- Anti-Stale-Output Verification ---")
    
    # 1. Check fig_binary_roc AUC
    fig_roc_auc = float(figure_audit.get("fig_binary_roc", {}).get("roc_auc", 0))
    expected_roc_auc = 0.924342105263158
    if abs(fig_roc_auc - expected_roc_auc) > 1e-6:
        failures.append(f"fig_binary_roc AUC mismatch: expected ~{expected_roc_auc:.6f}, found {fig_roc_auc:.6f}")
    else:
        print(f"PASS: fig_binary_roc AUC matches expected: {fig_roc_auc:.6f}")
        
    # 2. Check COVID OvR AUC
    posthoc_path_str = results.get("artifacts", {}).get("posthoc_summary")
    if not posthoc_path_str:
        failures.append("Missing posthoc_summary path in results artifacts.")
    else:
        posthoc_path = resolve_recorded_path(posthoc_path_str, results_path.parent.parent)
        if not posthoc_path.exists():
            failures.append(f"Posthoc summary file not found: {posthoc_path}")
        else:
            posthoc = load_json(posthoc_path)
            covid_auc = None
            for cw in posthoc.get("classwise_multiclass", []):
                if cw.get("label") == "covid":
                    covid_auc = cw.get("ovr_auc")
                    break
            
            if covid_auc is None:
                failures.append("COVID OvR AUC not found in posthoc summary.")
            else:
                expected_covid_auc = 0.944078947368421
                if abs(float(covid_auc) - expected_covid_auc) > 1e-4:
                    failures.append(f"COVID OvR AUC mismatch: expected ~{expected_covid_auc:.6f}, found {covid_auc:.6f}")
                else:
                    print(f"PASS: COVID OvR AUC matches expected: {covid_auc:.6f}")
    
    # 3. Check bootstrap and permutations
    bootstrap = results.get("metrics", {}).get("requested_bootstrap_draws", 0)
    permutations = results.get("metrics", {}).get("requested_permutations", 0)
    
    if bootstrap < 300:
        failures.append(f"Bootstrap count too low: {bootstrap} < 300")
    else:
        print(f"PASS: Bootstrap count sufficient: {bootstrap} >= 300")
        
    if permutations < 200:
        failures.append(f"Permutations count too low: {permutations} < 200")
    else:
        print(f"PASS: Permutations count sufficient: {permutations} >= 200")
        
    # 4. Check run_mode
    run_mode = results.get("run_mode")
    if run_mode != "submission":
        failures.append(f"run_mode is not 'submission': {run_mode}")
    else:
        print(f"PASS: run_mode is 'submission'")
        
    # 5. Check audit JSON problems
    audit_files = [
        "figure_sync_audit",
        "tex_submission_audit",
        "compiled_pdf_audit"
    ]
    
    audit_artifacts = results.get("audit_artifacts", {})
    for audit_name in audit_files:
        audit_path_str = audit_artifacts.get(audit_name)
        if not audit_path_str:
            failures.append(f"Audit path missing for {audit_name}")
            continue
            
        audit_path = resolve_recorded_path(audit_path_str, results_path.parent.parent)
        if not audit_path.exists():
            failures.append(f"Audit file not found: {audit_path}")
            continue
            
        audit_data = load_json(audit_path)
        problems = audit_data.get("problems", ["Unknown error loading problems list"])
        
        if problems:
            failures.append(f"{audit_name} has problems: {problems}")
        else:
            print(f"PASS: {audit_name} has no problems")
            
    if failures:
        print("\n--- VERIFICATION FAILED ---")
        for f in failures:
            print(f"- {f}")
        return 1
        
    print("\n--- VERIFICATION PASSED ---")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
