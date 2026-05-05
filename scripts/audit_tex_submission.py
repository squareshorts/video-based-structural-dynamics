from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEX = ROOT / "submission" / "jbhi_manuscript.tex"
DEFAULT_RESULTS = ROOT / "Results" / "submission_results.json"
DEFAULT_OUTPUT = ROOT / "Results" / "audit" / "tex_submission_audit.json"


REQUIRED_PHRASES = [
    "run_all.py",
    "make reproduce",
    "SHA-256",
    "submission_results.json",
    "Data and Code Availability",
    "Reproducibility and audit artifacts",
    "Fig. 2 is regenerated",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fail if the submission TeX omits required reproducibility and provenance language."
    )
    parser.add_argument("--tex", default=str(DEFAULT_TEX))
    parser.add_argument("--canonical-results-json", default=str(DEFAULT_RESULTS))
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def latex_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return text.replace("\\_", "_")


def canonical_metrics(path: Path) -> tuple[dict[str, float], dict[str, float]]:
    if not path.exists():
        return {}, {}
    
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    
    extended = {}
    posthoc_path = data.get("artifacts", {}).get("posthoc_summary")
    if posthoc_path:
        posthoc_file = resolve_recorded_path(posthoc_path, path.parent.parent)
        if posthoc_file.exists():
            posthoc = json.loads(posthoc_file.read_text(encoding="utf-8"))
            
            # Calibration
            for cal in posthoc.get("calibration", []):
                if cal.get("stage") == "before_recalibration":
                    extended["binary_pr_auc"] = cal.get("pr_auc")
                    extended["binary_brier_score"] = cal.get("brier_score")
                    extended["binary_ece"] = cal.get("ece")
                    extended["binary_mce"] = cal.get("mce")
            
            # Classwise AUC
            for cw in posthoc.get("classwise_multiclass", []):
                label = cw.get("label")
                if label:
                    extended[f"classwise_{label}_ovr_auc"] = cw.get("ovr_auc")
            
            # Permutation P-values
            for perm in posthoc.get("final_model_permutation", []):
                task = perm.get("task")
                if task:
                    extended[f"{task}_permutation_pvalue"] = perm.get("pvalue")
                    
            # Bootstrap CIs
            for boot in posthoc.get("binary_bootstrap", []):
                if boot.get("metric") == "roc_auc":
                    extended["binary_bootstrap_roc_auc_ci_low"] = boot.get("ci_low")
                    extended["binary_bootstrap_roc_auc_ci_high"] = boot.get("ci_high")
            
            for boot in posthoc.get("multiclass_bootstrap", []):
                if boot.get("metric") == "macro_f1":
                    extended["multiclass_bootstrap_macro_f1_ci_low"] = boot.get("ci_low")
                    extended["multiclass_bootstrap_macro_f1_ci_high"] = boot.get("ci_high")
            
            # Probe Transfer
            for pt in posthoc.get("probe_transfer_binary", []):
                if pt.get("train_probe") == "convex" and pt.get("test_probe") == "linear":
                    extended["probe_transfer_binary_convex_linear_roc_auc"] = pt.get("roc_auc")
            
            # Domain Holdout
            for dh in posthoc.get("pooled_source_failure", []):
                if dh.get("heldout_domain") == "pooled_tiny":
                    extended["domain_holdout_pooled_tiny_macro_f1"] = dh.get("macro_f1")
            
            # Viral Collapse
            for vc in posthoc.get("viral_collapse", []):
                if vc.get("video") == "Vir_liftl_H1N1_case2_clip1.mp4":
                    extended["viral_collapse_worst_prob_viral"] = vc.get("prob_viral")

    decision_path = data.get("artifacts", {}).get("decision_curve")
    if decision_path:
        decision_file = resolve_recorded_path(decision_path, path.parent.parent)
        if decision_file.exists():
            with decision_file.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            if rows:
                closest_025 = min(rows, key=lambda row: abs(float(row["threshold"]) - 0.25))
                positive_rows = [row for row in rows if float(row["model_net_benefit"]) > 0]
                extended["decision_curve_net_benefit_025"] = float(closest_025["model_net_benefit"])
                if positive_rows:
                    extended["decision_curve_positive_threshold_max"] = max(
                        float(row["threshold"]) for row in positive_rows
                    )
                    
    return metrics, extended

def resolve_recorded_path(value: str, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (root / path).resolve()


def contains_number(text: str, value: float, digits: int) -> bool:
    target = f"{value:.{digits}f}"
    escaped = re.escape(target)
    return re.search(rf"(?<!\d){escaped}(?!\d)", text) is not None


def main() -> int:
    args = parse_args()
    tex_path = Path(args.tex)
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    text = latex_text(tex_path)
    problems: list[str] = []
    missing = [phrase for phrase in REQUIRED_PHRASES if phrase not in text]
    if missing:
        problems.append(f"Missing required reproducibility phrases: {missing}")

    metrics, extended = canonical_metrics(Path(args.canonical_results_json))
    
    # Combine all metrics for checking
    all_metrics = {**metrics, **extended}
    
    numeric_checks = {
        "binary_loocv_roc_auc": 3,
        "binary_bootstrap_roc_auc_mean": 3,
        "multiclass_bootstrap_macro_f1_mean": 3,
        "multiclass_bootstrap_macro_ovr_auc_mean": 3,
        "binary_permutation_score": 3,
        "binary_permutation_pvalue": 5,
        "multiclass_permutation_score": 3,
        "multiclass_permutation_pvalue": 5,
        "binary_pr_auc": 3,
        "binary_brier_score": 3,
        "binary_ece": 3,
        "binary_mce": 3,
        "classwise_covid_ovr_auc": 3,
        "classwise_pneumonia_ovr_auc": 3,
        "classwise_normal_ovr_auc": 3,
        "classwise_viral_ovr_auc": 3,
        "binary_bootstrap_roc_auc_ci_low": 3,
        "binary_bootstrap_roc_auc_ci_high": 3,
        "multiclass_bootstrap_macro_f1_ci_low": 3,
        "multiclass_bootstrap_macro_f1_ci_high": 3,
        "probe_transfer_binary_convex_linear_roc_auc": 3,
        "domain_holdout_pooled_tiny_macro_f1": 3,
        "viral_collapse_worst_prob_viral": 4,
        "decision_curve_net_benefit_025": 3,
        "decision_curve_positive_threshold_max": 2,
    }
    for key, digits in numeric_checks.items():
        value = all_metrics.get(key)
        if value is None:
            continue
        if not contains_number(text, float(value), digits):
            problems.append(f"Canonical metric {key}={value:.{digits}f} not found in TeX.")

    payload = {
        "tex": str(tex_path),
        "canonical_results_json": str(args.canonical_results_json),
        "required_phrases": REQUIRED_PHRASES,
        "checked_metrics": sorted(numeric_checks),
        "problems": problems,
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
