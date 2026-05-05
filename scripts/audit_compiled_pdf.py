from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF = ROOT / "submission" / "jbhi_manuscript.pdf"
DEFAULT_RESULTS = ROOT / "Results" / "submission_results.json"
DEFAULT_FIGURE_DIR = ROOT / "submission" / "overleaf_figures"
DEFAULT_OUTPUT = ROOT / "Results" / "audit" / "compiled_pdf_audit.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit the compiled manuscript PDF against canonical submission results and figures."
    )
    parser.add_argument("--pdf", default=str(DEFAULT_PDF))
    parser.add_argument("--canonical-results-json", default=str(DEFAULT_RESULTS))
    parser.add_argument("--figure-dir", default=str(DEFAULT_FIGURE_DIR))
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--max-binary-roc-rmse", type=float, default=3.0)
    return parser.parse_args()


def extract_text(pdf_path: Path) -> str:
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        completed = subprocess.run(
            [pdftotext, str(pdf_path), "-"],
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if completed.returncode == 0:
            return completed.stdout
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Could not extract PDF text: pdftotext and pypdf are unavailable.") from exc
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_metrics(path: Path) -> tuple[dict[str, float], dict[str, float]]:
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
    rendered = f"{value:.{digits}f}"
    return rendered in text or rendered.replace("-", "\u2013") in text


def extract_images(pdf_path: Path, output_dir: Path) -> list[Path]:
    pdfimages = shutil.which("pdfimages")
    if not pdfimages:
        raise RuntimeError("pdfimages is required for embedded figure synchronization auditing.")
    image_dir = output_dir / "pdf_images"
    if image_dir.exists():
        for child in image_dir.glob("*"):
            child.unlink()
    image_dir.mkdir(parents=True, exist_ok=True)
    prefix = image_dir / "img"
    completed = subprocess.run(
        [pdfimages, "-png", str(pdf_path), str(prefix)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"pdfimages failed: {completed.stderr.strip()}")
    return sorted(image_dir.glob("*.png"))


def image_rmse(expected_path: Path, candidate_path: Path) -> float:
    expected = Image.open(expected_path).convert("RGB")
    candidate = Image.open(candidate_path).convert("RGB")
    if candidate.size != expected.size:
        candidate = candidate.resize(expected.size)
    exp = np.asarray(expected, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    return float(math.sqrt(np.mean((exp - cand) ** 2)))


def best_image_match(expected_path: Path, candidates: list[Path]) -> dict[str, object]:
    expected = Image.open(expected_path)
    expected_aspect = expected.width / expected.height
    expected_area = expected.width * expected.height
    best: dict[str, object] | None = None
    for candidate in candidates:
        try:
            with Image.open(candidate) as image:
                area = image.width * image.height
                if area < expected_area * 0.45:
                    continue
                aspect = image.width / image.height
                if abs(aspect - expected_aspect) > 0.2:
                    continue
            rmse = image_rmse(expected_path, candidate)
        except OSError:
            continue
        record = {"candidate": str(candidate), "rmse": rmse}
        if best is None or rmse < float(best["rmse"]):
            best = record
    if best is None:
        return {"candidate": "", "rmse": math.inf}
    return best


def main() -> int:
    args = parse_args()
    pdf_path = Path(args.pdf)
    figure_dir = Path(args.figure_dir)
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    if not pdf_path.exists():
        raise FileNotFoundError(f"Compiled PDF not found: {pdf_path}")
    metrics, extended = load_metrics(Path(args.canonical_results_json))
    text = extract_text(pdf_path)

    problems: list[str] = []
    
    # Combine all metrics for checking
    all_metrics = {**metrics, **extended}
    
    text_checks = {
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
    for key, digits in text_checks.items():
        value = all_metrics.get(key)
        if value is None:
            continue
        if not contains_number(text, float(value), digits):
            problems.append(f"Canonical metric {key}={value:.{digits}f} not found in compiled PDF text.")

    text_lower = text.lower()
    compact_text = "".join(ch for ch in text_lower if ch.isalnum())
    for phrase in ["Data and Code Availability", "run_all.py", "make reproduce", "SHA-256"]:
        phrase_lower = phrase.lower()
        compact_phrase = "".join(ch for ch in phrase_lower if ch.isalnum())
        if phrase_lower not in text_lower and compact_phrase not in compact_text:
            problems.append(f"Required PDF phrase missing: {phrase}")

    current_p = metrics.get("binary_permutation_pvalue")
    if current_p is not None and abs(float(current_p) - 0.0909) > 1e-4 and "0.0909" in text:
        problems.append("Compiled PDF contains stale smoke-run p-value 0.0909.")

    # Explicitly check that "AUC = 0.944" or "AUC 0.944" is not used as the binary ROC AUC,
    # but we can't globally ban 0.944 because COVID OvR AUC is 0.944.
    import re
    binary_auc_context_pattern = r"(?i)binary.{0,50}auc.{0,50}0\.944|auc.{0,50}0\.944.{0,50}binary|fig[a-z\.\s\~]+[12].{0,50}0\.944|figure.{0,50}0\.944"
    if re.search(binary_auc_context_pattern, text.replace("\n", " ")):
        problems.append("Compiled PDF appears to contain the stale 0.944 binary AUC value in a binary context.")

    extracted = extract_images(pdf_path, output_json.parent)
    image_matches = {}
    binary_roc = figure_dir / "fig_binary_roc.png"
    if not binary_roc.exists():
        problems.append(f"Binary ROC figure missing from figure directory: {binary_roc}")
    else:
        match = best_image_match(binary_roc, extracted)
        image_matches["fig_binary_roc.png"] = match
        if float(match["rmse"]) > args.max_binary_roc_rmse:
            problems.append(
                "Compiled PDF binary ROC image does not match the current figure "
                f"(best RMSE {float(match['rmse']):.3f} > {args.max_binary_roc_rmse:.3f})."
            )

    decision_curve = figure_dir / "fig_decision_curve.png"
    if not decision_curve.exists():
        problems.append(f"Decision-curve figure missing from figure directory: {decision_curve}")
    else:
        match = best_image_match(decision_curve, extracted)
        image_matches["fig_decision_curve.png"] = match
        if float(match["rmse"]) > args.max_binary_roc_rmse:
            problems.append(
                "Compiled PDF decision-curve image does not match the current figure "
                f"(best RMSE {float(match['rmse']):.3f} > {args.max_binary_roc_rmse:.3f})."
            )

    payload = {
        "pdf": str(pdf_path),
        "canonical_results_json": str(args.canonical_results_json),
        "figure_dir": str(figure_dir),
        "extracted_image_count": len(extracted),
        "image_matches": image_matches,
        "problems": problems,
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
