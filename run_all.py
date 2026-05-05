from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_ROOT = ROOT / ".tmp" / "clust_data" / "data" / "pocus_videos"
DEFAULT_MANIFEST = ROOT / "data" / "recovered_manifest.csv"
DEFAULT_CLUST_METADATA = ROOT / ".tmp" / "clust_data" / "data" / "dataset_metadata.csv"
DEFAULT_OUTPUT_DIR = ROOT / "Results" / "reproducibility_run"
DEFAULT_FIGURE_DIR = ROOT / "submission" / "overleaf_figures"
DEFAULT_CHECKSUM_MANIFEST = ROOT / "data" / "recovered_manifest_checksums.csv"
DEFAULT_MANUSCRIPT_TEX = ROOT / "submission" / "jbhi_manuscript.tex"
DEFAULT_COMPILED_PDF = ROOT / "submission" / "jbhi_manuscript.pdf"
DEFAULT_SUBMISSION_RESULTS = ROOT / "Results" / "submission_results.json"
MIN_SUBMISSION_BOOTSTRAP = 300
MIN_SUBMISSION_PERMUTATIONS = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Notebook-free reproducibility entry point for the 46-video LUS manuscript: "
            "manifest audit, raw feature extraction, feature families, statistics, model "
            "validation, posthoc audit artifacts, and manuscript figures."
        )
    )
    parser.add_argument("--input-root", default=str(DEFAULT_INPUT_ROOT))
    parser.add_argument("--manifest-csv", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--clust-metadata-csv", default=str(DEFAULT_CLUST_METADATA))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--figure-dir", default=str(DEFAULT_FIGURE_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--outer-repeats", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--include-per-video-figs", action="store_true")
    parser.add_argument(
        "--submission",
        "--full",
        action="store_true",
        help="Run in fail-closed submission mode with raw-video verification, full resampling, PDF build, and audits.",
    )
    parser.add_argument(
        "--allow-reuse-in-submission",
        action="store_true",
        help="Permit --reuse-existing-results in submission mode. Use only for an explicitly documented rerun.",
    )
    parser.add_argument("--checksum-manifest-csv", default=str(DEFAULT_CHECKSUM_MANIFEST))
    parser.add_argument("--manuscript-tex", default=str(DEFAULT_MANUSCRIPT_TEX))
    parser.add_argument("--compiled-pdf", default=str(DEFAULT_COMPILED_PDF))
    parser.add_argument("--submission-results-json", default=str(DEFAULT_SUBMISSION_RESULTS))
    parser.add_argument("--skip-pdf-compile", action="store_true")
    parser.add_argument(
        "--external-pdf-audit",
        default=None,
        help="Optional already-compiled PDF to audit in addition to the PDF built from --manuscript-tex.",
    )
    parser.add_argument(
        "--reuse-existing-results",
        default=None,
        help=(
            "Use an existing result directory for expensive raw/expanded feature inputs. "
            "This is useful for smoke audits; omit it for a full raw-video reproduction."
        ),
    )
    return parser.parse_args()


def run_step(name: str, command: list[str], output_dir: Path) -> None:
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RUN] {name}")
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    (log_dir / f"{name}.log").write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0:
        print(completed.stdout)
        raise RuntimeError(f"Step failed ({completed.returncode}): {name}")


def submission_mode(args: argparse.Namespace) -> bool:
    return bool(args.submission)


def validate_submission_args(args: argparse.Namespace) -> None:
    if not submission_mode(args):
        return
    if args.bootstrap < MIN_SUBMISSION_BOOTSTRAP:
        raise ValueError(
            f"Submission mode requires --bootstrap >= {MIN_SUBMISSION_BOOTSTRAP}; got {args.bootstrap}."
        )
    if args.permutations < MIN_SUBMISSION_PERMUTATIONS:
        raise ValueError(
            f"Submission mode requires --permutations >= {MIN_SUBMISSION_PERMUTATIONS}; got {args.permutations}."
        )
    if args.reuse_existing_results and not args.allow_reuse_in_submission:
        raise ValueError(
            "Submission mode refuses --reuse-existing-results by default. "
            "Run the raw-video pipeline or pass --allow-reuse-in-submission with an explicit reason."
        )


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_existing(paths: list[Path]) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for path in paths:
        if path.exists():
            out[str(path)] = {
                "bytes": int(path.stat().st_size),
                "sha256": sha256_path(path),
            }
    return out


def git_provenance() -> dict[str, object]:
    def run_git(*parts: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *parts],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

    rev = run_git("rev-parse", "HEAD")
    if rev.returncode != 0:
        return {
            "available": False,
            "commit": "",
            "dirty": None,
            "status": "",
            "note": "No git repository metadata was available in this workspace.",
        }
    status = run_git("status", "--short")
    return {
        "available": True,
        "commit": rev.stdout.strip(),
        "dirty": bool(status.stdout.strip()),
        "status": status.stdout,
    }


def read_csv_records(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def metric_from_rows(rows: list[dict[str, str]], metric: str, field: str = "mean") -> float:
    for row in rows:
        if row.get("metric") == metric:
            return float(row[field])
    raise KeyError(f"Metric {metric} not found")


def permutation_metric(rows: list[dict[str, str]], task: str, field: str) -> float:
    for row in rows:
        if row.get("task") == task:
            return float(row[field])
    raise KeyError(f"Permutation task {task} not found")


def collect_submission_results(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    source_dir: Path,
    start_utc: str,
    end_utc: str,
    summary: dict[str, object],
    artifact_paths: dict[str, Path],
    figure_hash_audit: Path | None,
    tex_audit: Path | None,
    pdf_audit: Path | None,
    compiled_pdf: Path | None,
) -> dict[str, object]:
    binary_bootstrap = read_csv_records(artifact_paths["binary_bootstrap"])
    multiclass_bootstrap = read_csv_records(artifact_paths["multiclass_bootstrap"])
    permutation = read_csv_records(artifact_paths["permutation_summary"])
    figure_audit_path = Path(summary["audit_artifacts"]["figure_audit"])
    figure_audit = json.loads(figure_audit_path.read_text(encoding="utf-8")) if figure_audit_path.exists() else {}

    metrics = {
        "binary_loocv_roc_auc": float(figure_audit.get("fig_binary_roc", {}).get("roc_auc", "nan")),
        "binary_bootstrap_roc_auc_mean": metric_from_rows(binary_bootstrap, "roc_auc"),
        "binary_bootstrap_valid_n_min": min(int(row["n"]) for row in binary_bootstrap),
        "multiclass_bootstrap_macro_f1_mean": metric_from_rows(multiclass_bootstrap, "macro_f1"),
        "multiclass_bootstrap_macro_ovr_auc_mean": metric_from_rows(multiclass_bootstrap, "macro_ovr_auc"),
        "multiclass_bootstrap_valid_n_min": min(int(row["n"]) for row in multiclass_bootstrap),
        "binary_permutation_score": permutation_metric(permutation, "binary", "score"),
        "binary_permutation_pvalue": permutation_metric(permutation, "binary", "pvalue"),
        "multiclass_permutation_score": permutation_metric(permutation, "multiclass", "score"),
        "multiclass_permutation_pvalue": permutation_metric(permutation, "multiclass", "pvalue"),
        "n_permutations": int(min(float(row.get("n_permutations", args.permutations)) for row in permutation)),
        "requested_bootstrap_draws": int(args.bootstrap),
        "requested_permutations": int(args.permutations),
    }
    hash_targets = [
        Path(args.manifest_csv),
        Path(args.checksum_manifest_csv),
        Path(args.clust_metadata_csv),
        *artifact_paths.values(),
        figure_audit_path,
    ]
    if figure_hash_audit:
        hash_targets.append(figure_hash_audit)
    if tex_audit:
        hash_targets.append(tex_audit)
        summary["audit_artifacts"]["tex_submission_audit"] = str(tex_audit)
    if pdf_audit:
        hash_targets.append(pdf_audit)
        summary["audit_artifacts"]["compiled_pdf_audit"] = str(pdf_audit)
    if compiled_pdf and compiled_pdf.exists():
        hash_targets.append(compiled_pdf)

    return {
        "schema_version": 1,
        "used_for_submission": True,
        "run_mode": "submission" if submission_mode(args) else "analysis",
        "entry_point": str(ROOT / "run_all.py"),
        "command": " ".join([sys.executable, *sys.argv]),
        "start_utc": start_utc,
        "end_utc": end_utc,
        "output_dir": str(output_dir),
        "source_results_dir": str(source_dir),
        "git": git_provenance(),
        "python": {
            "version": platform.python_version(),
            "platform": platform.platform(),
        },
        "parameters": {
            "seed": int(args.seed),
            "bootstrap": int(args.bootstrap),
            "permutations": int(args.permutations),
            "outer_splits": int(args.outer_splits),
            "outer_repeats": int(args.outer_repeats),
            "inner_splits": int(args.inner_splits),
            "reuse_existing_results": str(args.reuse_existing_results or ""),
        },
        "package_lock_hash": sha256_path(Path(summary["environment_lock"]["json"])) if "environment_lock" in summary else "",
        "metrics": metrics,
        "artifacts": {key: str(value) for key, value in artifact_paths.items()},
        "audit_artifacts": summary["audit_artifacts"],
        "hashes": hash_existing(hash_targets),
    }


def latest(path: Path, pattern: str) -> Path:
    matches = sorted(path.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matched {pattern} in {path}")
    return matches[-1]


def write_environment_lock(output_dir: Path, args: argparse.Namespace) -> tuple[Path, Path]:
    import cv2
    import matplotlib
    import numpy
    import pandas
    import scipy
    import sklearn

    payload = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "os_note": "Generated on Windows; scripts use cross-platform Python paths.",
        "random_seeds": {
            "global_seed": args.seed,
            "numpy_rng_seed": args.seed,
            "scikit_learn_random_state": args.seed,
            "paired_increment_covariate_seed": args.seed + 17,
        },
        "package_versions": {
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "matplotlib": matplotlib.__version__,
            "opencv-python": cv2.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "run_parameters": {
            "bootstrap": args.bootstrap,
            "permutations": args.permutations,
            "outer_splits": args.outer_splits,
            "outer_repeats": args.outer_repeats,
            "inner_splits": args.inner_splits,
        },
    }
    json_path = output_dir / "environment_lock.json"
    txt_path = output_dir / "environment_lock.txt"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        f"Python {payload['python']}",
        payload["platform"],
        "",
        "Packages:",
    ]
    lines.extend(f"- {name}=={version}" for name, version in payload["package_versions"].items())
    lines.extend(
        [
            "",
            "Random seeds:",
            *[f"- {key}: {value}" for key, value in payload["random_seeds"].items()],
        ]
    )
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, txt_path


def main() -> int:
    args = parse_args()
    validate_submission_args(args)
    start_utc = datetime.now(timezone.utc).isoformat()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_root = Path(args.input_root)
    manifest_csv = Path(args.manifest_csv)
    clust_metadata_csv = Path(args.clust_metadata_csv)
    figure_dir = Path(args.figure_dir)
    reuse_dir = Path(args.reuse_existing_results) if args.reuse_existing_results else None
    py = sys.executable

    env_json, env_txt = write_environment_lock(output_dir, args)

    manifest_output = output_dir / "dataset_manifest_audit.csv"
    run_step(
        "build_dataset_manifest",
        [
            py,
            "scripts/build_dataset_manifest.py",
            "--input-root",
            str(input_root),
            "--manifest-csv",
            str(manifest_csv),
            "--clust-metadata-csv",
            str(clust_metadata_csv),
            "--output-csv",
            str(manifest_output),
        ],
        output_dir,
    )

    raw_video_verification = None
    if submission_mode(args):
        raw_video_verification = output_dir / "raw_video_verification.json"
        run_step(
            "verify_raw_videos",
            [
                py,
                "scripts/verify_raw_videos.py",
                "--input-root",
                str(input_root),
                "--expected-csv",
                str(Path(args.checksum_manifest_csv)),
                "--output-json",
                str(raw_video_verification),
            ],
            output_dir,
        )

    if reuse_dir is None:
        pipeline_cmd = [
            py,
            "scripts/run_pipeline.py",
            "--input-root",
            str(input_root),
            "--metadata-csv",
            str(manifest_csv),
            "--results-root",
            str(output_dir),
            "--recursive",
            "--seed",
            str(args.seed),
        ]
        if not args.include_per_video_figs:
            pipeline_cmd.append("--skip-per-video-figs")
        run_step("extract_compact_cp_features", pipeline_cmd, output_dir)
        agg_csv = latest(output_dir, "lung_cp_metrics_agg_per_video_*.csv")

        run_step(
            "submission_strengthening_models",
            [
                py,
                "scripts/run_submission_strengthening.py",
                "--agg-csv",
                str(agg_csv),
                "--output-dir",
                str(output_dir),
                "--seed",
                str(args.seed),
                "--n-splits",
                str(args.outer_splits),
                "--n-repeats",
                str(args.outer_repeats),
            ],
            output_dir,
        )

        run_step(
            "extract_expanded_structural_features",
            [
                py,
                "scripts/run_structural_argument_suite.py",
                "--input-root",
                str(input_root),
                "--manifest-csv",
                str(manifest_csv),
                "--output-dir",
                str(output_dir),
                "--seed",
                str(args.seed),
                "--outer-splits",
                str(args.outer_splits),
                "--outer-repeats",
                str(args.outer_repeats),
                "--inner-splits",
                str(args.inner_splits),
            ],
            output_dir,
        )
        source_dir = output_dir
    else:
        source_dir = reuse_dir
        agg_csv = latest(source_dir, "lung_cp_metrics_agg_per_video_*.csv")

    features_csv = latest(source_dir, "structural_argument_features_*.csv")
    family_binary_csv = latest(source_dir, "structural_family_binary_*.csv")
    family_multiclass_csv = latest(source_dir, "structural_family_multiclass_*.csv")
    robustness_csv = latest(source_dir, "structural_robustness_*.csv")

    run_step(
        "statistical_tests",
        [
            py,
            "scripts/run_statistical_tests.py",
            "--agg-csv",
            str(agg_csv),
            "--output-dir",
            str(output_dir),
        ],
        output_dir,
    )

    run_step(
        "feature_dictionary",
        [
            py,
            "scripts/build_feature_dictionary.py",
            "--features-csv",
            str(features_csv),
            "--output-csv",
            str(output_dir / "feature_family_dictionary.csv"),
            "--output-json",
            str(output_dir / "feature_family_dictionary.json"),
        ],
        output_dir,
    )

    posthoc_cmd = [
            py,
            "scripts/run_posthoc_clinical_validations.py",
            "--features-csv",
            str(features_csv),
            "--output-dir",
            str(output_dir),
            "--seed",
            str(args.seed),
            "--bootstrap",
            str(args.bootstrap),
            "--permutations",
            str(args.permutations),
            "--outer-splits",
            str(args.outer_splits),
            "--outer-repeats",
            str(args.outer_repeats),
    ]
    if submission_mode(args):
        posthoc_cmd.append("--submission")
    run_step("posthoc_clinical_validations", posthoc_cmd, output_dir)

    binary_predictions = latest(output_dir, "posthoc_binary_predictions_*.csv")
    multiclass_predictions = latest(output_dir, "posthoc_multiclass_predictions_*.csv")
    multiclass_probabilities = latest(output_dir, "posthoc_multiclass_probabilities_*.csv")
    calibration_bins = latest(output_dir, "posthoc_calibration_bins_*.csv")
    decision_curve = latest(output_dir, "posthoc_decision_curve_*.csv")

    run_step(
        "regenerate_overleaf_figures",
        [
            py,
            "scripts/regenerate_overleaf_figures.py",
            "--results-dir",
            str(output_dir),
            "--output-dir",
            str(figure_dir),
            "--agg-csv",
            str(agg_csv),
            "--family-binary-csv",
            str(family_binary_csv),
            "--family-multiclass-csv",
            str(family_multiclass_csv),
            "--binary-predictions-csv",
            str(binary_predictions),
            "--multiclass-predictions-csv",
            str(multiclass_predictions),
            "--multiclass-probabilities-csv",
            str(multiclass_probabilities),
            "--calibration-bins-csv",
            str(calibration_bins),
            "--decision-curve-csv",
            str(decision_curve),
            "--robustness-csv",
            str(robustness_csv),
        ],
        output_dir,
    )

    figure_hash_audit = None
    if submission_mode(args):
        figure_hash_audit = output_dir / "figure_sync_audit.json"
        run_step(
            "audit_figure_sync",
            [
                py,
                "scripts/audit_figure_sync.py",
                "--figure-dir",
                str(figure_dir),
                "--binary-predictions-csv",
                str(binary_predictions),
                "--output-json",
                str(figure_hash_audit),
            ],
            output_dir,
        )

    posthoc_summary = latest(output_dir, "posthoc_summary_*.json")
    artifact_paths = {
        "dataset_manifest": manifest_output,
        "compact_cp_features": agg_csv,
        "expanded_features": features_csv,
        "feature_dictionary_csv": output_dir / "feature_family_dictionary.csv",
        "feature_dictionary_json": output_dir / "feature_family_dictionary.json",
        "posthoc_summary": posthoc_summary,
        "binary_predictions": binary_predictions,
        "multiclass_predictions": multiclass_predictions,
        "multiclass_probabilities": multiclass_probabilities,
        "binary_bootstrap": latest(output_dir, "posthoc_binary_bootstrap_*.csv"),
        "multiclass_bootstrap": latest(output_dir, "posthoc_multiclass_bootstrap_*.csv"),
        "decision_curve": decision_curve,
        "permutation_summary": latest(output_dir, "posthoc_final_model_permutation_[0-9]*.csv"),
        "permutation_null": latest(output_dir, "posthoc_final_model_permutation_null_*.csv"),
        "viral_collapse": latest(output_dir, "posthoc_viral_collapse_*.csv"),
        "probe_transfer_binary": latest(output_dir, "posthoc_probe_transfer_binary_*.csv"),
        "probe_transfer_multiclass": latest(output_dir, "posthoc_probe_transfer_multiclass_*.csv"),
        "domain_holdout": latest(output_dir, "posthoc_source_failure_pooled_summary_*.csv"),
        "robustness": robustness_csv,
    }
    if raw_video_verification:
        artifact_paths["raw_video_verification"] = raw_video_verification

    summary = {
        "entry_point": str(ROOT / "run_all.py"),
        "output_dir": str(output_dir),
        "source_results_dir": str(source_dir),
        "fixed_inputs": {
            "input_root": str(input_root),
            "manifest_csv": str(manifest_csv),
            "clust_metadata_csv": str(clust_metadata_csv),
        },
        "environment_lock": {
            "json": str(env_json),
            "txt": str(env_txt),
        },
        "audit_artifacts": {
            "dataset_manifest": str(artifact_paths["dataset_manifest"]),
            "compact_cp_features": str(artifact_paths["compact_cp_features"]),
            "expanded_features": str(artifact_paths["expanded_features"]),
            "feature_dictionary": str(artifact_paths["feature_dictionary_csv"]),
            "posthoc_summary": str(artifact_paths["posthoc_summary"]),
            "binary_predictions": str(artifact_paths["binary_predictions"]),
            "multiclass_predictions": str(artifact_paths["multiclass_predictions"]),
            "multiclass_probabilities": str(artifact_paths["multiclass_probabilities"]),
            "binary_bootstrap": str(artifact_paths["binary_bootstrap"]),
            "multiclass_bootstrap": str(artifact_paths["multiclass_bootstrap"]),
            "decision_curve": str(artifact_paths["decision_curve"]),
            "permutation_summary": str(artifact_paths["permutation_summary"]),
            "permutation_null": str(artifact_paths["permutation_null"]),
            "viral_collapse": str(artifact_paths["viral_collapse"]),
            "probe_transfer_binary": str(artifact_paths["probe_transfer_binary"]),
            "probe_transfer_multiclass": str(artifact_paths["probe_transfer_multiclass"]),
            "domain_holdout": str(artifact_paths["domain_holdout"]),
            "robustness": str(artifact_paths["robustness"]),
            "figure_audit": str(figure_dir / "figure_regeneration_audit.json"),
        },
    }
    if raw_video_verification:
        summary["audit_artifacts"]["raw_video_verification"] = str(raw_video_verification)
    if figure_hash_audit:
        summary["audit_artifacts"]["figure_sync_audit"] = str(figure_hash_audit)
    summary_path = output_dir / "reproducibility_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if submission_mode(args):
        submission_results_path = output_dir / "submission_results.json"
        preliminary = collect_submission_results(
            args=args,
            output_dir=output_dir,
            source_dir=source_dir,
            start_utc=start_utc,
            end_utc=datetime.now(timezone.utc).isoformat(),
            summary=summary,
            artifact_paths=artifact_paths,
            figure_hash_audit=figure_hash_audit,
            tex_audit=None,
            pdf_audit=None,
            compiled_pdf=None,
        )
        submission_results_path.write_text(json.dumps(preliminary, indent=2), encoding="utf-8")
        canonical_path = Path(args.submission_results_json)
        canonical_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(submission_results_path, canonical_path)

        tex_audit = output_dir / "tex_submission_audit.json"
        run_step(
            "audit_tex_submission",
            [
                py,
                "scripts/audit_tex_submission.py",
                "--tex",
                str(Path(args.manuscript_tex)),
                "--canonical-results-json",
                str(canonical_path),
                "--output-json",
                str(tex_audit),
            ],
            output_dir,
        )

        compiled_pdf = Path(args.compiled_pdf)
        if not args.skip_pdf_compile:
            run_step(
                "compile_manuscript_pdf",
                [
                    py,
                    "scripts/compile_manuscript_pdf.py",
                    "--tex",
                    str(Path(args.manuscript_tex)),
                    "--output-json",
                    str(output_dir / "compile_manuscript_pdf.json"),
                ],
                output_dir,
            )
        pdf_audit = output_dir / "compiled_pdf_audit.json"
        run_step(
            "audit_compiled_pdf",
            [
                py,
                "scripts/audit_compiled_pdf.py",
                "--pdf",
                str(compiled_pdf),
                "--canonical-results-json",
                str(canonical_path),
                "--figure-dir",
                str(figure_dir),
                "--output-json",
                str(pdf_audit),
            ],
            output_dir,
        )
        if args.external_pdf_audit:
            run_step(
                "audit_external_pdf",
                [
                    py,
                    "scripts/audit_compiled_pdf.py",
                    "--pdf",
                    str(Path(args.external_pdf_audit)),
                    "--canonical-results-json",
                    str(canonical_path),
                    "--figure-dir",
                    str(figure_dir),
                    "--output-json",
                    str(output_dir / "external_pdf_audit.json"),
                ],
                output_dir,
            )
        final_results = collect_submission_results(
            args=args,
            output_dir=output_dir,
            source_dir=source_dir,
            start_utc=start_utc,
            end_utc=datetime.now(timezone.utc).isoformat(),
            summary=summary,
            artifact_paths=artifact_paths,
            figure_hash_audit=figure_hash_audit,
            tex_audit=tex_audit,
            pdf_audit=pdf_audit,
            compiled_pdf=compiled_pdf,
        )
        submission_results_path.write_text(json.dumps(final_results, indent=2), encoding="utf-8")
        shutil.copy2(submission_results_path, canonical_path)
        print(json.dumps(final_results, indent=2))
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
