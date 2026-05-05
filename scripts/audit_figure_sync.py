from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIGURE_DIR = ROOT / "submission" / "overleaf_figures"
DEFAULT_OUTPUT = ROOT / "Results" / "audit" / "figure_sync_audit.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify manuscript figures were regenerated from the active run artifacts."
    )
    parser.add_argument("--figure-dir", default=str(DEFAULT_FIGURE_DIR))
    parser.add_argument("--figure-audit-json", default=None)
    parser.add_argument("--binary-predictions-csv", required=True)
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--auc-tolerance", type=float, default=5e-4)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_recorded_path(value: str, base: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (base / path).resolve()


def binary_auc(path: Path) -> float:
    pred = pd.read_csv(path)
    if {"true_binary", "prob_covid"}.issubset(pred.columns):
        y_true = pred["true_binary"].to_numpy(dtype=int)
    elif {"label", "prob_covid"}.issubset(pred.columns):
        y_true = (pred["label"] == "covid").astype(int).to_numpy()
    else:
        raise ValueError(f"{path} lacks true_binary/prob_covid or label/prob_covid columns.")
    y_prob = pred["prob_covid"].to_numpy(dtype=float)
    return float(roc_auc_score(y_true, y_prob))


def main() -> int:
    args = parse_args()
    figure_dir = Path(args.figure_dir)
    figure_audit = Path(args.figure_audit_json) if args.figure_audit_json else figure_dir / "figure_regeneration_audit.json"
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    if not figure_audit.exists():
        raise FileNotFoundError(f"Figure regeneration audit not found: {figure_audit}")
    audit_payload = json.loads(figure_audit.read_text(encoding="utf-8"))
    expected_binary = Path(args.binary_predictions_csv).resolve()
    recorded_binary = resolve_recorded_path(audit_payload["fig_binary_roc"]["source_csv"], ROOT)
    expected_auc = binary_auc(expected_binary)
    recorded_auc = float(audit_payload["fig_binary_roc"]["roc_auc"])

    problems: list[str] = []
    if recorded_binary != expected_binary:
        problems.append(
            f"fig_binary_roc source mismatch: audit records {recorded_binary}, active run is {expected_binary}"
        )
    if abs(recorded_auc - expected_auc) > args.auc_tolerance:
        problems.append(
            f"fig_binary_roc AUC mismatch: audit records {recorded_auc:.6f}, active predictions give {expected_auc:.6f}"
        )

    figure_hashes = {}
    for figure in sorted(figure_dir.glob("fig_*.png")):
        figure_hashes[figure.name] = {
            "path": str(figure),
            "bytes": int(figure.stat().st_size),
            "sha256": sha256_file(figure),
        }

    required = {
        "fig_binary_roc.png",
        "fig_binary_calibration.png",
        "fig_decision_curve.png",
        "fig_family_binary_auc.png",
        "fig_family_multiclass_macro_f1.png",
        "fig_multiclass_ovr_roc.png",
        "fig_robustness.png",
    }
    missing = sorted(required.difference(figure_hashes))
    if missing:
        problems.append(f"Missing required manuscript figures: {missing}")

    payload = {
        "figure_dir": str(figure_dir),
        "figure_audit_json": str(figure_audit),
        "binary_predictions_csv": str(expected_binary),
        "fig_binary_roc_auc": expected_auc,
        "figure_hashes": figure_hashes,
        "problems": problems,
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
