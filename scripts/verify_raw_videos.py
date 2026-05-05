from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = ROOT / ".tmp" / "clust_data" / "data" / "pocus_videos"
DEFAULT_EXPECTED = ROOT / "data" / "recovered_manifest_checksums.csv"
DEFAULT_OUTPUT = ROOT / "Results" / "audit" / "raw_video_verification.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify local raw LUS videos against the frozen SHA-256 checksum manifest."
    )
    parser.add_argument("--input-root", default=str(DEFAULT_INPUT_ROOT))
    parser.add_argument("--expected-csv", default=str(DEFAULT_EXPECTED))
    parser.add_argument("--output-json", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_by_name(input_root: Path) -> dict[str, Path]:
    suffixes = {".mp4", ".mov", ".avi", ".mpeg", ".mpg", ".gif"}
    return {
        path.name.lower(): path
        for path in input_root.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    }


def resolve_video_path(input_root: Path, row: dict[str, object], by_name: dict[str, Path]) -> Path | None:
    relative = str(row.get("relative_path", "") or "").strip()
    if relative:
        path = input_root / relative
        if path.exists():
            return path
    video = str(row.get("video", "") or "").strip().lower()
    return by_name.get(video)


def verify(input_root: Path, expected_csv: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    if not expected_csv.exists():
        raise FileNotFoundError(
            f"Expected checksum manifest not found: {expected_csv}. "
            "Regenerate it only after intentionally accepting the raw cohort state."
        )
    expected = pd.read_csv(expected_csv)
    required = {"video", "relative_path", "checksum_sha256"}
    missing = required.difference(expected.columns)
    if missing:
        raise ValueError(f"Checksum manifest missing required columns: {sorted(missing)}")

    by_name = discover_by_name(input_root)
    rows: list[dict[str, object]] = []
    for row in expected.to_dict(orient="records"):
        path = resolve_video_path(input_root, row, by_name)
        expected_hash = str(row.get("checksum_sha256", "") or "").strip().lower()
        actual_hash = sha256_file(path).lower() if path is not None and path.exists() else ""
        status = (
            "verified"
            if actual_hash and actual_hash == expected_hash
            else "missing"
            if not actual_hash
            else "checksum_mismatch"
        )
        rows.append(
            {
                "video": row.get("video", ""),
                "relative_path": row.get("relative_path", ""),
                "resolved_path": str(path) if path is not None else "",
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "status": status,
            }
        )

    result = pd.DataFrame(rows)
    summary = {
        "input_root": str(input_root),
        "expected_csv": str(expected_csv),
        "total_expected": int(len(result)),
        "verified": int((result["status"] == "verified").sum()),
        "missing": int((result["status"] == "missing").sum()),
        "checksum_mismatch": int((result["status"] == "checksum_mismatch").sum()),
        "checksum_algorithm": "sha256",
    }
    return result, summary


def main() -> int:
    args = parse_args()
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    result, summary = verify(Path(args.input_root), Path(args.expected_csv))
    output_csv = output_json.with_suffix(".csv")
    result.to_csv(output_csv, index=False)
    payload = {"summary": summary, "details_csv": str(output_csv)}
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if summary["missing"] or summary["checksum_mismatch"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
