from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = ROOT / ".tmp" / "clust_data" / "data" / "pocus_videos"
DEFAULT_MANIFEST = ROOT / "data" / "recovered_manifest.csv"
DEFAULT_CLUST_METADATA = ROOT / ".tmp" / "clust_data" / "data" / "dataset_metadata.csv"
DEFAULT_OUTPUT = ROOT / "Results" / "audit" / "dataset_manifest_audit.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a reproducible per-video manifest with provenance, video metadata, and checksums."
    )
    parser.add_argument("--input-root", default=str(DEFAULT_INPUT_ROOT))
    parser.add_argument("--manifest-csv", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--clust-metadata-csv", default=str(DEFAULT_CLUST_METADATA))
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--include-discovered-exclusions",
        action="store_true",
        help="Also include local videos under --input-root that are not in the recovered 46-video manifest.",
    )
    return parser.parse_args()


def normalize_key(value: str) -> str:
    value = Path(str(value)).stem.lower()
    value = re.sub(r"[^a-z0-9]+", "", value)
    return value


def source_domain(video_name: str) -> str:
    lower = video_name.lower()
    rules = [
        ("atlas", "atlas"),
        ("combatting", "combatting"),
        ("_avi_", "avi"),
        ("rippey", "rippey"),
        ("litfl", "litfl"),
        ("radiopaeda", "radiopaeda"),
        ("prospective", "prospective"),
        ("h1n1", "h1n1"),
        ("whitelung", "h1n1"),
        ("reg_image", "reg_image"),
        ("liftl", "liftl"),
        ("normallungs", "normallungs"),
    ]
    for token, label in rules:
        if token in lower:
            return label
    return "other"


def conservative_exam_id(video_name: str) -> str:
    stem = Path(video_name).stem.lower()
    stem = re.sub(r"(_trimmed|_crop)$", "", stem)
    stem = re.sub(r"_clip\d+$", "", stem)
    stem = re.sub(r"_file\d+$", "", stem)
    return stem


def canonical_label(value: str | float | None) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip().lower()
    if text.startswith("covid"):
        return "covid"
    if text.startswith("regular") or text.startswith("normal"):
        return "normal"
    if "viral" in text:
        return "viral"
    if "pneumonia" in text:
        return "pneumonia"
    return text


def load_clust_metadata(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin1")
    lookup: dict[str, dict[str, object]] = {}
    for row in df.to_dict(orient="records"):
        key = normalize_key(str(row.get("Filename", "")))
        if key:
            lookup[key] = row
    return lookup


def discover_local_videos(input_root: Path) -> dict[str, Path]:
    suffixes = {".mp4", ".mov", ".avi", ".mpeg", ".mpg", ".gif"}
    return {
        path.name.lower(): path
        for path in input_root.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    }


def sha256_file(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_video_metadata(path: Path | None) -> dict[str, object]:
    if path is None or not path.exists():
        return {
            "frame_count": "",
            "fps": "",
            "resolution": "",
            "width": "",
            "height": "",
        }
    cap = cv2.VideoCapture(str(path))
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return {
        "frame_count": frame_count,
        "fps": fps,
        "resolution": f"{width}x{height}" if width and height else "",
        "width": width,
        "height": height,
    }


def metadata_for_video(video_name: str, clust_lookup: dict[str, dict[str, object]]) -> dict[str, object]:
    direct = normalize_key(video_name)
    candidates = [
        direct,
        normalize_key(re.sub(r"(_trimmed|_crop)$", "", Path(video_name).stem)),
        normalize_key(re.sub(r"_clip\d+$", "", Path(video_name).stem)),
        normalize_key(re.sub(r"_file\d+$", "", Path(video_name).stem)),
    ]
    for key in candidates:
        if key in clust_lookup:
            return clust_lookup[key]
    return {}


def build_manifest(
    input_root: Path,
    manifest_csv: Path,
    clust_metadata_csv: Path,
    include_discovered_exclusions: bool,
) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_csv)
    required = {"video", "label", "probe"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    manifest = manifest.copy()
    manifest["video_lower"] = manifest["video"].str.lower()
    included_lookup = {
        str(row["video"]).lower(): row
        for row in manifest.to_dict(orient="records")
    }
    discovered = discover_local_videos(input_root)
    clust_lookup = load_clust_metadata(clust_metadata_csv)

    target_names = list(included_lookup)
    if include_discovered_exclusions:
        target_names.extend(sorted(name for name in discovered if name not in included_lookup))

    rows: list[dict[str, object]] = []
    for name_lower in target_names:
        row = included_lookup.get(name_lower)
        video_name = str(row["video"]) if row is not None else discovered[name_lower].name
        path = discovered.get(name_lower)
        clust_row = metadata_for_video(video_name, clust_lookup)
        local_metadata = read_video_metadata(path)
        included = row is not None and path is not None
        missing_file = row is not None and path is None
        status = (
            "included_primary"
            if included
            else "missing_manifest_video"
            if missing_file
            else "excluded_not_in_recovered_manifest"
        )
        label = str(row["label"]) if row is not None else canonical_label(clust_row.get("Label"))
        probe = str(row["probe"]) if row is not None else str(clust_row.get("Probe", "")).strip().lower()
        rows.append(
            {
                "video_id": Path(video_name).stem,
                "video": video_name,
                "relative_path": str(path.relative_to(input_root)) if path is not None else "",
                "public_source_url": str(clust_row.get("URL (Video Name)", "")),
                "label": canonical_label(label),
                "probe_type": probe,
                "source_domain": source_domain(video_name),
                "exam_id": conservative_exam_id(video_name),
                "frame_count": local_metadata["frame_count"],
                "fps": local_metadata["fps"],
                "resolution": local_metadata["resolution"],
                "width": local_metadata["width"],
                "height": local_metadata["height"],
                "inclusion_status": status,
                "checksum_sha256": sha256_file(path),
                "clust_filename": str(clust_row.get("Filename", "")),
                "clust_label": canonical_label(clust_row.get("Label")),
                "clust_probe": str(clust_row.get("Probe", "")),
                "clust_source_id": str(clust_row.get("Source ID", "")),
                "clust_license": str(clust_row.get("License", "")),
            }
        )
    return pd.DataFrame(rows)


def write_summary(df: pd.DataFrame, output_csv: Path) -> Path:
    included = df[df["inclusion_status"] == "included_primary"].copy()
    summary = {
        "manifest_csv": str(output_csv),
        "rows": int(len(df)),
        "included_primary": int(len(included)),
        "excluded_or_missing": int(len(df) - len(included)),
        "labels": included["label"].value_counts().sort_index().to_dict(),
        "probes": included["probe_type"].value_counts().sort_index().to_dict(),
        "source_domains": included["source_domain"].value_counts().sort_index().to_dict(),
        "exam_count": int(included["exam_id"].nunique()),
        "multi_clip_exam_count": int((included.groupby("exam_id").size() > 1).sum()),
        "checksum_algorithm": "sha256",
    }
    summary_path = output_csv.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path


def main() -> int:
    args = parse_args()
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = build_manifest(
        input_root=Path(args.input_root),
        manifest_csv=Path(args.manifest_csv),
        clust_metadata_csv=Path(args.clust_metadata_csv),
        include_discovered_exclusions=args.include_discovered_exclusions,
    )
    df.to_csv(output_csv, index=False)
    summary_path = write_summary(df, output_csv)
    print(json.dumps({"manifest": str(output_csv), "summary": str(summary_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
