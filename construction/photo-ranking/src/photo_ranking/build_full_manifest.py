"""Crosswalk the complete legacy prefilter plan to exact Stage 1 locations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pyarrow as pa
import pyarrow.parquet as pq

from photo_ranking.runtime_paths import parse_root_bindings, split_registered_path

VERSION = "photo-assessment-full-manifest/v1"


def identifier(root: str, relative: str) -> str:
    return "photo_assessment_" + hashlib.sha256(f"{root}\0{relative}".encode()).hexdigest()[:24]


def read(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    return pq.read_table(path, columns=columns).to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, action="append", required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roots = parse_root_bindings(args.root)
    catalog: dict[tuple[str, str], dict[str, Any]] = {}
    catalog_columns = [
        "file_location_id", "snapshot_id", "logical_root_id", "relative_path", "path_bytes_b64",
        "size_bytes", "mtime_ns", "entry_type", "stat_status",
    ]
    for source in args.catalog:
        for row in read(source, catalog_columns):
            if row["entry_type"] == "file" and row["stat_status"] == "ok":
                catalog[(row["logical_root_id"], row["relative_path"])] = row
    plan = read(args.plan, ["photo_prefilter_id", "file_id", "design_id", "source_dataset", "source_format", "image_path"])
    rows: dict[str, dict[str, Any]] = {}
    excluded = []
    for legacy in plan:
        path = str(legacy["image_path"])
        root, relative = split_registered_path(path, roots)
        item = catalog.get((root, relative))
        if item is None and "%" in relative:
            decoded = relative
            for _ in range(2):
                decoded = unquote(decoded)
                item = catalog.get((root, decoded))
                if item is not None:
                    relative = decoded
                    path = str(roots[root].joinpath(*Path(relative).parts))
                    break
        if item is None:
            excluded.append({"legacy_image_path": legacy["image_path"], "reason": "not_in_accepted_stage1_catalog"})
            continue
        example_id = identifier(root, relative)
        existing = rows.get(example_id)
        if existing is not None:
            existing["legacy_photo_prefilter_ids"].append(str(legacy["photo_prefilter_id"]))
            existing["legacy_design_ids"].append(str(legacy["design_id"]))
            continue
        rows[example_id] = {
            "example_id": example_id,
            "subject_id": example_id,
            "legacy_photo_prefilter_ids": [str(legacy["photo_prefilter_id"])],
            "legacy_file_id": str(legacy["file_id"]),
            "legacy_design_ids": [str(legacy["design_id"])],
            "source_dataset": str(legacy["source_dataset"]),
            "source_format": str(legacy["source_format"]),
            "source_photo_path": path,
            "snapshot_id": item["snapshot_id"],
            "file_location_id": item["file_location_id"],
            "logical_root_id": root,
            "relative_path": relative,
            "path_bytes_b64": item["path_bytes_b64"],
            "catalog_size_bytes": item["size_bytes"],
            "catalog_mtime_ns": item["mtime_ns"],
            "purpose": "stage4a_full_photo_assessment_observation",
            "output_namespace": str(args.out),
        }
    if args.out.exists():
        raise RuntimeError("output exists; use a fresh immutable namespace")
    args.out.mkdir(parents=True)
    table = pa.Table.from_pylist(sorted(rows.values(), key=lambda row: row["example_id"]))
    pq.write_table(table, args.out / "input_manifest.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(excluded), args.out / "excluded_legacy_rows.parquet", compression="zstd")
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_unpromoted",
        "legacy_plan_rows": len(plan),
        "unique_manifested_photos": len(rows),
        "excluded_legacy_plan_rows": len(excluded),
        "source_roots_enumerated": False,
        "source_images_read": False,
        "source_images_copied": False,
        "source_images_modified": False,
        "source_content_hashed": False,
    }
    (args.out / "manifest_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
