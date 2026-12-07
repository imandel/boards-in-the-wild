"""Freeze a catalog-bound real-photo registration-quality benchmark manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "registration-quality-manifest/v1"


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, *values: str) -> None:
        values = [value for value in values if value]
        if not values:
            return
        root = self.find(values[0])
        for value in values[1:]:
            other = self.find(value)
            if other != root:
                self.parent[other] = root


def _split(group_id: str) -> str:
    value = int(
        hashlib.sha256(f"registration-quality-split/v1:{group_id}".encode()).hexdigest()[:8], 16
    )
    bucket = value / 0xFFFFFFFF
    if bucket < 0.60:
        return "train"
    if bucket < 0.80:
        return "calibration"
    return "test"


def _anchor_tier(score: float) -> str:
    if score < 25:
        return "accepted_below_25"
    if score < 75:
        return "accepted_25_75"
    if score < 150:
        return "accepted_75_150"
    return "accepted_150_plus"


def _root_relative(path: str, roots: dict[str, Path]) -> tuple[str, str] | None:
    pure = PurePosixPath(path)
    for logical_root, root in roots.items():
        root_pure = PurePosixPath(str(root))
        try:
            relative = pure.relative_to(root_pure)
        except ValueError:
            continue
        return logical_root, relative.as_posix()
    return None


def _load_catalog_locations(
    catalog_paths: dict[str, Path], needed: dict[str, set[str]]
) -> dict[tuple[str, str], dict[str, Any]]:
    found: dict[tuple[str, str], dict[str, Any]] = {}
    columns = [
        "file_location_id",
        "snapshot_id",
        "logical_root_id",
        "relative_path",
        "path_bytes_b64",
        "entry_type",
        "size_bytes",
        "mtime_ns",
        "stat_status",
        "content_sha256",
    ]
    for logical_root, path in catalog_paths.items():
        targets = needed[logical_root]
        for row in pq.read_table(path, columns=columns).to_pylist():
            if row["relative_path"] in targets:
                found[(logical_root, row["relative_path"])] = row
    return found


def build(
    *,
    accepted_path: Path,
    reviewed_path: Path,
    full_candidates_path: Path,
    cached_candidates_path: Path,
    normalized_boards_path: Path,
    catalog_paths: dict[str, Path],
    roots: dict[str, Path],
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    if set(catalog_paths) != set(roots):
        raise ValueError("catalog paths and registered roots must have identical logical IDs")

    accepted = pq.read_table(accepted_path).to_pylist()
    reviewed = pq.read_table(reviewed_path).to_pylist()
    reviewed_candidate_ids = {row["legacy_match_candidate_id"] for row in reviewed}
    candidate_columns = [
        "match_candidate_id",
        "normalized_board_id",
        "image_path",
        "render_path",
        "render_variant",
        "side",
    ]
    full_candidate_by_id: dict[str, dict[str, Any]] = {}
    for candidate_path in (full_candidates_path, cached_candidates_path):
        for row in pq.read_table(candidate_path, columns=candidate_columns).to_pylist():
            if row["match_candidate_id"] in reviewed_candidate_ids:
                full_candidate_by_id[row["match_candidate_id"]] = row
    missing_candidates = reviewed_candidate_ids - set(full_candidate_by_id)
    if missing_candidates:
        raise ValueError(
            f"missing full-candidate metadata for {len(missing_candidates)} reviewed attempts"
        )

    normalized_by_id: dict[str, dict[str, Any]] = {}
    for row in pq.read_table(
        normalized_boards_path,
        columns=[
            "normalized_board_id",
            "source_sha256",
            "source_cad_path",
            "normalized_board_path",
            "canonical_format",
            "status",
        ],
    ).to_pylist():
        existing = normalized_by_id.get(row["normalized_board_id"])
        if existing is None or (row["status"] == "succeeded" and existing["status"] != "succeeded"):
            normalized_by_id[row["normalized_board_id"]] = row

    prepared: list[dict[str, Any]] = []
    for row in accepted:
        normalized = normalized_by_id.get(row["normalized_board_id"], {})
        prepared.append(
            {
                "benchmark_row_id": f"accepted:{row['match_candidate_id']}",
                "row_kind": "legacy_accepted_anchor",
                "evidence_tier": _anchor_tier(float(row["score"])),
                "review_label": "",
                "derived_task": "anchor_regression",
                "match_candidate_id": row["match_candidate_id"],
                "design_id": row["design_id"],
                "cad_content_sha256": normalized.get("source_sha256") or "",
                "normalized_board_id": row["normalized_board_id"],
                "normalized_board_path": row["normalized_board_path"],
                "photo_path": row["image_path"],
                "photo_content_sha256_evidence": row["source_photo_sha256"]
                or row["photo_content_sha256"]
                or "",
                "render_path": row["render_path"],
                "render_variant": row["render_variant"],
                "side": row["side"],
                "source_format": row["canonical_format"],
                "legacy_score": float(row["score"]),
                "legacy_inliers": int(row["inliers"]),
                "legacy_spread": float(row["spread"]),
                "legacy_h_raw_json": row["H_raw_json"],
                "accepted_reason": row["accept_reason"],
                "photo_width_evidence": int(row["width"]) if row["width"] else None,
                "photo_height_evidence": int(row["height"]) if row["height"] else None,
            }
        )
    for row in reviewed:
        candidate = full_candidate_by_id[row["legacy_match_candidate_id"]]
        normalized = normalized_by_id.get(candidate["normalized_board_id"], {})
        photo_path = row["protected_source_image_path"] or candidate["image_path"]
        prepared.append(
            {
                "benchmark_row_id": f"reviewed:{row['attempt_id']}",
                "row_kind": "reviewed_near_miss",
                "evidence_tier": f"reviewed_{row['review_label']}",
                "review_label": row["review_label"],
                "derived_task": row["derived_task"],
                "match_candidate_id": row["legacy_match_candidate_id"],
                "design_id": row["design_id"],
                "cad_content_sha256": row["cad_content_sha256"]
                or normalized.get("source_sha256")
                or "",
                "normalized_board_id": candidate["normalized_board_id"],
                "normalized_board_path": normalized.get("normalized_board_path") or "",
                "photo_path": photo_path,
                "photo_content_sha256_evidence": "",
                "render_path": row["render_path"] or candidate["render_path"],
                "render_variant": row["render_variant"],
                "side": row["side"],
                "source_format": row["source_format"],
                "legacy_score": float(row["legacy_score"]),
                "legacy_inliers": int(row["legacy_inliers"]),
                "legacy_spread": float(row["legacy_spread"]),
                "legacy_h_raw_json": row["legacy_h_raw_json"],
                "accepted_reason": "",
                "photo_width_evidence": None,
                "photo_height_evidence": None,
            }
        )

    needed = {logical_root: set() for logical_root in roots}
    unresolved_paths: list[str] = []
    for row in prepared:
        resolved = _root_relative(row["photo_path"], roots)
        if resolved is None:
            unresolved_paths.append(row["photo_path"])
            continue
        needed[resolved[0]].add(resolved[1])
    if unresolved_paths:
        raise ValueError(f"{len(unresolved_paths)} rows are outside registered roots")
    catalog = _load_catalog_locations(catalog_paths, needed)
    missing_locations = [
        (logical_root, relative)
        for logical_root, relatives in needed.items()
        for relative in relatives
        if (logical_root, relative) not in catalog
    ]
    if missing_locations:
        raise ValueError(
            f"{len(missing_locations)} selected files are absent from accepted catalogs"
        )

    uf = UnionFind()
    for row in prepared:
        logical_root, relative = _root_relative(row["photo_path"], roots) or ("", "")
        location = catalog[(logical_root, relative)]
        if location["entry_type"] != "file" or location["stat_status"] != "ok":
            raise ValueError(f"selected input is not an accepted regular file: {location}")
        row.update(
            {
                "source_snapshot_id": location["snapshot_id"],
                "photo_file_location_id": location["file_location_id"],
                "logical_root_id": logical_root,
                "relative_path": relative,
                "path_bytes_b64": location["path_bytes_b64"] or "",
                "catalog_size_bytes": int(location["size_bytes"]),
                "catalog_mtime_ns": int(location["mtime_ns"]),
                "catalog_content_sha256": location["content_sha256"] or "",
            }
        )
        entities = [
            f"design:{row['design_id']}",
            f"cad:{row['cad_content_sha256']}" if row["cad_content_sha256"] else "",
            f"photo_location:{location['file_location_id']}",
            f"photo_sha:{row['photo_content_sha256_evidence']}"
            if row["photo_content_sha256_evidence"]
            else "",
        ]
        uf.union(*entities)
        row["_entities"] = [entity for entity in entities if entity]

    component_entities: defaultdict[str, set[str]] = defaultdict(set)
    for row in prepared:
        root = uf.find(row["_entities"][0])
        component_entities[root].update(row["_entities"])
    component_id_by_root = {
        root: "registration_group_"
        + hashlib.sha256("\n".join(sorted(entities)).encode()).hexdigest()[:24]
        for root, entities in component_entities.items()
    }
    for row in prepared:
        root = uf.find(row.pop("_entities")[0])
        row["leakage_group_id"] = component_id_by_root[root]
        row["split"] = _split(row["leakage_group_id"])
        row["stage_purpose"] = "geometric_registration_quality"
        row["output_namespace"] = "registration_quality_v1"

    prepared.sort(key=lambda row: row["benchmark_row_id"])
    file_rows: dict[str, dict[str, Any]] = {}
    for row in prepared:
        file_rows.setdefault(
            row["photo_file_location_id"],
            {
                "source_snapshot_id": row["source_snapshot_id"],
                "file_location_id": row["photo_file_location_id"],
                "logical_root_id": row["logical_root_id"],
                "relative_path": row["relative_path"],
                "path_bytes_b64": row["path_bytes_b64"],
                "absolute_path_runtime": row["photo_path"],
                "catalog_entry_type": "file",
                "catalog_size_bytes": row["catalog_size_bytes"],
                "catalog_mtime_ns": row["catalog_mtime_ns"],
                "catalog_content_sha256": row["catalog_content_sha256"],
                "purpose": "registration_photo",
                "output_namespace": "registration_quality_v1",
                "preflight_status": "not_run",
            },
        )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    rows_path = stage / "benchmark_rows.parquet"
    files_path = stage / "input_files.parquet"
    pq.write_table(pa.Table.from_pylist(prepared), rows_path, compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(sorted(file_rows.values(), key=lambda row: row["file_location_id"])),
        files_path,
        compression="zstd",
    )
    summary = {
        "schema_version": VERSION,
        "benchmark_rows": len(prepared),
        "input_files": len(file_rows),
        "counts_by_kind": dict(sorted(Counter(row["row_kind"] for row in prepared).items())),
        "counts_by_tier": dict(sorted(Counter(row["evidence_tier"] for row in prepared).items())),
        "counts_by_task": dict(sorted(Counter(row["derived_task"] for row in prepared).items())),
        "counts_by_split": dict(sorted(Counter(row["split"] for row in prepared).items())),
        "leakage_groups": len({row["leakage_group_id"] for row in prepared}),
        "registered_roots": {key: str(value) for key, value in sorted(roots.items())},
        "inputs": {
            "accepted_sha256": sha256_file(accepted_path),
            "reviewed_sha256": sha256_file(reviewed_path),
            "full_candidates_sha256": sha256_file(full_candidates_path),
            "cached_candidates_sha256": sha256_file(cached_candidates_path),
            "normalized_boards_sha256": sha256_file(normalized_boards_path),
            "catalog_sha256": {
                key: sha256_file(value) for key, value in sorted(catalog_paths.items())
            },
        },
        "safety": {
            "catalog_only_planning": True,
            "legacy_files_opened": False,
            "directory_enumeration": False,
            "source_writes": False,
            "workers_must_preflight_exact_stat": True,
        },
        "interpretation": {
            "legacy_accepted_anchor": "XFeat-selected positive/regression evidence, not independent geometric gold",
            "reviewed_good": "acceptable difficult positive, not necessarily better than high-score anchors",
        },
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "registration-quality-manifest-success/v1",
        "benchmark_rows_sha256": sha256_file(rows_path),
        "input_files_sha256": sha256_file(files_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--full-candidates", type=Path, required=True)
    parser.add_argument("--cached-candidates", type=Path, required=True)
    parser.add_argument("--normalized-boards", type=Path, required=True)
    parser.add_argument("--catalog", action="append", required=True, metavar="ROOT=PATH")
    parser.add_argument("--root", action="append", required=True, metavar="ROOT=PATH")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    def pairs(values: list[str]) -> dict[str, Path]:
        result: dict[str, Path] = {}
        for value in values:
            key, path = value.split("=", 1)
            result[key] = Path(path)
        return result

    print(
        json.dumps(
            build(
                accepted_path=args.accepted,
                reviewed_path=args.reviewed,
                full_candidates_path=args.full_candidates,
                cached_candidates_path=args.cached_candidates,
                normalized_boards_path=args.normalized_boards,
                catalog_paths=pairs(args.catalog),
                roots=pairs(args.root),
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
