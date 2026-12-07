"""Build a unified photo candidate plan for normalization-v2 canonical subjects."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "unified-photo-candidate-plan/v2"
BATCH_SIZE = 8
_ROUTE_ORDER = {"PRIMARY": 0, "FALLBACK": 1, "DEFERRED": 2}
_EFFECTIVE_MATCH = {"matched"}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _subject_snapshot(subject_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    success = json.loads((subject_dir / "success.json").read_text(encoding="utf-8"))
    for name, key in (
        ("objects.parquet", "objects_sha256"),
        ("aliases.parquet", "aliases_sha256"),
        ("subjects.parquet", "subjects_sha256"),
    ):
        if sha256_file(subject_dir / name) != success[key]:
            raise ValueError(f"subject snapshot checksum mismatch: {name}")
    return (
        pq.read_table(subject_dir / "objects.parquet").to_pylist(),
        pq.read_table(subject_dir / "subjects.parquet").to_pylist(),
    )


def _request(paths: dict[str, Path]) -> dict[str, Any]:
    inputs = {key: sha256_file(path) for key, path in sorted(paths.items())}
    identity = {"version": VERSION, "inputs": inputs}
    identity["request_fingerprint"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return identity


def _completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    success_path = output_dir / "success.json"
    summary_path = output_dir / "summary.json"
    if not success_path.is_file() or not summary_path.is_file():
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if sha256_file(summary_path) != success["summary_sha256"]:
        raise ValueError("photo-plan summary checksum mismatch")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("request_fingerprint") != fingerprint:
        raise FileExistsError(f"completed output has different inputs: {output_dir}")
    for name, key in (
        ("photo_candidate_plan.parquet", "candidate_plan_sha256"),
        ("candidate_plan_subjects.parquet", "subjects_sha256"),
    ):
        if sha256_file(output_dir / name) != success[key]:
            raise ValueError(f"photo-plan checksum mismatch: {name}")
    return success


def build(
    *,
    subject_snapshot_dir: Path,
    sam_path: Path,
    gemini_path: Path,
    multiplicity_path: Path,
    file_claims_path: Path,
    source_record_scope_path: Path,
    legacy_normalized_boards_path: Path,
    legacy_plan_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    paths = {
        "subject_snapshot_success": subject_snapshot_dir / "success.json",
        "subject_snapshot_objects": subject_snapshot_dir / "objects.parquet",
        "subject_snapshot_subjects": subject_snapshot_dir / "subjects.parquet",
        "sam": sam_path,
        "gemini": gemini_path,
        "multiplicity": multiplicity_path,
        "file_claims": file_claims_path,
        "source_record_scope": source_record_scope_path,
        "legacy_normalized_boards": legacy_normalized_boards_path,
        "legacy_plan": legacy_plan_path,
    }
    request = _request(paths)
    if output_dir.exists():
        return _completed(output_dir, request["request_fingerprint"])
    objects, subjects = _subject_snapshot(subject_snapshot_dir)
    objects_by_id = {str(row["normalized_object_id"]): row for row in objects}

    gemini = {
        str(row["file_location_id"]): row
        for row in pq.read_table(
            gemini_path,
            columns=["file_location_id", "predicted_route", "predicted_label", "status"],
        ).to_pylist()
    }
    legacy_multiplicity = {
        str(row["file_location_id"]): row
        for row in pq.read_table(multiplicity_path).to_pylist()
    }
    sam_rows = pq.read_table(sam_path).to_pylist()
    sam_by_location = {str(row["file_location_id"]): row for row in sam_rows}
    if len(sam_by_location) != len(sam_rows):
        raise ValueError("SAM observations contain duplicate file locations")
    if set(sam_by_location) != set(gemini) or set(sam_by_location) != set(legacy_multiplicity):
        raise ValueError("SAM/Gemini/multiplicity photo universes differ")

    record_group = {
        str(row["source_record_id"]): str(row["project_group_id"])
        for row in pq.read_table(source_record_scope_path).to_pylist()
    }
    photo_groups: defaultdict[str, set[str]] = defaultdict(set)
    for batch in pq.ParquetFile(file_claims_path).iter_batches(
        batch_size=65_536,
        columns=["source_record_id", "file_location_id", "match_status"],
    ):
        for row in batch.to_pylist():
            location = row["file_location_id"]
            if location not in sam_by_location or row["match_status"] not in _EFFECTIVE_MATCH:
                continue
            group = record_group.get(str(row["source_record_id"]))
            if group:
                photo_groups[str(location)].add(group)
    group_photos: defaultdict[str, set[str]] = defaultdict(set)
    for location, groups in photo_groups.items():
        for group in groups:
            group_photos[group].add(location)

    legacy_board_by_raw: defaultdict[str, set[str]] = defaultdict(set)
    for batch in pq.ParquetFile(legacy_normalized_boards_path).iter_batches(
        batch_size=32_768,
        columns=["normalized_board_id", "source_sha256", "success"],
    ):
        for row in batch.to_pylist():
            if row["success"] and row["source_sha256"]:
                legacy_board_by_raw[str(row["source_sha256"])].add(
                    str(row["normalized_board_id"])
                )
    legacy_edges: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    for batch in pq.ParquetFile(legacy_plan_path).iter_batches(
        batch_size=32_768,
        columns=["normalized_board_id", "side", "file_location_id"],
    ):
        for row in batch.to_pylist():
            legacy_edges[(str(row["normalized_board_id"]), str(row["side"]))].add(
                str(row["file_location_id"])
            )

    content_groups: defaultdict[str, set[str]] = defaultdict(set)
    for location, row in legacy_multiplicity.items():
        content = str(row["content_media_sha256_768"])
        content_groups[content].update(photo_groups.get(location, set()))

    candidate_rows: list[dict[str, Any]] = []
    subject_rows: list[dict[str, Any]] = []
    edge_source_counts: Counter[str] = Counter()
    used_photos: set[str] = set()
    for subject in sorted(subjects, key=lambda row: row["normalized_subject_id"]):
        object_row = objects_by_id[str(subject["normalized_object_id"])]
        project_pool: set[str] = set()
        for group in object_row["project_group_ids"]:
            project_pool.update(group_photos.get(str(group), set()))
        legacy_pool: set[str] = set()
        for raw_sha in object_row["raw_content_sha256s"]:
            for old_board in legacy_board_by_raw.get(str(raw_sha), set()):
                legacy_pool.update(legacy_edges.get((old_board, str(subject["side"])), set()))
        pool = project_pool | legacy_pool

        def sort_key(location: str) -> tuple[Any, ...]:
            route = str(gemini[location]["predicted_route"])
            multiplicity = legacy_multiplicity[location]
            content = str(multiplicity["content_media_sha256_768"])
            scope_count = max(
                int(multiplicity["content_design_count"]), len(content_groups.get(content, set()))
            )
            photo = sam_by_location[location]
            return (
                _ROUTE_ORDER.get(route, 3),
                1 if scope_count >= 3 else 0,
                -float(photo["max_score"]),
                location,
            )

        ranked = sorted(pool, key=sort_key)
        route_counts: Counter[str] = Counter()
        for rank, location in enumerate(ranked, 1):
            photo = sam_by_location[location]
            gem = gemini[location]
            old_mult = legacy_multiplicity[location]
            content = str(old_mult["content_media_sha256_768"])
            project_count = len(content_groups.get(content, set()))
            scope_count = max(int(old_mult["content_design_count"]), project_count)
            in_project = location in project_pool
            in_legacy = location in legacy_pool
            edge_source = (
                "project_group_and_legacy_plan"
                if in_project and in_legacy
                else "project_group_claim"
                if in_project
                else "legacy_plan_reuse"
            )
            edge_source_counts[edge_source] += 1
            route = str(gem["predicted_route"])
            route_counts[route] += 1
            used_photos.add(location)
            candidate_rows.append(
                {
                    "normalized_subject_id": str(subject["normalized_subject_id"]),
                    "normalized_object_id": str(subject["normalized_object_id"]),
                    "normalized_sha256": str(subject["normalized_sha256"]),
                    "side": str(subject["side"]),
                    "candidate_rank": rank,
                    "matcher_batch_index": (rank - 1) // BATCH_SIZE + 1,
                    "candidate_edge_source": edge_source,
                    "project_group_edge": in_project,
                    "legacy_plan_edge": in_legacy,
                    "example_id": str(photo["example_id"]),
                    "file_location_id": location,
                    "predicted_route": route,
                    "predicted_label": str(gem["predicted_label"]),
                    "sam_max_score": float(photo["max_score"]),
                    "sam_instance_count": int(photo["instance_count"]),
                    "top_boxes_xyxy_normalized": photo["boxes_xyxy_normalized"][:2],
                    "top_box_scores": photo["scores"][:2],
                    "content_media_sha256_768": content,
                    "legacy_content_design_count": int(old_mult["content_design_count"]),
                    "content_project_group_count": project_count,
                    "content_scope_count": scope_count,
                    "design_promiscuous_3plus": scope_count >= 3,
                    "photo_project_group_ids": sorted(photo_groups.get(location, set())),
                    "legacy_design_ids": sorted(str(value) for value in photo["legacy_design_ids"]),
                    "source_dataset": str(photo["source_dataset"]),
                    "source_format": str(photo["source_format"]),
                    "snapshot_id": str(photo["snapshot_id"]),
                    "logical_root_id": str(photo["logical_root_id"]),
                    "relative_path": str(photo["relative_path"]),
                    "path_bytes_b64": str(photo["path_bytes_b64"] or ""),
                    "source_photo_path": str(photo["source_photo_path"]),
                    "catalog_size_bytes": int(photo["catalog_size_bytes"]),
                    "catalog_mtime_ns": int(photo["catalog_mtime_ns"]),
                    "legacy_file_id": str(photo["legacy_file_id"]),
                }
            )
        subject_rows.append(
            {
                **subject,
                "candidate_count": len(ranked),
                "batch_count": (len(ranked) + BATCH_SIZE - 1) // BATCH_SIZE,
                "candidate_status": "has_candidates" if ranked else "no_candidates",
                "route_primary": route_counts["PRIMARY"],
                "route_fallback": route_counts["FALLBACK"],
                "route_deferred": route_counts["DEFERRED"],
                "has_primary_candidate": route_counts["PRIMARY"] > 0,
                "project_group_candidate_count": len(project_pool),
                "legacy_plan_candidate_count": len(legacy_pool),
            }
        )

    candidate_rows.sort(
        key=lambda row: (row["normalized_subject_id"], int(row["candidate_rank"]))
    )
    subject_rows.sort(key=lambda row: row["normalized_subject_id"])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    plan_path = stage / "photo_candidate_plan.parquet"
    subjects_path = stage / "candidate_plan_subjects.parquet"
    pq.write_table(pa.Table.from_pylist(candidate_rows), plan_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(subject_rows), subjects_path, compression="zstd")
    summary = {
        "schema_version": VERSION,
        "batch_size": BATCH_SIZE,
        "ranking_key": "(route, scope_promiscuity, -sam_max_score, file_location_id)",
        "subjects": len(subject_rows),
        "subjects_with_candidates": sum(row["candidate_count"] > 0 for row in subject_rows),
        "subjects_no_candidates": sum(row["candidate_count"] == 0 for row in subject_rows),
        "render_eligible_subjects": sum(row["registration_render_eligible"] for row in subject_rows),
        "candidate_rows": len(candidate_rows),
        "unique_candidate_photos": len(used_photos),
        "candidates_in_batch_1": sum(row["matcher_batch_index"] == 1 for row in candidate_rows),
        "candidates_in_batches_1_2": sum(
            row["matcher_batch_index"] <= 2 for row in candidate_rows
        ),
        "subjects_needing_batch_2plus": sum(row["batch_count"] > 1 for row in subject_rows),
        "subjects_needing_batch_3plus": sum(row["batch_count"] > 2 for row in subject_rows),
        "route_counts": dict(
            sorted(Counter(row["predicted_route"] for row in candidate_rows).items())
        ),
        "edge_source_counts": dict(sorted(edge_source_counts.items())),
        "promiscuous_candidate_rows": sum(
            row["design_promiscuous_3plus"] for row in candidate_rows
        ),
        "max_candidates_per_subject": max(
            (row["candidate_count"] for row in subject_rows), default=0
        ),
        "request_fingerprint": request["request_fingerprint"],
        "inputs": request["inputs"],
        "source_writes": False,
        "vlm_inference_run": False,
        "legacy_directories_enumerated": False,
    }
    summary_path = stage / "summary.json"
    _write_json(summary_path, summary)
    success = {
        "schema_version": "unified-photo-candidate-plan-success/v2",
        "candidate_plan_sha256": sha256_file(plan_path),
        "subjects_sha256": sha256_file(subjects_path),
        "summary_sha256": sha256_file(summary_path),
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject-snapshot-dir", type=Path, required=True)
    parser.add_argument("--sam", type=Path, required=True)
    parser.add_argument("--gemini", type=Path, required=True)
    parser.add_argument("--multiplicity", type=Path, required=True)
    parser.add_argument("--file-claims", type=Path, required=True)
    parser.add_argument("--source-record-scope", type=Path, required=True)
    parser.add_argument("--legacy-normalized-boards", type=Path, required=True)
    parser.add_argument("--legacy-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                subject_snapshot_dir=args.subject_snapshot_dir,
                sam_path=args.sam,
                gemini_path=args.gemini,
                multiplicity_path=args.multiplicity,
                file_claims_path=args.file_claims,
                source_record_scope_path=args.source_record_scope,
                legacy_normalized_boards_path=args.legacy_normalized_boards,
                legacy_plan_path=args.legacy_plan,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
