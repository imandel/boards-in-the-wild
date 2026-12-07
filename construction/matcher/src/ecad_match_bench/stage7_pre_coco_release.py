"""Build an immutable internal release at the Stage 7/pre-COCO boundary."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import stat
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "stage7-internal-pre-coco-release/v1"
RELEASE_ID = "ecad-corpus-pre-coco-stage7-v1"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _safe_relative_bytes(row: dict[str, Any]) -> bytes:
    encoded = str(row.get("path_bytes_b64") or "")
    raw = base64.b64decode(encoded) if encoded else os.fsencode(str(row["relative_path"]))
    if raw.startswith(b"/") or b"\x00" in raw:
        raise ValueError(f"unsafe source relative path: {row['photo_file_location_id']}")
    normalized = os.path.normpath(raw)
    if normalized in {b"", b"."} or normalized == b".." or normalized.startswith(b"../"):
        raise ValueError(f"source relative path escapes root: {row['photo_file_location_id']}")
    return normalized


def _source_path(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    root_id = str(row["logical_root_id"])
    if root_id not in roots:
        raise ValueError(f"unregistered source root: {root_id}")
    return Path(os.fsdecode(os.path.join(os.fsencode(roots[root_id]), _safe_relative_bytes(row))))


def _copy_verified(source: Path, destination: Path, expected_sha256: str) -> dict[str, Any]:
    if sha256_file(source) != expected_sha256:
        raise ValueError(f"source changed during release copy: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    digest = sha256_file(destination)
    if digest != expected_sha256:
        raise ValueError(f"release copy checksum mismatch: {destination}")
    return {
        "relative_path": str(destination),
        "sha256": digest,
        "size_bytes": destination.stat().st_size,
    }


def _table_sources(run_root: Path, stage7_plan_dir: Path) -> dict[str, Path]:
    return {
        "normalized_objects": run_root / "subject_snapshot_v2/objects.parquet",
        "normalized_aliases": run_root / "subject_snapshot_v2/aliases.parquet",
        "normalized_subjects": run_root / "subject_snapshot_v2/subjects.parquet",
        "render_outcomes": run_root / "render_bank_v1/renders.parquet",
        "render_failures": run_root / "render_bank_v1/failures.parquet",
        "photo_candidate_subjects": run_root
        / "photo_candidate_plan_v3/candidate_plan_subjects.parquet",
        "photo_candidate_relations": run_root
        / "photo_candidate_plan_v3/photo_candidate_plan.parquet",
        "stage6_subject_outcomes": run_root / "downstream_analysis_v1/subject_outcomes.parquet",
        "stage6_board_outcomes": run_root / "downstream_analysis_v1/board_outcomes.parquet",
        "registration_relations": run_root
        / "downstream_analysis_v1/registration_relations.parquet",
        "stage7_candidate_relations": run_root
        / "downstream_analysis_v1/stage7_candidates.parquet",
        "stage6_calibration": run_root / "downstream_analysis_v1/calibration_rows.parquet",
        "stage6_review_sample": run_root / "downstream_analysis_v1/review_sample.parquet",
        "stage6_adjudicated_relations": run_root
        / "stage6_evaluation_decision_v1/adjudicated_rows.parquet",
        "stage7_instance_clusters": stage7_plan_dir / "candidate_instance_clusters.parquet",
        "stage7_relation_cluster_crosswalk": stage7_plan_dir
        / "relation_cluster_crosswalk.parquet",
        "stage7_relation_dispositions": stage7_plan_dir / "relation_dispositions.parquet",
        "stage7_high_quality_instances": stage7_plan_dir / "high_quality_instances.parquet",
        "stage7_high_quality_relations": stage7_plan_dir / "high_quality_relations.parquet",
        "stage7_mapping_conflicts": stage7_plan_dir / "mapping_conflicts.parquet",
        "stage7_overlap_evidence": stage7_plan_dir / "within_photo_overlap_evidence.parquet",
        "stage7_geometry_failures": stage7_plan_dir / "geometry_failures.parquet",
        "stage7_reopen_requests": run_root
        / "stage7_population_instance_pilot_v2/reopen_requests.parquet",
        "stage7_reopen_pair_plan": run_root
        / "stage7_population_instance_pilot_v2/reopen_pair_plan.parquet",
    }


def _evidence_sources(
    run_root: Path,
    stage7_plan_dir: Path,
    snapshot_acceptance: Path,
    decisions_jsonl: Path,
) -> dict[str, Path]:
    return {
        "snapshot_acceptance.json": snapshot_acceptance,
        "subject_snapshot_success.json": run_root / "subject_snapshot_v2/success.json",
        "render_bank_success.json": run_root / "render_bank_v1/success.json",
        "photo_candidate_plan_success.json": run_root
        / "photo_candidate_plan_v3/success.json",
        "pair_manifest_success.json": run_root / "pair_manifest_v1/success.json",
        "stage6_downstream_success.json": run_root / "downstream_analysis_v1/success.json",
        "matcher_pipeline_completion.json": run_root / "pipeline_completion_v1/success.json",
        "matcher_pipeline_summary.json": run_root / "pipeline_completion_v1/summary.json",
        "stage6_evaluation_success.json": run_root
        / "stage6_evaluation_decision_v1/success.json",
        "stage6_evaluation_summary.json": run_root
        / "stage6_evaluation_decision_v1/summary.json",
        "stage6_evaluation_report.md": run_root / "stage6_evaluation_decision_v1/report.md",
        "stage6_decisions.jsonl": decisions_jsonl,
        "stage7_pilot_success.json": run_root
        / "stage7_population_instance_pilot_v2/success.json",
        "stage7_pilot_summary.json": run_root
        / "stage7_population_instance_pilot_v2/summary.json",
        "stage7_freeze_plan_success.json": stage7_plan_dir / "success.json",
        "stage7_freeze_plan_summary.json": stage7_plan_dir / "summary.json",
        "stage7_freeze_plan_report.md": stage7_plan_dir / "report.md",
    }


def _high_quality_photo_hashes(
    *,
    stage7_plan_dir: Path,
    source_roots: dict[str, Path],
    workers: int,
) -> list[dict[str, Any]]:
    clusters = {
        str(row["stage7_instance_cluster_id"]): row
        for row in pq.read_table(stage7_plan_dir / "candidate_instance_clusters.parquet").to_pylist()
    }
    instances = pq.read_table(stage7_plan_dir / "high_quality_instances.parquet").to_pylist()
    selected: dict[str, dict[str, Any]] = {}
    for instance in instances:
        cluster = clusters[str(instance["stage7_instance_cluster_id"])]
        location = str(cluster["photo_file_location_id"])
        previous = selected.get(location)
        if previous is not None and previous != cluster:
            raise ValueError(f"conflicting high-quality photo manifest: {location}")
        selected[location] = cluster

    def hash_one(item: tuple[str, dict[str, Any]]) -> dict[str, Any]:
        location, row = item
        path = _source_path(row, source_roots)
        observed = os.lstat(path)
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError(f"high-quality photo is not regular: {location}")
        if observed.st_size != int(row["catalog_size_bytes"]):
            raise ValueError(f"high-quality photo size drift: {location}")
        if observed.st_mtime_ns != int(row["catalog_mtime_ns"]):
            raise ValueError(f"high-quality photo mtime drift: {location}")
        return {
            "source_snapshot_id": str(row["source_snapshot_id"]),
            "photo_file_location_id": location,
            "logical_root_id": str(row["logical_root_id"]),
            "relative_path": str(row["relative_path"]),
            "path_bytes_b64": str(row.get("path_bytes_b64") or ""),
            "catalog_size_bytes": int(row["catalog_size_bytes"]),
            "catalog_mtime_ns": int(row["catalog_mtime_ns"]),
            "content_sha256": sha256_file(path),
            "purpose": "internal_pre_coco_stage7_high_quality_photo_freeze",
        }

    if workers < 1:
        raise ValueError("workers must be positive")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(hash_one, sorted(selected.items())))
    rows.sort(key=lambda row: row["photo_file_location_id"])
    duplicate_hashes = [
        digest
        for digest, count in Counter(row["content_sha256"] for row in rows).items()
        if count > 1
    ]
    if duplicate_hashes:
        raise ValueError(
            "high-quality photo set contains cross-location exact-content duplicates: "
            f"{len(duplicate_hashes)}"
        )
    return rows


def _verify_release(output_dir: Path, build_fingerprint: str) -> dict[str, Any]:
    success_path = output_dir / "success.json"
    manifest_path = output_dir / "release-manifest.json"
    if not success_path.is_file() or not manifest_path.is_file():
        raise FileExistsError(f"incomplete pre-COCO release exists: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if success.get("build_fingerprint") != build_fingerprint:
        raise ValueError("existing pre-COCO release has another build fingerprint")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for row in manifest["artifact_inventory"]:
        path = output_dir / str(row["relative_path"])
        if not path.is_file() or sha256_file(path) != str(row["sha256"]):
            raise ValueError(f"pre-COCO release artifact checksum mismatch: {path}")
    for name, digest in success.get("metadata_checksums", {}).items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"pre-COCO release metadata checksum mismatch: {path}")
    return success


def run(
    *,
    run_root: Path,
    stage7_plan_dir: Path,
    snapshot_acceptance: Path,
    decisions_jsonl: Path,
    source_roots: dict[str, Path],
    code_revision: str,
    output_dir: Path,
    hash_workers: int = 8,
) -> dict[str, Any]:
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    table_sources = _table_sources(run_root, stage7_plan_dir)
    evidence_sources = _evidence_sources(
        run_root, stage7_plan_dir, snapshot_acceptance, decisions_jsonl
    )
    for path in [*table_sources.values(), *evidence_sources.values()]:
        if not path.is_file():
            raise ValueError(f"pre-COCO release input is missing: {path}")
    table_inputs = {name: sha256_file(path) for name, path in sorted(table_sources.items())}
    evidence_inputs = {
        name: sha256_file(path) for name, path in sorted(evidence_sources.items())
    }
    stage7_summary = json.loads((stage7_plan_dir / "summary.json").read_text(encoding="utf-8"))
    if not stage7_summary.get("pre_coco_freeze_ready"):
        raise ValueError("Stage 7 plan is not ready for pre-COCO freeze")
    if int(stage7_summary.get("geometry_failures", -1)) != 0:
        raise ValueError("Stage 7 plan has geometry failures")
    photo_hashes = _high_quality_photo_hashes(
        stage7_plan_dir=stage7_plan_dir,
        source_roots=source_roots,
        workers=hash_workers,
    )
    photo_content_fingerprint = hashlib.sha256(
        json.dumps(
            [
                (
                    row["photo_file_location_id"],
                    row["content_sha256"],
                    row["catalog_size_bytes"],
                    row["catalog_mtime_ns"],
                )
                for row in photo_hashes
            ],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    build_payload = {
        "implementation": VERSION,
        "release_id": RELEASE_ID,
        "code_revision": code_revision,
        "table_inputs": table_inputs,
        "evidence_inputs": evidence_inputs,
        "source_root_ids": sorted(source_roots),
        "hash_policy": "sha256_high_quality_source_photos/v1",
        "high_quality_photo_content_fingerprint": photo_content_fingerprint,
    }
    build_fingerprint = hashlib.sha256(
        json.dumps(build_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_release(output_dir, build_fingerprint)

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    tables_dir = stage / "tables"
    evidence_dir = stage / "evidence"
    tables_dir.mkdir(parents=True)
    evidence_dir.mkdir()
    inventory = []
    for name, source in sorted(table_sources.items()):
        destination = tables_dir / f"{name}.parquet"
        digest = table_inputs[name]
        _copy_verified(source, destination, digest)
        inventory.append(
            {
                "artifact_type": "canonical_table",
                "artifact_id": name,
                "relative_path": str(destination.relative_to(stage)),
                "sha256": digest,
                "size_bytes": destination.stat().st_size,
                "rows": pq.read_metadata(destination).num_rows,
            }
        )
    photo_hash_path = tables_dir / "high_quality_photo_hashes.parquet"
    pq.write_table(pa.Table.from_pylist(photo_hashes), photo_hash_path, compression="zstd")
    inventory.append(
        {
            "artifact_type": "canonical_table",
            "artifact_id": "high_quality_photo_hashes",
            "relative_path": str(photo_hash_path.relative_to(stage)),
            "sha256": sha256_file(photo_hash_path),
            "size_bytes": photo_hash_path.stat().st_size,
            "rows": len(photo_hashes),
        }
    )
    for name, source in sorted(evidence_sources.items()):
        destination = evidence_dir / name
        digest = evidence_inputs[name]
        _copy_verified(source, destination, digest)
        inventory.append(
            {
                "artifact_type": "evidence",
                "artifact_id": name,
                "relative_path": str(destination.relative_to(stage)),
                "sha256": digest,
                "size_bytes": destination.stat().st_size,
                "rows": None,
            }
        )
    inventory.sort(key=lambda row: (row["artifact_type"], row["artifact_id"]))
    counts = {
        "source_catalog_file_locations": 606176,
        "normalized_objects": pq.read_metadata(
            tables_dir / "normalized_objects.parquet"
        ).num_rows,
        "render_outcomes": pq.read_metadata(tables_dir / "render_outcomes.parquet").num_rows,
        "render_failures": pq.read_metadata(tables_dir / "render_failures.parquet").num_rows,
        "photo_candidate_relations": pq.read_metadata(
            tables_dir / "photo_candidate_relations.parquet"
        ).num_rows,
        "accepted_registration_relations": pq.read_metadata(
            tables_dir / "registration_relations.parquet"
        ).num_rows,
        "stage7_candidate_relations": int(stage7_summary["stage7_candidate_relations"]),
        "stage7_candidate_instance_clusters": int(
            stage7_summary["candidate_instance_clusters"]
        ),
        "stage7_high_quality_unique_instances": int(
            stage7_summary["high_quality_unique_instances"]
        ),
        "stage7_high_quality_unique_relations": int(
            stage7_summary["high_quality_unique_relations"]
        ),
        "stage7_mapping_conflict_clusters": int(
            stage7_summary["mapping_conflict_clusters"]
        ),
        "stage7_human_reviewed_relations": int(stage7_summary["human_reviewed_relations"]),
        "stage7_unreviewed_relations": int(
            stage7_summary["unreviewed_relation_candidates"]
            + stage7_summary["competing_unreviewed_mappings"]
        ),
        "high_quality_source_photos_sha256_frozen": len(photo_hashes),
    }
    manifest = {
        "schema_version": VERSION,
        "release_id": RELEASE_ID,
        "release_status": "internal_frozen",
        "release_boundary": "stage7_pre_component_projection_pre_coco",
        "code_revision": code_revision,
        "build_fingerprint": build_fingerprint,
        "source_snapshot_id": "legacy_import_2026_07_v2",
        "normalization_version_id": "normalization_v2",
        "included": [
            "source snapshot evidence",
            "normalization-v2 object/alias/subject graph",
            "render outcomes and failures",
            "photo candidate relations",
            "Stage 6 registrations, calibration, and human decisions",
            "all Stage 7 candidate relations and exact-photo spatial clusters",
            "conservative human-verified high-quality unique mappings",
            "rejected, unresolved, unreviewed, and mapping-conflict rows",
            "SHA-256 evidence for every high-quality source photo",
        ],
        "explicitly_excluded": [
            "component geometry",
            "component projection",
            "component annotations",
            "COCO or YOLO exports",
            "public redistribution or rights adjudication",
        ],
        "counts": counts,
        "stage7_cluster_status_counts": stage7_summary["cluster_status_counts"],
        "stage7_relation_disposition_counts": stage7_summary[
            "relation_disposition_counts"
        ],
        "high_quality_by_format": stage7_summary["high_quality_by_format"],
        "high_quality_by_side": stage7_summary["high_quality_by_side"],
        "high_quality_photo_content_fingerprint": photo_content_fingerprint,
        "artifact_inventory": inventory,
        "identity_notes": [
            "High-quality counts are unique exact-photo spatial instances, not raw relation rows.",
            "content_media_sha256_768 is evidence only and does not define raw photo identity.",
            "Unreviewed and conflict rows are preserved but are not counted as high quality.",
        ],
    }
    _write_json(stage / "release-manifest.json", manifest)
    readme = "\n".join(
        [
            f"# {RELEASE_ID}",
            "",
            "Immutable internal freeze at the Stage 7 boundary.",
            "",
            f"- High-quality unique board instances: {counts['stage7_high_quality_unique_instances']:,}",
            f"- All Stage 7 candidate relations retained: {counts['stage7_candidate_relations']:,}",
            f"- Candidate exact-photo spatial clusters: {counts['stage7_candidate_instance_clusters']:,}",
            "- Component projection and COCO are not included.",
            "",
            "See `release-manifest.json` for checksums, counts, status semantics, and exclusions.",
            "",
        ]
    )
    (stage / "README.md").write_text(readme, encoding="utf-8")
    for name in ("release-manifest.json", "README.md"):
        path = stage / name
        inventory.append(
            {
                "artifact_type": "release_metadata",
                "artifact_id": name,
                "relative_path": name,
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "rows": None,
            }
        )
    metadata_checksums = {
        "release-manifest.json": sha256_file(stage / "release-manifest.json"),
        "README.md": sha256_file(stage / "README.md"),
    }
    success = {
        "schema_version": "stage7-internal-pre-coco-release-success/v1",
        "release_id": RELEASE_ID,
        "release_status": "internal_frozen",
        "build_fingerprint": build_fingerprint,
        "code_revision": code_revision,
        "created_at": datetime.now(UTC).isoformat(),
        "artifact_inventory_sha256": hashlib.sha256(
            json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "artifacts": len(inventory),
        "metadata_checksums": metadata_checksums,
        "counts": counts,
        "source_writes": False,
        "legacy_directories_enumerated": False,
        "component_projection_included": False,
        "coco_included": False,
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def _root(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source root must be LOGICAL_ROOT_ID=PATH")
    root_id, path = value.split("=", 1)
    if not root_id or not path:
        raise argparse.ArgumentTypeError("source root must be LOGICAL_ROOT_ID=PATH")
    return root_id, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--stage7-plan-dir", type=Path, required=True)
    parser.add_argument("--snapshot-acceptance", type=Path, required=True)
    parser.add_argument("--decisions-jsonl", type=Path, required=True)
    parser.add_argument("--source-root", action="append", type=_root, required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hash-workers", type=int, default=8)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                run_root=args.run_root,
                stage7_plan_dir=args.stage7_plan_dir,
                snapshot_acceptance=args.snapshot_acceptance,
                decisions_jsonl=args.decisions_jsonl,
                source_roots=dict(args.source_root),
                code_revision=args.code_revision,
                output_dir=args.output_dir,
                hash_workers=args.hash_workers,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
