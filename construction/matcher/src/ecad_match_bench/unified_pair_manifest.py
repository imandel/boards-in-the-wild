"""Compose unified render/photo evidence into matcher-ready deterministic pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "unified-matcher-pair-manifest/v1"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _verified(path: Path, success: dict[str, Any], key: str) -> None:
    if sha256_file(path) != success[key]:
        raise ValueError(f"input checksum mismatch: {path}")


def _pair_id(subject_id: str, render_sha: str, location_id: str) -> str:
    return "unified_pair_" + hashlib.sha256(
        f"unified-pair-v1\0{subject_id}\0{render_sha}\0{location_id}".encode()
    ).hexdigest()[:24]


def _media_quality(row: dict[str, Any]) -> float:
    return (
        math.log1p(int(row["catalog_size_bytes"]))
        + 6.0 * (row["predicted_route"] == "PRIMARY")
        + 4.0 * float(row["sam_max_score"])
        - 5.0 * bool(row["design_promiscuous_3plus"])
    )


def _photo_preflight(row: dict[str, Any], roots: dict[str, Path]) -> dict[str, Any]:
    result = {
        "file_location_id": str(row["file_location_id"]),
        "source_snapshot_id": str(row["snapshot_id"]),
        "logical_root_id": str(row["logical_root_id"]),
        "relative_path": str(row["relative_path"]),
        "path_bytes_b64": str(row["path_bytes_b64"] or ""),
        "absolute_path_runtime": str(row["source_photo_path"]),
        "catalog_size_bytes": int(row["catalog_size_bytes"]),
        "catalog_mtime_ns": int(row["catalog_mtime_ns"]),
        "catalog_content_sha256": "",
        "status": "failed",
        "reason_code": "unknown",
        "observed_size_bytes": None,
        "observed_mtime_ns": None,
        "purpose": "unified_match_photo",
    }
    if result["path_bytes_b64"]:
        result["reason_code"] = "raw_path_bytes_require_specialized_opener"
        return result
    root = roots.get(result["logical_root_id"])
    relative = PurePosixPath(result["relative_path"])
    if root is None:
        result["reason_code"] = "unregistered_logical_root"
        return result
    if relative.is_absolute() or ".." in relative.parts:
        result["reason_code"] = "lexical_root_escape"
        return result
    expected_path = root.joinpath(*relative.parts)
    if str(expected_path) != result["absolute_path_runtime"]:
        result["reason_code"] = "runtime_path_manifest_mismatch"
        return result
    try:
        observed = os.lstat(result["absolute_path_runtime"])
    except OSError as exc:
        result["reason_code"] = f"lstat_{exc.__class__.__name__}"
        return result
    result["observed_size_bytes"] = observed.st_size
    result["observed_mtime_ns"] = observed.st_mtime_ns
    if not stat.S_ISREG(observed.st_mode):
        result["reason_code"] = "not_regular_file"
    elif observed.st_size != result["catalog_size_bytes"]:
        result["reason_code"] = "size_drift"
    elif observed.st_mtime_ns != result["catalog_mtime_ns"]:
        result["reason_code"] = "mtime_drift"
    else:
        result["status"] = "succeeded"
        result["reason_code"] = "catalog_stat_match"
    return result


def build(
    *,
    subject_snapshot_dir: Path,
    photo_plan_dir: Path,
    render_bank_dir: Path,
    output_dir: Path,
    roots: dict[str, Path],
    workers: int = 16,
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    subject_success = json.loads((subject_snapshot_dir / "success.json").read_text())
    photo_success = json.loads((photo_plan_dir / "success.json").read_text())
    render_success = json.loads((render_bank_dir / "success.json").read_text())
    _verified(subject_snapshot_dir / "subjects.parquet", subject_success, "subjects_sha256")
    _verified(
        photo_plan_dir / "photo_candidate_plan.parquet",
        photo_success,
        "candidate_plan_sha256",
    )
    _verified(render_bank_dir / "renders.parquet", render_success, "renders_sha256")
    _verified(render_bank_dir / "failures.parquet", render_success, "failures_sha256")

    subjects = {
        str(row["normalized_subject_id"]): row
        for row in pq.read_table(subject_snapshot_dir / "subjects.parquet").to_pylist()
    }
    renders = {
        str(row["normalized_subject_id"]): row
        for row in pq.read_table(render_bank_dir / "renders.parquet").to_pylist()
    }
    render_failures = {
        str(row["normalized_subject_id"]): row
        for row in pq.read_table(render_bank_dir / "failures.parquet").to_pylist()
    }
    plan_path = photo_plan_dir / "photo_candidate_plan.parquet"
    photo_evidence: dict[str, dict[str, Any]] = {}
    for batch in pq.ParquetFile(plan_path).iter_batches(batch_size=32_768):
        for row in batch.to_pylist():
            location = str(row["file_location_id"])
            evidence = {
                key: row[key]
                for key in (
                    "file_location_id",
                    "snapshot_id",
                    "logical_root_id",
                    "relative_path",
                    "path_bytes_b64",
                    "source_photo_path",
                    "catalog_size_bytes",
                    "catalog_mtime_ns",
                )
            }
            existing = photo_evidence.get(location)
            if existing is not None and existing != evidence:
                raise ValueError(f"conflicting photo evidence: {location}")
            photo_evidence[location] = evidence
    with ThreadPoolExecutor(max_workers=workers) as executor:
        file_rows = list(
            executor.map(lambda row: _photo_preflight(row, roots), photo_evidence.values())
        )
    file_rows.sort(key=lambda row: row["file_location_id"])
    files = {row["file_location_id"]: row for row in file_rows}

    pairs = []
    batch1 = []
    subject_candidate_counts: Counter[str] = Counter()
    dropped_photo_failure = 0
    for batch in pq.ParquetFile(plan_path).iter_batches(batch_size=16_384):
        for candidate in batch.to_pylist():
            subject_id = str(candidate["normalized_subject_id"])
            render = renders.get(subject_id)
            if render is None:
                continue
            file_row = files[str(candidate["file_location_id"])]
            if file_row["status"] != "succeeded":
                dropped_photo_failure += 1
                continue
            subject = subjects[subject_id]
            pair = {
                "pair_id": _pair_id(
                    subject_id,
                    str(render["render_sha256"]),
                    str(candidate["file_location_id"]),
                ),
                "pair_identity_version": "unified-pair-v1",
                "board_group_id": str(subject["normalized_object_id"]),
                "board_side_group_id": subject_id,
                "normalized_board_id": str(subject["normalized_object_id"]),
                "normalized_subject_id": subject_id,
                "normalized_object_id": str(subject["normalized_object_id"]),
                "normalized_sha256": str(subject["normalized_sha256"]),
                "normalized_board_path": str(subject["normalized_path_runtime"]),
                "design_id": "",
                "cad_asset_id": "",
                "canonical_format": "kicad_pcb",
                "side": str(subject["side"]),
                "render_variant": str(render["render_policy"]),
                "render_path": str(render["render_path"]),
                "render_sha256": str(render["render_sha256"]),
                "render_meta_path": str(render["render_meta_path"]),
                "render_meta_sha256": str(render["render_meta_sha256"]),
                "render_origin": "unified_normalization_v2_render_bank",
                "photo_file_id_legacy": str(candidate["legacy_file_id"]),
                "photo_file_location_id": str(candidate["file_location_id"]),
                "photo_path": str(candidate["source_photo_path"]),
                "source_snapshot_id": str(candidate["snapshot_id"]),
                "logical_root_id": str(candidate["logical_root_id"]),
                "relative_path": str(candidate["relative_path"]),
                "path_bytes_b64": str(candidate["path_bytes_b64"] or ""),
                "catalog_size_bytes": int(candidate["catalog_size_bytes"]),
                "catalog_mtime_ns": int(candidate["catalog_mtime_ns"]),
                "catalog_content_sha256": "",
                "plan_version": "unified_photo_candidate_plan_v2",
                "example_id": str(candidate["example_id"]),
                "candidate_rank": int(candidate["candidate_rank"]),
                "matcher_batch_index": int(candidate["matcher_batch_index"]),
                "candidate_edge_source": str(candidate["candidate_edge_source"]),
                "predicted_route": str(candidate["predicted_route"]),
                "predicted_label": str(candidate["predicted_label"]),
                "sam_max_score": float(candidate["sam_max_score"]),
                "sam_instance_count": int(candidate["sam_instance_count"]),
                "top_boxes_xyxy_normalized": candidate["top_boxes_xyxy_normalized"],
                "top_box_scores": candidate["top_box_scores"],
                "content_media_sha256_768": str(candidate["content_media_sha256_768"]),
                "content_design_count": int(candidate["content_scope_count"]),
                "design_promiscuous_3plus": bool(candidate["design_promiscuous_3plus"]),
                "source_dataset": str(candidate["source_dataset"]),
                "source_format": str(candidate["source_format"]),
                "prefilter_policy_reason": f"unified_plan:{candidate['predicted_route']}",
                "edge_family": str(candidate["candidate_edge_source"]),
                "provenance_strength": 1.0,
                "selection_strata": "unified_normalization_v2",
                "legacy_accepted_target": False,
                "legacy_score": None,
                "legacy_score_tier": "not_joined",
                "reviewed_task": "",
                "review_label": "",
                "source_pair_id": "",
                "source_render_variant": "",
                "media_quality_score_v2": _media_quality(candidate),
            }
            pairs.append(pair)
            subject_candidate_counts[subject_id] += 1
            if pair["matcher_batch_index"] == 1 and pair["predicted_route"] != "DEFERRED":
                batch1.append(pair)
    pairs.sort(key=lambda row: row["pair_id"])
    batch1.sort(key=lambda row: row["pair_id"])
    if len({row["pair_id"] for row in pairs}) != len(pairs):
        raise ValueError("duplicate unified pair IDs")

    subject_rows = []
    for subject_id, subject in sorted(subjects.items()):
        render = renders.get(subject_id)
        failure = render_failures.get(subject_id)
        subject_rows.append(
            {
                **subject,
                "render_status": "succeeded"
                if render
                else "failed"
                if failure
                else "not_planned",
                "render_reason_code": str(failure["reason_code"])
                if failure
                else "render_succeeded"
                if render
                else "no_registration_render",
                "translated_candidate_count": int(subject_candidate_counts[subject_id]),
            }
        )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pairs_path = stage / "pairs.parquet"
    batch1_path = stage / "pairs_batch1.parquet"
    files_path = stage / "input_files.parquet"
    subjects_path = stage / "subjects.parquet"
    pq.write_table(pa.Table.from_pylist(pairs), pairs_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(batch1), batch1_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(file_rows), files_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(subject_rows), subjects_path, compression="zstd")
    summary = {
        "schema_version": VERSION,
        "pairs": len(pairs),
        "batch1_pairs": len(batch1),
        "subjects": len(subject_rows),
        "render_succeeded_subjects": len(renders),
        "render_failed_subjects": len(render_failures),
        "render_not_planned_subjects": len(subjects) - len(renders) - len(render_failures),
        "unique_photos": len(file_rows),
        "photo_preflight_succeeded": sum(row["status"] == "succeeded" for row in file_rows),
        "photo_preflight_failed": sum(row["status"] != "succeeded" for row in file_rows),
        "dropped_pairs_for_photo_failure": dropped_photo_failure,
        "pairs_by_route": dict(sorted(Counter(row["predicted_route"] for row in pairs).items())),
        "pairs_by_render_policy": dict(
            sorted(Counter(row["render_variant"] for row in pairs).items())
        ),
        "inputs": {
            "subject_snapshot_success": sha256_file(subject_snapshot_dir / "success.json"),
            "photo_plan_success": sha256_file(photo_plan_dir / "success.json"),
            "render_bank_success": sha256_file(render_bank_dir / "success.json"),
        },
        "matcher_defaults": {"loma_keypoints": 4096, "initial_window_batch": 1},
        "execution_route_policy": "PRIMARY+FALLBACK; DEFERRED preserved review-only",
        "source_writes": False,
    }
    summary_path = stage / "summary.json"
    _write_json(summary_path, summary)
    success = {
        "schema_version": "unified-matcher-pair-manifest-success/v1",
        "pairs_sha256": sha256_file(pairs_path),
        "pairs_batch1_sha256": sha256_file(batch1_path),
        "input_files_sha256": sha256_file(files_path),
        "subjects_sha256": sha256_file(subjects_path),
        "summary_sha256": sha256_file(summary_path),
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject-snapshot-dir", type=Path, required=True)
    parser.add_argument("--photo-plan-dir", type=Path, required=True)
    parser.add_argument("--render-bank-dir", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True, metavar="ID=PATH")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                subject_snapshot_dir=args.subject_snapshot_dir,
                photo_plan_dir=args.photo_plan_dir,
                render_bank_dir=args.render_bank_dir,
                output_dir=args.output_dir,
                roots={
                    key: Path(path)
                    for key, path in (value.split("=", 1) for value in args.root)
                },
                workers=args.workers,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
