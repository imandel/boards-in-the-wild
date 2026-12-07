"""Reconcile the frozen photo plan with matcher renders and exact catalog inputs.

This stage never enumerates a legacy root and never opens source-file content. It reads
frozen Parquet evidence, hashes exact derived render files, and lstat-checks only the exact
photo paths named by the accepted plan/catalog join.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.winning_render_manifest import EAGLE_WINNER, KICAD_WINNER

SCHEMA_VERSION = "stage5-stage6-subject-preflight/v1"
PLAN_VERSION = "photo_candidate_plan_v1"
_VALID_ROUTES = {"PRIMARY", "FALLBACK", "DEFERRED"}
_PLAN_COLUMNS = {
    "normalized_board_id",
    "side",
    "design_id",
    "candidate_rank",
    "matcher_batch_index",
    "example_id",
    "file_location_id",
    "predicted_route",
    "predicted_label",
    "sam_max_score",
    "sam_instance_count",
    "top_boxes_xyxy_normalized",
    "top_box_scores",
    "content_media_sha256_768",
    "content_design_count",
    "design_promiscuous_3plus",
    "source_dataset",
    "source_format",
    "snapshot_id",
    "logical_root_id",
    "relative_path",
    "source_photo_path",
    "catalog_size_bytes",
    "catalog_mtime_ns",
    "legacy_file_id",
}
_SUBJECT_COLUMNS = {
    "normalized_board_id",
    "side",
    "design_id",
    "candidate_count",
    "batch_count",
    "status",
    "route_primary",
    "route_fallback",
    "route_deferred",
    "has_primary_candidate",
    "render_path",
    "render_size_bytes",
    "render_sha256",
}
_CATALOG_COLUMNS = [
    "file_location_id",
    "snapshot_id",
    "logical_root_id",
    "relative_path",
    "path_bytes_b64",
    "entry_type",
    "size_bytes",
    "mtime_ns",
    "mode",
    "stat_status",
    "content_sha256",
]
_RENDER_COLUMNS = [
    "normalized_board_id",
    "normalized_board_row_id",
    "cad_asset_id",
    "file_id",
    "design_id",
    "source_dataset",
    "source_format",
    "canonical_format",
    "side",
    "render_variant",
    "normalized_board_path",
    "success",
    "render_path",
    "render_meta_path",
    "render_size_bytes",
    "render_sha256",
    "render_hash_status",
]
_FILE_PLAN_FIELDS = (
    "snapshot_id",
    "logical_root_id",
    "relative_path",
    "source_photo_path",
    "catalog_size_bytes",
    "catalog_mtime_ns",
    "legacy_file_id",
    "content_media_sha256_768",
)


def _require_columns(path: Path, required: set[str]) -> None:
    available = set(pq.read_schema(path).names)
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_progress(
    stage: Path, *, phase: str, completed: int, total: int, started: float
) -> None:
    elapsed = time.monotonic() - started
    rate = completed / elapsed if elapsed > 0 else 0.0
    progress = {
        "schema_version": "stage5-stage6-subject-preflight-progress/v1",
        "phase": phase,
        "completed": completed,
        "total": total,
        "rate_per_second": rate,
        "elapsed_seconds": elapsed,
        "eta_seconds": (total - completed) / rate if rate > 0 else None,
    }
    temporary = stage / "progress.json.tmp"
    _write_json(temporary, progress)
    os.replace(temporary, stage / "progress.json")


def _validate_plan_artifacts(
    *, plan_path: Path, subjects_path: Path, artifact_manifest_path: Path
) -> dict[str, Any]:
    manifest = json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
    outputs = manifest.get("outputs", {})
    actual = {}
    for path in (plan_path, subjects_path):
        expected = outputs.get(path.name)
        if not expected:
            raise ValueError(f"artifact manifest has no entry for {path.name}")
        digest = sha256_file(path)
        rows = pq.ParquetFile(path).metadata.num_rows
        if digest != expected["sha256"]:
            raise ValueError(f"plan artifact hash mismatch: {path}")
        if rows != int(expected["rows"]):
            raise ValueError(f"plan artifact row-count mismatch: {path}")
        actual[path.name] = {"sha256": digest, "rows": rows}
    config_fingerprint = str(manifest.get("config_fingerprint", ""))
    if not config_fingerprint:
        raise ValueError("plan artifact manifest lacks config_fingerprint")
    return {
        "config_fingerprint": config_fingerprint,
        "artifact_manifest_sha256": sha256_file(artifact_manifest_path),
        "outputs": actual,
    }


def _index_unique_rows(
    rows: Iterable[dict[str, Any]],
    *,
    key_fields: tuple[str, ...],
    compared_fields: tuple[str, ...],
    label: str,
) -> dict[tuple[Any, ...], dict[str, Any]]:
    result: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        existing = result.get(key)
        if existing is not None and any(
            existing.get(field) != row.get(field) for field in compared_fields
        ):
            raise ValueError(f"conflicting {label} rows for {key}")
        result[key] = row
    return result


def _load_and_validate_plan(
    plan_path: Path, subjects_path: Path
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    _require_columns(plan_path, _PLAN_COLUMNS)
    _require_columns(subjects_path, _SUBJECT_COLUMNS)
    subject_rows = pq.read_table(subjects_path).to_pylist()
    subjects: dict[tuple[str, str], dict[str, Any]] = {}
    for row in subject_rows:
        key = (str(row["normalized_board_id"]), str(row["side"]))
        if key in subjects:
            raise ValueError(f"duplicate plan subject: {key}")
        if key[1] not in {"F", "B"}:
            raise ValueError(f"invalid plan subject side: {key}")
        subjects[key] = row

    ranks: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    route_counts: defaultdict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    batch_max: defaultdict[tuple[str, str], int] = defaultdict(int)
    candidate_counts: Counter[tuple[str, str]] = Counter()
    file_rows: dict[str, dict[str, Any]] = {}
    rows_seen = 0
    for batch in pq.ParquetFile(plan_path).iter_batches(batch_size=16_384):
        for row in batch.to_pylist():
            rows_seen += 1
            key = (str(row["normalized_board_id"]), str(row["side"]))
            subject = subjects.get(key)
            if subject is None:
                raise ValueError(f"candidate references absent subject: {key}")
            if row["design_id"] != subject["design_id"]:
                raise ValueError(f"candidate/subject design mismatch: {key}")
            route = str(row["predicted_route"])
            if route not in _VALID_ROUTES:
                raise ValueError(f"invalid predicted route {route!r}: {key}")
            rank = int(row["candidate_rank"])
            batch_index = int(row["matcher_batch_index"])
            if rank < 1 or batch_index != (rank - 1) // 8 + 1:
                raise ValueError(f"invalid rank/batch relation for {key}: {rank}/{batch_index}")
            ranks[key].append(rank)
            route_counts[key][route] += 1
            batch_max[key] = max(batch_max[key], batch_index)
            candidate_counts[key] += 1
            location_id = str(row["file_location_id"])
            evidence = {field: row[field] for field in _FILE_PLAN_FIELDS}
            evidence["file_location_id"] = location_id
            existing = file_rows.get(location_id)
            if existing is not None and any(
                existing[field] != evidence[field] for field in _FILE_PLAN_FIELDS
            ):
                raise ValueError(f"conflicting plan evidence for photo {location_id}")
            file_rows[location_id] = evidence

    for key, subject in subjects.items():
        expected_count = int(subject["candidate_count"])
        actual_count = int(candidate_counts[key])
        if actual_count != expected_count:
            raise ValueError(f"subject candidate count mismatch for {key}: {actual_count}/{expected_count}")
        expected_ranks = list(range(1, actual_count + 1))
        if sorted(ranks[key]) != expected_ranks:
            raise ValueError(f"candidate ranks are not dense/unique for {key}")
        actual_routes = route_counts[key]
        expected_routes = {
            "PRIMARY": int(subject["route_primary"]),
            "FALLBACK": int(subject["route_fallback"]),
            "DEFERRED": int(subject["route_deferred"]),
        }
        if dict(actual_routes) != {k: v for k, v in expected_routes.items() if v}:
            raise ValueError(f"subject route counts mismatch for {key}")
        expected_batches = (actual_count + 7) // 8
        if int(subject["batch_count"]) != expected_batches or batch_max[key] != expected_batches:
            raise ValueError(f"subject batch count mismatch for {key}")
        expected_status = "has_candidates" if actual_count else "no_candidates"
        if subject["status"] != expected_status:
            raise ValueError(f"subject status mismatch for {key}")
        if bool(subject["has_primary_candidate"]) != bool(expected_routes["PRIMARY"]):
            raise ValueError(f"subject PRIMARY flag mismatch for {key}")
    if rows_seen != sum(int(row["candidate_count"]) for row in subject_rows):
        raise ValueError("plan candidate total does not equal subject-table total")
    return subject_rows, file_rows


def _load_catalog_rows(
    *, catalog_paths: dict[str, Path], needed_location_ids: set[str]
) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for expected_root, path in sorted(catalog_paths.items()):
        _require_columns(path, set(_CATALOG_COLUMNS))
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=65_536, columns=_CATALOG_COLUMNS
        ):
            for row in batch.to_pylist():
                location_id = str(row["file_location_id"])
                if location_id not in needed_location_ids:
                    continue
                if row["logical_root_id"] != expected_root:
                    raise ValueError(f"catalog logical-root mismatch in {path}: {location_id}")
                existing = found.get(location_id)
                if existing is not None and existing != row:
                    raise ValueError(f"duplicate conflicting catalog location: {location_id}")
                found[location_id] = row
    return found


def _expected_runtime_path(root: Path, relative_path: str) -> Path | None:
    relative = PurePosixPath(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    return root.joinpath(*relative.parts)


def _preflight_photo(
    item: tuple[str, dict[str, Any]],
    *,
    catalog: dict[str, dict[str, Any]],
    roots: dict[str, Path],
) -> dict[str, Any]:
    location_id, plan = item
    result = {
        "file_location_id": location_id,
        "source_snapshot_id": str(plan["snapshot_id"]),
        "logical_root_id": str(plan["logical_root_id"]),
        "relative_path": str(plan["relative_path"]),
        "path_bytes_b64": "",
        "absolute_path_runtime": str(plan["source_photo_path"]),
        "catalog_entry_type": None,
        "catalog_size_bytes": int(plan["catalog_size_bytes"]),
        "catalog_mtime_ns": int(plan["catalog_mtime_ns"]),
        "catalog_content_sha256": "",
        "content_media_sha256_768": str(plan["content_media_sha256_768"]),
        "legacy_file_id": str(plan["legacy_file_id"]),
        "status": "failed",
        "reason_code": "unknown",
        "observed_size_bytes": None,
        "observed_mtime_ns": None,
        "purpose": "stage5_stage6_photo_candidate",
        "output_namespace": "stage5_stage6_integration_v1",
    }
    catalog_row = catalog.get(location_id)
    if catalog_row is None:
        result["reason_code"] = "absent_from_accepted_catalog"
        return result
    result.update(
        {
            "source_snapshot_id": str(catalog_row["snapshot_id"]),
            "logical_root_id": str(catalog_row["logical_root_id"]),
            "relative_path": str(catalog_row["relative_path"]),
            "path_bytes_b64": str(catalog_row["path_bytes_b64"] or ""),
            "catalog_entry_type": str(catalog_row["entry_type"]),
            "catalog_size_bytes": int(catalog_row["size_bytes"] or 0),
            "catalog_mtime_ns": int(catalog_row["mtime_ns"] or 0),
            "catalog_content_sha256": str(catalog_row["content_sha256"] or ""),
        }
    )
    comparisons = {
        "snapshot_id": catalog_row["snapshot_id"],
        "logical_root_id": catalog_row["logical_root_id"],
        "relative_path": catalog_row["relative_path"],
        "catalog_size_bytes": catalog_row["size_bytes"],
        "catalog_mtime_ns": catalog_row["mtime_ns"],
    }
    if any(plan[field] != value for field, value in comparisons.items()):
        result["reason_code"] = "plan_catalog_fingerprint_mismatch"
        return result
    if catalog_row["entry_type"] != "file" or catalog_row["stat_status"] != "ok":
        result["reason_code"] = "catalog_not_regular_ok_file"
        return result
    if catalog_row["path_bytes_b64"]:
        result["reason_code"] = "raw_path_bytes_require_specialized_opener"
        return result
    root = roots.get(str(catalog_row["logical_root_id"]))
    if root is None:
        result["reason_code"] = "unregistered_logical_root"
        return result
    expected_path = _expected_runtime_path(root, str(catalog_row["relative_path"]))
    if expected_path is None:
        result["reason_code"] = "lexical_root_escape"
        return result
    if str(expected_path) != str(plan["source_photo_path"]):
        result["reason_code"] = "runtime_path_manifest_mismatch"
        return result
    try:
        observed = os.lstat(expected_path)
    except OSError as exc:
        result["reason_code"] = f"lstat_{exc.__class__.__name__}"
        return result
    result["observed_size_bytes"] = observed.st_size
    result["observed_mtime_ns"] = observed.st_mtime_ns
    if not stat.S_ISREG(observed.st_mode):
        result["reason_code"] = "not_regular_file"
    elif observed.st_size != int(catalog_row["size_bytes"]):
        result["reason_code"] = "size_drift"
    elif observed.st_mtime_ns != int(catalog_row["mtime_ns"]):
        result["reason_code"] = "mtime_drift"
    else:
        result["status"] = "succeeded"
        result["reason_code"] = "catalog_stat_match"
    return result


def _render_indexes(
    renders_path: Path,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    _require_columns(renders_path, set(_RENDER_COLUMNS))
    rows = pq.read_table(renders_path, columns=_RENDER_COLUMNS).to_pylist()
    successful = [row for row in rows if row["success"]]
    compared = tuple(field for field in _RENDER_COLUMNS if field not in {"success"})
    base = _index_unique_rows(
        (row for row in successful if row["render_variant"] == "base"),
        key_fields=("normalized_board_id", "side"),
        compared_fields=compared,
        label="base render",
    )
    v3_base = _index_unique_rows(
        (row for row in successful if row["render_variant"] == EAGLE_WINNER),
        key_fields=("normalized_board_id", "side"),
        compared_fields=compared,
        label="v3_base render",
    )
    return base, v3_base


def _winning_render_index(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    # One normalized board may be claimed by several source CAD assets/designs. The
    # winning bank is keyed by normalized board-side and must agree only on the actual
    # registration representation; CAD provenance comes from the plan's base-render row.
    fields = (
        "canonical_format",
        "normalized_board_path",
        "render_variant",
        "render_path",
        "render_sha256",
        "render_origin",
    )
    _require_columns(path, {"normalized_board_id", "side", *fields})
    return _index_unique_rows(
        pq.read_table(path, columns=["normalized_board_id", "side", *fields]).to_pylist(),
        key_fields=("normalized_board_id", "side"),
        compared_fields=fields,
        label="winning render",
    )


def _prepare_subject_rows(
    *,
    plan_subjects: list[dict[str, Any]],
    base: dict[tuple[str, str], dict[str, Any]],
    v3_base: dict[tuple[str, str], dict[str, Any]],
    existing_winners: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    output = []
    for subject in sorted(
        plan_subjects, key=lambda row: (row["normalized_board_id"], row["side"])
    ):
        key = (str(subject["normalized_board_id"]), str(subject["side"]))
        base_row = base.get(key)
        row = {
            **subject,
            "board_group_id": key[0],
            "board_side_group_id": f"{key[0]}:{key[1]}",
            "plan_version": PLAN_VERSION,
            "required_for_matching": int(subject["candidate_count"]) > 0,
            "base_subject_status": "missing_base_render",
            "normalized_board_row_id": "",
            "cad_asset_id": "",
            "cad_file_id_legacy": "",
            "normalized_board_path": "",
            "canonical_format": "",
            "base_render_meta_path": "",
            "base_render_path_catalog": "",
            "base_render_sha256_catalog": "",
            "registration_recipe": "",
            "registration_render_path": "",
            "registration_render_sha256": "",
            "registration_render_origin": "",
            "registration_render_content_status": "not_applicable",
            "registration_status": "blocked_missing_base_render",
        }
        if base_row is None:
            output.append(row)
            continue
        row.update(
            {
                "normalized_board_row_id": str(base_row["normalized_board_row_id"] or ""),
                "cad_asset_id": str(base_row["cad_asset_id"] or ""),
                "cad_file_id_legacy": str(base_row["file_id"] or ""),
                "normalized_board_path": str(base_row["normalized_board_path"] or ""),
                "canonical_format": str(base_row["canonical_format"] or ""),
                "base_render_meta_path": str(base_row["render_meta_path"] or ""),
                "base_render_path_catalog": str(base_row["render_path"] or ""),
                "base_render_sha256_catalog": str(base_row["render_sha256"] or ""),
            }
        )
        plan_matches_base = (
            subject["render_path"] == base_row["render_path"]
            and subject["render_sha256"] == base_row["render_sha256"]
            and int(subject["render_size_bytes"]) == int(base_row["render_size_bytes"])
            and subject["design_id"] == base_row["design_id"]
        )
        if not plan_matches_base:
            row["base_subject_status"] = "plan_base_render_mismatch"
            row["registration_status"] = "blocked_plan_base_render_mismatch"
            output.append(row)
            continue
        row["base_subject_status"] = "plan_base_render_match"
        canonical_format = row["canonical_format"]
        if canonical_format == "eagle_brd":
            render = v3_base.get(key)
            if render is None:
                row["registration_status"] = "blocked_missing_eagle_v3_base"
            else:
                row.update(
                    {
                        "registration_recipe": EAGLE_WINNER,
                        "registration_render_path": str(render["render_path"]),
                        "registration_render_sha256": str(render["render_sha256"]),
                        "registration_render_origin": "renders_v0_v3_base",
                        "registration_render_content_status": "pending",
                        "registration_status": "ready_eagle_v3_base",
                    }
                )
        elif canonical_format == "kicad_pcb":
            render = existing_winners.get(key)
            if render is not None and render["render_variant"] == KICAD_WINNER:
                row.update(
                    {
                        "registration_recipe": KICAD_WINNER,
                        "registration_render_path": str(render["render_path"]),
                        "registration_render_sha256": str(render["render_sha256"]),
                        "registration_render_origin": str(render["render_origin"]),
                        "registration_render_content_status": "pending",
                        "registration_status": "ready_existing_kicad_winner",
                    }
                )
            else:
                row.update(
                    {
                        "registration_recipe": KICAD_WINNER,
                        "registration_render_origin": "derivation_required",
                        "registration_status": "derivation_required_kicad_winner",
                    }
                )
        else:
            row["registration_status"] = "blocked_unsupported_canonical_format"
        output.append(row)
    return output


def _verify_render(row: dict[str, Any]) -> tuple[str, str, str]:
    path = Path(row["registration_render_path"])
    try:
        observed = os.lstat(path)
        if not stat.S_ISREG(observed.st_mode):
            return row["board_side_group_id"], "not_regular_file", ""
        actual = sha256_file(path)
    except OSError as exc:
        return row["board_side_group_id"], f"read_{exc.__class__.__name__}", ""
    expected = row["registration_render_sha256"]
    return (
        row["board_side_group_id"],
        "sha256_match" if actual == expected else "sha256_mismatch",
        actual,
    )


def _evaluation_rows(rows_path: Path, decisions_path: Path) -> list[dict[str, Any]]:
    rows = pq.read_table(rows_path).to_pylist()
    decisions = pq.read_table(decisions_path).to_pylist()
    latest: dict[str, dict[str, Any]] = {}
    for decision in decisions:
        subject_id = str(decision["subject_id"])
        key = (
            int(decision["revision"]),
            str(decision["created_at"]),
            str(decision["decision_id"]),
        )
        current = latest.get(subject_id)
        if current is None or key > (
            int(current["revision"]),
            str(current["created_at"]),
            str(current["decision_id"]),
        ):
            latest[subject_id] = decision
    output = []
    for row in sorted(rows, key=lambda value: value["subject_id"]):
        decision = latest.get(str(row["subject_id"]))
        output.append(
            {
                **row,
                "decision_status": "present" if decision else "missing",
                "review_label": str(decision["label"]) if decision else "",
                "decision_id": str(decision["decision_id"]) if decision else "",
                "decision_revision": int(decision["revision"]) if decision else None,
                "decision_created_at": str(decision["created_at"]) if decision else "",
                "decision_comment": str(decision["comment"] or "") if decision else "",
            }
        )
    extra = set(latest) - {str(row["subject_id"]) for row in rows}
    if extra:
        raise ValueError(f"evaluation decisions contain {len(extra)} unknown subjects")
    return output


def _input_evidence(
    *,
    plan_path: Path,
    subjects_path: Path,
    artifact_manifest_path: Path,
    renders_path: Path,
    existing_winning_pairs_path: Path,
    catalog_paths: dict[str, Path],
    roots: dict[str, Path],
    evaluation_rows_path: Path,
    evaluation_decisions_path: Path,
) -> dict[str, Any]:
    inputs = {
        "plan_sha256": sha256_file(plan_path),
        "subjects_sha256": sha256_file(subjects_path),
        "artifact_manifest_sha256": sha256_file(artifact_manifest_path),
        "renders_sha256": sha256_file(renders_path),
        "existing_winning_pairs_sha256": sha256_file(existing_winning_pairs_path),
        "catalog_sha256": {
            key: sha256_file(path) for key, path in sorted(catalog_paths.items())
        },
        "evaluation_rows_sha256": sha256_file(evaluation_rows_path),
        "evaluation_decisions_sha256": sha256_file(evaluation_decisions_path),
    }
    identity = {
        "schema_version": SCHEMA_VERSION,
        "inputs": inputs,
        "registered_roots": {key: str(path) for key, path in sorted(roots.items())},
    }
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {**identity, "request_fingerprint": fingerprint}


def _completed_result(output_dir: Path, request_fingerprint: str) -> dict[str, Any]:
    success_path = output_dir / "success.json"
    summary_path = output_dir / "summary.json"
    if not success_path.is_file() or not summary_path.is_file():
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if sha256_file(summary_path) != success["summary_sha256"]:
        raise ValueError(f"completed output summary checksum mismatch: {output_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("request_fingerprint") != request_fingerprint:
        raise FileExistsError(f"completed output belongs to different inputs: {output_dir}")
    for name, key in (
        ("subjects.parquet", "subjects_sha256"),
        ("input_files.parquet", "input_files_sha256"),
        ("evaluation_subjects.parquet", "evaluation_subjects_sha256"),
    ):
        if sha256_file(output_dir / name) != success[key]:
            raise ValueError(f"completed output checksum mismatch: {output_dir / name}")
    return success


def build(
    *,
    plan_path: Path,
    subjects_path: Path,
    artifact_manifest_path: Path,
    renders_path: Path,
    existing_winning_pairs_path: Path,
    catalog_paths: dict[str, Path],
    roots: dict[str, Path],
    evaluation_rows_path: Path,
    evaluation_decisions_path: Path,
    output_dir: Path,
    workers: int = 16,
) -> dict[str, Any]:
    """Create an immutable reconciliation/preflight report."""

    if set(catalog_paths) != set(roots):
        raise ValueError("catalog paths and registered roots must have identical logical IDs")
    if workers < 1:
        raise ValueError("workers must be positive")

    started = time.monotonic()
    plan_artifacts = _validate_plan_artifacts(
        plan_path=plan_path,
        subjects_path=subjects_path,
        artifact_manifest_path=artifact_manifest_path,
    )
    request = _input_evidence(
        plan_path=plan_path,
        subjects_path=subjects_path,
        artifact_manifest_path=artifact_manifest_path,
        renders_path=renders_path,
        existing_winning_pairs_path=existing_winning_pairs_path,
        catalog_paths=catalog_paths,
        roots=roots,
        evaluation_rows_path=evaluation_rows_path,
        evaluation_decisions_path=evaluation_decisions_path,
    )
    if output_dir.exists():
        return _completed_result(output_dir, request["request_fingerprint"])
    plan_subjects, file_plan_rows = _load_and_validate_plan(plan_path, subjects_path)
    base, v3_base = _render_indexes(renders_path)
    existing_winners = _winning_render_index(existing_winning_pairs_path)
    subject_rows = _prepare_subject_rows(
        plan_subjects=plan_subjects,
        base=base,
        v3_base=v3_base,
        existing_winners=existing_winners,
    )
    catalog = _load_catalog_rows(
        catalog_paths=catalog_paths, needed_location_ids=set(file_plan_rows)
    )
    evaluation = _evaluation_rows(evaluation_rows_path, evaluation_decisions_path)

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    phase_started = time.monotonic()
    photo_items = sorted(file_plan_rows.items())
    photo_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        iterator = executor.map(
            lambda item: _preflight_photo(item, catalog=catalog, roots=roots), photo_items
        )
        for index, row in enumerate(iterator, 1):
            photo_rows.append(row)
            if index % 5_000 == 0 or index == len(photo_items):
                _write_progress(
                    stage,
                    phase="exact_photo_stat_preflight",
                    completed=index,
                    total=len(photo_items),
                    started=phase_started,
                )
                print(
                    f"photo preflight {index}/{len(photo_items)}",
                    file=sys.stderr,
                    flush=True,
                )

    ready_render_rows = [
        row
        for row in subject_rows
        if row["registration_render_content_status"] == "pending"
    ]
    render_results = {}
    phase_started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, result in enumerate(executor.map(_verify_render, ready_render_rows), 1):
            render_results[result[0]] = result
            if index % 1_000 == 0 or index == len(ready_render_rows):
                _write_progress(
                    stage,
                    phase="registration_render_hash_preflight",
                    completed=index,
                    total=len(ready_render_rows),
                    started=phase_started,
                )
                print(
                    f"render preflight {index}/{len(ready_render_rows)}",
                    file=sys.stderr,
                    flush=True,
                )
    for row in subject_rows:
        result = render_results.get(row["board_side_group_id"])
        if result is None:
            continue
        row["registration_render_content_status"] = result[1]
        row["observed_registration_render_sha256"] = result[2]
        if result[1] != "sha256_match":
            row["registration_status"] = "blocked_registration_render_content_failure"
    for row in subject_rows:
        row.setdefault("observed_registration_render_sha256", "")

    subject_rows.sort(key=lambda row: row["board_side_group_id"])
    photo_rows.sort(key=lambda row: row["file_location_id"])
    evaluation.sort(key=lambda row: row["subject_id"])
    subjects_output = stage / "subjects.parquet"
    files_output = stage / "input_files.parquet"
    evaluation_output = stage / "evaluation_subjects.parquet"
    pq.write_table(pa.Table.from_pylist(subject_rows), subjects_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(photo_rows), files_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(evaluation), evaluation_output, compression="zstd")

    candidate_subjects = [row for row in subject_rows if row["required_for_matching"]]
    blocked_candidate_subjects = [
        row for row in candidate_subjects if not row["registration_status"].startswith("ready_")
    ]
    failed_photos = [row for row in photo_rows if row["status"] != "succeeded"]
    missing_evaluation = [row for row in evaluation if row["decision_status"] != "present"]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "plan_version": PLAN_VERSION,
        "plan_config_fingerprint": plan_artifacts["config_fingerprint"],
        "ready_for_translation": not blocked_candidate_subjects
        and not failed_photos
        and not missing_evaluation,
        "subjects": {
            "total": len(subject_rows),
            "with_candidates": len(candidate_subjects),
            "without_candidates": len(subject_rows) - len(candidate_subjects),
            "by_canonical_format": dict(
                sorted(Counter(row["canonical_format"] for row in subject_rows).items())
            ),
            "registration_status_all": dict(
                sorted(Counter(row["registration_status"] for row in subject_rows).items())
            ),
            "registration_status_with_candidates": dict(
                sorted(Counter(row["registration_status"] for row in candidate_subjects).items())
            ),
            "candidate_pairs_by_registration_status": dict(
                sorted(
                    Counter(
                        {
                            status: sum(
                                int(row["candidate_count"])
                                for row in candidate_subjects
                                if row["registration_status"] == status
                            )
                            for status in {row["registration_status"] for row in candidate_subjects}
                        }
                    ).items()
                )
            ),
            "existing_winning_bank_subjects": len(existing_winners),
            "blocked_candidate_subjects": len(blocked_candidate_subjects),
        },
        "photos": {
            "unique": len(photo_rows),
            "succeeded": len(photo_rows) - len(failed_photos),
            "failed": len(failed_photos),
            "reason_counts": dict(sorted(Counter(row["reason_code"] for row in photo_rows).items())),
            "catalog_locations_found": len(catalog),
        },
        "evaluation_seed": {
            "subjects": len(evaluation),
            "decisions_present": len(evaluation) - len(missing_evaluation),
            "decisions_missing": len(missing_evaluation),
            "label_counts": dict(sorted(Counter(row["review_label"] for row in evaluation).items())),
        },
        "inputs": request["inputs"],
        "registered_roots": request["registered_roots"],
        "request_fingerprint": request["request_fingerprint"],
        "safety": {
            "directory_enumeration": False,
            "legacy_file_content_read": False,
            "exact_manifested_photo_lstat_only": True,
            "derived_render_content_hashed": True,
            "source_writes": False,
        },
        "runtime_seconds": time.monotonic() - started,
    }
    summary_output = stage / "summary.json"
    _write_json(summary_output, summary)
    success = {
        "schema_version": "stage5-stage6-subject-preflight-success/v1",
        "subjects_sha256": sha256_file(subjects_output),
        "input_files_sha256": sha256_file(files_output),
        "evaluation_subjects_sha256": sha256_file(evaluation_output),
        "summary_sha256": sha256_file(summary_output),
        "ready_for_translation": summary["ready_for_translation"],
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def _parse_pairs(values: list[str]) -> dict[str, Path]:
    return {key: Path(path) for key, path in (value.split("=", 1) for value in values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--subjects", type=Path, required=True)
    parser.add_argument("--artifact-manifest", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--existing-winning-pairs", type=Path, required=True)
    parser.add_argument("--catalog", action="append", required=True, metavar="ROOT=PATH")
    parser.add_argument("--root", action="append", required=True, metavar="ROOT=PATH")
    parser.add_argument("--evaluation-rows", type=Path, required=True)
    parser.add_argument("--evaluation-decisions", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                plan_path=args.plan,
                subjects_path=args.subjects,
                artifact_manifest_path=args.artifact_manifest,
                renders_path=args.renders,
                existing_winning_pairs_path=args.existing_winning_pairs,
                catalog_paths=_parse_pairs(args.catalog),
                roots=_parse_pairs(args.root),
                evaluation_rows_path=args.evaluation_rows,
                evaluation_decisions_path=args.evaluation_decisions,
                output_dir=args.output_dir,
                workers=args.workers,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
