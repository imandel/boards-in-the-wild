"""Validate release dry-run artifacts and emit compact Git-trackable receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ecad_corpus.storage import atomic_write_bytes

from .planning import RELEASE_PLAN_VERSION

RELEASE_PLAN_RECEIPT_VERSION = "ecad-corpus.release-plan-receipt/v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_release_plan(plan_root: Path) -> dict[str, Any]:
    success = plan_root / "success.json"
    if not success.is_file():
        raise ValueError(f"release plan lacks success manifest: {plan_root}")
    manifest = json.loads(success.read_text())
    if manifest.get("implementation_version") != RELEASE_PLAN_VERSION:
        raise ValueError("release plan implementation version is unsupported")
    if manifest.get("dry_run") is not True:
        raise ValueError("release plan is not marked as a dry run")
    for name, expected in manifest.get("artifact_checksums", {}).items():
        path = plan_root / name
        if not path.is_file() or _sha256_file(path) != expected:
            raise ValueError(f"release plan artifact checksum mismatch: {name}")
    row_expectations = {
        "board_candidates.parquet": manifest["board_candidates"],
        "raw_assets.parquet": manifest["raw_assets"],
        "normalized_objects.parquet": manifest["normalized_objects"],
        "canonical_objects.parquet": manifest["canonical_objects"],
        "source_record_scope.parquet": manifest["source_records"],
        "project_groups.parquet": manifest["project_groups"],
    }
    for name, expected in row_expectations.items():
        rows = pq.read_metadata(plan_root / name).num_rows
        if rows != expected:
            raise ValueError(f"release plan row count mismatch for {name}: {rows}/{expected}")
    candidates = pq.read_table(
        plan_root / "board_candidates.parquet",
        columns=["normalization_input_id", "file_location_id", "effective_status"],
    ).to_pylist()
    if len({row["normalization_input_id"] for row in candidates}) != len(candidates):
        raise ValueError("release plan contains duplicate normalization input IDs")
    if len({row["file_location_id"] for row in candidates}) != len(candidates):
        raise ValueError("release plan contains duplicate board candidate locations")
    normalized = pq.read_table(
        plan_root / "normalized_objects.parquet",
        columns=["normalized_sha256", "object_key", "size_bytes"],
    ).to_pylist()
    if len({row["normalized_sha256"] for row in normalized}) != len(normalized):
        raise ValueError("release plan contains duplicate normalized object hashes")
    for row in normalized:
        if (
            not row["object_key"]
            or ".." in row["object_key"].split("/")
            or int(row["size_bytes"]) < 0
        ):
            raise ValueError("release plan contains an invalid normalized object")
    safety = manifest.get("safety", {})
    if any(
        safety.get(field) is not False
        for field in (
            "legacy_source_files_opened",
            "legacy_directories_enumerated",
            "source_writes",
            "uploads_performed",
        )
    ):
        raise ValueError("release dry run safety declaration is incomplete")
    return {
        "valid": True,
        "release_id": manifest["release_id"],
        "plan_fingerprint": manifest["plan_fingerprint"],
        "artifact_checksums_valid": True,
        "row_counts_valid": True,
        "object_keys_valid": True,
        "dry_run_safety_valid": True,
    }


def write_release_plan_receipt(*, plan_root: Path, output: Path) -> Path:
    validate_release_plan(plan_root)
    manifest = json.loads((plan_root / "success.json").read_text())
    receipt = {
        "schema_version": RELEASE_PLAN_RECEIPT_VERSION,
        "release_id": manifest["release_id"],
        "snapshot_id": manifest["snapshot_id"],
        "normalization_version_id": manifest["normalization_version_id"],
        "plan_fingerprint": manifest["plan_fingerprint"],
        "spec_checksum": manifest["spec_checksum"],
        "input_checksums": manifest["input_checksums"],
        "artifact_checksums": manifest["artifact_checksums"],
        "board_candidates": manifest["board_candidates"],
        "processed_candidate_locations": manifest["processed_candidate_locations"],
        "unattempted_candidate_locations": manifest["unattempted_candidate_locations"],
        "candidate_status_counts": manifest["candidate_status_counts"],
        "effective_materialized_candidate_locations": manifest["effective_materializations"],
        "normalized_objects": manifest["normalized_objects"],
        "raw_assets": manifest["raw_assets"],
        "raw_bytes_upper_bound": manifest["raw_bytes_upper_bound"],
        "raw_asset_role_counts": manifest["raw_asset_role_counts"],
        "raw_asset_role_bytes": manifest["raw_asset_role_bytes"],
        "source_scoped_assets_excluded_by_policy": manifest[
            "source_scoped_assets_excluded_by_policy"
        ],
        "asset_policy": manifest["asset_policy"],
        "unresolved_raw_hashes": manifest["unresolved_raw_hashes"],
        "known_objects": manifest["known_objects"],
        "known_bytes": manifest["known_bytes"],
        "source_records": manifest["source_records"],
        "project_groups": manifest["project_groups"],
        "bundle_counts": manifest["bundle_counts"],
        "publish_target": manifest["publish_target"],
        "publish_ready": manifest["publish_ready"],
        "publish_blockers": manifest["publish_blockers"],
        "dry_run": True,
    }
    payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    if output.exists():
        if output.read_bytes() != payload:
            raise ValueError(f"existing release receipt differs: {output}")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(output, payload)
    return output
