"""Bounded drift refresh for exact release-manifested files.

This is not a catalog rewalk. A refresh plan may only select locations already present in
an immutable failed materialization table, captures a new exact stat manifest, and then
reads/hashes those same paths without enumerating a source directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.schema.paths import relative_path_bytes
from ecad_corpus.storage import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

REFRESH_PLAN_VERSION = "ecad-corpus.release-drift-refresh-plan/v1"
REFRESH_EXECUTION_VERSION = "ecad-corpus.release-drift-refresh-execution/v1"
COPY_BLOCK_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class DriftRefreshSummary:
    output_root: Path
    rows: int
    succeeded: int
    failed: int
    fingerprint: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(COPY_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _parquet_bytes(rows: list[dict[str, Any]]) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows), sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def _source_path(root: Path, row: dict[str, Any]) -> bytes:
    raw = relative_path_bytes(row["relative_path"], row.get("path_bytes_b64"))
    if raw.startswith(b"/") or any(part in {b"", b".", b".."} for part in raw.split(b"/")):
        raise ValueError("refresh path is not lexically contained")
    return os.path.join(os.fsencode(root), raw)


def _object_path(objects: Path, digest: str) -> Path:
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError("invalid SHA-256")
    return objects / "sha256" / digest[:2] / digest


def _matches_selection(row: dict[str, Any], selection_reason: str) -> bool:
    return selection_reason in set(row.get("selection_reasons") or [])


def build_drift_refresh_plan(
    *,
    failed_materializations: Path,
    source_roots: dict[str, Path],
    selection_reason: str,
    expected_rows: int,
    output_root: Path,
) -> DriftRefreshSummary:
    """Freeze current stats only for exact previously failed locations."""

    failed_checksum = _sha256_file(failed_materializations)
    if output_root.exists():
        success = json.loads((output_root / "success.json").read_text())
        if (
            success.get("implementation_version") == REFRESH_PLAN_VERSION
            and success.get("failed_materializations_checksum") == failed_checksum
            and success.get("selection_reason") == selection_reason
            and success.get("expected_rows") == expected_rows
        ):
            return DriftRefreshSummary(
                output_root, success["rows"], 0, 0, success["refresh_plan_fingerprint"]
            )
        raise ValueError("existing refresh plan has another input fingerprint")
    failures = [
        row
        for row in pq.read_table(failed_materializations).to_pylist()
        if row["status"] == "failed" and _matches_selection(row, selection_reason)
    ]
    failures.sort(key=lambda row: row["file_location_id"])
    if len(failures) != expected_rows:
        raise ValueError(f"refresh selection expected {expected_rows} rows, got {len(failures)}")
    rows = []
    for row in failures:
        root_id = row["logical_root_id"]
        if root_id not in source_roots:
            raise ValueError(f"refresh source root mapping missing: {root_id}")
        source = _source_path(source_roots[root_id], row)
        current = os.lstat(source)
        if not stat.S_ISREG(current.st_mode):
            raise ValueError(
                f"refresh selection is no longer a regular file: {row['file_location_id']}"
            )
        rows.append(
            {
                "file_location_id": row["file_location_id"],
                "logical_root_id": root_id,
                "relative_path": row["relative_path"],
                "path_bytes_b64": row.get("path_bytes_b64"),
                "prior_catalog_size_bytes": row["size_bytes"],
                "prior_catalog_mtime_ns": row["mtime_ns"],
                "refresh_size_bytes": current.st_size,
                "refresh_mtime_ns": current.st_mtime_ns,
                "selection_reasons": row["selection_reasons"],
                "purpose": "release_ecad_only_pro_drift_refresh_decision",
            }
        )
    fingerprint = stable_fingerprint(
        [
            (
                row["file_location_id"],
                row["refresh_size_bytes"],
                row["refresh_mtime_ns"],
            )
            for row in rows
        ],
        domain="ecad-corpus.release-drift-refresh/v1",
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    try:
        os.chmod(staging, 0o770)
        (staging / "refresh_manifest.parquet").write_bytes(_parquet_bytes(rows))
        manifest = {
            "implementation_version": REFRESH_PLAN_VERSION,
            "failed_materializations_checksum": failed_checksum,
            "selection_reason": selection_reason,
            "expected_rows": expected_rows,
            "rows": len(rows),
            "refresh_plan_fingerprint": fingerprint,
            "artifact_checksums": {
                "refresh_manifest.parquet": _sha256_file(staging / "refresh_manifest.parquet")
            },
            "safety": {
                "legacy_source_files_opened": False,
                "legacy_directories_enumerated": False,
                "source_writes": False,
                "uploads_performed": False,
                "exact_previously_manifested_locations_only": True,
            },
        }
        (staging / "success.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_root)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return DriftRefreshSummary(output_root, len(rows), 0, 0, fingerprint)


def accept_drift_refresh(
    *, refresh_execution_root: Path, delta_id: str, acceptance_reference: str, output: Path
) -> Path:
    """Persist explicit acceptance of a fully successful bounded current-content delta."""

    if not delta_id or "/" in delta_id or delta_id in {".", ".."}:
        raise ValueError("delta ID must be a safe nonempty identifier")
    success_path = refresh_execution_root / "success.json"
    decision_path = refresh_execution_root / "decision.json"
    results_path = refresh_execution_root / "refresh_results.parquet"
    execution = json.loads(success_path.read_text())
    decision = json.loads(decision_path.read_text())
    if (
        execution.get("implementation_version") != REFRESH_EXECUTION_VERSION
        or decision.get("decision") != "proposed_current_content_delta"
        or execution.get("failed") != 0
        or execution.get("succeeded") != execution.get("rows")
    ):
        raise ValueError("only a complete proposed refresh delta may be accepted")
    checksums = execution.get("artifact_checksums", {})
    if _sha256_file(results_path) != checksums.get("refresh_results.parquet"):
        raise ValueError("refresh result checksum mismatch")
    if _sha256_file(decision_path) != checksums.get("decision.json"):
        raise ValueError("refresh decision checksum mismatch")
    payload = {
        "schema_version": "ecad-corpus.release-drift-refresh-acceptance/v1",
        "status": "accepted",
        "delta_id": delta_id,
        "acceptance_reference": acceptance_reference,
        "refresh_plan_fingerprint": execution["refresh_plan_fingerprint"],
        "rows": execution["rows"],
        "refresh_execution_checksums": checksums,
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    if output.exists():
        if output.read_bytes() != encoded:
            raise ValueError("existing refresh acceptance differs")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    temporary.write_bytes(encoded)
    os.replace(temporary, output)
    return output


def _refresh_one(
    *, row: dict[str, Any], source_roots: dict[str, Path], objects_root: Path, scratch: Path
) -> dict[str, Any]:
    started = time.monotonic()
    result = {key: row[key] for key in row if key not in {"purpose"}}
    try:
        root_id = row["logical_root_id"]
        if root_id not in source_roots:
            raise ValueError(f"refresh source root mapping missing: {root_id}")
        source = _source_path(source_roots[root_id], row)
        before = os.lstat(source)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("refresh file is not regular")
        if (
            before.st_size != row["refresh_size_bytes"]
            or before.st_mtime_ns != row["refresh_mtime_ns"]
        ):
            raise ValueError("refresh stat drift after refresh plan")
        descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        scratch.mkdir(parents=True, exist_ok=True)
        temporary = scratch / f"{row['file_location_id']}.part-{os.getpid()}"
        digest = hashlib.sha256()
        try:
            opened = os.fstat(descriptor)
            if (
                not stat.S_ISREG(opened.st_mode)
                or opened.st_size != before.st_size
                or opened.st_mtime_ns != before.st_mtime_ns
            ):
                raise ValueError("refresh file changed between stat and open")
            with temporary.open("xb") as output:
                while True:
                    block = os.read(descriptor, COPY_BLOCK_BYTES)
                    if not block:
                        break
                    digest.update(block)
                    output.write(block)
                output.flush()
                os.fsync(output.fileno())
        finally:
            os.close(descriptor)
        content = digest.hexdigest()
        destination = _object_path(objects_root, content)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(destination.parent, 0o770)
        try:
            os.link(temporary, destination)
            os.chmod(destination, 0o660)
            already_present = False
        except FileExistsError:
            if _sha256_file(destination) != content:
                raise ValueError("existing refresh object content mismatch")
            already_present = True
        finally:
            temporary.unlink(missing_ok=True)
        result.update(
            {
                "status": "succeeded",
                "reason_code": "object_already_present" if already_present else "refreshed",
                "content_sha256": content,
                "object_relative_path": str(destination.relative_to(objects_root)),
                "object_size_bytes": destination.stat().st_size,
                "runtime_seconds": time.monotonic() - started,
                "detail": None,
            }
        )
    except BaseException as error:
        result.update(
            {
                "status": "failed",
                "reason_code": type(error).__name__,
                "content_sha256": None,
                "object_relative_path": None,
                "object_size_bytes": None,
                "runtime_seconds": time.monotonic() - started,
                "detail": str(error)[:1000],
            }
        )
    return result


def execute_drift_refresh(
    *, refresh_plan_root: Path, source_roots: dict[str, Path], output_root: Path, workers: int = 4
) -> DriftRefreshSummary:
    """Hash/materialize exact refresh-manifest files and produce a review decision record."""

    if workers < 1:
        raise ValueError("workers must be positive")
    plan = json.loads((refresh_plan_root / "success.json").read_text())
    if plan.get("implementation_version") != REFRESH_PLAN_VERSION:
        raise ValueError("unsupported refresh plan")
    refresh_manifest = refresh_plan_root / "refresh_manifest.parquet"
    expected = plan["artifact_checksums"]["refresh_manifest.parquet"]
    if _sha256_file(refresh_manifest) != expected:
        raise ValueError("refresh manifest checksum mismatch")
    if output_root.exists():
        success = json.loads((output_root / "success.json").read_text())
        if (
            success.get("implementation_version") == REFRESH_EXECUTION_VERSION
            and success.get("refresh_plan_fingerprint") == plan["refresh_plan_fingerprint"]
        ):
            return DriftRefreshSummary(
                output_root,
                success["rows"],
                success["succeeded"],
                success["failed"],
                plan["refresh_plan_fingerprint"],
            )
        raise ValueError("existing refresh execution has another input fingerprint")
    rows = pq.read_table(refresh_manifest).to_pylist()
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    try:
        os.chmod(staging, 0o770)
        objects = staging / "objects"
        scratch = staging / ".scratch"
        results = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _refresh_one,
                    row=row,
                    source_roots=source_roots,
                    objects_root=objects,
                    scratch=scratch,
                )
                for row in rows
            ]
            for index, future in enumerate(as_completed(futures), 1):
                results.append(future.result())
                if index % 25 == 0 or index == len(rows):
                    print(f"refreshed {index}/{len(rows)}", flush=True)
        results.sort(key=lambda row: row["file_location_id"])
        (staging / "refresh_results.parquet").write_bytes(_parquet_bytes(results))
        statuses = Counter(row["status"] for row in results)
        decision = {
            "schema_version": "ecad-corpus.release-drift-refresh-decision/v1",
            "decision": "proposed_current_content_delta"
            if statuses["failed"] == 0
            else "not_acceptable",
            "rows": len(results),
            "succeeded": statuses["succeeded"],
            "failed": statuses["failed"],
            "requires_explicit_acceptance": True,
            "acceptance_effect": (
                "a future release plan may reference this bounded current-content delta; "
                "the accepted legacy snapshot remains unchanged"
            ),
        }
        (staging / "decision.json").write_text(
            json.dumps(decision, indent=2, sort_keys=True) + "\n"
        )
        manifest = {
            "implementation_version": REFRESH_EXECUTION_VERSION,
            "refresh_plan_fingerprint": plan["refresh_plan_fingerprint"],
            "rows": len(results),
            "succeeded": statuses["succeeded"],
            "failed": statuses["failed"],
            "decision": decision,
            "artifact_checksums": {
                "refresh_results.parquet": _sha256_file(staging / "refresh_results.parquet"),
                "decision.json": _sha256_file(staging / "decision.json"),
            },
            "safety": {
                "manifest_bound_exact_file_reads": True,
                "lexical_containment_checked": True,
                "refresh_stat_checked": True,
                "content_sha256_verified": True,
                "legacy_directories_enumerated": False,
                "source_writes": False,
                "uploads_performed": False,
            },
        }
        (staging / "success.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        shutil.rmtree(scratch, ignore_errors=True)
        promote_directory(staging, output_root)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return DriftRefreshSummary(
        output_root,
        len(results),
        statuses["succeeded"],
        statuses["failed"],
        plan["refresh_plan_fingerprint"],
    )
