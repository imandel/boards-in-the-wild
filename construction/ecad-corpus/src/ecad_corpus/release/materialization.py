"""Manifest-bound raw ECAD asset materialization for a frozen release plan.

This stage is deliberately unable to discover source files: it consumes the exact
``raw_assets.parquet`` rows emitted by a validated release plan. Each worker validates
lexical containment and catalog stat fingerprints, streams one regular file to SHA-256,
and atomically installs a content-addressed project object.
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

from .validation import validate_release_plan

MATERIALIZATION_PLAN_VERSION = "ecad-corpus.release-materialization-plan/v1"
MATERIALIZATION_SHARD_VERSION = "ecad-corpus.release-materialization-shard/v1"
MATERIALIZATION_MERGE_VERSION = "ecad-corpus.release-materialization-merge/v1"
DEFAULT_SHARD_COUNT = 128
COPY_BLOCK_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class MaterializationPlanSummary:
    output_root: Path
    rows: int
    shards: int
    estimated_bytes: int
    fingerprint: str


@dataclass(frozen=True, slots=True)
class MaterializationShardSummary:
    output_root: Path
    shard_id: int
    rows: int
    succeeded: int
    failed: int
    bytes_read: int
    skipped_existing: bool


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


def _safe_object_path(objects_root: Path, digest: str) -> Path:
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"invalid SHA-256 digest: {digest!r}")
    return objects_root / "sha256" / digest[:2] / digest


def _lexical_source_path(root: Path, row: dict[str, Any]) -> bytes:
    raw = relative_path_bytes(row["relative_path"], row.get("path_bytes_b64"))
    if raw.startswith(b"/") or any(part in {b"", b".", b".."} for part in raw.split(b"/")):
        raise ValueError("release manifest path is not lexically contained")
    return os.path.join(os.fsencode(root), raw)


def _check_stat(value: os.stat_result, row: dict[str, Any], *, phase: str) -> None:
    if not stat.S_ISREG(value.st_mode):
        raise ValueError(f"manifested source is not a regular file during {phase}")
    if value.st_size != int(row["size_bytes"]) or value.st_mtime_ns != int(row["mtime_ns"]):
        raise ValueError(f"manifested source stat drift during {phase}")


def _install_object(temporary: Path, destination: Path, digest: str) -> tuple[bool, int]:
    """Install without replacing any existing content-addressed object."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(destination.parent, 0o770)
    try:
        os.link(temporary, destination)
        os.chmod(destination, 0o660)
        return False, temporary.stat().st_size
    except FileExistsError:
        if _sha256_file(destination) != digest:
            raise ValueError(f"existing object has incorrect content: {destination}")
        return True, destination.stat().st_size
    finally:
        temporary.unlink(missing_ok=True)


def _materialize_one(
    *,
    row: dict[str, Any],
    source_roots: dict[str, Path],
    objects_root: Path,
    scratch_root: Path,
) -> dict[str, Any]:
    started = time.monotonic()
    result = {
        "file_location_id": row["file_location_id"],
        "logical_root_id": row["logical_root_id"],
        "relative_path": row["relative_path"],
        "path_bytes_b64": row.get("path_bytes_b64"),
        "size_bytes": int(row["size_bytes"]),
        "mtime_ns": int(row["mtime_ns"]),
        "expected_content_sha256": row.get("content_sha256"),
        "selection_reasons": row["selection_reasons"],
    }
    try:
        root_id = row["logical_root_id"]
        if root_id not in source_roots:
            raise ValueError(f"source root mapping is missing: {root_id}")
        source = _lexical_source_path(source_roots[root_id], row)
        before = os.lstat(source)
        _check_stat(before, row, phase="lstat")
        scratch_root.mkdir(parents=True, exist_ok=True)
        temporary = scratch_root / f"{row['file_location_id']}.part-{os.getpid()}"
        digest = hashlib.sha256()
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(source, flags)
        try:
            opened = os.fstat(descriptor)
            _check_stat(opened, row, phase="open")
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
        expected = row.get("content_sha256")
        if expected and expected != content:
            temporary.unlink(missing_ok=True)
            raise ValueError("source SHA-256 differs from already-known content identity")
        object_path = _safe_object_path(objects_root, content)
        already_present, installed_size = _install_object(temporary, object_path, content)
        result.update(
            {
                "status": "succeeded",
                "reason_code": "object_already_present" if already_present else "materialized",
                "content_sha256": content,
                "object_relative_path": str(object_path.relative_to(objects_root)),
                "object_size_bytes": installed_size,
                "object_key": f"objects/sha256/{content[:2]}/{content}",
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
                "object_key": None,
                "runtime_seconds": time.monotonic() - started,
                "detail": str(error)[:1000],
            }
        )
    return result


def build_materialization_plan(
    *,
    release_plan_root: Path,
    output_root: Path,
    shard_count: int = DEFAULT_SHARD_COUNT,
) -> MaterializationPlanSummary:
    """Create deterministic size-balanced shards without opening any raw source asset."""

    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    validate_release_plan(release_plan_root)
    release_success = json.loads((release_plan_root / "success.json").read_text())
    raw_path = release_plan_root / "raw_assets.parquet"
    raw_checksum = _sha256_file(raw_path)
    release_fingerprint = release_success["plan_fingerprint"]
    if output_root.exists():
        success_path = output_root / "success.json"
        if not success_path.is_file():
            raise ValueError(f"existing materialization plan lacks success manifest: {output_root}")
        existing = json.loads(success_path.read_text())
        if (
            existing.get("implementation_version") != MATERIALIZATION_PLAN_VERSION
            or existing.get("release_plan_fingerprint") != release_fingerprint
            or existing.get("raw_assets_checksum") != raw_checksum
            or existing.get("shards") != shard_count
        ):
            raise ValueError("existing materialization plan has another input fingerprint")
        return MaterializationPlanSummary(
            output_root,
            existing["rows"],
            existing["shards"],
            existing["estimated_bytes"],
            existing["materialization_plan_fingerprint"],
        )
    rows = pq.read_table(raw_path).to_pylist()
    if len(rows) != release_success["raw_assets"]:
        raise ValueError("release raw asset count does not match success manifest")
    if len({row["file_location_id"] for row in rows}) != len(rows):
        raise ValueError("release raw assets contain duplicate locations")
    # Longest-processing-time greedy bin packing gives bounded metadata/I/O work without
    # reading content and is deterministic on ties.
    assigned: list[list[dict[str, Any]]] = [[] for _ in range(shard_count)]
    loads = [0] * shard_count
    for row in sorted(
        rows, key=lambda value: (-int(value["size_bytes"]), value["file_location_id"])
    ):
        target = min(range(shard_count), key=lambda index: (loads[index], index))
        assigned[target].append(row)
        loads[target] += int(row["size_bytes"])
    shards = []
    for shard_id, subset in enumerate(assigned):
        subset.sort(key=lambda value: value["file_location_id"])
        shards.append(
            {
                "shard_id": shard_id,
                "rows": len(subset),
                "estimated_bytes": loads[shard_id],
                "input_fingerprint": stable_fingerprint(
                    [
                        (
                            row["file_location_id"],
                            row["size_bytes"],
                            row["mtime_ns"],
                            row.get("content_sha256"),
                        )
                        for row in subset
                    ],
                    domain="ecad-corpus.release-materialization-shard/v1",
                ),
            }
        )
    fingerprint = stable_fingerprint(
        {
            "implementation": MATERIALIZATION_PLAN_VERSION,
            "release_plan_fingerprint": release_fingerprint,
            "raw_assets_checksum": raw_checksum,
            "shards": [(row["shard_id"], row["input_fingerprint"]) for row in shards],
        },
        domain="ecad-corpus.release-materialization-plan/v1",
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    try:
        os.chmod(staging, 0o770)
        for shard_id, subset in enumerate(assigned):
            (staging / f"shard_{shard_id:04d}.parquet").write_bytes(_parquet_bytes(subset))
        (staging / "shards.parquet").write_bytes(_parquet_bytes(shards))
        artifacts = {"shards.parquet": _sha256_file(staging / "shards.parquet")}
        artifacts.update(
            {
                f"shard_{shard_id:04d}.parquet": _sha256_file(
                    staging / f"shard_{shard_id:04d}.parquet"
                )
                for shard_id in range(shard_count)
            }
        )
        manifest = {
            "implementation_version": MATERIALIZATION_PLAN_VERSION,
            "release_plan_fingerprint": release_fingerprint,
            "raw_assets_checksum": raw_checksum,
            "materialization_plan_fingerprint": fingerprint,
            "rows": len(rows),
            "shards": shard_count,
            "estimated_bytes": sum(loads),
            "minimum_shard_bytes": min(loads),
            "maximum_shard_bytes": max(loads),
            "artifact_checksums": artifacts,
            "safety": {
                "legacy_source_files_opened": False,
                "legacy_directories_enumerated": False,
                "uploads_performed": False,
                "source_writes": False,
            },
        }
        (staging / "success.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_root)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return MaterializationPlanSummary(output_root, len(rows), shard_count, sum(loads), fingerprint)


def materialize_release_shard(
    *,
    materialization_plan_root: Path,
    output_root: Path,
    source_roots: dict[str, Path],
    shard_id: int,
    workers: int = 4,
) -> MaterializationShardSummary:
    """Materialize exactly one planned shard, preserving every terminal row."""

    if workers < 1:
        raise ValueError("workers must be positive")
    manifest = json.loads((materialization_plan_root / "success.json").read_text())
    if manifest.get("implementation_version") != MATERIALIZATION_PLAN_VERSION:
        raise ValueError("materialization plan has unsupported implementation version")
    if shard_id < 0 or shard_id >= int(manifest["shards"]):
        raise ValueError(f"invalid materialization shard: {shard_id}")
    shard_path = materialization_plan_root / f"shard_{shard_id:04d}.parquet"
    expected = manifest["artifact_checksums"].get(shard_path.name)
    if not expected or _sha256_file(shard_path) != expected:
        raise ValueError("materialization plan shard checksum mismatch")
    rows = pq.read_table(shard_path).to_pylist()
    destination = output_root / "shards" / f"{shard_id:04d}"
    if destination.exists():
        success_path = destination / "success.json"
        if not success_path.is_file():
            raise ValueError(
                f"existing materialization shard lacks success manifest: {destination}"
            )
        existing = json.loads(success_path.read_text())
        if (
            existing.get("implementation_version") != MATERIALIZATION_SHARD_VERSION
            or existing.get("input_checksum") != expected
            or existing.get("materialization_plan_fingerprint")
            != manifest["materialization_plan_fingerprint"]
        ):
            raise ValueError("existing materialization shard has another input fingerprint")
        return MaterializationShardSummary(
            destination,
            shard_id,
            existing["rows"],
            existing["succeeded"],
            existing["failed"],
            existing["bytes_read"],
            True,
        )
    output_root.mkdir(parents=True, exist_ok=True)
    os.chmod(output_root, 0o770)
    objects_root = output_root / "objects"
    scratch = output_root / ".scratch" / f"shard-{shard_id:04d}"
    scratch.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                _materialize_one,
                row=row,
                source_roots=source_roots,
                objects_root=objects_root,
                scratch_root=scratch,
            )
            for row in rows
        ]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 50 == 0 or index == len(rows):
                succeeded = sum(item["status"] == "succeeded" for item in results)
                print(f"materialized {index}/{len(rows)} succeeded={succeeded}", flush=True)
    results.sort(key=lambda row: row["file_location_id"])
    staging = create_staging_directory(destination)
    os.chmod(staging, 0o770)
    try:
        (staging / "materializations.parquet").write_bytes(_parquet_bytes(results))
        statuses = Counter(row["status"] for row in results)
        reasons = Counter(row["reason_code"] for row in results)
        summary = {
            "implementation_version": MATERIALIZATION_SHARD_VERSION,
            "materialization_plan_fingerprint": manifest["materialization_plan_fingerprint"],
            "input_checksum": expected,
            "shard_id": shard_id,
            "rows": len(results),
            "succeeded": statuses["succeeded"],
            "failed": statuses["failed"],
            "bytes_read": sum(row["size_bytes"] for row in results if row["status"] == "succeeded"),
            "counts_by_reason": dict(sorted(reasons.items())),
            "runtime_seconds": time.monotonic() - started,
            "workers": workers,
            "artifact_checksums": {
                "materializations.parquet": _sha256_file(staging / "materializations.parquet")
            },
            "safety": {
                "manifest_bound_exact_file_reads": True,
                "lexical_containment_checked": True,
                "catalog_stat_checked": True,
                "source_content_sha256_verified": True,
                "legacy_directories_enumerated": False,
                "source_writes": False,
                "uploads_performed": False,
            },
        }
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
    except BaseException:
        discard_staging_directory(staging)
        raise
    shutil.rmtree(scratch, ignore_errors=True)
    return MaterializationShardSummary(
        destination,
        shard_id,
        len(results),
        statuses["succeeded"],
        statuses["failed"],
        sum(row["size_bytes"] for row in results if row["status"] == "succeeded"),
        False,
    )


def merge_materializations(*, materialization_plan_root: Path, output_root: Path) -> Path:
    """Merge planned shards deterministically without discovering output directories."""

    manifest = json.loads((materialization_plan_root / "success.json").read_text())
    if manifest.get("implementation_version") != MATERIALIZATION_PLAN_VERSION:
        raise ValueError("materialization plan has unsupported implementation version")
    destination = output_root / "merged"
    if destination.exists():
        success = json.loads((destination / "success.json").read_text())
        if (
            success.get("implementation_version") == MATERIALIZATION_MERGE_VERSION
            and success.get("materialization_plan_fingerprint")
            == manifest["materialization_plan_fingerprint"]
        ):
            return destination
        raise ValueError("existing materialization merge has another input fingerprint")
    merged_rows = []
    shard_checksums = {}
    for shard_id in range(int(manifest["shards"])):
        shard = output_root / "shards" / f"{shard_id:04d}"
        success_path = shard / "success.json"
        if not success_path.is_file():
            raise ValueError(f"materialization shard is incomplete: {shard_id}")
        shard_success = json.loads(success_path.read_text())
        if (
            shard_success.get("implementation_version") != MATERIALIZATION_SHARD_VERSION
            or shard_success.get("materialization_plan_fingerprint")
            != manifest["materialization_plan_fingerprint"]
        ):
            raise ValueError(f"materialization shard fingerprint mismatch: {shard_id}")
        records = shard / "materializations.parquet"
        expected = shard_success["artifact_checksums"]["materializations.parquet"]
        if _sha256_file(records) != expected:
            raise ValueError(f"materialization shard checksum mismatch: {shard_id}")
        shard_checksums[str(shard_id)] = expected
        merged_rows.extend(pq.read_table(records).to_pylist())
    merged_rows.sort(key=lambda row: row["file_location_id"])
    if len(merged_rows) != int(manifest["rows"]):
        raise ValueError("merged materialization row count differs from plan")
    if len({row["file_location_id"] for row in merged_rows}) != len(merged_rows):
        raise ValueError("merged materialization contains duplicate file locations")
    objects: dict[str, dict[str, Any]] = {}
    for row in merged_rows:
        if row["status"] != "succeeded":
            continue
        digest = row["content_sha256"]
        object_row = {
            "content_sha256": digest,
            "object_relative_path": row["object_relative_path"],
            "object_size_bytes": row["object_size_bytes"],
            "object_key": row["object_key"],
        }
        prior = objects.setdefault(digest, object_row)
        if prior != object_row:
            raise ValueError(f"inconsistent materialized object metadata: {digest}")
    output_root.mkdir(parents=True, exist_ok=True)
    os.chmod(output_root, 0o770)
    staging = create_staging_directory(destination)
    os.chmod(staging, 0o770)
    try:
        (staging / "raw_asset_materializations.parquet").write_bytes(_parquet_bytes(merged_rows))
        (staging / "objects.parquet").write_bytes(
            _parquet_bytes([objects[key] for key in sorted(objects)])
        )
        statuses = Counter(row["status"] for row in merged_rows)
        bytes_by_digest = sum(row["object_size_bytes"] for row in objects.values())
        summary = {
            "implementation_version": MATERIALIZATION_MERGE_VERSION,
            "materialization_plan_fingerprint": manifest["materialization_plan_fingerprint"],
            "rows": len(merged_rows),
            "succeeded": statuses["succeeded"],
            "failed": statuses["failed"],
            "unique_objects": len(objects),
            "unique_object_bytes": bytes_by_digest,
            "publish_ready": statuses["failed"] == 0,
            "shard_checksums": shard_checksums,
            "artifact_checksums": {
                "raw_asset_materializations.parquet": _sha256_file(
                    staging / "raw_asset_materializations.parquet"
                ),
                "objects.parquet": _sha256_file(staging / "objects.parquet"),
            },
        }
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return destination
