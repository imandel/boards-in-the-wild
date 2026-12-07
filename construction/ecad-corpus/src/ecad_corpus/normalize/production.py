"""Production baseline normalization planning, hashing, sharding, and merge.

This module is executor-neutral.  It never discovers source files: every source location
comes from accepted catalog Parquet and every operation is bounded by an immutable plan.
SLURM wrappers merely assign numeric shards and runtime roots.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import fingerprint_config, stable_fingerprint
from ecad_corpus.schema.paths import escape_relative_path, relative_path_bytes
from ecad_corpus.storage import (
    atomic_write_bytes,
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from .pcbrnd import PCB_RND_BRIDGE_VERSION, load_pcbrnd_identity
from .routing import SIGNATURE_BYTES
from .runner import _attempt_one, _tool_version

PRODUCTION_VERSION = "normalization-production-baseline/v1"
PLAN_VERSION = "normalization-production-plan/v1"
HASH_VERSION = "normalization-production-hash/v1"
MERGE_VERSION = "normalization-production-merge/v1"
DEFAULT_HASH_SHARD_SIZE = 128
DEFAULT_NORMALIZE_SHARD_SIZE = 128
_UUID_RE = re.compile(
    r"(?i)[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
)
_TIMESTAMP_LINE_RE = re.compile(r"^\s*\((?:tstamp|timestamp|uuid)\s+[^)]*\)\s*$", re.I)


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def _parquet_bytes(rows: list[dict[str, Any]], schema: pa.Schema | None = None) -> bytes:
    table = pa.Table.from_pylist(rows, schema=schema)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_checksums(directory: Path, names: list[str]) -> dict[str, str]:
    return {name: _sha256_file(directory / name) for name in names}


def _write_json(path: Path, value: Any, *, replace: bool = False) -> None:
    atomic_write_bytes(
        path,
        (json.dumps(value, indent=2, sort_keys=True) + "\n").encode(),
        replace=replace,
    )


def _runtime_path(root: Path, row: dict[str, Any]) -> Path:
    raw = relative_path_bytes(row["relative_path"], row.get("path_bytes_b64"))
    return Path(os.fsdecode(os.path.join(os.fsencode(root), raw)))


def semantic_kicad_fingerprint(path: Path) -> str:
    """Fingerprint KiCad semantics while ignoring generated UUID/order noise."""

    lines = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if _TIMESTAMP_LINE_RE.match(line):
            continue
        lines.append(_UUID_RE.sub("<UUID>", line).strip())
    payload = "\n".join(sorted(line for line in lines if line)).encode()
    return hashlib.sha256(payload).hexdigest()


def _catalog_locations(paths: tuple[Path, ...]) -> dict[tuple[str, str], dict[str, Any]]:
    columns = [
        "file_location_id",
        "snapshot_id",
        "logical_root_id",
        "relative_path",
        "path_bytes_b64",
        "size_bytes",
        "mtime_ns",
        "entry_type",
        "stat_status",
    ]
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        for row in pq.read_table(path, columns=columns).to_pylist():
            if row["entry_type"] == "file" and row["stat_status"] == "ok":
                result[(row["logical_root_id"], row["relative_path"])] = row
    return result


def _legacy_crosswalk(
    cad_path: Path, files_path: Path, outcomes_path: Path
) -> tuple[list[dict[str, Any]], set[tuple[str, str]]]:
    cad = {row["cad_asset_id"]: row for row in pq.read_table(cad_path).to_pylist()}
    files = {row["file_id"]: row for row in pq.read_table(files_path).to_pylist()}
    root_map = {"hw_data": "legacy_hw", "oshwa_data": "legacy_oshwa"}
    aliases: list[dict[str, Any]] = []
    locations: set[tuple[str, str]] = set()
    for outcome in pq.read_table(outcomes_path).to_pylist():
        cad_row = cad[str(outcome["cad_asset_id"])]
        file_row = files[str(cad_row["file_id"])]
        logical_root = root_map[str(file_row["source_root_id"])]
        relative = escape_relative_path(
            str(file_row["relative_path"]).encode("utf-8", errors="surrogateescape")
        )
        locations.add((logical_root, relative))
        aliases.append(
            {
                "legacy_row_id": str(outcome["normalized_board_row_id"]),
                "legacy_normalized_board_id": str(outcome["normalized_board_id"]),
                "cad_asset_id": str(outcome["cad_asset_id"]),
                "legacy_file_id": str(outcome["file_id"]),
                "logical_root_id": logical_root,
                "relative_path": relative,
                "legacy_cad_format": str(outcome.get("cad_format") or ""),
                "legacy_status": str(outcome.get("status") or ""),
                "legacy_success": bool(outcome.get("success")),
                "legacy_error_class": str(outcome.get("error_class") or ""),
                "legacy_error_message": str(outcome.get("error_message") or "")[-1000:],
                "legacy_duration_ms": int(outcome.get("duration_ms") or 0),
            }
        )
    aliases.sort(key=lambda row: row["legacy_row_id"])
    return aliases, locations


def build_production_plan(
    *,
    catalog_records: tuple[Path, ...],
    legacy_cad_files: Path,
    legacy_files: Path,
    legacy_outcomes: Path,
    output_root: Path,
    expected_legacy_rows: int = 19606,
    expected_unique_locations: int = 19565,
    hash_shard_size: int = DEFAULT_HASH_SHARD_SIZE,
) -> Path:
    """Create the immutable production scope solely from accepted/legacy metadata."""

    metadata_inputs = [*catalog_records, legacy_cad_files, legacy_files, legacy_outcomes]
    metadata_checksums = {str(path): _sha256_file(path) for path in metadata_inputs}
    if output_root.exists():
        manifest = json.loads((output_root / "success.json").read_text())
        if manifest["implementation_version"] != PLAN_VERSION:
            raise ValueError("existing plan uses another implementation")
        if manifest.get("metadata_input_checksums") != metadata_checksums:
            raise ValueError("existing plan input metadata changed; use a new immutable plan root")
        return output_root
    aliases, keys = _legacy_crosswalk(legacy_cad_files, legacy_files, legacy_outcomes)
    if len(aliases) != expected_legacy_rows or len(keys) != expected_unique_locations:
        raise ValueError(
            f"scope mismatch: aliases={len(aliases)} locations={len(keys)}; "
            f"expected {expected_legacy_rows}/{expected_unique_locations}"
        )
    catalog = _catalog_locations(catalog_records)
    missing = sorted(key for key in keys if key not in catalog)
    if missing:
        raise ValueError(f"{len(missing)} production locations missing from accepted catalog")
    alias_count = Counter((row["logical_root_id"], row["relative_path"]) for row in aliases)
    locations = []
    for key in sorted(keys, key=lambda value: catalog[value]["file_location_id"]):
        row = catalog[key]
        locations.append(
            {
                "plan_index": len(locations),
                "file_location_id": row["file_location_id"],
                "snapshot_id": row["snapshot_id"],
                "logical_root_id": row["logical_root_id"],
                "relative_path": row["relative_path"],
                "path_bytes_b64": row.get("path_bytes_b64"),
                "size_bytes": int(row["size_bytes"]),
                "mtime_ns": int(row["mtime_ns"]),
                "legacy_alias_count": alias_count[key],
                "stat_fingerprint": stable_fingerprint(
                    {
                        "snapshot_id": row["snapshot_id"],
                        "logical_root_id": row["logical_root_id"],
                        "relative_path": row["relative_path"],
                        "path_bytes_b64": row.get("path_bytes_b64"),
                        "size_bytes": int(row["size_bytes"]),
                        "mtime_ns": int(row["mtime_ns"]),
                    },
                    domain="ecad-corpus.normalization-production-stat/v1",
                ),
            }
        )
    by_key = {(row["logical_root_id"], row["relative_path"]): row for row in locations}
    for row in aliases:
        row["file_location_id"] = by_key[(row["logical_root_id"], row["relative_path"])][
            "file_location_id"
        ]
    shards = []
    for start in range(0, len(locations), hash_shard_size):
        subset = locations[start : start + hash_shard_size]
        shards.append(
            {
                "shard_id": len(shards),
                "start_index": start,
                "end_index": start + len(subset),
                "item_count": len(subset),
                "input_fingerprint": stable_fingerprint(
                    [(row["file_location_id"], row["stat_fingerprint"]) for row in subset],
                    domain="ecad-corpus.normalization-production-hash-shard/v1",
                ),
            }
        )
    plan_fingerprint = stable_fingerprint(
        {
            "implementation": PLAN_VERSION,
            "locations": [(row["file_location_id"], row["stat_fingerprint"]) for row in locations],
            "legacy_rows": [row["legacy_row_id"] for row in aliases],
            "hash_shard_size": hash_shard_size,
            "deferred_queue_included": False,
        },
        domain="ecad-corpus.normalization-production-plan/v1",
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    try:
        (staging / "locations.parquet").write_bytes(_parquet_bytes(locations))
        (staging / "legacy_aliases.parquet").write_bytes(_parquet_bytes(aliases))
        (staging / "hash_shards.parquet").write_bytes(_parquet_bytes(shards))
        manifest = {
            "implementation_version": PLAN_VERSION,
            "plan_fingerprint": plan_fingerprint,
            "locations": len(locations),
            "legacy_rows": len(aliases),
            "hash_shards": len(shards),
            "scope_size_bytes": sum(row["size_bytes"] for row in locations),
            "deferred_dsn_asc_excluded": 3209,
            "metadata_input_checksums": metadata_checksums,
            "inputs": {
                "catalog_records": [str(path) for path in catalog_records],
                "legacy_cad_files": str(legacy_cad_files),
                "legacy_files": str(legacy_files),
                "legacy_outcomes": str(legacy_outcomes),
            },
        }
        names = ["locations.parquet", "legacy_aliases.parquet", "hash_shards.parquet"]
        manifest["artifact_checksums"] = _artifact_checksums(staging, names)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        manifest["artifact_checksums"]["manifest.json"] = _sha256_file(staging / "manifest.json")
        (staging / "success.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_root)
        return output_root
    except BaseException:
        discard_staging_directory(staging)
        raise


def _aggregate_progress(root: Path, phase: str, *, total: int) -> None:
    lock_path = root / phase / ".progress.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        completed = 0
        failed = 0
        bytes_done = 0
        for path in (root / phase / "shards").glob("*/progress.json"):
            try:
                value = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            completed += int(value.get("completed", 0))
            failed += int(value.get("failed", 0))
            bytes_done += int(value.get("bytes_done", 0))
        event = {
            "phase": phase,
            "completed": completed,
            "planned": total,
            "failed": failed,
            "bytes_done": bytes_done,
            "updated_at": _utc(),
        }
        _write_json(root / phase / "progress.json", event, replace=True)
        with (root / phase / "progress.log").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")


def hash_production_shard(
    *,
    plan_root: Path,
    run_root: Path,
    source_roots: dict[str, Path],
    shard_id: int,
    workers: int = 8,
) -> Path:
    locations = pq.read_table(plan_root / "locations.parquet").to_pylist()
    shard_rows = pq.read_table(plan_root / "hash_shards.parquet").to_pylist()
    descriptor = next((row for row in shard_rows if row["shard_id"] == shard_id), None)
    if descriptor is None:
        raise ValueError(f"unknown hash shard {shard_id}")
    subset = locations[descriptor["start_index"] : descriptor["end_index"]]
    destination = run_root / "hash" / "shards" / f"{shard_id:05d}"
    if (destination / "success.json").exists():
        prior = json.loads((destination / "success.json").read_text())
        if prior["input_fingerprint"] != descriptor["input_fingerprint"]:
            raise ValueError("existing hash shard fingerprint mismatch")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(destination)
    started = time.monotonic()
    results: list[dict[str, Any]] = []

    def hash_one(row: dict[str, Any]) -> dict[str, Any]:
        item_started = time.monotonic()
        path = _runtime_path(source_roots[row["logical_root_id"]], row)
        try:
            digest = _sha256_file(path)
            status, error = "ok", None
        except OSError as exc:
            digest, status, error = None, "failed", repr(exc)
        return {
            "file_location_id": row["file_location_id"],
            "content_sha256": digest,
            "status": status,
            "error": error,
            "size_bytes": row["size_bytes"],
            "stat_fingerprint": row["stat_fingerprint"],
            "runtime_seconds": time.monotonic() - item_started,
        }

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(hash_one, row) for row in subset]
            for index, future in enumerate(as_completed(futures), 1):
                results.append(future.result())
                if index % 25 == 0 or index == len(subset):
                    progress = {
                        "shard_id": shard_id,
                        "completed": index,
                        "planned": len(subset),
                        "failed": sum(row["status"] != "ok" for row in results),
                        "bytes_done": sum(row["size_bytes"] for row in results),
                        "updated_at": _utc(),
                    }
                    _write_json(
                        staging / "progress.json",
                        progress,
                        replace=(staging / "progress.json").exists(),
                    )
                    _aggregate_progress(run_root, "hash", total=len(locations))
        results.sort(key=lambda row: row["file_location_id"])
        (staging / "hashes.parquet").write_bytes(_parquet_bytes(results))
        summary = {
            "implementation_version": HASH_VERSION,
            "shard_id": shard_id,
            "input_fingerprint": descriptor["input_fingerprint"],
            "rows": len(results),
            "success": sum(row["status"] == "ok" for row in results),
            "failed": sum(row["status"] != "ok" for row in results),
            "bytes_hashed": sum(row["size_bytes"] for row in results if row["status"] == "ok"),
            "runtime_seconds": time.monotonic() - started,
            "workers": workers,
            "artifact_checksums": {"hashes.parquet": _sha256_file(staging / "hashes.parquet")},
        }
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
        _aggregate_progress(run_root, "hash", total=len(locations))
        return destination
    except BaseException:
        discard_staging_directory(staging)
        raise


def merge_production_hashes(
    *,
    plan_root: Path,
    run_root: Path,
    normalize_shard_size: int = DEFAULT_NORMALIZE_SHARD_SIZE,
) -> Path:
    destination = run_root / "hash" / "merged"
    if (destination / "success.json").exists():
        return destination
    locations = pq.read_table(plan_root / "locations.parquet").to_pylist()
    expected = pq.read_table(plan_root / "hash_shards.parquet").to_pylist()
    hashes: list[dict[str, Any]] = []
    shard_checksums = []
    for descriptor in expected:
        shard = run_root / "hash" / "shards" / f"{descriptor['shard_id']:05d}"
        success = json.loads((shard / "success.json").read_text())
        if success["input_fingerprint"] != descriptor["input_fingerprint"]:
            raise ValueError("hash shard input mismatch")
        if (
            _sha256_file(shard / "hashes.parquet")
            != success["artifact_checksums"]["hashes.parquet"]
        ):
            raise ValueError("hash shard checksum mismatch")
        hashes.extend(pq.read_table(shard / "hashes.parquet").to_pylist())
        shard_checksums.append(
            (descriptor["shard_id"], success["artifact_checksums"]["hashes.parquet"])
        )
    hashes.sort(key=lambda row: row["file_location_id"])
    if len(hashes) != len(locations) or len({row["file_location_id"] for row in hashes}) != len(
        locations
    ):
        raise ValueError("hash merge does not cover production locations exactly once")
    failures = [row for row in hashes if row["status"] != "ok"]
    if failures:
        raise ValueError(f"cannot normalize with {len(failures)} source hash failures")
    location_by_id = {row["file_location_id"]: row for row in locations}
    content_members: dict[str, list[str]] = defaultdict(list)
    for row in hashes:
        content_members[row["content_sha256"]].append(row["file_location_id"])
    suffix_priority = {".kicad_pcb": 0, ".brd": 1, ".pcbdoc": 2, ".cpa": 3, ".pcb": 4}
    contents = []
    aliases = []
    for digest, member_ids in sorted(content_members.items()):
        member_ids.sort()
        representative = min(
            member_ids,
            key=lambda item: (
                suffix_priority.get(
                    PurePosixPath(location_by_id[item]["relative_path"]).suffix.lower(), 99
                ),
                item,
            ),
        )
        contents.append(
            {
                "content_sha256": digest,
                "representative_file_location_id": representative,
                "location_count": len(member_ids),
                "size_bytes": location_by_id[representative]["size_bytes"],
            }
        )
        for member in member_ids:
            aliases.append(
                {
                    "content_sha256": digest,
                    "file_location_id": member,
                    "is_representative": member == representative,
                }
            )
    contents.sort(key=lambda row: row["content_sha256"])
    members_by_content = {
        digest: tuple(sorted(member_ids)) for digest, member_ids in content_members.items()
    }
    work = []
    for index, content in enumerate(contents):
        location = location_by_id[content["representative_file_location_id"]]
        work.append(
            {
                "work_index": index,
                **content,
                "snapshot_id": location["snapshot_id"],
                "logical_root_id": location["logical_root_id"],
                "relative_path": location["relative_path"],
                "path_bytes_b64": location.get("path_bytes_b64"),
                "mtime_ns": location["mtime_ns"],
                "input_fingerprint": stable_fingerprint(
                    {
                        "content_sha256": content["content_sha256"],
                        "location_aliases": members_by_content[content["content_sha256"]],
                    },
                    domain="ecad-corpus.normalization-production-content/v1",
                ),
            }
        )
    normalization_shards = []
    for start in range(0, len(work), normalize_shard_size):
        subset = work[start : start + normalize_shard_size]
        normalization_shards.append(
            {
                "shard_id": len(normalization_shards),
                "start_index": start,
                "end_index": start + len(subset),
                "item_count": len(subset),
                "input_fingerprint": stable_fingerprint(
                    [(row["content_sha256"], row["input_fingerprint"]) for row in subset],
                    domain="ecad-corpus.normalization-production-work-shard/v1",
                ),
            }
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(destination)
    try:
        files = {
            "locations_hashed.parquet": hashes,
            "contents.parquet": contents,
            "content_aliases.parquet": aliases,
            "work_items.parquet": work,
            "normalization_shards.parquet": normalization_shards,
        }
        for name, rows in files.items():
            (staging / name).write_bytes(_parquet_bytes(rows))
        summary = {
            "implementation_version": HASH_VERSION,
            "locations": len(locations),
            "unique_contents": len(contents),
            "duplicate_locations_avoided": len(locations) - len(contents),
            "normalization_shards": len(normalization_shards),
            "scope_size_bytes": sum(row["size_bytes"] for row in locations),
            "unique_content_size_bytes": sum(row["size_bytes"] for row in contents),
            "hash_shard_checksums": shard_checksums,
            "artifact_checksums": _artifact_checksums(staging, list(files)),
        }
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
        return destination
    except BaseException:
        discard_staging_directory(staging)
        raise


def normalize_production_shard(
    *,
    hash_merge_root: Path,
    run_root: Path,
    source_roots: dict[str, Path],
    shard_id: int,
    kicad_cli: str,
    scratch_root: Path,
    workers: int = 8,
    timeout: int = 300,
    pcb_rnd: str | None = None,
    pcb_rnd_package_manifest: Path | None = None,
) -> Path:
    work = pq.read_table(hash_merge_root / "work_items.parquet").to_pylist()
    descriptors = pq.read_table(hash_merge_root / "normalization_shards.parquet").to_pylist()
    descriptor = next((row for row in descriptors if row["shard_id"] == shard_id), None)
    if descriptor is None:
        raise ValueError(f"unknown normalization shard {shard_id}")
    destination = run_root / "normalization" / "shards" / f"{shard_id:05d}"
    tool_version = _tool_version(kicad_cli)
    if (pcb_rnd is None) != (pcb_rnd_package_manifest is None):
        raise ValueError("pcb_rnd and pcb_rnd_package_manifest must be configured together")
    pcb_rnd_identity = (
        load_pcbrnd_identity(pcb_rnd, pcb_rnd_package_manifest)
        if pcb_rnd is not None and pcb_rnd_package_manifest is not None
        else None
    )
    config_fingerprint = fingerprint_config(
        {
            "stage": "normalization-production",
            "implementation_version": PRODUCTION_VERSION,
            "tool": {"name": "kicad-cli", "version": tool_version},
            "timeout_seconds": timeout,
            "signature_bytes": SIGNATURE_BYTES,
            "validation": "kicad-structure-edge-svg-v2-with-legacy-kicad",
            "transform": "eagle-undefined-layer-to-dwgs-user/v1",
            "semantic_equality": "uuid-timestamp-normalized-line-multiset/v1",
            "optional_bridges": (
                {
                    "implementation": PCB_RND_BRIDGE_VERSION,
                    "tool": pcb_rnd_identity.to_dict(),
                }
                if pcb_rnd_identity is not None
                else None
            ),
        }
    )
    if (destination / "success.json").exists():
        prior = json.loads((destination / "success.json").read_text())
        if prior["input_fingerprint"] != descriptor["input_fingerprint"]:
            raise ValueError("normalization shard input fingerprint mismatch")
        if prior.get("config_fingerprint") != config_fingerprint:
            raise ValueError("normalization shard configuration changed; use a new run root")
        return destination
    subset = work[descriptor["start_index"] : descriptor["end_index"]]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=True)
    (destination / "items").mkdir(exist_ok=True)
    scratch_root.mkdir(parents=True, exist_ok=True)
    manifests: list[dict[str, Any]] = []
    started = time.monotonic()
    progress_log = (destination / "progress.log").open("a", encoding="utf-8", buffering=1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for row in subset:
                attempt_row = {
                    "file_location_id": "content_sha256_" + row["content_sha256"],
                    "logical_root_id": row["logical_root_id"],
                    "relative_path": row["relative_path"],
                    "path_bytes_b64": row.get("path_bytes_b64"),
                    "size_bytes": row["size_bytes"],
                    "mtime_ns": row["mtime_ns"],
                    "matrix_group": "production",
                    "selection_bucket": "production",
                    "project_context_paths": [],
                    "input_fingerprint": row["input_fingerprint"],
                    "content_sha256": row["content_sha256"],
                    "content_location_count": row["location_count"],
                    "legacy_cad_format": None,
                    "legacy_status": None,
                    "legacy_success": None,
                    "legacy_error_class": None,
                    "legacy_error_message": None,
                }
                future = executor.submit(
                    _attempt_one,
                    attempt_row,
                    source_roots=source_roots,
                    run_root=destination,
                    kicad_cli=kicad_cli,
                    tool_version=tool_version,
                    config_fingerprint=config_fingerprint,
                    timeout=timeout,
                    scratch_root=scratch_root,
                    pcb_rnd=pcb_rnd,
                    pcb_rnd_identity=pcb_rnd_identity,
                )
                futures[future] = row
            for index, future in enumerate(as_completed(futures), 1):
                manifest, skipped = future.result()
                item = destination / "items" / manifest["attempt_id"]
                board = item / "board.kicad_pcb"
                manifest_summary = {
                    "content_sha256": futures[future]["content_sha256"],
                    "representative_file_location_id": futures[future][
                        "representative_file_location_id"
                    ],
                    "attempt_id": manifest["attempt_id"],
                    "status": manifest["status"],
                    "reason_code": manifest["reason_code"],
                    "detected_format": manifest["route"]["detected_format"],
                    "runtime_seconds": manifest["runtime_seconds"],
                    "normalized_sha256": manifest["normalized_sha256"],
                    "materializer": manifest["route"].get("materializer"),
                    "materialization_status": (manifest.get("bridge") or {}).get("status"),
                    "materialization_reason_code": (manifest.get("bridge") or {}).get(
                        "reason_code"
                    ),
                    "bridge_kicad_sha256": (manifest.get("bridge") or {}).get("kicad_sha256"),
                    "bridge_native_sha256": (manifest.get("bridge") or {}).get("native_sha256"),
                    "semantic_sha256": semantic_kicad_fingerprint(board)
                    if board.is_file()
                    else None,
                    "panelization_label": (manifest.get("validation") or {}).get(
                        "panelization_label"
                    ),
                    "footprint_count": (manifest.get("validation") or {}).get("footprint_count"),
                    "pad_count": (manifest.get("validation") or {}).get("pad_count"),
                    "transform_patch_count": (manifest.get("transform") or {}).get("patch_count"),
                    "skipped_existing": skipped,
                }
                manifests.append(manifest_summary)
                if index % 16 == 0 or index == len(subset):
                    progress = {
                        "shard_id": shard_id,
                        "completed": index,
                        "planned": len(subset),
                        "failed": sum(row["status"] != "succeeded" for row in manifests),
                        "bytes_done": 0,
                        "updated_at": _utc(),
                    }
                    _write_json(
                        destination / "progress.json",
                        progress,
                        replace=(destination / "progress.json").exists(),
                    )
                    progress_log.write(json.dumps(progress, sort_keys=True) + "\n")
                    _aggregate_progress(run_root, "normalization", total=len(work))
    except BaseException:
        # Keep completed immutable items for resume, but no shard success marker.
        raise
    finally:
        progress_log.close()
    manifests.sort(key=lambda row: row["content_sha256"])
    atomic_write_bytes(
        destination / "attempts.parquet",
        _parquet_bytes(manifests),
        replace=(destination / "attempts.parquet").exists(),
    )
    summary = {
        "implementation_version": PRODUCTION_VERSION,
        "shard_id": shard_id,
        "input_fingerprint": descriptor["input_fingerprint"],
        "config_fingerprint": config_fingerprint,
        "tool_version": tool_version,
        "tool_versions": {
            "kicad-cli": tool_version,
            **({"pcb-rnd": pcb_rnd_identity.version} if pcb_rnd_identity else {}),
        },
        "rows": len(manifests),
        "success": sum(row["status"] == "succeeded" for row in manifests),
        "failed": sum(row["status"] != "succeeded" for row in manifests),
        "runtime_seconds": time.monotonic() - started,
        "workers": workers,
        "artifact_checksums": {"attempts.parquet": _sha256_file(destination / "attempts.parquet")},
    }
    _write_json(destination / "success.json", summary)
    _aggregate_progress(run_root, "normalization", total=len(work))
    return destination


def _comparison(legacy: dict[str, Any], current: dict[str, Any]) -> str:
    succeeded = current["status"] == "succeeded"
    if legacy["legacy_success"] and succeeded:
        return "parity_success"
    if not legacy["legacy_success"] and succeeded:
        return (
            "recovered_failure" if legacy["legacy_status"] == "failed" else "recovered_unsupported"
        )
    if legacy["legacy_success"] and not succeeded:
        return "stronger_rejection"
    return "persistent_failure"


def merge_production_results(*, plan_root: Path, hash_merge_root: Path, run_root: Path) -> Path:
    destination = run_root / "normalization" / "merged"
    if (destination / "success.json").exists():
        return destination
    descriptors = pq.read_table(hash_merge_root / "normalization_shards.parquet").to_pylist()
    attempts: list[dict[str, Any]] = []
    shard_checksums = []
    for descriptor in descriptors:
        shard = run_root / "normalization" / "shards" / f"{descriptor['shard_id']:05d}"
        success = json.loads((shard / "success.json").read_text())
        if success["input_fingerprint"] != descriptor["input_fingerprint"]:
            raise ValueError("normalization shard input mismatch")
        checksum = _sha256_file(shard / "attempts.parquet")
        if checksum != success["artifact_checksums"]["attempts.parquet"]:
            raise ValueError("normalization shard checksum mismatch")
        attempts.extend(pq.read_table(shard / "attempts.parquet").to_pylist())
        shard_checksums.append((descriptor["shard_id"], checksum))
    attempts.sort(key=lambda row: row["content_sha256"])
    contents = pq.read_table(hash_merge_root / "contents.parquet").to_pylist()
    if len(attempts) != len(contents) or len({row["content_sha256"] for row in attempts}) != len(
        contents
    ):
        raise ValueError("normalization merge does not cover unique contents exactly once")
    attempt_by_content = {row["content_sha256"]: row for row in attempts}
    content_aliases = pq.read_table(hash_merge_root / "content_aliases.parquet").to_pylist()
    content_by_location = {
        row["file_location_id"]: row["content_sha256"] for row in content_aliases
    }
    legacy = pq.read_table(plan_root / "legacy_aliases.parquet").to_pylist()
    comparisons = []
    for row in legacy:
        content = content_by_location[row["file_location_id"]]
        attempt = attempt_by_content[content]
        comparisons.append(
            {
                "legacy_row_id": row["legacy_row_id"],
                "file_location_id": row["file_location_id"],
                "content_sha256": content,
                "legacy_status": row["legacy_status"],
                "legacy_success": row["legacy_success"],
                "current_status": attempt["status"],
                "current_reason_code": attempt["reason_code"],
                "detected_format": attempt["detected_format"],
                "comparison": _comparison(row, attempt),
            }
        )
    comparisons.sort(key=lambda row: row["legacy_row_id"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(destination)
    try:
        files = {"attempts.parquet": attempts, "legacy_comparison.parquet": comparisons}
        for name, rows in files.items():
            (staging / name).write_bytes(_parquet_bytes(rows))
        statuses = Counter(row["status"] for row in attempts)
        reasons = Counter(row["reason_code"] for row in attempts)
        formats = Counter(row["detected_format"] for row in attempts)
        panels = Counter(row.get("panelization_label") or "none" for row in attempts)
        comparison_counts = Counter(row["comparison"] for row in comparisons)
        hash_summary = json.loads((hash_merge_root / "success.json").read_text())
        summary = {
            "implementation_version": MERGE_VERSION,
            "legacy_rows": len(legacy),
            "legacy_unique_locations": len(content_aliases),
            "unique_contents_attempted": len(attempts),
            "duplicate_location_work_avoided": hash_summary["duplicate_locations_avoided"],
            "duplicate_legacy_rows_avoided": len(legacy) - len(attempts),
            "success": statuses["succeeded"],
            "failed": statuses["failed"],
            "counts_by_reason": dict(sorted(reasons.items())),
            "counts_by_format": dict(sorted(formats.items())),
            "panelization_distribution": dict(sorted(panels.items())),
            "legacy_comparisons": dict(sorted(comparison_counts.items())),
            "total_item_runtime_seconds": sum(float(row["runtime_seconds"]) for row in attempts),
            "tool_version": "10.0.4",
            "shard_checksums": shard_checksums,
            "artifact_checksums": _artifact_checksums(staging, list(files)),
            "semantic_equality_policy": "uuid-timestamp-normalized-line-multiset/v1",
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        summary["artifact_checksums"]["summary.json"] = _sha256_file(staging / "summary.json")
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
        return destination
    except BaseException:
        discard_staging_directory(staging)
        raise


def build_production_analysis(
    *, plan_root: Path, hash_merge_root: Path, run_root: Path, output_root: Path
) -> Path:
    """Produce deterministic row- and location-level legacy comparisons and priorities."""

    if (output_root / "success.json").exists():
        return output_root
    legacy = pq.read_table(plan_root / "legacy_aliases.parquet").to_pylist()
    row_comparison = pq.read_table(
        run_root / "normalization" / "merged" / "legacy_comparison.parquet"
    ).to_pylist()
    attempts = pq.read_table(run_root / "normalization" / "merged" / "attempts.parquet").to_pylist()
    content_aliases = pq.read_table(hash_merge_root / "content_aliases.parquet").to_pylist()
    content_by_location = {
        row["file_location_id"]: row["content_sha256"] for row in content_aliases
    }
    attempt_by_content = {row["content_sha256"]: row for row in attempts}
    legacy_by_location: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in legacy:
        legacy_by_location[row["file_location_id"]].append(row)
    locations = []
    for location_id, aliases in sorted(legacy_by_location.items()):
        content = content_by_location[location_id]
        attempt = attempt_by_content[content]
        legacy_success = any(row["legacy_success"] for row in aliases)
        legacy_statuses = sorted({row["legacy_status"] for row in aliases})
        effective = {
            "legacy_success": legacy_success,
            "legacy_status": "ok"
            if legacy_success
            else ("failed" if "failed" in legacy_statuses else "unsupported"),
        }
        comparison = _comparison(effective, attempt)
        reason = attempt["reason_code"]
        if comparison != "stronger_rejection":
            classification = comparison
        elif reason in {
            "missing_board_outline",
            "empty_or_placeholder_import",
            "empty_or_unexportable_legacy_kicad",
            "edge_export_failed",
            "edge_export_invalid_svg",
        }:
            classification = "stronger_validation_rejection"
        elif reason == "kicad_import_failed" and attempt["detected_format"] == "eagle_xml":
            classification = "legacy_eagle_preserved_bridge_failure"
        else:
            classification = "potential_import_regression"
        locations.append(
            {
                "file_location_id": location_id,
                "content_sha256": content,
                "legacy_alias_count": len(aliases),
                "legacy_success": legacy_success,
                "legacy_statuses": legacy_statuses,
                "legacy_formats": sorted({row["legacy_cad_format"] for row in aliases}),
                "current_status": attempt["status"],
                "current_reason_code": reason,
                "detected_format": attempt["detected_format"],
                "comparison": comparison,
                "classification": classification,
            }
        )
    format_status = Counter((row["detected_format"], row["status"]) for row in attempts)
    location_comparisons = Counter(row["comparison"] for row in locations)
    classifications = Counter(row["classification"] for row in locations)
    row_comparisons = Counter(row["comparison"] for row in row_comparison)
    summary = {
        "implementation_version": "normalization-production-analysis/v1",
        "legacy_rows": len(legacy),
        "legacy_unique_locations": len(locations),
        "unique_contents": len(attempts),
        "legacy_row_comparisons": dict(sorted(row_comparisons.items())),
        "location_comparisons": dict(sorted(location_comparisons.items())),
        "location_classifications": dict(sorted(classifications.items())),
        "format_status": {
            format_name: {
                "succeeded": format_status[(format_name, "succeeded")],
                "failed": format_status[(format_name, "failed")],
            }
            for format_name in sorted({key[0] for key in format_status})
        },
        "improvement_opportunities": [
            {
                "priority": 1,
                "subject": "Eagle source-preserving fallback",
                "evidence": "legacy Eagle materialization succeeded without conversion; targeted 10.0.0/10.0.3 probes reproduce bridge failures",
            },
            {
                "priority": 2,
                "subject": "outline/empty validation adjudication",
                "evidence": "stronger validation catches placeholders and missing/invalid outlines, but outline fallback layers and panel assets need structured policy",
            },
            {
                "priority": 3,
                "subject": "targeted importer fallback versions",
                "evidence": "LAY-90894_B.brd succeeds on KiCad 10.0.0 but fails on 10.0.3/10.0.4",
            },
            {
                "priority": 4,
                "subject": "unsupported ASCII/binary formats",
                "evidence": "PADS/unknown .pcb remain unsupported; deferred census found no PADS ASCII header",
            },
        ],
    }
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    try:
        (staging / "location_comparison.parquet").write_bytes(_parquet_bytes(locations))
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        summary["artifact_checksums"] = _artifact_checksums(
            staging, ["location_comparison.parquet", "summary.json"]
        )
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_root)
        return output_root
    except BaseException:
        discard_staging_directory(staging)
        raise


def validate_production_run(*, plan_root: Path, run_root: Path) -> dict[str, Any]:
    hash_root = run_root / "hash" / "merged"
    merged = run_root / "normalization" / "merged"
    for directory in (plan_root, hash_root, merged):
        if not (directory / "success.json").is_file():
            raise ValueError(f"missing success manifest: {directory}")
    plan = json.loads((plan_root / "success.json").read_text())
    hash_summary = json.loads((hash_root / "success.json").read_text())
    result = json.loads((merged / "success.json").read_text())
    if not (plan["locations"] == hash_summary["locations"] == result["legacy_unique_locations"]):
        raise ValueError("location counts disagree")
    for directory, manifest in ((plan_root, plan), (hash_root, hash_summary), (merged, result)):
        for name, expected in manifest.get("artifact_checksums", {}).items():
            if _sha256_file(directory / name) != expected:
                raise ValueError(f"artifact checksum mismatch: {directory / name}")
    item_manifests = 0
    raw_artifacts = 0
    descriptors = pq.read_table(hash_root / "normalization_shards.parquet").to_pylist()
    for descriptor in descriptors:
        shard = run_root / "normalization" / "shards" / f"{descriptor['shard_id']:05d}"
        shard_success = json.loads((shard / "success.json").read_text())
        attempts_path = shard / "attempts.parquet"
        if _sha256_file(attempts_path) != shard_success["artifact_checksums"]["attempts.parquet"]:
            raise ValueError(f"shard attempt checksum mismatch: {shard}")
        for attempt in pq.read_table(attempts_path).to_pylist():
            item = shard / "items" / attempt["attempt_id"]
            manifest = json.loads((item / "attempt.json").read_text())
            if manifest["status"] != attempt["status"]:
                raise ValueError(f"item status mismatch: {item}")
            item_manifests += 1
            if attempt.get("normalized_sha256"):
                board = item / "board.kicad_pcb"
                if _sha256_file(board) != attempt["normalized_sha256"]:
                    raise ValueError(f"normalized artifact checksum mismatch: {board}")
                raw_artifacts += 1
    report = {
        "validated_at": _utc(),
        "plan_locations": plan["locations"],
        "legacy_rows": plan["legacy_rows"],
        "unique_contents": hash_summary["unique_contents"],
        "attempts": result["unique_contents_attempted"],
        "success": result["success"],
        "failed": result["failed"],
        "item_manifests_validated": item_manifests,
        "raw_artifacts_validated": raw_artifacts,
        "all_manifest_checksums_valid": True,
    }
    _write_json(
        run_root / "validation.json", report, replace=(run_root / "validation.json").exists()
    )
    return report


def _roots(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        key, separator, raw = value.partition("=")
        if not separator:
            raise ValueError("source roots require ID=PATH")
        result[key] = Path(raw)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ecad-normalization-production")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--catalog-records", action="append", type=Path, required=True)
    plan.add_argument("--legacy-cad-files", type=Path, required=True)
    plan.add_argument("--legacy-files", type=Path, required=True)
    plan.add_argument("--legacy-outcomes", type=Path, required=True)
    plan.add_argument("--output-root", type=Path, required=True)
    hashing = commands.add_parser("hash-shard")
    hashing.add_argument("--plan-root", type=Path, required=True)
    hashing.add_argument("--run-root", type=Path, required=True)
    hashing.add_argument("--source-root", action="append", required=True)
    hashing.add_argument("--shard-id", type=int, required=True)
    hashing.add_argument("--workers", type=int, default=8)
    hash_merge = commands.add_parser("merge-hashes")
    hash_merge.add_argument("--plan-root", type=Path, required=True)
    hash_merge.add_argument("--run-root", type=Path, required=True)
    normalizing = commands.add_parser("normalize-shard")
    normalizing.add_argument("--hash-merge-root", type=Path, required=True)
    normalizing.add_argument("--run-root", type=Path, required=True)
    normalizing.add_argument("--source-root", action="append", required=True)
    normalizing.add_argument("--shard-id", type=int, required=True)
    normalizing.add_argument("--kicad-cli", required=True)
    normalizing.add_argument("--pcb-rnd")
    normalizing.add_argument("--pcb-rnd-package-manifest", type=Path)
    normalizing.add_argument("--scratch-root", type=Path, required=True)
    normalizing.add_argument("--workers", type=int, default=8)
    normalizing.add_argument("--timeout", type=int, default=300)
    merging = commands.add_parser("merge-results")
    merging.add_argument("--plan-root", type=Path, required=True)
    merging.add_argument("--hash-merge-root", type=Path, required=True)
    merging.add_argument("--run-root", type=Path, required=True)
    analysis = commands.add_parser("analyze")
    analysis.add_argument("--plan-root", type=Path, required=True)
    analysis.add_argument("--hash-merge-root", type=Path, required=True)
    analysis.add_argument("--run-root", type=Path, required=True)
    analysis.add_argument("--output-root", type=Path, required=True)
    validating = commands.add_parser("validate")
    validating.add_argument("--plan-root", type=Path, required=True)
    validating.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        build_production_plan(
            catalog_records=tuple(args.catalog_records),
            legacy_cad_files=args.legacy_cad_files,
            legacy_files=args.legacy_files,
            legacy_outcomes=args.legacy_outcomes,
            output_root=args.output_root,
        )
    elif args.command == "hash-shard":
        hash_production_shard(
            plan_root=args.plan_root,
            run_root=args.run_root,
            source_roots=_roots(args.source_root),
            shard_id=args.shard_id,
            workers=args.workers,
        )
    elif args.command == "merge-hashes":
        merge_production_hashes(plan_root=args.plan_root, run_root=args.run_root)
    elif args.command == "normalize-shard":
        normalize_production_shard(
            hash_merge_root=args.hash_merge_root,
            run_root=args.run_root,
            source_roots=_roots(args.source_root),
            shard_id=args.shard_id,
            kicad_cli=args.kicad_cli,
            scratch_root=args.scratch_root,
            workers=args.workers,
            timeout=args.timeout,
            pcb_rnd=args.pcb_rnd,
            pcb_rnd_package_manifest=args.pcb_rnd_package_manifest,
        )
    elif args.command == "merge-results":
        merge_production_results(
            plan_root=args.plan_root,
            hash_merge_root=args.hash_merge_root,
            run_root=args.run_root,
        )
    elif args.command == "analyze":
        build_production_analysis(
            plan_root=args.plan_root,
            hash_merge_root=args.hash_merge_root,
            run_root=args.run_root,
            output_root=args.output_root,
        )
    else:
        print(
            json.dumps(
                validate_production_run(plan_root=args.plan_root, run_root=args.run_root), indent=2
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
