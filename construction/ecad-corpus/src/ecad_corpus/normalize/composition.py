"""Compose an immutable normalization version from a parent run and recovery overlay.

Composition never reruns or copies parent normalization artifacts. Recovery producers emit
one portable record per candidate artifact; this module validates those artifacts and
selects a deterministic best candidate only for parent failures.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.storage import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

COMPOSITION_VERSION = "normalization-version-composition/v1"
RECOVERY_SCHEMA_VERSION = "ecad-corpus.normalization-recovery/v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ALLOWED_EFFECTIVE = {"validated", "materialized"}
_ALLOWED_MATERIALIZATION = {"populated"}
_ALLOWED_OUTLINE = {"validated", "missing", "synthetic", "unusable", "unknown"}
_ALLOWED_REGION = {"validated", "synthetic", "none", "not_assessed"}
_ALLOWED_RENDER = {"validated", "failed", "invalid", "not_attempted"}

RECOVERY_SCHEMA = pa.schema(
    [
        pa.field("recovery_id", pa.string(), nullable=False),
        pa.field("content_sha256", pa.string(), nullable=False),
        pa.field("implementation", pa.string(), nullable=False),
        pa.field("implementation_version", pa.string(), nullable=False),
        pa.field("priority", pa.int32(), nullable=False),
        pa.field("effective_status", pa.string(), nullable=False),
        pa.field("reason_code", pa.string(), nullable=False),
        pa.field("materialization_status", pa.string(), nullable=False),
        pa.field("outline_status", pa.string(), nullable=False),
        pa.field("region_status", pa.string(), nullable=False),
        pa.field("render_status", pa.string(), nullable=False),
        pa.field("footprint_count", pa.int64(), nullable=False),
        pa.field("pad_count", pa.int64(), nullable=False),
        pa.field("artifact_root_id", pa.string(), nullable=False),
        pa.field("artifact_relative_path", pa.string(), nullable=False),
        pa.field("normalized_sha256", pa.string(), nullable=False),
        pa.field("evidence_uri", pa.string(), nullable=False),
        pa.field("input_fingerprint", pa.string(), nullable=False),
        pa.field("config_fingerprint", pa.string(), nullable=False),
    ],
    metadata={
        b"ecad_corpus.table_name": b"normalization_recoveries",
        b"ecad_corpus.table_schema_version": RECOVERY_SCHEMA_VERSION.encode(),
    },
)


@dataclass(frozen=True, slots=True)
class CompositionSummary:
    output_root: Path
    parent_rows: int
    parent_successes: int
    recovery_candidates: int
    added_materializations: int
    effective_materializations: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parquet_bytes(rows: list[dict[str, Any]], schema: pa.Schema | None = None) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def _contained_artifact(root: Path, relative: str) -> Path:
    pure = Path(relative)
    if pure.is_absolute() or not relative or any(part in {"", ".", ".."} for part in pure.parts):
        raise ValueError(f"recovery artifact path is not lexically contained: {relative!r}")
    return root.joinpath(*pure.parts)


def _validate_recovery(row: dict[str, Any], artifact_roots: dict[str, Path]) -> Path:
    for field in ("content_sha256", "normalized_sha256"):
        if not _SHA256.fullmatch(str(row[field])):
            raise ValueError(f"invalid {field} for recovery {row['recovery_id']}")
    if row["effective_status"] not in _ALLOWED_EFFECTIVE:
        raise ValueError(f"invalid effective status: {row['effective_status']}")
    if row["materialization_status"] not in _ALLOWED_MATERIALIZATION:
        raise ValueError("accepted recovery must be a populated materialization")
    if row["outline_status"] not in _ALLOWED_OUTLINE:
        raise ValueError(f"invalid outline status: {row['outline_status']}")
    if row["region_status"] not in _ALLOWED_REGION:
        raise ValueError(f"invalid region status: {row['region_status']}")
    if row["render_status"] not in _ALLOWED_RENDER:
        raise ValueError(f"invalid render status: {row['render_status']}")
    if int(row["footprint_count"]) < 1 or int(row["pad_count"]) < 1:
        raise ValueError("accepted recovery must contain at least one footprint and pad")
    root_id = str(row["artifact_root_id"])
    if root_id not in artifact_roots:
        raise ValueError(f"missing artifact root mapping: {root_id}")
    artifact = _contained_artifact(artifact_roots[root_id], str(row["artifact_relative_path"]))
    if not artifact.is_file():
        raise ValueError(f"missing recovery artifact: {root_id}:{row['artifact_relative_path']}")
    if _sha256_file(artifact) != row["normalized_sha256"]:
        raise ValueError(f"recovery artifact checksum mismatch: {row['recovery_id']}")
    return artifact


def compose_normalization_version(
    *,
    parent_attempts: Path,
    recovery_records: Path,
    artifact_roots: dict[str, Path],
    output_root: Path,
    parent_version_id: str,
    version_id: str,
) -> CompositionSummary:
    """Reference parent successes unchanged and overlay validated recovery artifacts."""

    input_checksums = {
        "parent_attempts": _sha256_file(parent_attempts),
        "recovery_records": _sha256_file(recovery_records),
    }
    if output_root.exists():
        success_path = output_root / "success.json"
        if not success_path.is_file():
            raise ValueError(f"existing output lacks success manifest: {output_root}")
        manifest = json.loads(success_path.read_text())
        if (
            manifest.get("implementation_version") != COMPOSITION_VERSION
            or manifest.get("input_checksums") != input_checksums
            or manifest.get("version_id") != version_id
            or manifest.get("parent_version_id") != parent_version_id
        ):
            raise ValueError(
                "existing composed normalization has another input/version fingerprint"
            )
        return CompositionSummary(
            output_root,
            manifest["parent_rows"],
            manifest["parent_successes"],
            manifest["recovery_candidates"],
            manifest["added_materializations"],
            manifest["effective_materializations"],
        )

    parent = pq.read_table(parent_attempts).to_pylist()
    recoveries_table = pq.read_table(recovery_records)
    schema_version = (recoveries_table.schema.metadata or {}).get(
        b"ecad_corpus.table_schema_version"
    )
    if schema_version != RECOVERY_SCHEMA_VERSION.encode():
        raise ValueError("recovery table has the wrong or missing schema version")
    recoveries = recoveries_table.cast(RECOVERY_SCHEMA).to_pylist()
    parent_by_content: dict[str, dict[str, Any]] = {}
    for row in parent:
        content = str(row["content_sha256"])
        if content in parent_by_content:
            raise ValueError(f"duplicate parent content: {content}")
        parent_by_content[content] = row

    recovery_ids: set[str] = set()
    by_content: dict[str, list[dict[str, Any]]] = {}
    for row in recoveries:
        recovery_id = str(row["recovery_id"])
        if recovery_id in recovery_ids:
            raise ValueError(f"duplicate recovery ID: {recovery_id}")
        recovery_ids.add(recovery_id)
        content = str(row["content_sha256"])
        if content not in parent_by_content:
            raise ValueError(f"recovery content absent from parent: {content}")
        if parent_by_content[content]["status"] == "succeeded":
            raise ValueError(f"recovery would replace a parent success: {content}")
        _validate_recovery(row, artifact_roots)
        by_content.setdefault(content, []).append(row)

    selected: dict[str, dict[str, Any]] = {}
    for content, candidates in by_content.items():
        ordered = sorted(candidates, key=lambda row: (int(row["priority"]), row["recovery_id"]))
        if len(ordered) > 1 and ordered[0]["priority"] == ordered[1]["priority"]:
            raise ValueError(f"ambiguous equal-priority recoveries for {content}")
        selected[content] = ordered[0]

    composed = []
    for content in sorted(parent_by_content):
        base = parent_by_content[content]
        recovery = selected.get(content)
        parent_success = base["status"] == "succeeded"
        if parent_success:
            effective_status = "validated"
            effective_reason = str(base["reason_code"])
            source = "parent"
            artifact_uri = (
                f"normalization-version://{parent_version_id}/attempt/{base['attempt_id']}"
            )
        elif recovery:
            effective_status = recovery["effective_status"]
            effective_reason = recovery["reason_code"]
            source = "recovery"
            artifact_uri = (
                f"artifact-root://{recovery['artifact_root_id']}/"
                f"{recovery['artifact_relative_path']}"
            )
        else:
            effective_status = "rejected"
            effective_reason = str(base["reason_code"])
            source = "parent_rejection"
            artifact_uri = None
        composed.append(
            {
                "content_sha256": content,
                "parent_attempt_id": base["attempt_id"],
                "parent_status": base["status"],
                "parent_reason_code": base["reason_code"],
                "parent_detected_format": base["detected_format"],
                "effective_status": effective_status,
                "effective_reason_code": effective_reason,
                "effective_source": source,
                "recovery_id": recovery["recovery_id"] if recovery else None,
                "implementation": recovery["implementation"] if recovery else None,
                "implementation_version": recovery["implementation_version"] if recovery else None,
                "materialization_status": recovery["materialization_status"]
                if recovery
                else ("populated" if parent_success else "none"),
                "outline_status": recovery["outline_status"]
                if recovery
                else ("validated" if parent_success else "unknown"),
                "region_status": recovery["region_status"]
                if recovery
                else ("not_assessed" if parent_success else "none"),
                "render_status": recovery["render_status"]
                if recovery
                else ("validated" if parent_success else "not_attempted"),
                "footprint_count": recovery["footprint_count"]
                if recovery
                else base.get("footprint_count"),
                "pad_count": recovery["pad_count"] if recovery else base.get("pad_count"),
                "normalized_sha256": recovery["normalized_sha256"]
                if recovery
                else base.get("normalized_sha256"),
                "artifact_uri": artifact_uri,
                "evidence_uri": recovery["evidence_uri"] if recovery else None,
            }
        )

    parent_successes = sum(row["status"] == "succeeded" for row in parent)
    effective_materializations = sum(
        row["effective_status"] in _ALLOWED_EFFECTIVE for row in composed
    )
    counts = Counter(row["effective_status"] for row in composed)
    reason_counts = Counter(row["effective_reason_code"] for row in composed)
    fingerprint = stable_fingerprint(
        {
            "implementation": COMPOSITION_VERSION,
            "parent_version_id": parent_version_id,
            "version_id": version_id,
            "inputs": input_checksums,
            "selected": [
                (content, selected[content]["recovery_id"], selected[content]["normalized_sha256"])
                for content in sorted(selected)
            ],
        },
        domain="ecad-corpus.normalization-version-composition/v1",
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    try:
        (staging / "attempts.parquet").write_bytes(_parquet_bytes(composed))
        (staging / "recovery_candidates.parquet").write_bytes(
            _parquet_bytes(
                sorted(
                    recoveries,
                    key=lambda row: (row["content_sha256"], row["priority"], row["recovery_id"]),
                ),
                RECOVERY_SCHEMA,
            )
        )
        (staging / "selected_recoveries.parquet").write_bytes(
            _parquet_bytes([selected[key] for key in sorted(selected)], RECOVERY_SCHEMA)
        )
        artifacts = {
            name: _sha256_file(staging / name)
            for name in (
                "attempts.parquet",
                "recovery_candidates.parquet",
                "selected_recoveries.parquet",
            )
        }
        summary = {
            "implementation_version": COMPOSITION_VERSION,
            "version_id": version_id,
            "parent_version_id": parent_version_id,
            "composition_fingerprint": fingerprint,
            "parent_rows": len(parent),
            "parent_successes": parent_successes,
            "recovery_candidates": len(recoveries),
            "added_materializations": len(selected),
            "effective_materializations": effective_materializations,
            "effective_counts": dict(sorted(counts.items())),
            "effective_reason_counts": dict(sorted(reason_counts.items())),
            "parent_artifacts_copied": False,
            "recovery_artifacts_copied": False,
            "input_checksums": input_checksums,
            "artifact_checksums": artifacts,
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        summary["artifact_checksums"]["summary.json"] = _sha256_file(staging / "summary.json")
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_root)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return CompositionSummary(
        output_root,
        len(parent),
        parent_successes,
        len(recoveries),
        len(selected),
        effective_materializations,
    )
