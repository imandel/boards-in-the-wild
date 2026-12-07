"""Deterministic targeted plan for audited Eagle-binary normalization rescues."""

from __future__ import annotations

import hashlib
import json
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

from .planning import MATRIX_SCHEMA

PCB_RND_RESCUE_PLAN_VERSION = "normalization-pcbrnd-rescue-plan/v1"
TARGET_CLASSIFICATION = "eagle_source_preservation_fallback"


@dataclass(frozen=True, slots=True)
class PcbRndRescuePlanSummary:
    output_root: Path
    matrix_path: Path
    plan_fingerprint: str
    unique_contents: int
    legacy_rows: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parquet_bytes(rows: list[dict[str, Any]]) -> bytes:
    table = pa.Table.from_pylist(rows, schema=MATRIX_SCHEMA)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def build_pcbrnd_rescue_plan(
    *,
    rejection_classifications: Path,
    production_work_items: Path,
    output_root: Path,
    expected_unique_contents: int = 120,
    expected_legacy_rows: int = 122,
) -> PcbRndRescuePlanSummary:
    """Crosswalk audited fallback rows to hashed production representatives.

    This planning step reads only canonical Parquet evidence. Source bytes are read later by
    the explicitly bounded normalization runner.
    """

    input_checksums = {
        "rejection_classifications": _sha256(rejection_classifications),
        "production_work_items": _sha256(production_work_items),
    }
    if (output_root / "success.json").exists():
        prior = json.loads((output_root / "success.json").read_text())
        if prior.get("implementation_version") != PCB_RND_RESCUE_PLAN_VERSION:
            raise ValueError("existing pcb-rnd rescue plan uses another implementation")
        if prior.get("input_checksums") != input_checksums:
            raise ValueError("pcb-rnd rescue plan inputs changed; use a new output root")
        return PcbRndRescuePlanSummary(
            output_root=output_root,
            matrix_path=output_root / "matrix.parquet",
            plan_fingerprint=prior["plan_fingerprint"],
            unique_contents=prior["unique_contents"],
            legacy_rows=prior["legacy_rows"],
        )

    rejection_rows = [
        row
        for row in pq.read_table(rejection_classifications).to_pylist()
        if row.get("classification_reason") == TARGET_CLASSIFICATION
    ]
    contents = sorted({str(row["content_sha256"]) for row in rejection_rows})
    if len(rejection_rows) != expected_legacy_rows or len(contents) != expected_unique_contents:
        raise ValueError(
            f"audited fallback scope mismatch: {len(rejection_rows)} rows / {len(contents)} "
            f"contents; expected {expected_legacy_rows}/{expected_unique_contents}"
        )

    work_by_content = {
        str(row["content_sha256"]): row for row in pq.read_table(production_work_items).to_pylist()
    }
    missing = [content for content in contents if content not in work_by_content]
    if missing:
        raise ValueError(
            f"{len(missing)} audited Eagle contents missing from production work items"
        )

    matrix_rows = []
    for index, content in enumerate(contents):
        row = work_by_content[content]
        matrix_rows.append(
            {
                "matrix_index": index,
                "normalization_input_id": f"pcbrnd_rescue_{content}",
                "file_location_id": str(row["representative_file_location_id"]),
                "logical_root_id": str(row["logical_root_id"]),
                "relative_path": str(row["relative_path"]),
                "path_bytes_b64": row.get("path_bytes_b64"),
                "size_bytes": int(row["size_bytes"]),
                "mtime_ns": int(row["mtime_ns"]),
                "matrix_group": "eagle_binary_pcbrnd_rescue",
                "selection_bucket": "audited_legacy_source_preservation",
                "legacy_cad_format": "eagle",
                "legacy_status": "ok_or_cached",
                "legacy_success": True,
                "legacy_error_class": None,
                "legacy_error_message": "legacy success preserved source bytes without conversion",
                "project_context_paths": [],
                "input_fingerprint": str(row["input_fingerprint"]),
            }
        )

    plan_fingerprint = stable_fingerprint(
        {
            "implementation_version": PCB_RND_RESCUE_PLAN_VERSION,
            "input_checksums": input_checksums,
            "contents": contents,
            "target_classification": TARGET_CLASSIFICATION,
        },
        domain="ecad-corpus.normalization.pcbrnd-rescue-plan/v1",
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    try:
        matrix_bytes = _parquet_bytes(matrix_rows)
        (staging / "matrix.parquet").write_bytes(matrix_bytes)
        manifest = {
            "implementation_version": PCB_RND_RESCUE_PLAN_VERSION,
            "plan_fingerprint": plan_fingerprint,
            "target_classification": TARGET_CLASSIFICATION,
            "unique_contents": len(contents),
            "legacy_rows": len(rejection_rows),
            "input_checksums": input_checksums,
            "artifact_checksums": {
                "matrix.parquet": hashlib.sha256(matrix_bytes).hexdigest(),
            },
        }
        payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        (staging / "plan.json").write_text(payload)
        (staging / "success.json").write_text(payload)
        promote_directory(staging, output_root)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return PcbRndRescuePlanSummary(
        output_root=output_root,
        matrix_path=output_root / "matrix.parquet",
        plan_fingerprint=plan_fingerprint,
        unique_contents=len(contents),
        legacy_rows=len(rejection_rows),
    )
