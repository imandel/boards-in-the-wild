"""Generic, non-destructive import of explicitly registered legacy decision tables."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.schema import derive_id
from ecad_corpus.storage import (
    atomic_write_bytes,
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)


@dataclass(frozen=True, slots=True)
class ObservationInput:
    key: str
    task: str
    path: Path


def import_legacy_observations(
    *, snapshot_id: str, inputs: tuple[ObservationInput, ...], output_root: Path
) -> Path:
    inventory = [(x.key, x.task, _sha(x.path)) for x in inputs]
    fp = hashlib.sha256(b"ecad-corpus.legacy-observations/v1\0" + _json(inventory)).hexdigest()
    final = output_root / "legacy_observations" / fp
    if final.exists():
        return final
    observations = []
    sources = []
    for spec in inputs:
        native = _read(spec.path)
        sources.append(
            {
                "legacy_observation_source_key": spec.key,
                "task": spec.task,
                "format": spec.path.suffix.lower().lstrip("."),
                "content_sha256": _sha(spec.path),
                "row_count": len(native),
            }
        )
        for i, (native_key, row) in enumerate(native, 1):
            payload = json.dumps(
                row, ensure_ascii=False, default=str, sort_keys=True, separators=(",", ":")
            )
            subject = _subject(row, native_key, i)
            oid = derive_id(
                "legacy_observation",
                snapshot_id.encode(),
                spec.key.encode(),
                str(i).encode(),
                payload.encode(),
            )
            observations.append(
                {
                    "legacy_observation_id": oid,
                    "snapshot_id": snapshot_id,
                    "source_key": spec.key,
                    "task": spec.task,
                    "origin": "legacy_import",
                    "subject_type": "legacy_unresolved",
                    "legacy_subject_id": subject,
                    "legacy_row_number": i,
                    "payload_json": payload,
                }
            )
    schemas = {
        "observation_sources": pa.schema(
            [
                pa.field("legacy_observation_source_key", pa.string(), False),
                pa.field("task", pa.string(), False),
                pa.field("format", pa.string(), False),
                pa.field("content_sha256", pa.string(), False),
                pa.field("row_count", pa.int64(), False),
            ]
        ),
        "observations": pa.schema(
            [
                pa.field("legacy_observation_id", pa.string(), False),
                pa.field("snapshot_id", pa.string(), False),
                pa.field("source_key", pa.string(), False),
                pa.field("task", pa.string(), False),
                pa.field("origin", pa.string(), False),
                pa.field("subject_type", pa.string(), False),
                pa.field("legacy_subject_id", pa.string(), False),
                pa.field("legacy_row_number", pa.int64(), False),
                pa.field("payload_json", pa.string(), False),
            ]
        ),
    }
    data = {"observation_sources": sources, "observations": observations}
    staging = create_staging_directory(final)
    try:
        artifacts = {}
        for name, rows in data.items():
            path = staging / f"{name}.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    sorted(rows, key=lambda r: next(iter(r.values()))),
                    schema=schemas[name].with_metadata(
                        {b"ecad_corpus.table_schema_version": b"ecad-corpus.legacy-observations/v1"}
                    ),
                ),
                path,
                compression="zstd",
                use_dictionary=False,
                write_statistics=False,
            )
            artifacts[name] = {
                "relative_uri": path.name,
                "row_count": len(rows),
                "content_sha256": _sha(path),
            }
        atomic_write_bytes(
            staging / "success.json",
            _json(
                {
                    "fingerprint": fp,
                    "snapshot_id": snapshot_id,
                    "source_count": len(sources),
                    "observation_count": len(observations),
                    "artifacts": artifacts,
                    "inputs": inventory,
                }
            ),
        )
        promote_directory(staging, final)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return final


def _read(path: Path) -> list[tuple[str | None, Any]]:
    if path.suffix.lower() == ".parquet":
        return [(None, row) for row in pq.read_table(path).to_pylist()]
    if path.suffix.lower() == ".csv":
        csv.field_size_limit(max(csv.field_size_limit(), 64 * 1024 * 1024))
        with path.open(newline="", encoding="utf-8") as f:
            return [(None, row) for row in csv.DictReader(f)]
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        return [(str(k), v) for k, v in value.items()]
    if isinstance(value, list):
        return [(None, v) for v in value]
    return [(None, value)]


def _subject(row: Any, key: str | None, index: int) -> str:
    if isinstance(row, dict):
        for field in (
            "subject_id",
            "match_id",
            "photo_id",
            "photo_path",
            "image_path",
            "candidate_id",
            "cad_side_key",
            "board_id",
        ):
            value = row.get(field)
            if value is not None and str(value):
                return str(value)
    return key or f"legacy-row-{index}"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1024 * 1024):
            h.update(b)
    return h.hexdigest()


def _json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, default=str, sort_keys=True, separators=(",", ":")
    ).encode()


__all__ = ["ObservationInput", "import_legacy_observations"]
