"""Import the historical unified manifest strictly as non-authoritative evidence."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.schema import derive_id, escape_relative_path, validate_relative_path_bytes
from ecad_corpus.storage import (
    atomic_write_bytes,
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

LEGACY_MANIFEST_IMPORT_VERSION = "2"


@dataclass(frozen=True, slots=True)
class LegacyRootBinding:
    logical_root_id: str
    runtime_root: Path
    records_parquet: Path


@dataclass(frozen=True, slots=True)
class LegacyManifestSummary:
    fingerprint: str
    directory: Path
    row_count: int
    claim_count: int
    matched_claim_count: int
    issue_count: int


def import_legacy_manifest(
    *, snapshot_id: str, manifest_csv: Path, roots: tuple[LegacyRootBinding, ...], output_root: Path
) -> LegacyManifestSummary:
    inputs = {
        "version": LEGACY_MANIFEST_IMPORT_VERSION,
        "snapshot_id": snapshot_id,
        "manifest_sha256": _sha(manifest_csv),
        "catalogs": [(r.logical_root_id, _sha(r.records_parquet)) for r in roots],
    }
    fingerprint = hashlib.sha256(b"ecad-corpus.legacy-manifest/v1\0" + _json(inputs)).hexdigest()
    final = output_root / "legacy_evidence" / fingerprint
    if final.exists():
        return _summary(final)
    indexes = {
        r.logical_root_id: {
            p: i
            for p, i in zip(
                pq.read_table(r.records_parquet, columns=["relative_path"])[
                    "relative_path"
                ].to_pylist(),
                pq.read_table(r.records_parquet, columns=["file_location_id"])[
                    "file_location_id"
                ].to_pylist(),
                strict=True,
            )
        }
        for r in roots
    }
    root_paths = sorted(
        ((r.logical_root_id, r.runtime_root.resolve()) for r in roots),
        key=lambda x: len(str(x[1])),
        reverse=True,
    )
    rows = []
    claims = []
    issues = []
    csv.field_size_limit(max(csv.field_size_limit(), 64 * 1024 * 1024))
    with manifest_csv.open(newline="", encoding="utf-8") as stream:
        for row_number, row in enumerate(csv.DictReader(stream), 1):
            payload = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            row_id = derive_id(
                "legacy_manifest_row",
                snapshot_id.encode(),
                str(row_number).encode(),
                payload.encode(),
            )
            rows.append(
                {
                    "legacy_manifest_row_id": row_id,
                    "snapshot_id": snapshot_id,
                    "legacy_row_number": row_number,
                    "evidence_type": "legacy_manifest_relation",
                    "payload_json": payload,
                }
            )
            values = [
                ("source_board_file", row.get("source_board_file") or ""),
                ("board_file", row.get("board_file") or ""),
            ]
            values.extend(
                ("photo_path", value)
                for value in (row.get("photo_paths") or "").split("|")
                if value
            )
            for role, value in values:
                claim_id = derive_id(
                    "legacy_manifest_claim", row_id.encode(), role.encode(), value.encode()
                )
                root_id, relative = _resolve(value, root_paths)
                location_id = (
                    indexes.get(root_id, {}).get(relative) if root_id and relative else None
                )
                status = (
                    "matched"
                    if location_id
                    else ("outside_registered_roots" if root_id is None else "missing")
                )
                claims.append(
                    {
                        "legacy_manifest_claim_id": claim_id,
                        "legacy_manifest_row_id": row_id,
                        "claim_role": role,
                        "original_path": value,
                        "logical_root_id": root_id,
                        "relative_path": relative,
                        "file_location_id": location_id,
                        "match_status": status,
                    }
                )
                if status != "matched":
                    issue_id = derive_id(
                        "legacy_manifest_issue", claim_id.encode(), status.encode()
                    )
                    issues.append(
                        {
                            "legacy_manifest_issue_id": issue_id,
                            "legacy_manifest_claim_id": claim_id,
                            "reason_code": f"legacy_claim_{status}",
                            "detail": value,
                        }
                    )
    schemas = {
        "legacy_manifest_rows": pa.schema(
            [
                pa.field("legacy_manifest_row_id", pa.string(), False),
                pa.field("snapshot_id", pa.string(), False),
                pa.field("legacy_row_number", pa.int64(), False),
                pa.field("evidence_type", pa.string(), False),
                pa.field("payload_json", pa.string(), False),
            ]
        ),
        "legacy_manifest_file_claims": pa.schema(
            [
                pa.field("legacy_manifest_claim_id", pa.string(), False),
                pa.field("legacy_manifest_row_id", pa.string(), False),
                pa.field("claim_role", pa.string(), False),
                pa.field("original_path", pa.string(), False),
                pa.field("logical_root_id", pa.string()),
                pa.field("relative_path", pa.string()),
                pa.field("file_location_id", pa.string()),
                pa.field("match_status", pa.string(), False),
            ]
        ),
        "legacy_manifest_issues": pa.schema(
            [
                pa.field("legacy_manifest_issue_id", pa.string(), False),
                pa.field("legacy_manifest_claim_id", pa.string(), False),
                pa.field("reason_code", pa.string(), False),
                pa.field("detail", pa.string(), False),
            ]
        ),
    }
    data = {
        "legacy_manifest_rows": rows,
        "legacy_manifest_file_claims": claims,
        "legacy_manifest_issues": issues,
    }
    staging = create_staging_directory(final)
    try:
        artifacts = {}
        for name, items in data.items():
            path = staging / f"{name}.parquet"
            table = pa.Table.from_pylist(
                sorted(items, key=lambda x: next(iter(x.values()))),
                schema=schemas[name].with_metadata(
                    {
                        b"ecad_corpus.table_schema_version": b"ecad-corpus.legacy-manifest-evidence/v1",
                        b"ecad_corpus.table_name": name.encode(),
                    }
                ),
            )
            pq.write_table(
                table, path, compression="zstd", use_dictionary=False, write_statistics=False
            )
            artifacts[name] = {
                "relative_uri": path.name,
                "row_count": len(items),
                "content_sha256": _sha(path),
            }
        manifest = {
            "fingerprint": fingerprint,
            "implementation_version": LEGACY_MANIFEST_IMPORT_VERSION,
            "snapshot_id": snapshot_id,
            "counts": {
                "rows": len(rows),
                "claims": len(claims),
                "matched_claims": sum(c["match_status"] == "matched" for c in claims),
                "issues": len(issues),
            },
            "artifacts": artifacts,
            "inputs": inputs,
        }
        atomic_write_bytes(staging / "success.json", _json(manifest))
        promote_directory(staging, final)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return _summary(final)


def _resolve(value: str, roots: list[tuple[str, Path]]) -> tuple[str | None, str | None]:
    path = Path(value)
    if not path.is_absolute():
        return None, None
    for root_id, root in roots:
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        raw = relative.as_posix().encode("utf-8")
        validate_relative_path_bytes(raw)
        return root_id, escape_relative_path(raw)
    return None, None


def _summary(path: Path) -> LegacyManifestSummary:
    d = json.loads((path / "success.json").read_text())
    c = d["counts"]
    return LegacyManifestSummary(
        d["fingerprint"], path, c["rows"], c["claims"], c["matched_claims"], c["issues"]
    )


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1024 * 1024):
            h.update(b)
    return h.hexdigest()


def _json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


__all__ = [
    "LEGACY_MANIFEST_IMPORT_VERSION",
    "LegacyManifestSummary",
    "LegacyRootBinding",
    "import_legacy_manifest",
]
