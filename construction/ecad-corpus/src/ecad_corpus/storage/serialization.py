"""Canonical and inspection table serialization for Stage 1 catalog outputs.

The promoted Stage 1 catalog backend is :class:`ParquetTableSerializer`.  Its schemas,
row order, writer settings, artifact checksum, and schema metadata are explicit.  The
canonical equality contract remains stable ID-sorted row equality rather than Parquet
byte identity: Parquet libraries may encode equivalent tables differently across
versions.

``JsonlTableSerializer`` remains available only for small inspection/transport uses. It
is deliberately rejected by :class:`ecad_corpus.storage.CatalogOutputStore`.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.parquet as pq

from .atomic import atomic_write_bytes, fsync_directory, fsync_file

Row = Mapping[str, Any]

CANONICAL_PARQUET_SERIALIZER = "parquet-canonical-v1"
CANONICAL_PARQUET_FORMAT_VERSION = "ecad-corpus.parquet/v1"
_RECORDS_SCHEMA_VERSION = "ecad-corpus.catalog.records/v1"
_ISSUES_SCHEMA_VERSION = "ecad-corpus.catalog.issues/v1"
_RESULTS_SCHEMA_VERSION = "ecad-corpus.catalog.results/v1"


class TableSerializationError(ValueError):
    """A table cannot be represented or verified by its declared serializer."""


def _is_safe_artifact_filename(value: str) -> bool:
    return (
        bool(value)
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
        and "\x00" not in value
    )


class TableSerializer(Protocol):
    """Write/read one table and return immutable inventory metadata."""

    name: str
    canonical: bool

    def schema_version_for(self, table_name: str) -> str | None:
        """Return the table schema version, if this backend owns one."""

    def write_table(
        self,
        directory: Path,
        table_name: str,
        rows: Iterable[Row],
        *,
        sort_key: Callable[[Row], object],
    ) -> TableArtifact: ...

    def read_table(self, directory: Path, artifact: TableArtifact) -> list[dict[str, Any]]:
        """Read and validate one artifact's backend-specific representation."""


@dataclass(frozen=True, slots=True)
class TableArtifact:
    """Immutable table inventory attached to a promoted shard/merge manifest."""

    table_name: str
    relative_uri: str
    serializer: str
    schema_version: str | None
    row_count: int
    row_fingerprint: str
    content_sha256: str
    canonical: bool = False

    def to_mapping(self) -> dict[str, object]:
        return {
            "table_name": self.table_name,
            "relative_uri": self.relative_uri,
            "serializer": self.serializer,
            "schema_version": self.schema_version,
            "row_count": self.row_count,
            "row_fingerprint": self.row_fingerprint,
            "content_sha256": self.content_sha256,
            "canonical": self.canonical,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> TableArtifact:
        expected = {
            "table_name",
            "relative_uri",
            "serializer",
            "schema_version",
            "row_count",
            "row_fingerprint",
            "content_sha256",
            "canonical",
        }
        if set(value) != expected:
            raise TableSerializationError(
                f"artifact fields must be exactly {sorted(expected)!r}, got {sorted(value)!r}"
            )
        table_name = value["table_name"]
        relative_uri = value["relative_uri"]
        serializer = value["serializer"]
        schema_version = value["schema_version"]
        row_count = value["row_count"]
        row_fingerprint = value["row_fingerprint"]
        content_sha256 = value["content_sha256"]
        canonical = value["canonical"]
        if not all(
            isinstance(item, str) and item for item in (table_name, relative_uri, serializer)
        ):
            raise TableSerializationError(
                "artifact table_name, relative_uri, and serializer must be text"
            )
        assert isinstance(relative_uri, str)
        if not _is_safe_artifact_filename(relative_uri):
            raise TableSerializationError("artifact relative_uri must be one safe filename")
        if schema_version is not None and (
            not isinstance(schema_version, str) or not schema_version
        ):
            raise TableSerializationError("artifact schema_version must be text or null")
        if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 0:
            raise TableSerializationError("artifact row_count must be a non-negative integer")
        if not _is_sha256_hex(row_fingerprint):
            raise TableSerializationError("artifact row_fingerprint must be a SHA-256 hex digest")
        if not _is_sha256_hex(content_sha256):
            raise TableSerializationError("artifact content_sha256 must be a SHA-256 hex digest")
        if not isinstance(canonical, bool):
            raise TableSerializationError("artifact canonical must be a boolean")
        return cls(
            table_name=table_name,
            relative_uri=relative_uri,
            serializer=serializer,
            schema_version=schema_version,
            row_count=row_count,
            row_fingerprint=row_fingerprint,
            content_sha256=content_sha256,
            canonical=canonical,
        )


def canonical_json_bytes(value: object) -> bytes:
    """Encode a machine-readable manifest or row deterministically."""

    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def rows_fingerprint(rows: Iterable[Row]) -> str:
    """Fingerprint rows in their caller-defined deterministic order."""

    digest = hashlib.sha256(b"ecad-corpus.storage.rows/v1\0")
    for row in rows:
        encoded = canonical_json_bytes(dict(row))
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _is_sha256_hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _ordered_rows(
    rows: Iterable[Row], sort_key: Callable[[Row], object]
) -> tuple[dict[str, Any], ...]:
    return tuple(sorted((dict(row) for row in rows), key=sort_key))


def _safe_artifact_path(directory: Path, relative_uri: str) -> Path:
    if not _is_safe_artifact_filename(relative_uri):
        raise TableSerializationError(f"unsafe table artifact URI: {relative_uri!r}")
    return directory / relative_uri


@dataclass(frozen=True, slots=True)
class JsonlTableSerializer:
    """A non-canonical JSONL serializer for explicitly disposable inspection output."""

    name: str = "jsonl-inspection-v1"
    canonical: bool = False

    def schema_version_for(self, table_name: str) -> None:
        del table_name
        return None

    def write_table(
        self,
        directory: Path,
        table_name: str,
        rows: Iterable[Row],
        *,
        sort_key: Callable[[Row], object],
    ) -> TableArtifact:
        ordered_rows = _ordered_rows(rows, sort_key)
        payload = b"".join(canonical_json_bytes(row) + b"\n" for row in ordered_rows)
        filename = f"{table_name}.jsonl"
        atomic_write_bytes(directory / filename, payload)
        return TableArtifact(
            table_name=table_name,
            relative_uri=filename,
            serializer=self.name,
            schema_version=None,
            row_count=len(ordered_rows),
            row_fingerprint=rows_fingerprint(ordered_rows),
            content_sha256=hashlib.sha256(payload).hexdigest(),
            canonical=False,
        )

    def read_table(self, directory: Path, artifact: TableArtifact) -> list[dict[str, Any]]:
        if artifact.serializer != self.name or artifact.canonical:
            raise TableSerializationError("artifact does not use this JSONL inspection serializer")
        if artifact.schema_version is not None:
            raise TableSerializationError(
                "JSONL inspection artifacts must not claim a schema version"
            )
        path = _safe_artifact_path(directory, artifact.relative_uri)
        try:
            payload = path.read_bytes()
            rows = [json.loads(line) for line in payload.splitlines()]
        except (OSError, json.JSONDecodeError) as error:
            raise TableSerializationError(f"could not read JSONL artifact: {path}") from error
        if any(not isinstance(row, dict) for row in rows):
            raise TableSerializationError("JSONL table has non-object rows")
        if hashlib.sha256(payload).hexdigest() != artifact.content_sha256:
            raise TableSerializationError("JSONL artifact content checksum mismatch")
        return rows


def _schema(table_name: str, schema_version: str, fields: list[pa.Field]) -> pa.Schema:
    return pa.schema(
        fields,
        metadata={
            b"ecad_corpus.format": CANONICAL_PARQUET_FORMAT_VERSION.encode("ascii"),
            b"ecad_corpus.table_name": table_name.encode("ascii"),
            b"ecad_corpus.table_schema_version": schema_version.encode("ascii"),
        },
    )


_CANONICAL_SCHEMAS: dict[str, tuple[str, pa.Schema]] = {
    "records": (
        _RECORDS_SCHEMA_VERSION,
        _schema(
            "records",
            _RECORDS_SCHEMA_VERSION,
            [
                pa.field("file_location_id", pa.string(), nullable=False),
                pa.field("snapshot_id", pa.string(), nullable=False),
                pa.field("logical_root_id", pa.string(), nullable=False),
                pa.field("relative_path", pa.string(), nullable=False),
                pa.field("path_bytes_b64", pa.string()),
                pa.field("basename", pa.string(), nullable=False),
                pa.field("suffix", pa.string(), nullable=False),
                pa.field("entry_type", pa.string(), nullable=False),
                pa.field("symlink_target", pa.string()),
                pa.field("symlink_target_bytes_b64", pa.string()),
                pa.field("symlink_target_kind", pa.string()),
                pa.field("size_bytes", pa.uint64()),
                pa.field("mtime_ns", pa.int64()),
                pa.field("mode", pa.uint32()),
                pa.field("uid", pa.uint64()),
                pa.field("gid", pa.uint64()),
                pa.field("inode", pa.uint64()),
                pa.field("device", pa.uint64()),
                pa.field("nlink", pa.uint64()),
                pa.field("stat_status", pa.string(), nullable=False),
                pa.field("content_sha256", pa.string()),
                pa.field("classification_status", pa.string(), nullable=False),
            ],
        ),
    ),
    "issues": (
        _ISSUES_SCHEMA_VERSION,
        _schema(
            "issues",
            _ISSUES_SCHEMA_VERSION,
            [
                pa.field("snapshot_id", pa.string(), nullable=False),
                pa.field("logical_root_id", pa.string(), nullable=False),
                pa.field("relative_path", pa.string(), nullable=False),
                pa.field("path_bytes_b64", pa.string()),
                pa.field("operation", pa.string(), nullable=False),
                pa.field("reason_code", pa.string(), nullable=False),
                pa.field("error_type", pa.string()),
                pa.field("errno", pa.int64()),
                pa.field("message", pa.string()),
            ],
        ),
    ),
    "results": (
        _RESULTS_SCHEMA_VERSION,
        _schema(
            "results",
            _RESULTS_SCHEMA_VERSION,
            [
                pa.field("canonical_id", pa.string(), nullable=False),
                pa.field("status", pa.string(), nullable=False),
                pa.field("output_fingerprint", pa.string()),
                pa.field("reason_code", pa.string()),
                pa.field("error_type", pa.string()),
                pa.field("error_message", pa.string()),
                pa.field("created_at", pa.string()),
                pa.field("runtime_seconds", pa.float64()),
            ],
        ),
    ),
}


def canonical_schema(table_name: str) -> pa.Schema:
    """Return the version-pinned canonical schema for a promoted Stage 1 table."""

    try:
        return _CANONICAL_SCHEMAS[table_name][1]
    except KeyError as error:
        raise TableSerializationError(
            f"no canonical Parquet schema for table {table_name!r}"
        ) from error


def canonical_schema_version(table_name: str) -> str:
    """Return the version identifier paired with :func:`canonical_schema`."""

    try:
        return _CANONICAL_SCHEMAS[table_name][0]
    except KeyError as error:
        raise TableSerializationError(
            f"no canonical Parquet schema for table {table_name!r}"
        ) from error


def _validate_canonical_rows(table_name: str, rows: tuple[dict[str, Any], ...]) -> None:
    expected = set(canonical_schema(table_name).names)
    for index, row in enumerate(rows):
        actual = set(row)
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        if missing or unknown:
            raise TableSerializationError(
                f"{table_name} row {index} fields differ from the v1 schema; "
                f"missing={missing!r}, unknown={unknown!r}"
            )


def _write_parquet_atomically(destination: Path, table: pa.Table) -> None:
    """Write and fsync an immutable file inside a not-yet-promoted staging directory."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        pq.write_table(
            table,
            temporary,
            compression="zstd",
            compression_level=3,
            use_dictionary=False,
            write_statistics=False,
            row_group_size=65_536,
            version="2.6",
            data_page_version="1.0",
        )
        fsync_file(temporary)
        os.replace(temporary, destination)
        fsync_directory(destination.parent)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class ParquetTableSerializer:
    """The strict, versioned canonical Parquet backend for Stage 1 tables."""

    name: str = CANONICAL_PARQUET_SERIALIZER
    canonical: bool = True

    def schema_version_for(self, table_name: str) -> str:
        return canonical_schema_version(table_name)

    def write_table(
        self,
        directory: Path,
        table_name: str,
        rows: Iterable[Row],
        *,
        sort_key: Callable[[Row], object],
    ) -> TableArtifact:
        ordered_rows = _ordered_rows(rows, sort_key)
        _validate_canonical_rows(table_name, ordered_rows)
        schema = canonical_schema(table_name)
        try:
            table = pa.Table.from_pylist(list(ordered_rows), schema=schema)
        except (pa.ArrowException, TypeError, ValueError) as error:
            raise TableSerializationError(
                f"{table_name} rows cannot be represented by its canonical v1 schema"
            ) from error
        filename = f"{table_name}.parquet"
        destination = directory / filename
        _write_parquet_atomically(destination, table)
        return TableArtifact(
            table_name=table_name,
            relative_uri=filename,
            serializer=self.name,
            schema_version=self.schema_version_for(table_name),
            row_count=len(ordered_rows),
            row_fingerprint=rows_fingerprint(ordered_rows),
            content_sha256=_file_sha256(destination),
            canonical=True,
        )

    def read_table(self, directory: Path, artifact: TableArtifact) -> list[dict[str, Any]]:
        if artifact.serializer != self.name or not artifact.canonical:
            raise TableSerializationError("artifact does not use the canonical Parquet serializer")
        if artifact.schema_version != self.schema_version_for(artifact.table_name):
            raise TableSerializationError(
                "canonical Parquet artifact has an unexpected schema version"
            )
        path = _safe_artifact_path(directory, artifact.relative_uri)
        try:
            content_sha256 = _file_sha256(path)
        except OSError as error:
            raise TableSerializationError(
                f"could not read canonical Parquet artifact: {path}"
            ) from error
        if content_sha256 != artifact.content_sha256:
            raise TableSerializationError("canonical Parquet artifact content checksum mismatch")
        try:
            table = pq.read_table(path)
        except (OSError, pa.ArrowException) as error:
            raise TableSerializationError(
                f"could not read canonical Parquet artifact: {path}"
            ) from error
        schema = canonical_schema(artifact.table_name)
        if not table.schema.equals(schema, check_metadata=True):
            raise TableSerializationError("canonical Parquet artifact schema/metadata mismatch")
        return table.to_pylist()


__all__ = [
    "CANONICAL_PARQUET_FORMAT_VERSION",
    "CANONICAL_PARQUET_SERIALIZER",
    "JsonlTableSerializer",
    "ParquetTableSerializer",
    "TableArtifact",
    "TableSerializationError",
    "TableSerializer",
    "canonical_json_bytes",
    "canonical_schema",
    "canonical_schema_version",
    "rows_fingerprint",
]
