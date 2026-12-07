"""Backend-neutral records emitted by the Stage 1 filesystem scanner.

These records deliberately contain filesystem metadata only.  They neither inspect file
contents nor decide whether a file is CAD, an image, or an archive.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ecad_corpus.schema import (
    escape_relative_path,
    has_clean_utf8,
    path_bytes_b64,
    relative_path_bytes,
)


class EntryType(StrEnum):
    """The lstat-derived type of a directory entry."""

    FILE = "file"
    DIRECTORY = "directory"
    SYMLINK = "symlink"
    OTHER = "other"
    UNKNOWN = "unknown"


class StatStatus(StrEnum):
    """Whether no-follow metadata was successfully collected."""

    OK = "ok"
    ERROR = "error"


class SymlinkTargetKind(StrEnum):
    """Safe, no-follow classification of a symlink target."""

    INTERNAL = "internal"
    EXTERNAL = "external"
    BROKEN = "broken"
    CYCLE = "cycle"
    UNRESOLVED = "unresolved"
    READ_ERROR = "read_error"


class ShardKind(StrEnum):
    """A disjoint unit in a deterministic top-level catalog plan."""

    ROOT_ENTRIES = "root_entries"
    DIRECTORY_TREE = "directory_tree"


def bytes_b64(value: bytes) -> str:
    """Encode raw filesystem bytes in portable ASCII without dropping information."""

    return base64.b64encode(value).decode("ascii")


def bytes_from_b64(value: str) -> bytes:
    """Decode a value produced by :func:`bytes_b64`."""

    return base64.b64decode(value.encode("ascii"), validate=True)


def display_path_bytes(value: bytes) -> tuple[str, str | None]:
    """Return a display path and nullable exact-byte fallback.

    Clean UTF-8 paths are returned unchanged and need no fallback.  For other names,
    invalid bytes are displayed as ``\\xHH`` and literal backslashes as ``\\\\``.  The
    accompanying base64 field is authoritative for round-tripping; the escaped display
    is intentionally human-readable rather than a second identity representation.
    """

    try:
        return value.decode("utf-8"), None
    except UnicodeDecodeError:
        decoded = value.decode("utf-8", errors="surrogateescape")
        rendered: list[str] = []
        for character in decoded:
            codepoint = ord(character)
            if 0xDC80 <= codepoint <= 0xDCFF:
                rendered.append(f"\\x{codepoint - 0xDC00:02x}")
            elif character == "\\":
                rendered.append("\\\\")
            elif codepoint < 0x20 or codepoint == 0x7F:
                rendered.append(f"\\x{codepoint:02x}")
            else:
                rendered.append(character)
        return "".join(rendered), bytes_b64(value)


def display_relative_path_bytes(value: bytes) -> tuple[str, str | None]:
    """Return schema-canonical display/fallback fields for a relative path."""

    relative_path = escape_relative_path(value)
    return relative_path, None if has_clean_utf8(value) else path_bytes_b64(value)


@dataclass(frozen=True, slots=True)
class CatalogRecord:
    """One observed directory entry, represented without content reads."""

    file_location_id: str
    snapshot_id: str
    logical_root_id: str
    relative_path: str
    path_bytes_b64: str | None
    basename: str
    suffix: str
    entry_type: EntryType
    symlink_target: str | None
    symlink_target_bytes_b64: str | None
    symlink_target_kind: SymlinkTargetKind | None
    size_bytes: int | None
    mtime_ns: int | None
    mode: int | None
    uid: int | None
    gid: int | None
    inode: int | None
    device: int | None
    nlink: int | None
    stat_status: StatStatus
    content_sha256: None = None
    classification_status: str = "unclassified"

    def canonical_sort_key(self) -> tuple[bytes, str]:
        """Stable sort key independent of a machine-specific absolute root."""

        return (
            relative_path_bytes(self.relative_path, self.path_bytes_b64),
            self.file_location_id,
        )

    def to_mapping(self) -> dict[str, Any]:
        """Return only JSON/Parquet-friendly scalar values."""

        return {
            "file_location_id": self.file_location_id,
            "snapshot_id": self.snapshot_id,
            "logical_root_id": self.logical_root_id,
            "relative_path": self.relative_path,
            "path_bytes_b64": self.path_bytes_b64,
            "basename": self.basename,
            "suffix": self.suffix,
            "entry_type": self.entry_type.value,
            "symlink_target": self.symlink_target,
            "symlink_target_bytes_b64": self.symlink_target_bytes_b64,
            "symlink_target_kind": (
                self.symlink_target_kind.value if self.symlink_target_kind is not None else None
            ),
            "size_bytes": self.size_bytes,
            "mtime_ns": self.mtime_ns,
            "mode": self.mode,
            "uid": self.uid,
            "gid": self.gid,
            "inode": self.inode,
            "device": self.device,
            "nlink": self.nlink,
            "stat_status": self.stat_status.value,
            "content_sha256": None,
            "classification_status": self.classification_status,
        }


@dataclass(frozen=True, slots=True)
class CatalogIssue:
    """A preserved failure; scanners never silently discard it."""

    snapshot_id: str
    logical_root_id: str
    relative_path: str
    path_bytes_b64: str | None
    operation: str
    reason_code: str
    error_type: str | None
    errno: int | None
    message: str | None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "logical_root_id": self.logical_root_id,
            "relative_path": self.relative_path,
            "path_bytes_b64": self.path_bytes_b64,
            "operation": self.operation,
            "reason_code": self.reason_code,
            "error_type": self.error_type,
            "errno": self.errno,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class CatalogShard:
    """A disjoint path scope, serialized without an absolute filesystem path."""

    shard_id: str
    kind: ShardKind
    relative_prefix_bytes: bytes

    @property
    def relative_prefix(self) -> str:
        if not self.relative_prefix_bytes:
            return ""
        return display_relative_path_bytes(self.relative_prefix_bytes)[0]

    def to_mapping(self) -> dict[str, str]:
        return {
            "shard_id": self.shard_id,
            "kind": self.kind.value,
            "relative_prefix_bytes_b64": bytes_b64(self.relative_prefix_bytes),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, str]) -> CatalogShard:
        return cls(
            shard_id=value["shard_id"],
            kind=ShardKind(value["kind"]),
            relative_prefix_bytes=bytes_from_b64(value["relative_prefix_bytes_b64"]),
        )


@dataclass(frozen=True, slots=True)
class ShardPlan:
    """A deterministic plan that an executor may persist in any backend."""

    plan_id: str
    snapshot_id: str
    logical_root_id: str
    shards: tuple[CatalogShard, ...]
    issues: tuple[CatalogIssue, ...] = ()
    version: str = "catalog-shard-plan-v1"

    def to_mapping(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "plan_id": self.plan_id,
            "snapshot_id": self.snapshot_id,
            "logical_root_id": self.logical_root_id,
            "shards": [shard.to_mapping() for shard in self.shards],
            "issues": [issue.to_mapping() for issue in self.issues],
        }


@dataclass(frozen=True, slots=True)
class ScanCheckpoint:
    """A post-directory output-commit barrier.

    A storage backend must durably write preceding rows before acknowledging this marker.
    The marker intentionally contains no absolute source path.
    """

    snapshot_id: str
    logical_root_id: str
    shard_id: str
    completed_directory: str
    completed_directory_bytes_b64: str | None
    records_emitted: int
    issues_emitted: int

    def to_mapping(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "logical_root_id": self.logical_root_id,
            "shard_id": self.shard_id,
            "completed_directory": self.completed_directory,
            "completed_directory_bytes_b64": self.completed_directory_bytes_b64,
            "records_emitted": self.records_emitted,
            "issues_emitted": self.issues_emitted,
        }


@dataclass(frozen=True, slots=True)
class ScanProgress:
    """Cumulative progress suitable for terminal or machine-readable reporting."""

    entries_seen: int
    directories_seen: int
    regular_files_seen: int
    represented_bytes: int
    stat_failures: int
    issues_seen: int
    current_relative_path: str
    current_relative_path_bytes_b64: str | None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "entries_seen": self.entries_seen,
            "directories_seen": self.directories_seen,
            "regular_files_seen": self.regular_files_seen,
            "represented_bytes": self.represented_bytes,
            "stat_failures": self.stat_failures,
            "issues_seen": self.issues_seen,
            "current_relative_path": self.current_relative_path,
            "current_relative_path_bytes_b64": self.current_relative_path_bytes_b64,
        }


@dataclass(frozen=True, slots=True)
class CatalogBatch:
    """A bounded storage-neutral output batch or a checkpoint-only barrier batch."""

    records: tuple[CatalogRecord, ...]
    issues: tuple[CatalogIssue, ...]
    progress: ScanProgress
    checkpoint: ScanCheckpoint | None = None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "records": [record.to_mapping() for record in self.records],
            "issues": [issue.to_mapping() for issue in self.issues],
            "progress": self.progress.to_mapping(),
            "checkpoint": (self.checkpoint.to_mapping() if self.checkpoint is not None else None),
        }
