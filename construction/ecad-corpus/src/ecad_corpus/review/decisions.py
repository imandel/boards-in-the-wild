"""Append-only review decisions and deterministic exports.

The JSONL log is the write authority.  A decision is an immutable event; a new
revision supersedes an earlier event rather than editing it.  Replay exposes
concurrent labels as conflicts instead of silently choosing a human reviewer.
Parquet is an optional read/analytics projection and is never required to
append a decision.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:  # Explicit capability check; do not silently weaken concurrent append semantics.
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX platforms.
    fcntl = None  # type: ignore[assignment]


DECISION_SCHEMA_VERSION = "review-decision/v1"
_CONFLICT_STATUSES = frozenset({"none", "open", "resolved"})


class DecisionValidationError(ValueError):
    """Raised when an immutable decision record is malformed."""


class DecisionLogError(ValueError):
    """Raised when a JSONL log is malformed or violates append-only identity."""


class DuplicateDecisionError(DecisionLogError):
    """Raised when a decision ID is appended more than once."""


class ParquetUnavailableError(RuntimeError):
    """Raised when optional PyArrow support is not installed."""


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DecisionValidationError(f"{name} must be a non-empty string")
    if "\n" in value or "\r" in value:
        raise DecisionValidationError(f"{name} must not contain line breaks")
    return value


def _id_list(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise DecisionValidationError(f"{name} must be a list")
    values = tuple(_text(item, f"{name}[]") for item in value)
    if len(set(values)) != len(values):
        raise DecisionValidationError(f"{name} must not contain duplicates")
    return values


def _canonical_timestamp(value: Any) -> str:
    value = _text(value, "created_at")
    if not value.endswith("Z"):
        raise DecisionValidationError("created_at must be an RFC3339 UTC timestamp ending in Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise DecisionValidationError(
            f"created_at is not a valid RFC3339 timestamp: {value!r}"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise DecisionValidationError("created_at must be UTC")
    return parsed.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class DecisionRecord:
    decision_id: str
    reviewer_id: str
    created_at: str
    task_id: str
    subject_id: str
    label: str
    revision: int
    base_revision: int
    comment: str | None = None
    conflict_status: str = "none"
    conflict_with: tuple[str, ...] = ()
    supersedes_decision_id: str | None = None
    resolves_decision_ids: tuple[str, ...] = ()
    schema_version: str = DECISION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "decision_id", _text(self.decision_id, "decision_id"))
        object.__setattr__(self, "reviewer_id", _text(self.reviewer_id, "reviewer_id"))
        object.__setattr__(self, "created_at", _canonical_timestamp(self.created_at))
        object.__setattr__(self, "task_id", _text(self.task_id, "task_id"))
        object.__setattr__(self, "subject_id", _text(self.subject_id, "subject_id"))
        object.__setattr__(self, "label", _text(self.label, "label"))
        if self.schema_version != DECISION_SCHEMA_VERSION:
            raise DecisionValidationError(
                f"unsupported schema_version {self.schema_version!r}; expected {DECISION_SCHEMA_VERSION!r}"
            )
        if (
            not isinstance(self.revision, int)
            or isinstance(self.revision, bool)
            or self.revision < 1
        ):
            raise DecisionValidationError("revision must be a positive integer")
        if (
            not isinstance(self.base_revision, int)
            or isinstance(self.base_revision, bool)
            or self.base_revision < 0
            or self.base_revision != self.revision - 1
        ):
            raise DecisionValidationError("base_revision must be revision - 1")
        if self.comment is not None:
            _text(self.comment, "comment")
        if self.conflict_status not in _CONFLICT_STATUSES:
            raise DecisionValidationError(
                f"conflict_status must be one of {sorted(_CONFLICT_STATUSES)}"
            )
        conflict_with = _id_list(self.conflict_with, "conflict_with")
        resolves = _id_list(self.resolves_decision_ids, "resolves_decision_ids")
        if self.decision_id in conflict_with or self.decision_id in resolves:
            raise DecisionValidationError(
                "a decision cannot refer to itself as a conflict or resolution"
            )
        if self.conflict_status == "none" and conflict_with:
            raise DecisionValidationError("conflict_with requires conflict_status=open or resolved")
        if resolves and self.conflict_status != "resolved":
            raise DecisionValidationError("resolves_decision_ids requires conflict_status=resolved")
        if self.conflict_status == "resolved" and not resolves:
            raise DecisionValidationError("conflict_status=resolved requires resolves_decision_ids")
        if self.supersedes_decision_id is not None:
            supersedes = _text(self.supersedes_decision_id, "supersedes_decision_id")
            if supersedes == self.decision_id:
                raise DecisionValidationError("a decision cannot supersede itself")
            object.__setattr__(self, "supersedes_decision_id", supersedes)
        object.__setattr__(self, "conflict_with", conflict_with)
        object.__setattr__(self, "resolves_decision_ids", resolves)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> DecisionRecord:
        if not isinstance(value, Mapping):
            raise DecisionValidationError("decision must be an object")
        allowed = {
            "schema_version",
            "decision_id",
            "reviewer_id",
            "created_at",
            "task_id",
            "subject_id",
            "label",
            "revision",
            "base_revision",
            "comment",
            "conflict_status",
            "conflict_with",
            "supersedes_decision_id",
            "resolves_decision_ids",
        }
        unknown = set(value) - allowed
        if unknown:
            raise DecisionValidationError(f"unknown decision fields: {sorted(unknown)}")
        missing = [
            key
            for key in (
                "decision_id",
                "reviewer_id",
                "created_at",
                "task_id",
                "subject_id",
                "label",
                "revision",
                "base_revision",
            )
            if key not in value
        ]
        if missing:
            raise DecisionValidationError(f"decision is missing required fields: {missing}")
        return cls(
            decision_id=value["decision_id"],
            reviewer_id=value["reviewer_id"],
            created_at=value["created_at"],
            task_id=value["task_id"],
            subject_id=value["subject_id"],
            label=value["label"],
            revision=value["revision"],
            base_revision=value["base_revision"],
            comment=value.get("comment"),
            conflict_status=value.get("conflict_status", "none"),
            conflict_with=tuple(value.get("conflict_with") or ()),
            supersedes_decision_id=value.get("supersedes_decision_id"),
            resolves_decision_ids=tuple(value.get("resolves_decision_ids") or ()),
            schema_version=value.get("schema_version", DECISION_SCHEMA_VERSION),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "base_revision": self.base_revision,
            "comment": self.comment,
            "conflict_status": self.conflict_status,
            "conflict_with": list(self.conflict_with),
            "created_at": self.created_at,
            "decision_id": self.decision_id,
            "label": self.label,
            "resolves_decision_ids": list(self.resolves_decision_ids),
            "revision": self.revision,
            "reviewer_id": self.reviewer_id,
            "schema_version": self.schema_version,
            "subject_id": self.subject_id,
            "supersedes_decision_id": self.supersedes_decision_id,
            "task_id": self.task_id,
        }

    def canonical_json(self) -> str:
        return json.dumps(
            self.to_mapping(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

    @property
    def subject_key(self) -> tuple[str, str]:
        return self.task_id, self.subject_id


@dataclass(frozen=True)
class ReplayConflict:
    task_id: str
    subject_id: str
    revision: int
    decision_ids: tuple[str, ...]
    labels: tuple[str, ...]
    resolved: bool = False


@dataclass(frozen=True)
class ReplayState:
    current: Mapping[tuple[str, str], DecisionRecord]
    conflicts: tuple[ReplayConflict, ...]
    records: tuple[DecisionRecord, ...]

    @property
    def unresolved_conflicts(self) -> tuple[ReplayConflict, ...]:
        return tuple(conflict for conflict in self.conflicts if not conflict.resolved)


def _sort_key(record: DecisionRecord) -> tuple[Any, ...]:
    return (
        record.task_id,
        record.subject_id,
        record.revision,
        record.created_at,
        record.decision_id,
    )


def _normalize_records(
    records: Iterable[DecisionRecord | Mapping[str, Any]],
) -> list[DecisionRecord]:
    normalized: list[DecisionRecord] = []
    seen: set[str] = set()
    for value in records:
        record = value if isinstance(value, DecisionRecord) else DecisionRecord.from_mapping(value)
        if record.decision_id in seen:
            raise DuplicateDecisionError(f"duplicate decision_id {record.decision_id!r}")
        seen.add(record.decision_id)
        normalized.append(record)
    return normalized


def deterministic_export(records: Iterable[DecisionRecord | Mapping[str, Any]]) -> str:
    """Return stable, copy/pasteable JSONL sorted by subject and revision."""
    ordered = sorted(_normalize_records(records), key=_sort_key)
    if not ordered:
        return ""
    return "".join(record.canonical_json() + "\n" for record in ordered)


def read_jsonl(path: str | Path) -> list[DecisionRecord]:
    path = Path(path)
    records: list[DecisionRecord] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    raise DecisionLogError(f"blank JSONL line at {path}:{line_number}")
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DecisionLogError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
                try:
                    records.append(DecisionRecord.from_mapping(value))
                except DecisionValidationError as exc:
                    raise DecisionLogError(
                        f"invalid decision at {path}:{line_number}: {exc}"
                    ) from exc
    except OSError as exc:
        raise DecisionLogError(f"could not read decision log {path}: {exc}") from exc
    return sorted(_normalize_records(records), key=_sort_key)


def _write_all(fd: int, payload: bytes) -> None:
    """Write the complete JSONL event or fail without treating a short write as success."""

    remaining = memoryview(payload)
    while remaining:
        written = os.write(fd, remaining)
        if written <= 0:
            raise DecisionLogError("failed to append complete decision payload")
        remaining = remaining[written:]


class DecisionLog:
    """A JSONL append log with server-side durable writes and deterministic replay."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(
        self,
        record: DecisionRecord | Mapping[str, Any],
        *,
        fsync: bool = True,
    ) -> DecisionRecord:
        """Append one immutable record under a process-safe POSIX advisory lock.

        The duplicate-ID check happens while holding the same lock as the append, so a
        retry from a concurrent web request cannot corrupt a canonical log. A deployment
        without POSIX advisory locking must provide a different storage adapter rather
        than silently accepting weaker semantics.
        """

        record = (
            record if isinstance(record, DecisionRecord) else DecisionRecord.from_mapping(record)
        )
        if fcntl is None:
            raise DecisionLogError(
                "JSONL append requires POSIX advisory locking; use a server storage adapter"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = (record.canonical_json() + "\n").encode("utf-8")
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o660)
        os.fchmod(fd, 0o660)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            existing_ids = {item.decision_id for item in read_jsonl(self.path)}
            if record.decision_id in existing_ids:
                raise DuplicateDecisionError(f"decision_id already exists: {record.decision_id!r}")
            os.lseek(fd, 0, os.SEEK_END)
            _write_all(fd, payload)
            if fsync:
                os.fsync(fd)
        finally:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        return record

    def records(self) -> list[DecisionRecord]:
        return read_jsonl(self.path)

    def export(self) -> str:
        return deterministic_export(self.records())

    def replay(self) -> ReplayState:
        return replay_records(self.records())


def replay_records(
    values: Iterable[DecisionRecord | Mapping[str, Any]],
) -> ReplayState:
    """Replay an exact in-memory decision snapshot without reopening a path."""
    records = tuple(sorted(_normalize_records(values), key=_sort_key))
    grouped: dict[tuple[str, str], list[DecisionRecord]] = {}
    for record in records:
        grouped.setdefault(record.subject_key, []).append(record)
    by_id = {record.decision_id: record for record in records}
    for record in records:
        for reference in (*record.conflict_with, *record.resolves_decision_ids):
            target = by_id.get(reference)
            if target is None or target.subject_key != record.subject_key:
                raise DecisionLogError(
                    f"decision {record.decision_id!r} has a foreign or missing conflict reference"
                )
        if any(
            by_id[reference].revision >= record.revision
            for reference in record.resolves_decision_ids
        ):
            raise DecisionLogError(
                f"decision {record.decision_id!r} resolves a same-or-later revision"
            )
    current: dict[tuple[str, str], DecisionRecord] = {}
    conflicts: list[ReplayConflict] = []
    for key, group in sorted(grouped.items()):
        by_revision: dict[int, list[DecisionRecord]] = {}
        for record in group:
            by_revision.setdefault(record.revision, []).append(record)
        latest = by_revision[max(by_revision)]
        # Concurrent records are branches even when their labels and payloads
        # happen to agree.  Timestamps and IDs provide deterministic export
        # ordering, never authority to choose one branch over another.
        if len(latest) == 1:
            current[key] = latest[0]
        for revision, branch in sorted(by_revision.items()):
            labels = tuple(sorted({record.label for record in branch}))
            explicit = [record for record in branch if record.conflict_status == "open"]
            # A lone resolved record is a later resolution event, not a new
            # branch.  Any multiplicity at one revision is a conflict,
            # regardless of matching labels, comments, timestamps, or IDs.
            if len(branch) < 2 and not explicit:
                continue
            ids = tuple(sorted(record.decision_id for record in branch))
            related = set(ids)
            for record in explicit:
                related.update(record.conflict_with)
            conflicts.append(
                ReplayConflict(
                    task_id=key[0],
                    subject_id=key[1],
                    revision=revision,
                    decision_ids=tuple(sorted(related)),
                    labels=labels,
                    resolved=any(
                        record.conflict_status == "resolved"
                        and record.revision > revision
                        and set(ids).issubset(record.resolves_decision_ids)
                        for record in group
                    ),
                )
            )
    return ReplayState(current=current, conflicts=tuple(conflicts), records=records)


def compact_to_parquet(
    records: Iterable[DecisionRecord | Mapping[str, Any]] | str | Path,
    destination: str | Path,
) -> Path:
    """Write a deterministic row-ordered Parquet projection when PyArrow exists.

    PyArrow is imported here rather than at review-package import time. It is a
    project dependency because Stage 1 catalog storage is canonical Parquet;
    JSONL remains the review system's portable canonical write authority.
    """
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ParquetUnavailableError(
            "Parquet compaction requires the project's pyarrow dependency; JSONL read/write remains available"
        ) from exc
    if isinstance(records, (str, Path)):
        normalized = read_jsonl(records)
    else:
        normalized = _normalize_records(records)
    ordered = sorted(normalized, key=_sort_key)
    schema = pa.schema(
        [
            pa.field("schema_version", pa.string(), nullable=False),
            pa.field("decision_id", pa.string(), nullable=False),
            pa.field("reviewer_id", pa.string(), nullable=False),
            pa.field("created_at", pa.string(), nullable=False),
            pa.field("task_id", pa.string(), nullable=False),
            pa.field("subject_id", pa.string(), nullable=False),
            pa.field("label", pa.string(), nullable=False),
            pa.field("revision", pa.int64(), nullable=False),
            pa.field("base_revision", pa.int64(), nullable=False),
            pa.field("comment", pa.string()),
            pa.field("conflict_status", pa.string(), nullable=False),
            pa.field("conflict_with", pa.list_(pa.string()), nullable=False),
            pa.field("supersedes_decision_id", pa.string()),
            pa.field("resolves_decision_ids", pa.list_(pa.string()), nullable=False),
        ]
    )
    table = pa.Table.from_pylist([record.to_mapping() for record in ordered], schema=schema)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        pq.write_table(
            table,
            temporary_path,
            # ``None`` is the portable spelling for uncompressed data in
            # PyArrow; the old "uncompressed" string is not accepted by all
            # supported PyArrow releases.
            compression=None,
            use_dictionary=False,
            write_statistics=False,
        )
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination


# Explicit aliases make the integration seam easy to discover without making a
# Parquet dependency part of the package's import-time requirements.
compact_decisions_to_parquet = compact_to_parquet


__all__ = [
    "DECISION_SCHEMA_VERSION",
    "DecisionLog",
    "DecisionLogError",
    "DecisionRecord",
    "DecisionValidationError",
    "DuplicateDecisionError",
    "ParquetUnavailableError",
    "ReplayConflict",
    "ReplayState",
    "compact_decisions_to_parquet",
    "compact_to_parquet",
    "deterministic_export",
    "read_jsonl",
    "replay_records",
]
