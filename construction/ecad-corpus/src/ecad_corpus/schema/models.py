"""Dependency-free canonical record contracts for the initial corpus graph.

These frozen dataclasses are deliberately storage-neutral: a table adapter may flatten
them to Parquet, but it must preserve every field and the explicit ``schema_version``.
They contain no root-resolution or executor assumptions.  IDs and artifact references
are portable identifiers/URIs, never machine filesystem paths.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Final, TypeAlias
from urllib.parse import urlsplit

from .ids import file_location_id, file_stat_fingerprint, validate_canonical_id
from .paths import (
    basename_from_relative_path,
    escape_relative_path,
    has_clean_utf8,
    path_bytes_b64,
    relative_path_bytes,
    suffix_from_relative_path,
)

SCHEMA_VERSION: Final = "1.0.0"
_SHA256_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_DRIVE_ABSOLUTE_RE: Final = re.compile(r"^[A-Za-z]:[\\/]")


def _validate_schema_version(schema_version: str) -> None:
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version must be {SCHEMA_VERSION!r}; use a version-specific reader "
            "for a different canonical schema"
        )


def _validate_datetime(value: datetime, *, field_name: str) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")


def _validate_finite(value: float, *, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")


def _validate_nonnegative_int(
    value: int | None, *, field_name: str, allow_none: bool = True
) -> None:
    if value is None and allow_none:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")


def _validate_token(value: str, *, field_name: str) -> None:
    validate_canonical_id(value, field_name=field_name)


def _validate_sha256(value: str | None) -> None:
    if value is not None and (not isinstance(value, str) or not _SHA256_RE.fullmatch(value)):
        raise ValueError("content_sha256 must be a lowercase 64-character SHA-256 hex digest")


def _validate_portable_uri(value: str, *, field_name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty URI")
    if value.startswith(("/", "\\")) or _DRIVE_ABSOLUTE_RE.match(value):
        raise ValueError(f"{field_name} must not be an absolute filesystem path")
    parsed = urlsplit(value)
    if not parsed.scheme or parsed.scheme.lower() == "file":
        raise ValueError(f"{field_name} must be a portable non-filesystem URI")


def _validate_enum(value: object, enum_type: type[Enum], *, field_name: str) -> None:
    if not isinstance(value, enum_type):
        raise TypeError(f"{field_name} must be a {enum_type.__name__}")


def _validate_sorted_unique_ids(values: tuple[str, ...], *, field_name: str) -> None:
    if not isinstance(values, tuple) or not values:
        raise ValueError(f"{field_name} must be a non-empty tuple")
    for value in values:
        _validate_token(value, field_name=field_name)
    if tuple(sorted(values)) != values or len(set(values)) != len(values):
        raise ValueError(f"{field_name} must be sorted and unique")


def _validate_json_value(value: Any, *, field_name: str) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int) and not isinstance(value, bool):
        return
    if isinstance(value, float):
        _validate_finite(value, field_name=field_name)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_json_value(item, field_name=field_name)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{field_name} object keys must be strings")
            _validate_json_value(item, field_name=field_name)
        return
    raise TypeError(f"{field_name} must be JSON-compatible")


class SnapshotKind(str, Enum):
    """Whether a snapshot is catalog metadata only or byte-complete."""

    CATALOG = "catalog"
    BYTE = "byte"


class FileEntryType(str, Enum):
    """Filesystem entry type observed without following links."""

    REGULAR = "regular"
    DIRECTORY = "directory"
    SYMLINK = "symlink"
    OTHER = "other"


class StatStatus(str, Enum):
    """Outcome of the metadata read used for a file-location stat record."""

    OK = "ok"
    ERROR = "error"


class ClassificationStatus(str, Enum):
    """Lifecycle state for later asset classification annotations."""

    UNCLASSIFIED = "unclassified"
    CLASSIFIED = "classified"
    FAILED = "failed"


class AttemptStatus(str, Enum):
    """Persistent result state for an operational stage attempt."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class BoardSide(str, Enum):
    """The explicit physical side key used by normalized/rendered board records."""

    FRONT = "front"
    BACK = "back"


class ObservationOrigin(str, Enum):
    """Origin category; observations are not promoted to ground truth by origin."""

    SOURCE = "source"
    MACHINE = "machine"
    HUMAN = "human"
    LEGACY_IMPORT = "legacy_import"


class SubjectType(str, Enum):
    """Initial typed subject vocabulary for heterogeneous observations."""

    SOURCE_RECORD = "source_record"
    FILE_LOCATION = "file_location"
    PHOTO_ASSET = "photo_asset"
    PHOTO_IDENTITY_GROUP = "photo_identity_group"
    BOARD_INSTANCE = "board_instance"
    NORMALIZED_BOARD_SIDE = "normalized_board_side"
    CANDIDATE_RELATION = "candidate_relation"
    ACCEPTED_RELATION = "accepted_relation"
    COMPONENT_GEOMETRY = "component_geometry"
    PROJECTION = "projection"


class RelationEvidence(str, Enum):
    """Evidence origins for CAD-side to board-instance candidate relations."""

    SOURCE_ASSERTED = "source_asserted"
    SAME_SOURCE_DESIGN = "same_source_design"
    SAME_REPOSITORY = "same_repository"
    SAME_PRODUCT_PAGE = "same_product_page"
    FILENAME_HEURISTIC = "filename_heuristic"
    EXTRACTION_RECORDED = "extraction_recorded"
    EXTRACTION_INFERRED = "extraction_inferred"
    LEGACY_MANIFEST_RELATION = "legacy_manifest_relation"
    VISUAL_RETRIEVAL = "visual_retrieval"
    GEOMETRIC_REGISTRATION = "geometric_registration"
    HUMAN_CONFIRMED = "human_confirmed"
    HUMAN_REJECTED = "human_rejected"


@dataclass(frozen=True, slots=True, kw_only=True)
class SourceSnapshot:
    """A versioned, immutable registration of one or more logical source roots."""

    snapshot_id: str
    source_id: str
    logical_root_ids: tuple[str, ...]
    captured_at: datetime
    snapshot_kind: SnapshotKind
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version)
        _validate_token(self.snapshot_id, field_name="snapshot_id")
        _validate_token(self.source_id, field_name="source_id")
        _validate_sorted_unique_ids(self.logical_root_ids, field_name="logical_root_ids")
        _validate_datetime(self.captured_at, field_name="captured_at")
        _validate_enum(self.snapshot_kind, SnapshotKind, field_name="snapshot_kind")


@dataclass(frozen=True, slots=True, kw_only=True)
class FileStatFingerprint:
    """Observed stat metadata; only successful rows yield an initial stat fingerprint."""

    stat_status: StatStatus
    size_bytes: int | None
    mtime_ns: int | None
    mode: int | None = None
    uid: int | None = None
    gid: int | None = None
    inode: int | None = None
    device: int | None = None
    nlink: int | None = None
    error_code: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version)
        _validate_enum(self.stat_status, StatStatus, field_name="stat_status")
        _validate_nonnegative_int(self.size_bytes, field_name="size_bytes")
        if self.mtime_ns is not None and (
            isinstance(self.mtime_ns, bool) or not isinstance(self.mtime_ns, int)
        ):
            raise ValueError("mtime_ns must be an integer or null")
        for field_name in ("mode", "uid", "gid", "inode", "device"):
            _validate_nonnegative_int(getattr(self, field_name), field_name=field_name)
        _validate_nonnegative_int(self.nlink, field_name="nlink")
        if self.nlink == 0:
            raise ValueError("nlink must be positive when present")
        if self.stat_status is StatStatus.OK:
            if self.size_bytes is None or self.mtime_ns is None:
                raise ValueError("successful stat records require size_bytes and mtime_ns")
            if self.error_code is not None:
                raise ValueError("successful stat records must not carry error_code")
        elif not self.error_code:
            raise ValueError("failed stat records require error_code")


@dataclass(frozen=True, slots=True, kw_only=True)
class FileLocation:
    """A snapshot-scoped location plus its lossless path and stat metadata."""

    file_location_id: str
    snapshot_id: str
    logical_root_id: str
    relative_path: str
    path_bytes_b64: str | None
    entry_type: FileEntryType
    stat: FileStatFingerprint
    content_sha256: str | None = None
    classification_status: ClassificationStatus = ClassificationStatus.UNCLASSIFIED
    symlink_target: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version)
        _validate_token(self.snapshot_id, field_name="snapshot_id")
        _validate_token(self.logical_root_id, field_name="logical_root_id")
        raw_path = relative_path_bytes(self.relative_path, self.path_bytes_b64)
        expected_id = file_location_id(self.snapshot_id, self.logical_root_id, raw_path)
        if self.file_location_id != expected_id:
            raise ValueError("file_location_id does not match the v1 location ID protocol")
        _validate_enum(self.entry_type, FileEntryType, field_name="entry_type")
        if not isinstance(self.stat, FileStatFingerprint):
            raise TypeError("stat must be a FileStatFingerprint")
        _validate_sha256(self.content_sha256)
        _validate_enum(
            self.classification_status,
            ClassificationStatus,
            field_name="classification_status",
        )
        if self.entry_type is not FileEntryType.SYMLINK and self.symlink_target is not None:
            raise ValueError("symlink_target is only valid for symlink entries")
        if self.symlink_target is not None and (
            not isinstance(self.symlink_target, str) or "\x00" in self.symlink_target
        ):
            raise ValueError("symlink_target must be a NUL-free string")

    @classmethod
    def from_relative_path_bytes(
        cls,
        *,
        snapshot_id: str,
        logical_root_id: str,
        raw_relative_path: bytes,
        entry_type: FileEntryType,
        stat: FileStatFingerprint,
        content_sha256: str | None = None,
        classification_status: ClassificationStatus = ClassificationStatus.UNCLASSIFIED,
        symlink_target: str | None = None,
    ) -> FileLocation:
        """Create a valid location record from exact source-root-relative path bytes."""

        relative_path = escape_relative_path(raw_relative_path)
        encoded_bytes = (
            None if has_clean_utf8(raw_relative_path) else path_bytes_b64(raw_relative_path)
        )
        return cls(
            file_location_id=file_location_id(snapshot_id, logical_root_id, raw_relative_path),
            snapshot_id=snapshot_id,
            logical_root_id=logical_root_id,
            relative_path=relative_path,
            path_bytes_b64=encoded_bytes,
            entry_type=entry_type,
            stat=stat,
            content_sha256=content_sha256,
            classification_status=classification_status,
            symlink_target=symlink_target,
        )

    @property
    def relative_path_raw_bytes(self) -> bytes:
        """Exact source-root-relative bytes recovered from canonical storage fields."""

        return relative_path_bytes(self.relative_path, self.path_bytes_b64)

    @property
    def basename(self) -> str:
        """Canonical escaped basename derived from the stored raw path bytes."""

        return basename_from_relative_path(self.relative_path_raw_bytes)

    @property
    def suffix(self) -> str:
        """Canonical escaped final suffix derived from the stored raw path bytes."""

        return suffix_from_relative_path(self.relative_path_raw_bytes)

    @property
    def initial_stat_fingerprint(self) -> str | None:
        """Initial static-import fingerprint, or ``None`` when stat metadata failed."""

        if self.stat.stat_status is not StatStatus.OK:
            return None
        assert self.stat.size_bytes is not None
        assert self.stat.mtime_ns is not None
        return file_stat_fingerprint(
            self.snapshot_id,
            self.logical_root_id,
            self.relative_path_raw_bytes,
            entry_type=self.entry_type.value,
            size_bytes=self.stat.size_bytes,
            mtime_ns=self.stat.mtime_ns,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolVersion:
    """A tool name/version pair captured as operational provenance."""

    tool_name: str
    version: str

    def __post_init__(self) -> None:
        _validate_token(self.tool_name, field_name="tool_name")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("version must be a non-empty string")


@dataclass(frozen=True, slots=True, kw_only=True)
class StageAttempt:
    """Append-only operational attempt metadata, including failures and runtime facts."""

    attempt_id: str
    subject_id: str
    stage_name: str
    implementation: str
    implementation_version: str
    input_fingerprint: str
    config_fingerprint: str
    status: AttemptStatus
    created_at: datetime
    reason_code: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    artifact_uri: str | None = None
    runtime_seconds: float | None = None
    worker_id: str | None = None
    tool_versions: tuple[ToolVersion, ...] = ()
    runtime_metadata: tuple[tuple[str, str], ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version)
        for field_name in (
            "attempt_id",
            "subject_id",
            "stage_name",
            "implementation",
            "implementation_version",
            "input_fingerprint",
            "config_fingerprint",
        ):
            _validate_token(getattr(self, field_name), field_name=field_name)
        _validate_enum(self.status, AttemptStatus, field_name="status")
        _validate_datetime(self.created_at, field_name="created_at")
        if self.reason_code is not None:
            _validate_token(self.reason_code, field_name="reason_code")
        if self.status is AttemptStatus.FAILED and self.reason_code is None:
            raise ValueError("failed attempts require reason_code")
        if self.status is AttemptStatus.SUCCEEDED and (
            self.error_type is not None or self.error_message is not None
        ):
            raise ValueError("successful attempts must not carry error details")
        if (self.error_type is None) != (self.error_message is None):
            raise ValueError("error_type and error_message must be present together")
        if self.error_type is not None and self.status is not AttemptStatus.FAILED:
            raise ValueError("error details are only valid for failed attempts")
        if self.artifact_uri is not None:
            _validate_portable_uri(self.artifact_uri, field_name="artifact_uri")
        if self.runtime_seconds is not None:
            _validate_finite(self.runtime_seconds, field_name="runtime_seconds")
            if self.runtime_seconds < 0:
                raise ValueError("runtime_seconds must be non-negative")
        if self.worker_id is not None and not isinstance(self.worker_id, str):
            raise TypeError("worker_id must be a string or null")
        if not isinstance(self.tool_versions, tuple) or any(
            not isinstance(tool, ToolVersion) for tool in self.tool_versions
        ):
            raise TypeError("tool_versions must be a tuple of ToolVersion")
        tool_keys = tuple((tool.tool_name, tool.version) for tool in self.tool_versions)
        if tuple(sorted(tool_keys)) != tool_keys or len(set(tool_keys)) != len(tool_keys):
            raise ValueError("tool_versions must be sorted and unique")
        if not isinstance(self.runtime_metadata, tuple):
            raise TypeError("runtime_metadata must be a tuple")
        if any(
            not isinstance(item, tuple)
            or len(item) != 2
            or not all(isinstance(part, str) and part for part in item)
            for item in self.runtime_metadata
        ):
            raise TypeError("runtime_metadata must contain non-empty string pairs")
        metadata_keys = tuple(key for key, _ in self.runtime_metadata)
        if tuple(sorted(metadata_keys)) != metadata_keys or len(set(metadata_keys)) != len(
            metadata_keys
        ):
            raise ValueError("runtime_metadata keys must be sorted and unique")


@dataclass(frozen=True, slots=True)
class Point:
    """Finite two-dimensional coordinate in the coordinate system declared by its owner."""

    x: float
    y: float

    def __post_init__(self) -> None:
        _validate_finite(self.x, field_name="x")
        _validate_finite(self.y, field_name="y")


@dataclass(frozen=True, slots=True)
class Polygon:
    """Non-degenerate open polygon ring with finite, unique vertices."""

    points: tuple[Point, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.points, tuple) or len(self.points) < 3:
            raise ValueError("polygon points must be a tuple of at least three points")
        if any(not isinstance(point, Point) for point in self.points):
            raise TypeError("polygon points must be Point instances")
        coordinates = tuple((point.x, point.y) for point in self.points)
        if len(set(coordinates)) != len(coordinates):
            raise ValueError(
                "polygon vertices must be unique and must not repeat the closing point"
            )
        if not math.isfinite(self.signed_area) or self.signed_area == 0:
            raise ValueError("polygon must have finite non-zero area")

    @property
    def signed_area(self) -> float:
        """Signed shoelace area; its sign records winding but is not normalized here."""

        return 0.5 * sum(
            point.x * next_point.y - next_point.x * point.y
            for point, next_point in zip(
                self.points, self.points[1:] + self.points[:1], strict=True
            )
        )


@dataclass(frozen=True, slots=True)
class ImageCrop:
    """Finite positive crop rectangle in original-photo pixel coordinates."""

    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        for field_name in ("x", "y", "width", "height"):
            _validate_finite(getattr(self, field_name), field_name=field_name)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("crop width and height must be positive")


@dataclass(frozen=True, slots=True)
class Homography:
    """Finite non-singular 3x3 transform, represented in row-major order."""

    rows: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]

    def __post_init__(self) -> None:
        if not isinstance(self.rows, tuple) or len(self.rows) != 3:
            raise ValueError("homography requires exactly three rows")
        if any(not isinstance(row, tuple) or len(row) != 3 for row in self.rows):
            raise ValueError("homography rows must each contain exactly three values")
        for row in self.rows:
            for value in row:
                _validate_finite(value, field_name="homography value")
        determinant = self.determinant
        if not math.isfinite(determinant) or abs(determinant) <= 1e-15:
            raise ValueError("homography must be non-singular")

    @property
    def determinant(self) -> float:
        """Matrix determinant, used to rule out transforms with no inverse."""

        (a, b, c), (d, e, f), (g, h, i) = self.rows
        return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


@dataclass(frozen=True, slots=True, kw_only=True)
class BoardInstance:
    """Canonical visual unit: one board region/crop in one photo asset."""

    board_instance_id: str
    photo_asset_id: str
    board_polygon: Polygon | None = None
    crop: ImageCrop | None = None
    crop_to_photo_transform: Homography | None = None
    proposal_id: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version)
        _validate_token(self.board_instance_id, field_name="board_instance_id")
        _validate_token(self.photo_asset_id, field_name="photo_asset_id")
        if self.board_polygon is not None and not isinstance(self.board_polygon, Polygon):
            raise TypeError("board_polygon must be a Polygon or null")
        if self.crop is not None and not isinstance(self.crop, ImageCrop):
            raise TypeError("crop must be an ImageCrop or null")
        if self.crop_to_photo_transform is not None and not isinstance(
            self.crop_to_photo_transform, Homography
        ):
            raise TypeError("crop_to_photo_transform must be a Homography or null")
        if self.board_polygon is None and self.crop is None:
            raise ValueError("a board instance requires a polygon, a crop, or both")
        if self.crop is None and self.crop_to_photo_transform is not None:
            raise ValueError("crop_to_photo_transform requires a crop")
        if self.crop is not None and self.crop_to_photo_transform is None:
            raise ValueError("a crop requires crop_to_photo_transform back to the photo")
        if self.proposal_id is not None:
            _validate_token(self.proposal_id, field_name="proposal_id")


@dataclass(frozen=True, slots=True, kw_only=True)
class NormalizedBoardSide:
    """A normalized board keyed explicitly by its front/back side."""

    normalized_board_side_id: str
    normalized_board_id: str
    source_cad_asset_id: str
    normalization_attempt_id: str
    side: BoardSide
    normalized_board_artifact_uri: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version)
        for field_name in (
            "normalized_board_side_id",
            "normalized_board_id",
            "source_cad_asset_id",
            "normalization_attempt_id",
        ):
            _validate_token(getattr(self, field_name), field_name=field_name)
        _validate_enum(self.side, BoardSide, field_name="side")
        if self.normalized_board_artifact_uri is not None:
            _validate_portable_uri(
                self.normalized_board_artifact_uri,
                field_name="normalized_board_artifact_uri",
            )

    @property
    def side_key(self) -> tuple[str, BoardSide]:
        """The normalized-board/side uniqueness key used by table-level validators."""

        return (self.normalized_board_id, self.side)


@dataclass(frozen=True, slots=True, kw_only=True)
class PhotoIdentityGroup:
    """An evidence-preserving near-duplicate image identity cluster."""

    photo_identity_group_id: str
    representative_photo_asset_id: str
    member_photo_asset_ids: tuple[str, ...]
    grouping_attempt_id: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version)
        _validate_token(self.photo_identity_group_id, field_name="photo_identity_group_id")
        _validate_token(
            self.representative_photo_asset_id,
            field_name="representative_photo_asset_id",
        )
        _validate_sorted_unique_ids(
            self.member_photo_asset_ids, field_name="member_photo_asset_ids"
        )
        if self.representative_photo_asset_id not in self.member_photo_asset_ids:
            raise ValueError("representative_photo_asset_id must be a group member")
        if self.grouping_attempt_id is not None:
            _validate_token(self.grouping_attempt_id, field_name="grouping_attempt_id")


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationProvenance:
    """Producer provenance attached to every imported or newly-created label."""

    origin: ObservationOrigin
    producer: str
    producer_version: str | None = None
    source_uri: str | None = None

    def __post_init__(self) -> None:
        _validate_enum(self.origin, ObservationOrigin, field_name="origin")
        _validate_token(self.producer, field_name="producer")
        if self.producer_version is not None and (
            not isinstance(self.producer_version, str) or not self.producer_version.strip()
        ):
            raise ValueError("producer_version must be a non-empty string or null")
        if self.source_uri is not None:
            _validate_portable_uri(self.source_uri, field_name="source_uri")


JsonValue: TypeAlias = (
    str
    | int
    | float
    | bool
    | None
    | list["JsonValue"]
    | tuple["JsonValue", ...]
    | Mapping[str, "JsonValue"]
)


@dataclass(frozen=True, slots=True, kw_only=True)
class LabelObservation:
    """One non-destructive machine, human, source, or legacy label observation."""

    label_observation_id: str
    subject_type: SubjectType
    subject_id: str
    task: str
    value: JsonValue
    provenance: ObservationProvenance
    observed_at: datetime
    confidence: float | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version)
        _validate_token(self.label_observation_id, field_name="label_observation_id")
        _validate_enum(self.subject_type, SubjectType, field_name="subject_type")
        _validate_token(self.subject_id, field_name="subject_id")
        _validate_token(self.task, field_name="task")
        _validate_json_value(self.value, field_name="value")
        if not isinstance(self.provenance, ObservationProvenance):
            raise TypeError("provenance must be an ObservationProvenance")
        _validate_datetime(self.observed_at, field_name="observed_at")
        if self.confidence is not None:
            _validate_finite(self.confidence, field_name="confidence")
            if not 0 <= self.confidence <= 1:
                raise ValueError("confidence must be in [0, 1]")


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateBoardInstanceRelation:
    """An evidence-bearing possible relation from a CAD side to a board instance."""

    candidate_relation_id: str
    normalized_board_side_id: str
    board_instance_id: str
    evidence_origins: tuple[RelationEvidence, ...]
    created_at: datetime
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version)
        for field_name in (
            "candidate_relation_id",
            "normalized_board_side_id",
            "board_instance_id",
        ):
            _validate_token(getattr(self, field_name), field_name=field_name)
        if not isinstance(self.evidence_origins, tuple) or not self.evidence_origins:
            raise ValueError("evidence_origins must be a non-empty tuple")
        if any(not isinstance(origin, RelationEvidence) for origin in self.evidence_origins):
            raise TypeError("evidence_origins must contain RelationEvidence values")
        evidence_values = tuple(origin.value for origin in self.evidence_origins)
        if tuple(sorted(evidence_values)) != evidence_values or len(set(evidence_values)) != len(
            evidence_values
        ):
            raise ValueError("evidence_origins must be sorted and unique")
        _validate_datetime(self.created_at, field_name="created_at")


@dataclass(frozen=True, slots=True, kw_only=True)
class AcceptedBoardInstanceRelation:
    """An accepted CAD-side to populated-board-instance relation referencing its candidate."""

    accepted_relation_id: str
    candidate_relation_id: str
    normalized_board_side_id: str
    board_instance_id: str
    accepted_at: datetime
    decision_observation_id: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_schema_version(self.schema_version)
        for field_name in (
            "accepted_relation_id",
            "candidate_relation_id",
            "normalized_board_side_id",
            "board_instance_id",
        ):
            _validate_token(getattr(self, field_name), field_name=field_name)
        if self.decision_observation_id is not None:
            _validate_token(self.decision_observation_id, field_name="decision_observation_id")
        _validate_datetime(self.accepted_at, field_name="accepted_at")
