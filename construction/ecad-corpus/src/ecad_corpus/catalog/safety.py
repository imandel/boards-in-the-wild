"""Portable Stage 1 catalog safety-preflight contracts.

This module deliberately separates runtime filesystem bindings from canonical catalog
identity.  Registered root paths, writer-probe evidence, and timestamps are runtime
provenance only; no function here derives a catalog ID or stage fingerprint from an
absolute path.

The contracts are intentionally probe-neutral.  An environment integration may inspect
its own process table, scheduler, storage service, or another source of evidence and
submit :class:`WriterObservation` values through :class:`WriterCheckProbe`.  Core code
never assumes how that evidence is collected.
"""

from __future__ import annotations

import base64
import errno
import hashlib
import os
import stat as stat_module
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from os import PathLike
from typing import Protocol

from ecad_corpus.schema import (
    escape_relative_path,
    has_clean_utf8,
    path_bytes_b64,
    relative_path_bytes,
    validate_canonical_id,
    validate_relative_path_bytes,
)

from .models import CatalogRecord
from .models import StatStatus as CatalogStatStatus

PathInput = str | bytes | PathLike[str] | PathLike[bytes]

# Constructing an authorization is intentionally explicit.  This is an acknowledgement
# contract rather than an authentication mechanism; an executor remains responsible for
# authenticating the person or system that supplied the authorization reference.
STAGE1_CATALOG_SCAN_ACKNOWLEDGEMENT = "I_ACKNOWLEDGE_STAGE1_CATALOG_SCAN"


class Stage1Operation(StrEnum):
    """The operation whose source-root access must be explicitly acknowledged."""

    CATALOG_SCAN = "stage1_catalog_scan"


class WriterState(StrEnum):
    """A probe's evidence-based conclusion for one registered source root."""

    WRITER_FREE = "writer_free"
    WRITERS_PRESENT = "writers_present"
    UNKNOWN = "unknown"


class UnknownWriterPolicy(StrEnum):
    """Whether an explicit caller accepts an inconclusive writer check."""

    REFUSE = "refuse"
    ALLOW = "allow"


class DriftEntryType(StrEnum):
    """No-follow entry type retained in a metadata-only drift fingerprint."""

    FILE = "file"
    DIRECTORY = "directory"
    SYMLINK = "symlink"
    OTHER = "other"


class StatDriftStatus(StrEnum):
    """Comparison outcome for one deterministic end-of-scan sample target."""

    UNCHANGED = "unchanged"
    CHANGED = "changed"
    REPLACED = "replaced"
    DELETED = "deleted"
    STAT_ERROR = "stat_error"


class SafetyFailureCode(StrEnum):
    """Stable, machine-readable reasons for refusing unsafe Stage 1 work."""

    AUTHORIZATION_MISSING = "authorization_missing"
    AUTHORIZATION_OPERATION_MISMATCH = "authorization_operation_mismatch"
    AUTHORIZATION_ACKNOWLEDGEMENT_INVALID = "authorization_acknowledgement_invalid"
    AUTHORIZATION_REFERENCE_MISSING = "authorization_reference_missing"
    NO_REGISTERED_SOURCE_ROOTS = "no_registered_source_roots"
    ROOT_IDENTIFIER_INVALID = "root_identifier_invalid"
    DUPLICATE_LOGICAL_ROOT_ID = "duplicate_logical_root_id"
    ROOT_PATH_INVALID = "root_path_invalid"
    ROOT_STAT_FAILED = "root_stat_failed"
    ROOT_IS_SYMLINK = "root_is_symlink"
    ROOT_PATH_CONTAINS_SYMLINK = "root_path_contains_symlink"
    ROOT_NOT_DIRECTORY = "root_not_directory"
    REGISTERED_ROOTS_OVERLAP = "registered_roots_overlap"
    OUTPUT_ROOT_STAT_FAILED = "output_root_stat_failed"
    OUTPUT_ROOT_IS_SYMLINK = "output_root_is_symlink"
    OUTPUT_ROOT_PATH_CONTAINS_SYMLINK = "output_root_path_contains_symlink"
    OUTPUT_ROOT_NOT_DIRECTORY = "output_root_not_directory"
    SOURCE_OUTPUT_OVERLAP = "source_output_overlap"
    WRITER_OBSERVATION_UNREGISTERED_ROOT = "writer_observation_unregistered_root"
    WRITER_STATE_UNKNOWN = "writer_state_unknown"
    WRITERS_PRESENT = "writers_present"
    WRITER_REPORT_STALE = "writer_report_stale"
    WRITER_REPORT_FROM_FUTURE = "writer_report_from_future"
    DRIFT_ROOT_UNREGISTERED = "drift_root_unregistered"
    DRIFT_BASELINE_MISSING = "drift_baseline_missing"
    DRIFT_BASELINE_STAT_FAILED = "drift_baseline_stat_failed"


@dataclass(frozen=True, slots=True)
class SafetyFailure:
    """One actionable preflight refusal, serializable without parsing exception text."""

    code: SafetyFailureCode
    subject: str
    message: str
    remediation: str
    runtime_paths: tuple[str, ...] = ()

    def to_mapping(self) -> dict[str, object]:
        """Return runtime-report data, never a canonical catalog record."""

        return {
            "code": self.code.value,
            "subject": self.subject,
            "message": self.message,
            "remediation": self.remediation,
            "runtime_paths": list(self.runtime_paths),
        }


class CatalogSafetyPreflightError(RuntimeError):
    """Raised before scanning when one or more safety contracts are not satisfied."""

    def __init__(self, failures: Iterable[SafetyFailure]):
        self.failures = tuple(failures)
        if not self.failures:
            raise ValueError("CatalogSafetyPreflightError requires at least one failure")
        message = "; ".join(f"{failure.code.value}: {failure.message}" for failure in self.failures)
        super().__init__(f"catalog safety preflight refused: {message}")

    def to_mapping(self) -> dict[str, object]:
        """Return an actionable machine-readable refusal report."""

        return {
            "status": "refused",
            "failures": [failure.to_mapping() for failure in self.failures],
        }


class StatDriftCaptureError(CatalogSafetyPreflightError):
    """Raised when a requested drift baseline cannot be captured with metadata only."""


@dataclass(frozen=True, slots=True)
class RegisteredRoot:
    """A configured source-root binding; ``root`` is runtime-only provenance."""

    logical_root_id: str
    root: PathInput


@dataclass(frozen=True, slots=True)
class ValidatedSourceRoot:
    """A source root proven to be an existing, non-symlink directory at preflight."""

    logical_root_id: str
    runtime_path_bytes: bytes
    device: int
    inode: int

    @property
    def runtime_path(self) -> str:
        """Display the absolute runtime location; it is never a canonical identity input."""

        return os.fsdecode(self.runtime_path_bytes)

    def runtime_provenance_mapping(self) -> dict[str, object]:
        """Return path-bearing runtime provenance, not canonical catalog data."""

        return {
            "logical_root_id": self.logical_root_id,
            "runtime_path": self.runtime_path,
            "device": self.device,
            "inode": self.inode,
        }


@dataclass(frozen=True, slots=True)
class ValidatedOutputRoot:
    """An existing, non-symlink output directory separate from every source root."""

    runtime_path_bytes: bytes
    device: int
    inode: int

    @property
    def runtime_path(self) -> str:
        """Display the absolute runtime location; it is not canonical identity data."""

        return os.fsdecode(self.runtime_path_bytes)

    def runtime_provenance_mapping(self) -> dict[str, object]:
        """Return path-bearing runtime provenance, not canonical catalog data."""

        return {
            "runtime_path": self.runtime_path,
            "device": self.device,
            "inode": self.inode,
        }


@dataclass(frozen=True, slots=True)
class RootValidationReport:
    """Passing root validation with runtime provenance isolated from canonical data."""

    source_roots: tuple[ValidatedSourceRoot, ...]
    output_root: ValidatedOutputRoot

    def runtime_provenance_mapping(self) -> dict[str, object]:
        """Return only a runtime report; do not use it as an ID/fingerprint input."""

        return {
            "source_roots": [root.runtime_provenance_mapping() for root in self.source_roots],
            "output_root": self.output_root.runtime_provenance_mapping(),
        }


@dataclass(frozen=True, slots=True)
class OperationAuthorization:
    """An explicit acknowledgement and external authorization reference for Stage 1."""

    operation: Stage1Operation | str
    acknowledgement: str
    authorization_reference: str


@dataclass(frozen=True, slots=True)
class WriterObservation:
    """One environment-specific writer conclusion with concrete supporting evidence."""

    logical_root_id: str
    state: WriterState
    probe_name: str
    evidence: str
    observed_at: datetime

    def __post_init__(self) -> None:
        validate_canonical_id(self.logical_root_id, field_name="logical_root_id")
        if not isinstance(self.state, WriterState):
            raise TypeError("state must be a WriterState")
        if not isinstance(self.probe_name, str) or not self.probe_name.strip():
            raise ValueError("probe_name must be a non-empty string")
        if not isinstance(self.evidence, str) or not self.evidence.strip():
            raise ValueError("writer observations require non-empty evidence")
        _validate_aware_datetime(self.observed_at, field_name="observed_at")

    def to_mapping(self) -> dict[str, str]:
        """Return observation provenance for a runtime safety report."""

        return {
            "logical_root_id": self.logical_root_id,
            "state": self.state.value,
            "probe_name": self.probe_name,
            "evidence": self.evidence,
            "observed_at": self.observed_at.isoformat(),
        }


class WriterCheckProbe(Protocol):
    """Environment adapter that observes one root without prescribing a probe mechanism."""

    def observe(self, root: ValidatedSourceRoot) -> WriterObservation:
        """Return evidence-based state for ``root``; do not assume writer-free by default."""


@dataclass(frozen=True, slots=True)
class WriterCheckReport:
    """A collection of writer observations; omitted roots remain explicitly unknown."""

    observed_at: datetime
    observations: tuple[WriterObservation, ...]

    def __post_init__(self) -> None:
        _validate_aware_datetime(self.observed_at, field_name="observed_at")
        if not isinstance(self.observations, tuple):
            raise TypeError("observations must be a tuple")
        if any(not isinstance(item, WriterObservation) for item in self.observations):
            raise TypeError("observations must contain WriterObservation values")
        if any(item.observed_at > self.observed_at for item in self.observations):
            raise ValueError("writer observations cannot postdate the report timestamp")

    def state_for(self, logical_root_id: str) -> WriterState:
        """Aggregate evidence conservatively; any missing/inconclusive evidence is unknown."""

        states = [
            observation.state
            for observation in self.observations
            if observation.logical_root_id == logical_root_id
        ]
        if WriterState.WRITERS_PRESENT in states:
            return WriterState.WRITERS_PRESENT
        if not states or WriterState.UNKNOWN in states:
            return WriterState.UNKNOWN
        return WriterState.WRITER_FREE

    def to_mapping(self) -> dict[str, object]:
        """Return a runtime report.  It never turns absent evidence into writer-free."""

        return {
            "observed_at": self.observed_at.isoformat(),
            "observations": [observation.to_mapping() for observation in self.observations],
        }


@dataclass(frozen=True, slots=True)
class WriterRootAssessment:
    """The aggregate state and policy decision for one registered root."""

    logical_root_id: str
    state: WriterState
    permitted: bool

    def to_mapping(self) -> dict[str, object]:
        """Return a machine-readable policy result."""

        return {
            "logical_root_id": self.logical_root_id,
            "state": self.state.value,
            "permitted": self.permitted,
        }


@dataclass(frozen=True, slots=True)
class WriterPolicyAssessment:
    """A policy evaluation that records unknown state instead of silently clearing it."""

    policy: UnknownWriterPolicy
    roots: tuple[WriterRootAssessment, ...]

    @property
    def permitted(self) -> bool:
        """Whether every root is allowed under the selected unknown-state policy."""

        return all(root.permitted for root in self.roots)

    def to_mapping(self) -> dict[str, object]:
        """Return machine-readable writer-policy provenance."""

        return {
            "policy": self.policy.value,
            "permitted": self.permitted,
            "roots": [root.to_mapping() for root in self.roots],
        }


@dataclass(frozen=True, slots=True)
class Stage1SafetyPreflight:
    """Passing safety gate required before a Stage 1 catalog traversal begins."""

    root_validation: RootValidationReport
    authorization: OperationAuthorization
    writer_report: WriterCheckReport
    writer_assessment: WriterPolicyAssessment
    checked_at: datetime

    def runtime_provenance_mapping(self) -> dict[str, object]:
        """Return a path-bearing runtime report kept outside canonical output identity."""

        return {
            "operation": Stage1Operation.CATALOG_SCAN.value,
            "authorization_reference": self.authorization.authorization_reference,
            "checked_at": self.checked_at.isoformat(),
            "roots": self.root_validation.runtime_provenance_mapping(),
            "writer_report": self.writer_report.to_mapping(),
            "writer_assessment": self.writer_assessment.to_mapping(),
        }


@dataclass(frozen=True, slots=True)
class ScanWindowMetadata:
    """Runtime scan-window timestamps and writer state, with no absolute root paths."""

    operation: Stage1Operation
    logical_root_ids: tuple[str, ...]
    preflight_checked_at: datetime
    scan_started_at: datetime
    scan_finished_at: datetime | None
    writer_assessment: WriterPolicyAssessment

    def to_mapping(self) -> dict[str, object]:
        """Return serializable scan-window metadata suitable for a run manifest."""

        return {
            "operation": self.operation.value,
            "logical_root_ids": list(self.logical_root_ids),
            "preflight_checked_at": self.preflight_checked_at.isoformat(),
            "scan_started_at": self.scan_started_at.isoformat(),
            "scan_finished_at": (
                self.scan_finished_at.isoformat() if self.scan_finished_at is not None else None
            ),
            "writer_assessment": self.writer_assessment.to_mapping(),
        }


@dataclass(frozen=True, slots=True)
class StatDriftTarget:
    """A source-root-relative target; its raw bytes deliberately exclude a runtime root."""

    logical_root_id: str
    relative_path_bytes: bytes

    def __post_init__(self) -> None:
        validate_canonical_id(self.logical_root_id, field_name="logical_root_id")
        validate_relative_path_bytes(self.relative_path_bytes)

    def sort_key(self) -> tuple[str, bytes]:
        """Return a stable key independent of absolute filesystem locations."""

        return self.logical_root_id, self.relative_path_bytes

    def to_mapping(self) -> dict[str, str | None]:
        """Return lossless relative-path fields without a runtime root prefix."""

        return {
            "logical_root_id": self.logical_root_id,
            "relative_path": escape_relative_path(self.relative_path_bytes),
            "path_bytes_b64": (
                None
                if has_clean_utf8(self.relative_path_bytes)
                else path_bytes_b64(self.relative_path_bytes)
            ),
        }


@dataclass(frozen=True, slots=True)
class StatMetadataFingerprint:
    """No-follow stat metadata only; this class never contains file-content hashes."""

    entry_type: DriftEntryType
    size_bytes: int
    mtime_ns: int
    mode: int
    uid: int
    gid: int
    inode: int
    device: int
    nlink: int

    def to_mapping(self) -> dict[str, int | str]:
        """Return metadata-only comparison fields."""

        return {
            "entry_type": self.entry_type.value,
            "size_bytes": self.size_bytes,
            "mtime_ns": self.mtime_ns,
            "mode": self.mode,
            "uid": self.uid,
            "gid": self.gid,
            "inode": self.inode,
            "device": self.device,
            "nlink": self.nlink,
        }


@dataclass(frozen=True, slots=True)
class StatDriftBaseline:
    """The scan-time no-follow metadata expected for one later re-stat target."""

    target: StatDriftTarget
    fingerprint: StatMetadataFingerprint

    def to_mapping(self) -> dict[str, object]:
        """Return a root-relative, metadata-only baseline record."""

        return {"target": self.target.to_mapping(), "fingerprint": self.fingerprint.to_mapping()}


@dataclass(frozen=True, slots=True)
class StatDriftSample:
    """A deterministic bottom-k sample selected from scan-time stat baselines."""

    sampling_seed: bytes
    sample_size: int
    entries: tuple[StatDriftBaseline, ...]
    version: str = "stage1-stat-drift-sample-v1"

    def to_mapping(self) -> dict[str, object]:
        """Return a reproducible, path-relative sample manifest with no absolute paths."""

        return {
            "version": self.version,
            "sampling_seed_b64": base64.b64encode(self.sampling_seed).decode("ascii"),
            "sample_size": self.sample_size,
            "entries": [entry.to_mapping() for entry in self.entries],
        }


@dataclass(frozen=True, slots=True)
class StatDriftResult:
    """One end-of-scan metadata comparison; content bytes are never opened or hashed."""

    target: StatDriftTarget
    expected: StatMetadataFingerprint
    observed: StatMetadataFingerprint | None
    status: StatDriftStatus
    error_code: str | None = None

    def to_mapping(self) -> dict[str, object]:
        """Return a machine-readable drift result with only root-relative paths."""

        return {
            "target": self.target.to_mapping(),
            "expected": self.expected.to_mapping(),
            "observed": self.observed.to_mapping() if self.observed is not None else None,
            "status": self.status.value,
            "error_code": self.error_code,
        }


@dataclass(frozen=True, slots=True)
class StatDriftReport:
    """End-of-scan deterministic sample comparison, including all detected drift."""

    sample: StatDriftSample
    results: tuple[StatDriftResult, ...]

    @property
    def clean(self) -> bool:
        """Return true only when every sampled entry retained its scan-time metadata."""

        return bool(self.results) and all(
            result.status is StatDriftStatus.UNCHANGED for result in self.results
        )

    def to_mapping(self) -> dict[str, object]:
        """Return a runtime/report artifact with no absolute root paths or content hashes."""

        return {
            "clean": self.clean,
            "sample": self.sample.to_mapping(),
            "results": [result.to_mapping() for result in self.results],
        }


def validate_registered_roots(
    source_roots: Sequence[RegisteredRoot], output_root: PathInput
) -> RootValidationReport:
    """Validate safe, disjoint source/output directory boundaries before any scan.

    The function performs only root metadata checks.  It does not enumerate directories,
    open regular files, read file contents, or hash content bytes.
    """

    registrations = tuple(source_roots)
    failures: list[SafetyFailure] = []
    if not registrations:
        failures.append(
            SafetyFailure(
                SafetyFailureCode.NO_REGISTERED_SOURCE_ROOTS,
                "source_roots",
                "at least one registered source root is required",
                "register each source root explicitly before planning a catalog scan",
            )
        )

    seen_ids: set[str] = set()
    validated_sources: list[ValidatedSourceRoot] = []
    for index, registration in enumerate(registrations):
        subject = f"source_roots[{index}]"
        if not isinstance(registration, RegisteredRoot):
            failures.append(
                SafetyFailure(
                    SafetyFailureCode.ROOT_PATH_INVALID,
                    subject,
                    "registered source roots must be RegisteredRoot values",
                    "supply a logical_root_id and runtime root path in RegisteredRoot",
                )
            )
            continue
        try:
            validate_canonical_id(registration.logical_root_id, field_name="logical_root_id")
        except (TypeError, ValueError) as error:
            failures.append(
                SafetyFailure(
                    SafetyFailureCode.ROOT_IDENTIFIER_INVALID,
                    subject,
                    str(error),
                    "use a non-path portable logical root identifier",
                )
            )
            continue
        if registration.logical_root_id in seen_ids:
            failures.append(
                SafetyFailure(
                    SafetyFailureCode.DUPLICATE_LOGICAL_ROOT_ID,
                    registration.logical_root_id,
                    "logical root IDs must be unique",
                    "assign a distinct logical_root_id to each registered source root",
                )
            )
            continue
        seen_ids.add(registration.logical_root_id)
        validated = _validate_source_root(registration, failures)
        if validated is not None:
            validated_sources.append(validated)

    validated_output = _validate_output_root(output_root, failures)

    for left_index, left in enumerate(validated_sources):
        for right in validated_sources[left_index + 1 :]:
            if _paths_overlap(left.runtime_path_bytes, right.runtime_path_bytes):
                failures.append(
                    SafetyFailure(
                        SafetyFailureCode.REGISTERED_ROOTS_OVERLAP,
                        f"{left.logical_root_id},{right.logical_root_id}",
                        "registered source roots overlap",
                        "configure disjoint source roots; a nested source root would duplicate catalog rows",
                        (left.runtime_path, right.runtime_path),
                    )
                )

    if validated_output is not None:
        for source in validated_sources:
            if _paths_overlap(source.runtime_path_bytes, validated_output.runtime_path_bytes):
                failures.append(
                    SafetyFailure(
                        SafetyFailureCode.SOURCE_OUTPUT_OVERLAP,
                        source.logical_root_id,
                        "the output root overlaps a registered source root",
                        "place scan outputs in a directory disjoint from every source root",
                        (source.runtime_path, validated_output.runtime_path),
                    )
                )

    if failures:
        raise CatalogSafetyPreflightError(failures)
    assert validated_output is not None
    return RootValidationReport(tuple(validated_sources), validated_output)


def collect_writer_report(
    source_roots: Sequence[ValidatedSourceRoot],
    probes: Iterable[WriterCheckProbe],
    *,
    observed_at: datetime,
) -> WriterCheckReport:
    """Collect external writer evidence without embedding an environment-specific probe."""

    _validate_aware_datetime(observed_at, field_name="observed_at")
    observations: list[WriterObservation] = []
    for probe in probes:
        for root in source_roots:
            observation = probe.observe(root)
            if not isinstance(observation, WriterObservation):
                raise TypeError("WriterCheckProbe.observe must return WriterObservation")
            if observation.logical_root_id != root.logical_root_id:
                raise ValueError(
                    "WriterCheckProbe observation root does not match the requested root"
                )
            observations.append(observation)
    return WriterCheckReport(observed_at=observed_at, observations=tuple(observations))


def evaluate_writer_policy(
    report: WriterCheckReport,
    source_roots: Sequence[ValidatedSourceRoot],
    *,
    policy: UnknownWriterPolicy = UnknownWriterPolicy.REFUSE,
) -> WriterPolicyAssessment:
    """Evaluate positive/unknown writer evidence without ever inferring writer-free."""

    if not isinstance(policy, UnknownWriterPolicy):
        raise TypeError("policy must be an UnknownWriterPolicy")
    root_ids = {root.logical_root_id for root in source_roots}
    failures: list[SafetyFailure] = []
    for observation in report.observations:
        if observation.logical_root_id not in root_ids:
            failures.append(
                SafetyFailure(
                    SafetyFailureCode.WRITER_OBSERVATION_UNREGISTERED_ROOT,
                    observation.logical_root_id,
                    "writer evidence refers to an unregistered root",
                    "rerun the probe only for the roots registered for this catalog attempt",
                )
            )

    assessments: list[WriterRootAssessment] = []
    for root in sorted(source_roots, key=lambda item: item.logical_root_id):
        state = report.state_for(root.logical_root_id)
        permitted = state is WriterState.WRITER_FREE or (
            state is WriterState.UNKNOWN and policy is UnknownWriterPolicy.ALLOW
        )
        assessments.append(WriterRootAssessment(root.logical_root_id, state, permitted))
        if state is WriterState.WRITERS_PRESENT:
            failures.append(
                SafetyFailure(
                    SafetyFailureCode.WRITERS_PRESENT,
                    root.logical_root_id,
                    "writer evidence indicates an active writer in the registered source root",
                    "wait for or stop the writer, then collect fresh writer evidence before scanning",
                    (root.runtime_path,),
                )
            )
        elif state is WriterState.UNKNOWN and policy is UnknownWriterPolicy.REFUSE:
            failures.append(
                SafetyFailure(
                    SafetyFailureCode.WRITER_STATE_UNKNOWN,
                    root.logical_root_id,
                    "writer state is unknown because no complete writer-free evidence was supplied",
                    "supply evidence from an environment-specific writer probe or explicitly select the allow policy",
                    (root.runtime_path,),
                )
            )

    if failures:
        raise CatalogSafetyPreflightError(failures)
    return WriterPolicyAssessment(policy=policy, roots=tuple(assessments))


def require_stage1_catalog_authorization(
    authorization: OperationAuthorization | None,
) -> OperationAuthorization:
    """Refuse before any root access unless Stage 1 scan acknowledgement is explicit."""

    if authorization is None:
        raise CatalogSafetyPreflightError(
            (
                SafetyFailure(
                    SafetyFailureCode.AUTHORIZATION_MISSING,
                    Stage1Operation.CATALOG_SCAN.value,
                    "Stage 1 catalog scan authorization was not supplied",
                    "supply an OperationAuthorization with the required acknowledgement",
                ),
            )
        )
    failures: list[SafetyFailure] = []
    if authorization.operation is not Stage1Operation.CATALOG_SCAN:
        failures.append(
            SafetyFailure(
                SafetyFailureCode.AUTHORIZATION_OPERATION_MISMATCH,
                Stage1Operation.CATALOG_SCAN.value,
                "authorization does not name the Stage 1 catalog scan operation",
                "set operation to Stage1Operation.CATALOG_SCAN",
            )
        )
    if authorization.acknowledgement != STAGE1_CATALOG_SCAN_ACKNOWLEDGEMENT:
        failures.append(
            SafetyFailure(
                SafetyFailureCode.AUTHORIZATION_ACKNOWLEDGEMENT_INVALID,
                Stage1Operation.CATALOG_SCAN.value,
                "authorization acknowledgement does not match the required Stage 1 text",
                "use STAGE1_CATALOG_SCAN_ACKNOWLEDGEMENT exactly",
            )
        )
    if (
        not isinstance(authorization.authorization_reference, str)
        or not authorization.authorization_reference.strip()
    ):
        failures.append(
            SafetyFailure(
                SafetyFailureCode.AUTHORIZATION_REFERENCE_MISSING,
                Stage1Operation.CATALOG_SCAN.value,
                "authorization requires a non-empty external reference",
                "record the approval ticket, decision, or operator reference",
            )
        )
    if failures:
        raise CatalogSafetyPreflightError(failures)
    return authorization


def preflight_stage1_catalog_scan(
    *,
    source_roots: Sequence[RegisteredRoot],
    output_root: PathInput,
    authorization: OperationAuthorization | None,
    writer_report: WriterCheckReport | None = None,
    unknown_writer_policy: UnknownWriterPolicy = UnknownWriterPolicy.REFUSE,
    checked_at: datetime | None = None,
    max_writer_report_age_seconds: float = 300.0,
) -> Stage1SafetyPreflight:
    """Run authorization, root, and writer gates before any Stage 1 traversal starts.

    Authorization is intentionally checked first, so a missing acknowledgement refuses
    without touching a configured root.  No call in this function enumerates a source
    directory, opens a regular file, reads content, or computes a content hash.
    """

    accepted_authorization = require_stage1_catalog_authorization(authorization)
    checked = checked_at or datetime.now(UTC)
    _validate_aware_datetime(checked, field_name="checked_at")
    root_validation = validate_registered_roots(source_roots, output_root)
    effective_writer_report = writer_report or WriterCheckReport(checked, ())
    _require_fresh_writer_report(
        effective_writer_report,
        checked_at=checked,
        max_age_seconds=max_writer_report_age_seconds,
    )
    writer_assessment = evaluate_writer_policy(
        effective_writer_report,
        root_validation.source_roots,
        policy=unknown_writer_policy,
    )
    return Stage1SafetyPreflight(
        root_validation=root_validation,
        authorization=accepted_authorization,
        writer_report=effective_writer_report,
        writer_assessment=writer_assessment,
        checked_at=checked,
    )


def _require_fresh_writer_report(
    report: WriterCheckReport,
    *,
    checked_at: datetime,
    max_age_seconds: float,
) -> None:
    """Refuse stale or future-dated writer evidence before a scan can begin."""

    if isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, (int, float)):
        raise TypeError("max_writer_report_age_seconds must be a number")
    if max_age_seconds <= 0:
        raise ValueError("max_writer_report_age_seconds must be positive")
    if report.observed_at > checked_at:
        raise CatalogSafetyPreflightError(
            (
                SafetyFailure(
                    SafetyFailureCode.WRITER_REPORT_FROM_FUTURE,
                    "writer_report",
                    "writer evidence is timestamped after the safety preflight",
                    "collect fresh writer evidence using the executor's current clock",
                ),
            )
        )
    age_seconds = (checked_at - report.observed_at).total_seconds()
    if age_seconds > max_age_seconds:
        raise CatalogSafetyPreflightError(
            (
                SafetyFailure(
                    SafetyFailureCode.WRITER_REPORT_STALE,
                    "writer_report",
                    f"writer evidence is {age_seconds:.3f} seconds old",
                    "collect fresh writer evidence immediately before scanning",
                ),
            )
        )


def begin_scan_window(
    preflight: Stage1SafetyPreflight, *, scan_started_at: datetime
) -> ScanWindowMetadata:
    """Record a scan start after a passing preflight, without embedding runtime paths."""

    _validate_aware_datetime(scan_started_at, field_name="scan_started_at")
    if scan_started_at < preflight.checked_at:
        raise ValueError("scan_started_at cannot precede checked_at")
    return ScanWindowMetadata(
        operation=Stage1Operation.CATALOG_SCAN,
        logical_root_ids=tuple(
            sorted(root.logical_root_id for root in preflight.root_validation.source_roots)
        ),
        preflight_checked_at=preflight.checked_at,
        scan_started_at=scan_started_at,
        scan_finished_at=None,
        writer_assessment=preflight.writer_assessment,
    )


def finish_scan_window(
    window: ScanWindowMetadata, *, scan_finished_at: datetime
) -> ScanWindowMetadata:
    """Close a scan window with an explicit end timestamp after traversal/drift checking."""

    _validate_aware_datetime(scan_finished_at, field_name="scan_finished_at")
    if window.scan_finished_at is not None:
        raise ValueError("scan window is already finished")
    if scan_finished_at < window.scan_started_at:
        raise ValueError("scan_finished_at cannot precede scan_started_at")
    return ScanWindowMetadata(
        operation=window.operation,
        logical_root_ids=window.logical_root_ids,
        preflight_checked_at=window.preflight_checked_at,
        scan_started_at=window.scan_started_at,
        scan_finished_at=scan_finished_at,
        writer_assessment=window.writer_assessment,
    )


def baseline_from_catalog_record(record: CatalogRecord) -> StatDriftBaseline:
    """Convert one successful metadata-only scanner row into a drift baseline.

    This is the intended Stage 1 integration seam: select sample rows from the catalog
    records emitted during traversal, then re-stat those rows at scan end.  It does not
    inspect the filesystem or file contents itself.
    """

    if not isinstance(record, CatalogRecord):
        raise TypeError("record must be a CatalogRecord")
    if record.stat_status is not CatalogStatStatus.OK:
        raise ValueError("a stat-error catalog row cannot supply a drift baseline")
    values = (
        record.size_bytes,
        record.mtime_ns,
        record.mode,
        record.uid,
        record.gid,
        record.inode,
        record.device,
        record.nlink,
    )
    if any(value is None for value in values):
        raise ValueError("a successful catalog row requires complete stat metadata")
    return StatDriftBaseline(
        target=StatDriftTarget(
            logical_root_id=record.logical_root_id,
            relative_path_bytes=relative_path_bytes(record.relative_path, record.path_bytes_b64),
        ),
        fingerprint=StatMetadataFingerprint(
            entry_type=DriftEntryType(record.entry_type.value),
            size_bytes=record.size_bytes,
            mtime_ns=record.mtime_ns,
            mode=record.mode,
            uid=record.uid,
            gid=record.gid,
            inode=record.inode,
            device=record.device,
            nlink=record.nlink,
        ),
    )


def capture_stat_drift_baselines(
    roots: RootValidationReport, targets: Iterable[StatDriftTarget]
) -> tuple[StatDriftBaseline, ...]:
    """Capture no-follow metadata baselines for synthetic/tests or a planned sample.

    This helper opens only directories needed to anchor descriptor-relative ``lstat``
    calls.  It never opens a regular file, reads bytes, or hashes content.
    """

    root_by_id = _source_roots_by_id(roots)
    baselines: list[StatDriftBaseline] = []
    failures: list[SafetyFailure] = []
    for target in _sorted_unique_targets(targets):
        root = root_by_id.get(target.logical_root_id)
        if root is None:
            failures.append(
                SafetyFailure(
                    SafetyFailureCode.DRIFT_ROOT_UNREGISTERED,
                    target.logical_root_id,
                    "stat-drift target refers to an unregistered source root",
                    "derive drift targets only from rows of the registered catalog roots",
                )
            )
            continue
        metadata, error = _lstat_relative_no_follow(root, target.relative_path_bytes)
        if metadata is None:
            code = (
                SafetyFailureCode.DRIFT_BASELINE_MISSING
                if error is not None and error.errno in {errno.ENOENT, errno.ENOTDIR}
                else SafetyFailureCode.DRIFT_BASELINE_STAT_FAILED
            )
            failures.append(
                SafetyFailure(
                    code,
                    _target_subject(target),
                    "could not capture metadata-only stat-drift baseline",
                    "retain the target under its registered root and rerun preflight planning",
                    (root.runtime_path,),
                )
            )
            continue
        baselines.append(
            StatDriftBaseline(target=target, fingerprint=_metadata_fingerprint(metadata))
        )
    if failures:
        raise StatDriftCaptureError(failures)
    return tuple(baselines)


def select_stat_drift_sample(
    baselines: Iterable[StatDriftBaseline],
    *,
    sample_size: int,
    sampling_seed: bytes,
) -> StatDriftSample:
    """Select a deterministic root-relative bottom-k sample without file-content access.

    SHA-256 below ranks only caller-supplied logical root IDs and relative path bytes.
    It never receives bytes read from a cataloged file and is not a content hash.
    """

    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 1:
        raise ValueError("sample_size must be a positive integer")
    if not isinstance(sampling_seed, bytes) or not sampling_seed:
        raise ValueError("sampling_seed must be non-empty bytes")

    unique: dict[tuple[str, bytes], StatDriftBaseline] = {}
    for baseline in baselines:
        if not isinstance(baseline, StatDriftBaseline):
            raise TypeError("baselines must contain StatDriftBaseline values")
        key = baseline.target.sort_key()
        existing = unique.get(key)
        if existing is not None and existing != baseline:
            raise ValueError("duplicate stat-drift targets have conflicting baseline metadata")
        unique[key] = baseline

    ranked = sorted(
        unique.values(),
        key=lambda baseline: (
            _sampling_rank(sampling_seed, baseline.target),
            baseline.target.sort_key(),
        ),
    )
    return StatDriftSample(
        sampling_seed=sampling_seed,
        sample_size=sample_size,
        entries=tuple(ranked[:sample_size]),
    )


def compare_stat_drift(sample: StatDriftSample, roots: RootValidationReport) -> StatDriftReport:
    """Re-stat every sample target without following links or reading any file content."""

    if not isinstance(sample, StatDriftSample):
        raise TypeError("sample must be a StatDriftSample")
    root_by_id = _source_roots_by_id(roots)
    results: list[StatDriftResult] = []
    for baseline in sample.entries:
        root = root_by_id.get(baseline.target.logical_root_id)
        if root is None:
            results.append(
                StatDriftResult(
                    target=baseline.target,
                    expected=baseline.fingerprint,
                    observed=None,
                    status=StatDriftStatus.STAT_ERROR,
                    error_code=SafetyFailureCode.DRIFT_ROOT_UNREGISTERED.value,
                )
            )
            continue
        metadata, error = _lstat_relative_no_follow(root, baseline.target.relative_path_bytes)
        if metadata is None:
            status = (
                StatDriftStatus.DELETED
                if error is not None and error.errno in {errno.ENOENT, errno.ENOTDIR}
                else StatDriftStatus.STAT_ERROR
            )
            results.append(
                StatDriftResult(
                    target=baseline.target,
                    expected=baseline.fingerprint,
                    observed=None,
                    status=status,
                    error_code=_stat_error_code(error),
                )
            )
            continue
        observed = _metadata_fingerprint(metadata)
        if observed == baseline.fingerprint:
            status = StatDriftStatus.UNCHANGED
        elif (observed.device, observed.inode) != (
            baseline.fingerprint.device,
            baseline.fingerprint.inode,
        ):
            status = StatDriftStatus.REPLACED
        else:
            status = StatDriftStatus.CHANGED
        results.append(
            StatDriftResult(
                target=baseline.target,
                expected=baseline.fingerprint,
                observed=observed,
                status=status,
            )
        )
    return StatDriftReport(sample=sample, results=tuple(results))


def _validate_source_root(
    registration: RegisteredRoot, failures: list[SafetyFailure]
) -> ValidatedSourceRoot | None:
    path = _absolute_runtime_path(
        registration.root, registration.logical_root_id, failures, output=False
    )
    if path is None:
        return None
    try:
        metadata = os.lstat(path)
    except OSError as error:
        failures.append(
            SafetyFailure(
                SafetyFailureCode.ROOT_STAT_FAILED,
                registration.logical_root_id,
                f"could not stat registered source root: {error}",
                "ensure the source root exists and the executor can stat it",
                (_runtime_display(path),),
            )
        )
        return None
    if stat_module.S_ISLNK(metadata.st_mode):
        failures.append(
            SafetyFailure(
                SafetyFailureCode.ROOT_IS_SYMLINK,
                registration.logical_root_id,
                "registered source root must not be a symlink",
                "register the real directory directly rather than a symlink",
                (_runtime_display(path),),
            )
        )
        return None
    if _has_symlink_component(path):
        failures.append(
            SafetyFailure(
                SafetyFailureCode.ROOT_PATH_CONTAINS_SYMLINK,
                registration.logical_root_id,
                "registered source-root path resolves through a symlink",
                "register a symlink-free directory path to preserve a stable traversal boundary",
                (_runtime_display(path),),
            )
        )
        return None
    if not stat_module.S_ISDIR(metadata.st_mode):
        failures.append(
            SafetyFailure(
                SafetyFailureCode.ROOT_NOT_DIRECTORY,
                registration.logical_root_id,
                "registered source root is not a directory",
                "register an existing directory containing source data",
                (_runtime_display(path),),
            )
        )
        return None
    return ValidatedSourceRoot(
        logical_root_id=registration.logical_root_id,
        runtime_path_bytes=path,
        device=metadata.st_dev,
        inode=metadata.st_ino,
    )


def _validate_output_root(
    output_root: PathInput, failures: list[SafetyFailure]
) -> ValidatedOutputRoot | None:
    path = _absolute_runtime_path(output_root, "output_root", failures, output=True)
    if path is None:
        return None
    try:
        metadata = os.lstat(path)
    except OSError as error:
        failures.append(
            SafetyFailure(
                SafetyFailureCode.OUTPUT_ROOT_STAT_FAILED,
                "output_root",
                f"could not stat output root: {error}",
                "create or configure an existing output directory outside every source root",
                (_runtime_display(path),),
            )
        )
        return None
    if stat_module.S_ISLNK(metadata.st_mode):
        failures.append(
            SafetyFailure(
                SafetyFailureCode.OUTPUT_ROOT_IS_SYMLINK,
                "output_root",
                "output root must not be a symlink",
                "configure the real output directory directly rather than a symlink",
                (_runtime_display(path),),
            )
        )
        return None
    if _has_symlink_component(path):
        failures.append(
            SafetyFailure(
                SafetyFailureCode.OUTPUT_ROOT_PATH_CONTAINS_SYMLINK,
                "output_root",
                "output-root path resolves through a symlink",
                "configure a symlink-free output directory path",
                (_runtime_display(path),),
            )
        )
        return None
    if not stat_module.S_ISDIR(metadata.st_mode):
        failures.append(
            SafetyFailure(
                SafetyFailureCode.OUTPUT_ROOT_NOT_DIRECTORY,
                "output_root",
                "output root is not a directory",
                "configure an existing directory outside every source root",
                (_runtime_display(path),),
            )
        )
        return None
    return ValidatedOutputRoot(
        runtime_path_bytes=path, device=metadata.st_dev, inode=metadata.st_ino
    )


def _absolute_runtime_path(
    value: PathInput,
    subject: str,
    failures: list[SafetyFailure],
    *,
    output: bool,
) -> bytes | None:
    code = SafetyFailureCode.ROOT_PATH_INVALID
    if output:
        code = SafetyFailureCode.OUTPUT_ROOT_STAT_FAILED
    try:
        raw_path = os.fspath(value)
        if not isinstance(raw_path, (str, bytes)):
            raise TypeError("path-like value must resolve to str or bytes")
        return os.path.normpath(os.path.abspath(os.fsencode(raw_path)))
    except (TypeError, ValueError, OSError) as error:
        failures.append(
            SafetyFailure(
                code,
                subject,
                f"configured runtime path is invalid: {error}",
                "supply a valid filesystem path for the registered root",
            )
        )
        return None


def _has_symlink_component(path: bytes) -> bool:
    """Return whether any component is symlinked, without resolving it for traversal."""

    resolved = os.path.normpath(os.path.realpath(path))
    return resolved != path


def _paths_overlap(left: bytes, right: bytes) -> bool:
    """Detect lexical and resolved ancestor overlap for already validated directories."""

    return _path_is_ancestor_or_same(left, right) or _path_is_ancestor_or_same(
        os.path.normpath(os.path.realpath(left)), os.path.normpath(os.path.realpath(right))
    )


def _path_is_ancestor_or_same(left: bytes, right: bytes) -> bool:
    try:
        common = os.path.commonpath((left, right))
    except ValueError:
        return False
    return common == left or common == right


def _validate_aware_datetime(value: datetime, *, field_name: str) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")


def _runtime_display(path: bytes) -> str:
    return os.fsdecode(path)


def _source_roots_by_id(roots: RootValidationReport) -> dict[str, ValidatedSourceRoot]:
    if not isinstance(roots, RootValidationReport):
        raise TypeError("roots must be a RootValidationReport")
    return {root.logical_root_id: root for root in roots.source_roots}


def _sorted_unique_targets(targets: Iterable[StatDriftTarget]) -> tuple[StatDriftTarget, ...]:
    unique: dict[tuple[str, bytes], StatDriftTarget] = {}
    for target in targets:
        if not isinstance(target, StatDriftTarget):
            raise TypeError("targets must contain StatDriftTarget values")
        unique[target.sort_key()] = target
    return tuple(unique[key] for key in sorted(unique))


def _target_subject(target: StatDriftTarget) -> str:
    return f"{target.logical_root_id}:{escape_relative_path(target.relative_path_bytes)}"


def _directory_open_flags() -> int:
    if not hasattr(os, "O_NOFOLLOW"):
        raise OSError(errno.ENOTSUP, "platform lacks O_NOFOLLOW")
    return (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW")
    )


def _lstat_relative_no_follow(
    root: ValidatedSourceRoot, relative_path: bytes
) -> tuple[os.stat_result | None, OSError | None]:
    """Lstat an internal path through no-follow directory descriptors only."""

    parts = relative_path.split(b"/")
    try:
        directory_fd = os.open(root.runtime_path_bytes, _directory_open_flags())
    except OSError as error:
        return None, error
    try:
        for index, part in enumerate(parts):
            try:
                metadata = os.stat(part, dir_fd=directory_fd, follow_symlinks=False)
            except OSError as error:
                return None, error
            if index == len(parts) - 1:
                return metadata, None
            if stat_module.S_ISLNK(metadata.st_mode):
                return None, OSError(errno.ELOOP, "symlinked parent path is unsafe", part)
            if not stat_module.S_ISDIR(metadata.st_mode):
                return None, NotADirectoryError(errno.ENOTDIR, "parent is not a directory", part)
            try:
                child_fd = os.open(part, _directory_open_flags(), dir_fd=directory_fd)
            except OSError as error:
                return None, error
            os.close(directory_fd)
            directory_fd = child_fd
    finally:
        os.close(directory_fd)
    raise AssertionError("validated relative path had no components")


def _metadata_fingerprint(metadata: os.stat_result) -> StatMetadataFingerprint:
    mode = metadata.st_mode
    if stat_module.S_ISREG(mode):
        entry_type = DriftEntryType.FILE
    elif stat_module.S_ISDIR(mode):
        entry_type = DriftEntryType.DIRECTORY
    elif stat_module.S_ISLNK(mode):
        entry_type = DriftEntryType.SYMLINK
    else:
        entry_type = DriftEntryType.OTHER
    return StatMetadataFingerprint(
        entry_type=entry_type,
        size_bytes=metadata.st_size,
        mtime_ns=metadata.st_mtime_ns,
        mode=stat_module.S_IMODE(mode),
        uid=metadata.st_uid,
        gid=metadata.st_gid,
        inode=metadata.st_ino,
        device=metadata.st_dev,
        nlink=metadata.st_nlink,
    )


def _sampling_rank(seed: bytes, target: StatDriftTarget) -> bytes:
    """Hash only caller-supplied path identity bytes to rank a deterministic sample."""

    digest = hashlib.sha256()
    for part in (
        b"stage1-stat-drift-sample-v1",
        seed,
        target.logical_root_id.encode("utf-8"),
        target.relative_path_bytes,
    ):
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.digest()


def _stat_error_code(error: OSError | None) -> str:
    if error is None:
        return "unknown_stat_error"
    if error.errno is not None:
        return f"errno_{error.errno}"
    return type(error).__name__
