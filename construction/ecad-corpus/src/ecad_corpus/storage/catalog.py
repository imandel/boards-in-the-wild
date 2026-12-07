"""Immutable local output layout for Stage 1 catalog shard results.

The layout is rooted entirely by a caller-supplied local path/``file:`` URI:

``<root>/catalog/<plan-fingerprint>/plan.json``
``<root>/catalog/<plan-fingerprint>/shards/<zero-padded-index>/success.json``
``<root>/catalog/<plan-fingerprint>/merged/success.json``

A shard or merge directory becomes promoted only after its data tables and explicit
``success.json`` have been fully staged and fsynced.  A final directory is never
modified.  A crashed staging directory has no final-path effect; an incomplete final
path is treated as unsafe and requires operator investigation rather than patching.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ecad_corpus.catalog import CatalogRunPlan
from ecad_corpus.execution import (
    MergedCompletionManifest,
    MergeValidationError,
    ShardCompletionManifest,
    merge_completions,
)

from .atomic import (
    PromotionRefusedError,
    create_staging_directory,
    discard_staging_directory,
    local_path_from_uri,
    promote_directory,
)
from .serialization import (
    ParquetTableSerializer,
    TableArtifact,
    TableSerializationError,
    TableSerializer,
    canonical_json_bytes,
    rows_fingerprint,
)


class CatalogStorageError(RuntimeError):
    """A catalog output violates immutable layout or inventory requirements."""


class OutputConflictError(CatalogStorageError, PromotionRefusedError):
    """A caller attempted to overwrite, patch, or reuse promoted output differently."""


class OutputValidationError(CatalogStorageError, MergeValidationError):
    """A shard/merge output is incomplete or incompatible with its execution plan."""


_SUCCESS_FILENAME = "success.json"
_LAYOUT_VERSION = "catalog-output-layout-v1"


def _shard_name(shard_index: int) -> str:
    if shard_index < 0:
        raise ValueError("shard_index cannot be negative")
    return f"{shard_index:05d}"


def _as_row(value: Mapping[str, Any] | object) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    to_mapping = getattr(value, "to_mapping", None)
    if callable(to_mapping):
        return dict(to_mapping())
    raise TypeError("catalog output rows must be mappings or provide to_mapping()")


def _record_key(row: Mapping[str, Any]) -> str:
    value = row.get("file_location_id")
    if not isinstance(value, str) or not value:
        raise OutputValidationError("record rows require a non-empty file_location_id")
    return value


def _issue_key(row: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(dict(row))


def _result_rows(
    manifest: ShardCompletionManifest | MergedCompletionManifest,
) -> list[dict[str, Any]]:
    return [result.to_dict() for result in manifest.results]


def _artifact_mapping(artifact: TableArtifact) -> dict[str, object]:
    return artifact.to_mapping()


@dataclass(frozen=True, slots=True)
class StoredShard:
    """One validated promoted shard, including its preserved record and issue rows."""

    directory: Path
    completion: ShardCompletionManifest
    records: tuple[dict[str, Any], ...]
    issues: tuple[dict[str, Any], ...]
    success_manifest: dict[str, Any]


@dataclass(frozen=True, slots=True)
class StoredMerge:
    """One validated promoted full-plan merge."""

    directory: Path
    completion: MergedCompletionManifest
    records: tuple[dict[str, Any], ...]
    issues: tuple[dict[str, Any], ...]
    success_manifest: dict[str, Any]


class CatalogOutputStore:
    """Write and validate immutable Stage 1 shard and merged outputs.

    This class consumes the core :class:`CatalogRunPlan` directly. Its embedded
    generic ``WorkPlan`` remains the only authority for numeric execution completion,
    while catalog-scope ownership comes from that same core plan rather than a second
    reconstructed work plan.
    """

    def __init__(
        self,
        root: str | Path,
        plan: CatalogRunPlan,
        *,
        serializer: TableSerializer | None = None,
    ) -> None:
        if not isinstance(plan, CatalogRunPlan):
            raise TypeError("CatalogOutputStore requires a core CatalogRunPlan")
        self.root = local_path_from_uri(root)
        self.plan = plan
        self.execution_plan = plan.work_plan
        self.serializer = serializer or ParquetTableSerializer()
        if not self.serializer.canonical:
            raise ValueError(
                "CatalogOutputStore promotes only canonical table serializers; "
                "JSONL is inspection-only"
            )
        self.stage_directory = self.root / "catalog" / plan.plan_fingerprint
        self.shards_directory = self.stage_directory / "shards"
        self.merged_directory = self.stage_directory / "merged"

    @property
    def layout_uri(self) -> str:
        """A local URI for diagnostics; it is never an input to canonical identity."""

        return self.stage_directory.absolute().as_uri()

    def ensure_plan(self) -> Path:
        """Write the immutable plan declaration, or verify an identical prior one."""

        self.stage_directory.mkdir(parents=True, exist_ok=True)
        path = self.stage_directory / "plan.json"
        payload = canonical_json_bytes(
            {
                "layout_version": _LAYOUT_VERSION,
                "catalog_run_plan": self.plan.canonical_mapping(),
                "table_backend": {
                    "serializer": self.serializer.name,
                    "canonical": self.serializer.canonical,
                    "schema_versions": {
                        table_name: self.serializer.schema_version_for(table_name)
                        for table_name in ("records", "issues", "results")
                    },
                },
            }
        )
        if path.exists():
            if path.read_bytes() == payload:
                return path
            raise OutputConflictError(f"plan declaration conflicts with existing output: {path}")
        from .atomic import atomic_write_bytes

        try:
            atomic_write_bytes(path, payload)
        except PromotionRefusedError as error:
            if path.exists() and path.read_bytes() == payload:
                return path
            raise OutputConflictError(
                f"plan declaration conflicts with existing output: {path}"
            ) from error
        return path

    def _shard_directory(self, shard_index: int) -> Path:
        return self.shards_directory / _shard_name(shard_index)

    def _expected_shard_manifest(
        self,
        completion: ShardCompletionManifest,
        records: tuple[dict[str, Any], ...],
        issues: tuple[dict[str, Any], ...],
    ) -> dict[str, Any]:
        try:
            # Delegation avoids a second implementation of plan/shard validation.
            merge_completions(
                self.execution_plan, [completion], shard_indices=[completion.shard_index]
            )
        except MergeValidationError as error:
            raise OutputValidationError(str(error)) from error
        if len({_record_key(row) for row in records}) != len(records):
            raise OutputValidationError("shard records contain duplicate file_location_id values")
        result_rows = _result_rows(completion)
        catalog_scope_ids = [
            assignment.catalog_shard.shard_id
            for assignment in self.plan.assignments_for_execution_shard(completion.shard_index)
        ]
        return {
            "layout_version": _LAYOUT_VERSION,
            "kind": "catalog_shard_success",
            "status": "complete",
            "catalog_run_plan_fingerprint": self.plan.plan_fingerprint,
            "plan_fingerprint": completion.plan_fingerprint,
            "shard_index": completion.shard_index,
            "catalog_scope_ids": catalog_scope_ids,
            "checkpoint_fingerprint": completion.checkpoint_fingerprint,
            "result_fingerprint": completion.result_fingerprint,
            "tables": {
                "records": {
                    "row_count": len(records),
                    "row_fingerprint": rows_fingerprint(
                        sorted(records, key=lambda row: _record_key(row))
                    ),
                },
                "issues": {
                    "row_count": len(issues),
                    "row_fingerprint": rows_fingerprint(sorted(issues, key=_issue_key)),
                },
                "results": {
                    "row_count": len(result_rows),
                    "row_fingerprint": rows_fingerprint(
                        sorted(result_rows, key=lambda row: str(row["canonical_id"]))
                    ),
                },
            },
        }

    def write_shard(
        self,
        completion: ShardCompletionManifest,
        *,
        records: Iterable[Mapping[str, Any] | object],
        issues: Iterable[Mapping[str, Any] | object],
    ) -> StoredShard:
        """Promote one complete shard once; exact repeats are a no-op.

        All failure/issue rows are serialized as provided.  Duplicate record IDs and
        incomplete/wrong execution completions are rejected before data promotion.
        """

        self.ensure_plan()
        record_rows = tuple(_as_row(row) for row in records)
        issue_rows = tuple(_as_row(row) for row in issues)
        expected = self._expected_shard_manifest(completion, record_rows, issue_rows)
        final = self._shard_directory(completion.shard_index)
        if final.exists() or final.is_symlink():
            stored = self.read_shard(completion.shard_index)
            if stored.success_manifest == expected:
                return stored
            raise OutputConflictError(f"promoted shard may not be patched: {final}")

        self.shards_directory.mkdir(parents=True, exist_ok=True)
        staging = create_staging_directory(final)
        try:
            artifacts = self._write_tables(
                staging, records=record_rows, issues=issue_rows, completion=completion
            )
            success = dict(expected)
            success["artifacts"] = artifacts
            from .atomic import atomic_write_bytes

            atomic_write_bytes(staging / _SUCCESS_FILENAME, canonical_json_bytes(success))
            promote_directory(staging, final)
        except BaseException:
            discard_staging_directory(staging)
            raise
        return self.read_shard(completion.shard_index)

    def _write_tables(
        self,
        directory: Path,
        *,
        records: tuple[dict[str, Any], ...],
        issues: tuple[dict[str, Any], ...],
        completion: ShardCompletionManifest | MergedCompletionManifest,
    ) -> dict[str, dict[str, object]]:
        try:
            artifacts = (
                self.serializer.write_table(
                    directory, "records", records, sort_key=lambda row: _record_key(row)
                ),
                self.serializer.write_table(directory, "issues", issues, sort_key=_issue_key),
                self.serializer.write_table(
                    directory,
                    "results",
                    _result_rows(completion),
                    sort_key=lambda row: str(row["canonical_id"]),
                ),
            )
        except TableSerializationError as error:
            raise OutputValidationError(
                "catalog rows do not satisfy the canonical table schema"
            ) from error
        return {artifact.table_name: _artifact_mapping(artifact) for artifact in artifacts}

    def read_shard(self, shard_index: int) -> StoredShard:
        """Read a promoted shard only after validating its explicit success inventory."""

        directory = self._shard_directory(shard_index)
        success = self._read_success(directory)
        if success.get("kind") != "catalog_shard_success" or success.get("status") != "complete":
            raise OutputValidationError(f"shard has no explicit completion manifest: {directory}")
        if success.get("catalog_run_plan_fingerprint") != self.plan.plan_fingerprint:
            raise OutputValidationError(
                f"shard belongs to a different catalog run plan: {directory}"
            )
        if success.get("plan_fingerprint") != self.execution_plan.plan_fingerprint:
            raise OutputValidationError(f"shard belongs to a different execution plan: {directory}")
        if success.get("shard_index") != shard_index:
            raise OutputValidationError(f"shard directory identity mismatch: {directory}")
        records, issues, result_rows = self._read_and_validate_tables(directory, success)
        completion = _completion_from_rows(success, result_rows)
        expected = self._expected_shard_manifest(completion, records, issues)
        if _manifest_identity(success) != expected:
            raise OutputValidationError(f"shard success manifest inventory mismatch: {directory}")
        return StoredShard(directory, completion, tuple(records), tuple(issues), expected)

    def merge(self, *, shard_indices: Iterable[int] | None = None) -> StoredMerge:
        """Validate promoted shard inventory and atomically promote a deterministic merge."""

        self.ensure_plan()
        required = (
            tuple(range(self.plan.execution_shard_count))
            if shard_indices is None
            else tuple(sorted(shard_indices))
        )
        if len(set(required)) != len(required):
            raise OutputValidationError("merge shard indices must be unique")
        shards = tuple(self.read_shard(index) for index in required)
        try:
            completion = merge_completions(
                self.execution_plan,
                (shard.completion for shard in shards),
                shard_indices=required,
            )
        except MergeValidationError as error:
            raise OutputValidationError(str(error)) from error
        records = tuple(row for shard in shards for row in shard.records)
        issues = tuple(row for shard in shards for row in shard.issues)
        if len({_record_key(row) for row in records}) != len(records):
            raise OutputValidationError(
                "merged shard records contain duplicate file_location_id values"
            )
        expected = self._expected_merge_manifest(completion, records, issues)
        final = self.merged_directory
        if final.exists() or final.is_symlink():
            stored = self.read_merge()
            if stored.success_manifest == expected:
                return stored
            raise OutputConflictError(f"promoted merge may not be patched: {final}")

        staging = create_staging_directory(final)
        try:
            artifacts = self._write_tables(
                staging, records=records, issues=issues, completion=completion
            )
            success = dict(expected)
            success["artifacts"] = artifacts
            from .atomic import atomic_write_bytes

            atomic_write_bytes(staging / _SUCCESS_FILENAME, canonical_json_bytes(success))
            promote_directory(staging, final)
        except BaseException:
            discard_staging_directory(staging)
            raise
        return self.read_merge()

    def _expected_merge_manifest(
        self,
        completion: MergedCompletionManifest,
        records: tuple[dict[str, Any], ...],
        issues: tuple[dict[str, Any], ...],
    ) -> dict[str, Any]:
        if completion.plan_fingerprint != self.execution_plan.plan_fingerprint:
            raise OutputValidationError("merged completion belongs to a different execution plan")
        if len({_record_key(row) for row in records}) != len(records):
            raise OutputValidationError("merged records contain duplicate file_location_id values")
        result_rows = _result_rows(completion)
        return {
            "layout_version": _LAYOUT_VERSION,
            "kind": "catalog_merge_success",
            "status": "complete",
            "catalog_run_plan_fingerprint": self.plan.plan_fingerprint,
            "plan_fingerprint": completion.plan_fingerprint,
            "shard_indices": list(completion.shard_indices),
            "catalog_scope_ids": [
                assignment.catalog_shard.shard_id for assignment in self.plan.scope_assignments
            ],
            "result_fingerprint": completion.result_fingerprint,
            "tables": {
                "records": {
                    "row_count": len(records),
                    "row_fingerprint": rows_fingerprint(
                        sorted(records, key=lambda row: _record_key(row))
                    ),
                },
                "issues": {
                    "row_count": len(issues),
                    "row_fingerprint": rows_fingerprint(sorted(issues, key=_issue_key)),
                },
                "results": {
                    "row_count": len(result_rows),
                    "row_fingerprint": rows_fingerprint(
                        sorted(result_rows, key=lambda row: str(row["canonical_id"]))
                    ),
                },
            },
        }

    def read_merge(self) -> StoredMerge:
        """Read and validate the immutable merged output."""

        success = self._read_success(self.merged_directory)
        if success.get("kind") != "catalog_merge_success" or success.get("status") != "complete":
            raise OutputValidationError("merged directory has no explicit completion manifest")
        if success.get("catalog_run_plan_fingerprint") != self.plan.plan_fingerprint:
            raise OutputValidationError("merged output belongs to a different catalog run plan")
        if success.get("plan_fingerprint") != self.execution_plan.plan_fingerprint:
            raise OutputValidationError("merged output belongs to a different execution plan")
        records, issues, result_rows = self._read_and_validate_tables(
            self.merged_directory, success
        )
        completion = _merged_completion_from_rows(success, result_rows)
        expected = self._expected_merge_manifest(completion, records, issues)
        if _manifest_identity(success) != expected:
            raise OutputValidationError("merged success manifest inventory mismatch")
        return StoredMerge(
            self.merged_directory, completion, tuple(records), tuple(issues), expected
        )

    @staticmethod
    def _read_success(directory: Path) -> dict[str, Any]:
        path = directory / _SUCCESS_FILENAME
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise OutputValidationError(f"missing success manifest: {path}") from error
        except (OSError, json.JSONDecodeError) as error:
            raise OutputValidationError(f"unreadable success manifest: {path}") from error
        if not isinstance(value, dict):
            raise OutputValidationError(f"success manifest must be an object: {path}")
        return value

    def _read_and_validate_tables(
        self, directory: Path, success: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        artifacts = success.get("artifacts")
        if not isinstance(artifacts, dict):
            raise OutputValidationError(f"missing table artifacts: {directory}")
        tables: list[list[dict[str, Any]]] = []
        for name, sort_key in (
            ("records", _record_key),
            ("issues", _issue_key),
            ("results", lambda row: row["canonical_id"]),
        ):
            artifact_mapping = artifacts.get(name)
            expected = (
                success.get("tables", {}).get(name)
                if isinstance(success.get("tables"), dict)
                else None
            )
            if not isinstance(artifact_mapping, dict) or not isinstance(expected, dict):
                raise OutputValidationError(f"missing {name} artifact inventory: {directory}")
            try:
                artifact = TableArtifact.from_mapping(artifact_mapping)
            except TableSerializationError as error:
                raise OutputValidationError(
                    f"invalid {name} artifact inventory: {directory}"
                ) from error
            if artifact.table_name != name:
                raise OutputValidationError(f"{name} artifact table identity mismatch: {directory}")
            if (
                artifact.serializer != self.serializer.name
                or artifact.canonical is not self.serializer.canonical
                or artifact.schema_version != self.serializer.schema_version_for(name)
            ):
                raise OutputValidationError(f"{name} serializer/schema mismatch: {directory}")
            if (
                artifact.relative_uri in {".", ".."}
                or "/" in artifact.relative_uri
                or "\\" in artifact.relative_uri
                or "\x00" in artifact.relative_uri
            ):
                raise OutputValidationError(f"unsafe table artifact URI: {artifact.relative_uri!r}")
            try:
                rows = self.serializer.read_table(directory, artifact)
            except TableSerializationError as error:
                raise OutputValidationError(f"unreadable {name} table: {directory}") from error
            ordered = sorted(rows, key=sort_key)
            if rows != ordered:
                raise OutputValidationError(f"{name} table is not deterministically sorted")
            actual_count = len(rows)
            actual_fingerprint = rows_fingerprint(rows)
            if (
                artifact.row_count != actual_count
                or artifact.row_fingerprint != actual_fingerprint
                or expected.get("row_count") != actual_count
                or expected.get("row_fingerprint") != actual_fingerprint
            ):
                raise OutputValidationError(f"{name} table inventory mismatch")
            tables.append(rows)
        return tables[0], tables[1], tables[2]


def _completion_from_rows(
    success: Mapping[str, Any], rows: Iterable[Mapping[str, Any]]
) -> ShardCompletionManifest:
    from ecad_corpus.execution import Checkpoint, ItemStatus, WorkResult

    result_rows = tuple(rows)
    try:
        results = tuple(
            WorkResult(
                canonical_id=str(row["canonical_id"]),
                status=ItemStatus(str(row["status"])),
                output_fingerprint=row.get("output_fingerprint"),
                reason_code=row.get("reason_code"),
                error_type=row.get("error_type"),
                error_message=row.get("error_message"),
                created_at=row.get("created_at"),
                runtime_seconds=row.get("runtime_seconds"),
            )
            for row in result_rows
        )
        completion = ShardCompletionManifest(
            plan_fingerprint=str(success["plan_fingerprint"]),
            shard_index=int(success["shard_index"]),
            results=results,
            checkpoint_fingerprint=str(success["checkpoint_fingerprint"]),
        )
        # Verify the stored completion fingerprint is a real checkpoint fingerprint.
        checkpoint = Checkpoint(
            plan_fingerprint=completion.plan_fingerprint,
            shard_index=completion.shard_index,
            results=completion.results,
        )
        if checkpoint.checkpoint_fingerprint != completion.checkpoint_fingerprint:
            raise OutputValidationError("stored shard checkpoint fingerprint mismatch")
        return completion
    except (KeyError, TypeError, ValueError) as error:
        raise OutputValidationError("invalid stored shard result rows") from error


def _merged_completion_from_rows(
    success: Mapping[str, Any], rows: Iterable[Mapping[str, Any]]
) -> MergedCompletionManifest:
    from ecad_corpus.execution import ItemStatus, WorkResult

    try:
        results = tuple(
            WorkResult(
                canonical_id=str(row["canonical_id"]),
                status=ItemStatus(str(row["status"])),
                output_fingerprint=row.get("output_fingerprint"),
                reason_code=row.get("reason_code"),
                error_type=row.get("error_type"),
                error_message=row.get("error_message"),
                created_at=row.get("created_at"),
                runtime_seconds=row.get("runtime_seconds"),
            )
            for row in rows
        )
        indices_value = success["shard_indices"]
        if not isinstance(indices_value, list):
            raise TypeError("shard_indices must be a list")
        return MergedCompletionManifest(
            plan_fingerprint=str(success["plan_fingerprint"]),
            shard_indices=tuple(int(index) for index in indices_value),
            results=results,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise OutputValidationError("invalid stored merged result rows") from error


def _manifest_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    """Drop serialization-backend detail before comparing logical success manifests."""

    return {key: value for key, value in value.items() if key != "artifacts"}
