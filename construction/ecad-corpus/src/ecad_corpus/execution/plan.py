"""Deterministic plans, checkpoints, and validation for independently run shards.

A :class:`WorkPlan` deliberately contains only canonical stage inputs. Executor
selection, resource availability, absolute paths, hostnames, scheduler IDs, and GPU
facts belong in runtime provenance and cannot change its fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .fingerprints import (
    canonical_json,
    fingerprint_config,
    fingerprint_inputs,
    stable_fingerprint,
)


class PlanValidationError(ValueError):
    """Raised when a work plan or checkpoint violates its canonical contract."""


class MergeValidationError(PlanValidationError):
    """Raised when completed shard manifests cannot be safely merged."""


class ItemStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"

    @property
    def terminal(self) -> bool:
        return self in {self.SUCCEEDED, self.FAILED, self.SKIPPED}


@dataclass(frozen=True, order=True)
class WorkItem:
    """One canonical subject in a plan; payload loading remains stage-owned."""

    canonical_id: str
    input_fingerprint: str

    def __post_init__(self) -> None:
        if not self.canonical_id:
            raise PlanValidationError("canonical_id must be non-empty")
        if not self.input_fingerprint:
            raise PlanValidationError("input_fingerprint must be non-empty")


@dataclass(frozen=True)
class RuntimeProvenance:
    """Non-canonical execution observations retained solely for auditability."""

    executor: str | None = None
    hostname: str | None = None
    scheduler_job_id: str | None = None
    scheduler_task_id: str | None = None
    gpu_descriptors: tuple[str, ...] = ()
    tool_versions: tuple[tuple[str, str], ...] = ()
    workspace: str | None = None
    process_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        fields = {
            "executor": self.executor,
            "hostname": self.hostname,
            "scheduler_job_id": self.scheduler_job_id,
            "scheduler_task_id": self.scheduler_task_id,
            "gpu_descriptors": list(self.gpu_descriptors),
            "tool_versions": dict(self.tool_versions),
            "workspace": self.workspace,
            "process_id": self.process_id,
        }
        return {key: value for key, value in fields.items() if value not in (None, [], {})}


@dataclass(frozen=True)
class WorkResult:
    """A terminal or in-progress item attempt recorded by a checkpoint."""

    canonical_id: str
    status: ItemStatus
    output_fingerprint: str | None = None
    reason_code: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    created_at: str | None = None
    runtime_seconds: float | None = None

    def __post_init__(self) -> None:
        if not self.canonical_id:
            raise PlanValidationError("result canonical_id must be non-empty")
        if self.runtime_seconds is not None and self.runtime_seconds < 0:
            raise PlanValidationError("runtime_seconds cannot be negative")

    def identity_payload(self) -> dict[str, str | None]:
        """Only stable result fields; timings and diagnostic text are provenance."""

        return {
            "canonical_id": self.canonical_id,
            "status": self.status.value,
            "output_fingerprint": self.output_fingerprint,
            "reason_code": self.reason_code,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_id": self.canonical_id,
            "status": self.status.value,
            "output_fingerprint": self.output_fingerprint,
            "reason_code": self.reason_code,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "created_at": self.created_at,
            "runtime_seconds": self.runtime_seconds,
        }


@dataclass(frozen=True)
class WorkPlan:
    """An immutable, executor-neutral plan with deterministic shard assignment."""

    stage_name: str
    implementation: str
    implementation_version: str
    schema_version: str
    shard_count: int
    items: tuple[WorkItem, ...]
    config_json: str
    config_fingerprint: str
    tool_versions_json: str
    tool_versions_fingerprint: str
    input_fingerprint: str
    plan_fingerprint: str
    plan_format_version: str = "1"

    @classmethod
    def build(
        cls,
        *,
        stage_name: str,
        implementation: str,
        implementation_version: str,
        config: Mapping[str, Any],
        items: Iterable[WorkItem],
        tool_versions: Mapping[str, str] | None = None,
        shard_count: int,
        schema_version: str = "1",
    ) -> WorkPlan:
        for label, value in {
            "stage_name": stage_name,
            "implementation": implementation,
            "implementation_version": implementation_version,
            "schema_version": schema_version,
        }.items():
            if not value:
                raise PlanValidationError(f"{label} must be non-empty")
        if shard_count < 1:
            raise PlanValidationError("shard_count must be at least one")

        ordered_items = tuple(sorted(items))
        if len({item.canonical_id for item in ordered_items}) != len(ordered_items):
            raise PlanValidationError("plan contains duplicate canonical IDs")
        config_json = canonical_json(config)
        config_fp = fingerprint_config(config)
        canonical_tool_versions = tool_versions or {}
        if any(
            not isinstance(tool, str) or not tool or not isinstance(version, str) or not version
            for tool, version in canonical_tool_versions.items()
        ):
            raise PlanValidationError("tool_versions must map non-empty tool names to versions")
        tool_versions_json = canonical_json(canonical_tool_versions)
        tool_versions_fp = stable_fingerprint(
            canonical_tool_versions, domain="ecad-corpus.execution.tool-versions/v1"
        )
        input_fp = fingerprint_inputs(
            (item.canonical_id, item.input_fingerprint) for item in ordered_items
        )
        payload = {
            "plan_format_version": "1",
            "stage_name": stage_name,
            "implementation": implementation,
            "implementation_version": implementation_version,
            "schema_version": schema_version,
            "shard_count": shard_count,
            "config_fingerprint": config_fp,
            "tool_versions_fingerprint": tool_versions_fp,
            "input_fingerprint": input_fp,
        }
        plan_fp = stable_fingerprint(payload, domain="ecad-corpus.execution.plan/v1")
        return cls(
            stage_name=stage_name,
            implementation=implementation,
            implementation_version=implementation_version,
            schema_version=schema_version,
            shard_count=shard_count,
            items=ordered_items,
            config_json=config_json,
            config_fingerprint=config_fp,
            tool_versions_json=tool_versions_json,
            tool_versions_fingerprint=tool_versions_fp,
            input_fingerprint=input_fp,
            plan_fingerprint=plan_fp,
        )

    @property
    def stage_fingerprint(self) -> str:
        """Alias emphasizing that the plan fingerprint is the stage input identity."""

        return self.plan_fingerprint

    @property
    def tool_versions(self) -> Any:
        """A newly decoded tool-version snapshot used in this stage identity."""

        return json.loads(self.tool_versions_json)

    @property
    def config(self) -> Any:
        """A newly decoded canonical configuration snapshot."""

        return json.loads(self.config_json)

    def shard_for(self, canonical_id: str) -> int:
        return shard_for_id(canonical_id, self.shard_count)

    def items_for_shard(self, shard_index: int) -> tuple[WorkItem, ...]:
        _validate_shard_index(shard_index, self.shard_count)
        return tuple(
            item for item in self.items if self.shard_for(item.canonical_id) == shard_index
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "implementation": self.implementation,
            "implementation_version": self.implementation_version,
            "schema_version": self.schema_version,
            "shard_count": self.shard_count,
            "items": [
                {
                    "canonical_id": item.canonical_id,
                    "input_fingerprint": item.input_fingerprint,
                }
                for item in self.items
            ],
            "config": self.config,
            "config_fingerprint": self.config_fingerprint,
            "tool_versions": self.tool_versions,
            "tool_versions_fingerprint": self.tool_versions_fingerprint,
            "input_fingerprint": self.input_fingerprint,
            "plan_fingerprint": self.plan_fingerprint,
            "plan_format_version": self.plan_format_version,
        }


def shard_for_id(canonical_id: str, shard_count: int) -> int:
    """Map a canonical ID to one stable shard, independent of executor and order."""

    if not canonical_id:
        raise PlanValidationError("canonical_id must be non-empty")
    if shard_count < 1:
        raise PlanValidationError("shard_count must be at least one")
    digest = hashlib.sha256(b"ecad-corpus.execution.shard/v1\0" + canonical_id.encode("utf-8"))
    return int.from_bytes(digest.digest(), "big") % shard_count


@dataclass(frozen=True)
class Checkpoint:
    """A possibly partial shard record. It is not proof of completed output alone."""

    plan_fingerprint: str
    shard_index: int
    results: tuple[WorkResult, ...]
    runtime_provenance: RuntimeProvenance = field(default_factory=RuntimeProvenance)

    def __post_init__(self) -> None:
        if not self.plan_fingerprint:
            raise PlanValidationError("checkpoint plan_fingerprint must be non-empty")
        if self.shard_index < 0:
            raise PlanValidationError("checkpoint shard_index cannot be negative")
        ordered = tuple(sorted(self.results, key=lambda result: result.canonical_id))
        if len({result.canonical_id for result in ordered}) != len(ordered):
            raise PlanValidationError("checkpoint contains duplicate item results")
        object.__setattr__(self, "results", ordered)

    @property
    def checkpoint_fingerprint(self) -> str:
        return stable_fingerprint(
            {
                "plan_fingerprint": self.plan_fingerprint,
                "shard_index": self.shard_index,
                "results": [result.identity_payload() for result in self.results],
            },
            domain="ecad-corpus.execution.checkpoint/v1",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_fingerprint": self.plan_fingerprint,
            "shard_index": self.shard_index,
            "results": [result.to_dict() for result in self.results],
            "checkpoint_fingerprint": self.checkpoint_fingerprint,
            "runtime_provenance": self.runtime_provenance.to_dict(),
        }


@dataclass(frozen=True)
class ShardCompletionManifest:
    """An explicit, validated completion record for exactly one full shard."""

    plan_fingerprint: str
    shard_index: int
    results: tuple[WorkResult, ...]
    checkpoint_fingerprint: str
    runtime_provenance: RuntimeProvenance = field(default_factory=RuntimeProvenance)
    status: str = "complete"

    @property
    def result_fingerprint(self) -> str:
        return stable_fingerprint(
            [result.identity_payload() for result in self.results],
            domain="ecad-corpus.execution.shard-results/v1",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "plan_fingerprint": self.plan_fingerprint,
            "shard_index": self.shard_index,
            "results": [result.to_dict() for result in self.results],
            "checkpoint_fingerprint": self.checkpoint_fingerprint,
            "result_fingerprint": self.result_fingerprint,
            "runtime_provenance": self.runtime_provenance.to_dict(),
        }


@dataclass(frozen=True)
class MergedCompletionManifest:
    """Validated deterministic merge metadata; result rows stay stable-ID sorted."""

    plan_fingerprint: str
    shard_indices: tuple[int, ...]
    results: tuple[WorkResult, ...]
    runtime_provenance: RuntimeProvenance = field(default_factory=RuntimeProvenance)
    status: str = "complete"

    @property
    def result_fingerprint(self) -> str:
        return stable_fingerprint(
            {
                "plan_fingerprint": self.plan_fingerprint,
                "shard_indices": list(self.shard_indices),
                "results": [result.identity_payload() for result in self.results],
            },
            domain="ecad-corpus.execution.merged-results/v1",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "plan_fingerprint": self.plan_fingerprint,
            "shard_indices": list(self.shard_indices),
            "results": [result.to_dict() for result in self.results],
            "result_fingerprint": self.result_fingerprint,
            "runtime_provenance": self.runtime_provenance.to_dict(),
        }


def validate_checkpoint(
    plan: WorkPlan, checkpoint: Checkpoint, *, require_complete: bool = False
) -> None:
    """Check that checkpoint records are unique, assigned, and plan-compatible."""

    if checkpoint.plan_fingerprint != plan.plan_fingerprint:
        raise PlanValidationError("checkpoint belongs to a different work plan")
    _validate_shard_index(checkpoint.shard_index, plan.shard_count)
    expected = {item.canonical_id for item in plan.items_for_shard(checkpoint.shard_index)}
    seen = {result.canonical_id for result in checkpoint.results}
    unknown = seen - expected
    if unknown:
        raise PlanValidationError(
            f"checkpoint includes IDs not assigned to shard {checkpoint.shard_index}: {sorted(unknown)!r}"
        )
    if require_complete:
        missing = expected - seen
        if missing:
            raise PlanValidationError(
                f"checkpoint is incomplete for shard {checkpoint.shard_index}; missing {len(missing)} IDs"
            )
        in_progress = [
            result.canonical_id for result in checkpoint.results if not result.status.terminal
        ]
        if in_progress:
            raise PlanValidationError(f"completion has non-terminal item results: {in_progress!r}")


def complete_checkpoint(plan: WorkPlan, checkpoint: Checkpoint) -> ShardCompletionManifest:
    """Turn a full terminal checkpoint into the explicit completion proof."""

    validate_checkpoint(plan, checkpoint, require_complete=True)
    return ShardCompletionManifest(
        plan_fingerprint=plan.plan_fingerprint,
        shard_index=checkpoint.shard_index,
        results=checkpoint.results,
        checkpoint_fingerprint=checkpoint.checkpoint_fingerprint,
        runtime_provenance=checkpoint.runtime_provenance,
    )


def merge_completions(
    plan: WorkPlan,
    completions: Iterable[ShardCompletionManifest],
    *,
    shard_indices: Iterable[int] | None = None,
    runtime_provenance: RuntimeProvenance | None = None,
) -> MergedCompletionManifest:
    """Validate and merge independently completed shards deterministically.

    ``shard_indices`` permits an external scheduler to merge a deliberately assigned
    subset under the same contract. Omitting it requires all shards in the plan.
    """

    required = (
        tuple(range(plan.shard_count)) if shard_indices is None else tuple(sorted(shard_indices))
    )
    if len(set(required)) != len(required):
        raise MergeValidationError("requested shard indices must be unique")
    for shard_index in required:
        _validate_shard_index(shard_index, plan.shard_count)

    by_shard: dict[int, ShardCompletionManifest] = {}
    for completion in completions:
        if completion.status != "complete":
            raise MergeValidationError("only explicit complete manifests may be merged")
        if completion.plan_fingerprint != plan.plan_fingerprint:
            raise MergeValidationError("completion belongs to a different work plan")
        if completion.shard_index in by_shard:
            raise MergeValidationError(f"duplicate completion for shard {completion.shard_index}")
        checkpoint = Checkpoint(
            plan_fingerprint=completion.plan_fingerprint,
            shard_index=completion.shard_index,
            results=completion.results,
            runtime_provenance=completion.runtime_provenance,
        )
        try:
            validate_checkpoint(plan, checkpoint, require_complete=True)
        except PlanValidationError as exc:
            raise MergeValidationError(str(exc)) from exc
        if completion.checkpoint_fingerprint != checkpoint.checkpoint_fingerprint:
            raise MergeValidationError(
                f"completion checkpoint fingerprint does not match shard {completion.shard_index}"
            )
        by_shard[completion.shard_index] = completion

    unexpected = sorted(set(by_shard) - set(required))
    if unexpected:
        raise MergeValidationError(f"received unrequested shard completions: {unexpected!r}")
    missing = sorted(set(required) - set(by_shard))
    if missing:
        raise MergeValidationError(f"missing completion manifests for shards: {missing!r}")

    results = tuple(
        sorted(
            (result for shard_index in required for result in by_shard[shard_index].results),
            key=lambda result: result.canonical_id,
        )
    )
    if len({result.canonical_id for result in results}) != len(results):
        raise MergeValidationError("merged completions contain duplicate canonical IDs")
    return MergedCompletionManifest(
        plan_fingerprint=plan.plan_fingerprint,
        shard_indices=required,
        results=results,
        runtime_provenance=runtime_provenance or RuntimeProvenance(),
    )


def _validate_shard_index(shard_index: int, shard_count: int) -> None:
    if not 0 <= shard_index < shard_count:
        raise PlanValidationError(f"shard index {shard_index} is outside [0, {shard_count})")
