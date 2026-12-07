"""Canonical Stage 1 catalog-run planning.

A :class:`CatalogRunPlan` is the one canonical bridge between top-level catalog scopes
and generic execution.  It deliberately stores no runtime source root, configuration
file path, host, scheduler, or GPU facts.  Those bindings are supplied separately by
an executor when it scans the scopes described here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ecad_corpus.execution import WorkItem, WorkPlan, shard_for_id, stable_fingerprint
from ecad_corpus.execution.fingerprints import canonical_json
from ecad_corpus.schema import validate_canonical_id

from .models import CatalogShard, ShardPlan
from .scanner import ScanConfig, build_top_level_shard_plan

CATALOG_RUN_PLAN_FORMAT_VERSION = "catalog-run-plan-v1"
CATALOG_SCOPE_CHECKPOINT_PROTOCOL = "catalog-scope-checkpoint-v1"


class CatalogRunPlanError(ValueError):
    """A catalog run cannot be represented as one complete canonical plan."""


class RootEnumerationNotAcknowledged(CatalogRunPlanError):
    """Planning was requested without the required explicit root acknowledgement."""


@dataclass(frozen=True, slots=True)
class CatalogRunSettings:
    """Canonical settings for one metadata-only catalog attempt.

    ``execution_shard_count`` groups one or more catalog scopes into every numeric
    execution shard.  Concurrency and executor selection are deliberately absent:
    they are runtime/executor choices and cannot alter this plan's identity.
    """

    batch_size: int
    execution_shard_count: int | None = None
    implementation: str = "portable_metadata_scanner"
    implementation_version: str = "2"
    schema_version: str = "1"
    tool_versions: tuple[tuple[str, str], ...] = (("catalog_metadata_scanner", "2"),)

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise CatalogRunPlanError("batch_size must be a positive integer")
        if self.execution_shard_count is not None and (
            type(self.execution_shard_count) is not int or self.execution_shard_count < 1
        ):
            raise CatalogRunPlanError("execution_shard_count must be a positive integer")
        for field_name in ("implementation", "implementation_version", "schema_version"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise CatalogRunPlanError(f"{field_name} must be a non-empty string")
        if not isinstance(self.tool_versions, tuple):
            raise CatalogRunPlanError("tool_versions must be a tuple of name/version pairs")
        if not self.tool_versions:
            raise CatalogRunPlanError("tool_versions must identify at least one tool")
        names: set[str] = set()
        for tool, version in self.tool_versions:
            if not isinstance(tool, str) or not tool or not isinstance(version, str) or not version:
                raise CatalogRunPlanError(
                    "tool_versions must use non-empty string name/version pairs"
                )
            if tool in names:
                raise CatalogRunPlanError("tool_versions must not repeat tool names")
            names.add(tool)

    @property
    def tool_versions_mapping(self) -> dict[str, str]:
        """Return a deterministic mapping suitable for :class:`WorkPlan`."""

        return dict(sorted(self.tool_versions))


@dataclass(frozen=True, slots=True)
class CatalogScopeAssignment:
    """One lossless mapping from a catalog scope to a generic work item."""

    catalog_shard: CatalogShard
    work_item: WorkItem
    execution_shard_index: int

    def to_mapping(self) -> dict[str, Any]:
        return {
            "catalog_shard": self.catalog_shard.to_mapping(),
            "work_item": {
                "canonical_id": self.work_item.canonical_id,
                "input_fingerprint": self.work_item.input_fingerprint,
            },
            "execution_shard_index": self.execution_shard_index,
        }


@dataclass(frozen=True, slots=True)
class CatalogOutputUriTemplates:
    """Portable configured-URI templates for catalog outputs and checkpoints."""

    file_locations: str
    catalog_issues: str
    promoted_manifest: str
    execution_shard_manifest: str
    catalog_scope_checkpoint: str

    @classmethod
    def for_catalog(cls, *, snapshot_id: str, logical_root_id: str) -> CatalogOutputUriTemplates:
        base = (
            "configured://roots.data/"
            f"snapshots/{snapshot_id}/catalog/{logical_root_id}/plans/{{plan_fingerprint}}"
        )
        run_base = "configured://roots.runs/catalog/{plan_fingerprint}"
        return cls(
            file_locations=f"{base}/catalog-scopes/{{catalog_shard_id}}/file_locations.parquet",
            catalog_issues=f"{base}/catalog-scopes/{{catalog_shard_id}}/catalog_issues.parquet",
            promoted_manifest=f"{base}/manifest.json",
            execution_shard_manifest=(
                f"{run_base}/execution-shards/{{execution_shard_index}}/success.json"
            ),
            catalog_scope_checkpoint=(
                f"{run_base}/catalog-scopes/{{catalog_shard_id}}/"
                "checkpoints/{checkpoint_key}.json"
            ),
        )

    def to_mapping(self) -> dict[str, str]:
        return {
            "file_locations": self.file_locations,
            "catalog_issues": self.catalog_issues,
            "promoted_manifest": self.promoted_manifest,
            "execution_shard_manifest": self.execution_shard_manifest,
            "catalog_scope_checkpoint": self.catalog_scope_checkpoint,
        }


@dataclass(frozen=True, slots=True)
class CatalogRunPlan:
    """One immutable canonical catalog plan with a generic execution projection.

    Each ``CatalogScopeAssignment`` maps exactly one top-level ``CatalogShard`` to a
    ``WorkItem``.  Numeric execution shards own the assignments selected by the generic
    ``WorkPlan``; every numeric shard is deliberately non-empty and therefore owns one
    or more catalog scopes.
    """

    snapshot_id: str
    logical_root_id: str
    settings: CatalogRunSettings
    catalog_shard_plan: ShardPlan
    work_plan: WorkPlan
    scope_assignments: tuple[CatalogScopeAssignment, ...]
    output_uri_templates: CatalogOutputUriTemplates
    plan_fingerprint: str
    plan_id: str
    format_version: str = CATALOG_RUN_PLAN_FORMAT_VERSION

    def __post_init__(self) -> None:
        try:
            validate_canonical_id(self.snapshot_id, field_name="snapshot_id")
            validate_canonical_id(self.logical_root_id, field_name="logical_root_id")
        except (TypeError, ValueError) as error:
            raise CatalogRunPlanError(str(error)) from error
        if self.format_version != CATALOG_RUN_PLAN_FORMAT_VERSION:
            raise CatalogRunPlanError("unsupported catalog run plan format")
        if self.catalog_shard_plan.issues:
            raise CatalogRunPlanError(
                "catalog shard plans with metadata issues cannot become run plans"
            )
        if (
            self.catalog_shard_plan.snapshot_id != self.snapshot_id
            or self.catalog_shard_plan.logical_root_id != self.logical_root_id
        ):
            raise CatalogRunPlanError(
                "catalog shard plan identity does not match the catalog run plan"
            )
        catalog_shards = self.catalog_shard_plan.shards
        if not catalog_shards:
            raise CatalogRunPlanError("catalog run plans require at least one catalog shard")
        expected_scope_ids = tuple(shard.shard_id for shard in catalog_shards)
        actual_scope_ids = tuple(
            assignment.catalog_shard.shard_id for assignment in self.scope_assignments
        )
        if len(set(actual_scope_ids)) != len(actual_scope_ids) or set(actual_scope_ids) != set(
            expected_scope_ids
        ):
            raise CatalogRunPlanError("scope assignments must map every catalog shard exactly once")
        by_scope_id = {shard.shard_id: shard for shard in catalog_shards}
        work_items: list[WorkItem] = []
        execution_counts = [0] * self.work_plan.shard_count
        for assignment in self.scope_assignments:
            expected_shard = by_scope_id[assignment.catalog_shard.shard_id]
            if assignment.catalog_shard != expected_shard:
                raise CatalogRunPlanError("scope assignment changed a catalog shard definition")
            actual_index = self.work_plan.shard_for(assignment.work_item.canonical_id)
            if assignment.execution_shard_index != actual_index:
                raise CatalogRunPlanError(
                    "scope assignment disagrees with generic WorkPlan sharding"
                )
            work_items.append(assignment.work_item)
            execution_counts[actual_index] += 1
        if tuple(sorted(work_items)) != self.work_plan.items:
            raise CatalogRunPlanError(
                "scope assignment work items do not equal the generic WorkPlan"
            )
        if any(count == 0 for count in execution_counts):
            raise CatalogRunPlanError("every numeric execution shard must own a catalog scope")
        if self.plan_fingerprint != self.work_plan.plan_fingerprint:
            raise CatalogRunPlanError("catalog and generic plan fingerprints must be identical")
        if self.plan_id != f"catalog_run_plan_v1_{self.plan_fingerprint}":
            raise CatalogRunPlanError("catalog run plan ID does not match its fingerprint")

    @property
    def execution_shard_count(self) -> int:
        """Return the dense number of generic numeric execution shards."""

        return self.work_plan.shard_count

    def assignments_for_execution_shard(
        self, shard_index: int
    ) -> tuple[CatalogScopeAssignment, ...]:
        """Return the catalog scopes owned by one numeric execution shard."""

        if not 0 <= shard_index < self.execution_shard_count:
            raise CatalogRunPlanError(
                f"execution shard index {shard_index} is outside [0, {self.execution_shard_count})"
            )
        return tuple(
            assignment
            for assignment in self.scope_assignments
            if assignment.execution_shard_index == shard_index
        )

    def assignment_for_catalog_shard(self, shard_id: str) -> CatalogScopeAssignment:
        """Return the exact work/execution ownership for one catalog scope ID."""

        for assignment in self.scope_assignments:
            if assignment.catalog_shard.shard_id == shard_id:
                return assignment
        raise CatalogRunPlanError(f"catalog shard is not in this plan: {shard_id}")

    def canonical_mapping(self) -> dict[str, Any]:
        """Return all identity-bearing data with no runtime source/configuration path."""

        execution_shards = [
            {
                "execution_shard_index": index,
                "catalog_shard_ids": [
                    assignment.catalog_shard.shard_id
                    for assignment in self.assignments_for_execution_shard(index)
                ],
            }
            for index in range(self.execution_shard_count)
        ]
        return {
            "format_version": self.format_version,
            "plan_id": self.plan_id,
            "plan_fingerprint": self.plan_fingerprint,
            "snapshot_id": self.snapshot_id,
            "logical_root_id": self.logical_root_id,
            "stage_name": self.work_plan.stage_name,
            "implementation": self.settings.implementation,
            "implementation_version": self.settings.implementation_version,
            "schema_version": self.settings.schema_version,
            "batch_size": self.settings.batch_size,
            "execution_shard_count": self.execution_shard_count,
            "config_fingerprint": self.work_plan.config_fingerprint,
            "tool_versions": self.work_plan.tool_versions,
            "tool_versions_fingerprint": self.work_plan.tool_versions_fingerprint,
            "input_fingerprint": self.work_plan.input_fingerprint,
            "catalog_shard_plan": self.catalog_shard_plan.to_mapping(),
            "catalog_scope_assignments": [
                assignment.to_mapping() for assignment in self.scope_assignments
            ],
            "execution_shards": execution_shards,
            "output_uri_templates": self.output_uri_templates.to_mapping(),
            "checkpoint_protocol": CATALOG_SCOPE_CHECKPOINT_PROTOCOL,
            "work_plan": self.work_plan.to_dict(),
        }

    def to_json(self) -> str:
        """Serialize canonical plan data deterministically."""

        return canonical_json(self.canonical_mapping())

    def render_uri_template(self, template_name: str, **values: str | int) -> str:
        """Render a declared URI template for diagnostics without changing identity."""

        templates = self.output_uri_templates.to_mapping()
        try:
            template = templates[template_name]
        except KeyError as error:
            raise CatalogRunPlanError(f"unknown catalog URI template: {template_name}") from error
        substitutions: dict[str, str | int] = {"plan_fingerprint": self.plan_fingerprint}
        substitutions.update(values)
        try:
            return template.format(**substitutions)
        except KeyError as error:
            raise CatalogRunPlanError(
                f"missing value for catalog URI template {template_name}: {error.args[0]}"
            ) from error

    @classmethod
    def build(
        cls,
        shard_plan: ShardPlan,
        *,
        settings: CatalogRunSettings,
    ) -> CatalogRunPlan:
        """Build one core plan after acknowledged top-level scope planning succeeded."""

        if shard_plan.issues:
            reasons = ", ".join(sorted({issue.reason_code for issue in shard_plan.issues}))
            raise CatalogRunPlanError(
                "root shard planning produced metadata issues and cannot be promoted: " + reasons
            )
        catalog_shards = shard_plan.shards
        if not catalog_shards:
            raise CatalogRunPlanError("top-level catalog planning produced no catalog scopes")
        execution_shard_count = settings.execution_shard_count or len(catalog_shards)
        if execution_shard_count > len(catalog_shards):
            raise CatalogRunPlanError(
                "execution_shard_count cannot exceed catalog scope count; every numeric "
                "execution shard must own one or more catalog scopes"
            )
        output_templates = CatalogOutputUriTemplates.for_catalog(
            snapshot_id=shard_plan.snapshot_id,
            logical_root_id=shard_plan.logical_root_id,
        )
        assignments = tuple(
            _assignment_for_scope(
                shard,
                ordinal=ordinal,
                execution_shard_count=execution_shard_count,
                snapshot_id=shard_plan.snapshot_id,
                logical_root_id=shard_plan.logical_root_id,
            )
            for ordinal, shard in enumerate(catalog_shards)
        )
        work_config = {
            "catalog_run_plan_format_version": CATALOG_RUN_PLAN_FORMAT_VERSION,
            "snapshot_id": shard_plan.snapshot_id,
            "logical_root_id": shard_plan.logical_root_id,
            "batch_size": settings.batch_size,
            "execution_shard_count": execution_shard_count,
            "catalog_shard_plan": {
                "version": shard_plan.version,
                "plan_id": shard_plan.plan_id,
                "shards": [shard.to_mapping() for shard in shard_plan.shards],
            },
            "catalog_scope_assignments": [assignment.to_mapping() for assignment in assignments],
            "output_uri_templates": output_templates.to_mapping(),
            "checkpoint_protocol": CATALOG_SCOPE_CHECKPOINT_PROTOCOL,
        }
        work_plan = WorkPlan.build(
            stage_name="catalog",
            implementation=settings.implementation,
            implementation_version=settings.implementation_version,
            schema_version=settings.schema_version,
            config=work_config,
            items=(assignment.work_item for assignment in assignments),
            tool_versions=settings.tool_versions_mapping,
            shard_count=execution_shard_count,
        )
        return cls(
            snapshot_id=shard_plan.snapshot_id,
            logical_root_id=shard_plan.logical_root_id,
            settings=settings,
            catalog_shard_plan=shard_plan,
            work_plan=work_plan,
            scope_assignments=assignments,
            output_uri_templates=output_templates,
            plan_fingerprint=work_plan.plan_fingerprint,
            plan_id=f"catalog_run_plan_v1_{work_plan.plan_fingerprint}",
        )


def plan_catalog_run(
    scan_config: ScanConfig,
    *,
    settings: CatalogRunSettings | None = None,
    acknowledge_root_enumeration: bool = False,
) -> CatalogRunPlan:
    """Acknowledge root metadata enumeration, plan scopes, then build the core plan.

    The supplied ``ScanConfig.root`` is used only for top-level enumeration and is not
    retained in the returned canonical plan.
    """

    if not acknowledge_root_enumeration:
        raise RootEnumerationNotAcknowledged(
            "root enumeration requires explicit acknowledgement; no source root was accessed"
        )
    try:
        validate_canonical_id(scan_config.snapshot_id, field_name="snapshot_id")
        validate_canonical_id(scan_config.logical_root_id, field_name="logical_root_id")
    except (TypeError, ValueError) as error:
        raise CatalogRunPlanError(str(error)) from error
    effective_settings = settings or CatalogRunSettings(batch_size=scan_config.batch_size)
    if effective_settings.batch_size != scan_config.batch_size:
        raise CatalogRunPlanError(
            "CatalogRunSettings.batch_size must match the runtime ScanConfig batch_size"
        )
    return CatalogRunPlan.build(
        build_top_level_shard_plan(scan_config), settings=effective_settings
    )


def _assignment_for_scope(
    shard: CatalogShard,
    *,
    ordinal: int,
    execution_shard_count: int,
    snapshot_id: str,
    logical_root_id: str,
) -> CatalogScopeAssignment:
    """Create a stable work ID deliberately assigned to a dense numeric shard.

    ``WorkPlan`` owns generic numeric assignment through ``shard_for_id``.  The
    deterministic nonce below chooses a work-item identifier that maps each ordered
    catalog scope to ``ordinal % execution_shard_count``.  This preserves the generic
    execution contract while guaranteeing that no numeric shard is empty.
    """

    target_index = ordinal % execution_shard_count
    nonce = 0
    while True:
        canonical_id = f"catalog-scope-work-v1:{shard.shard_id}:{nonce}"
        if shard_for_id(canonical_id, execution_shard_count) == target_index:
            break
        nonce += 1
        if nonce > 1_000_000:  # defensive only; each trial is an independent SHA-256 bucket.
            raise CatalogRunPlanError("could not derive a deterministic execution work item ID")
    input_fingerprint = stable_fingerprint(
        {
            "snapshot_id": snapshot_id,
            "logical_root_id": logical_root_id,
            "catalog_shard": shard.to_mapping(),
        },
        domain="ecad-corpus.catalog.scope-input/v1",
    )
    return CatalogScopeAssignment(
        catalog_shard=shard,
        work_item=WorkItem(canonical_id=canonical_id, input_fingerprint=input_fingerprint),
        execution_shard_index=target_index,
    )


__all__ = [
    "CATALOG_RUN_PLAN_FORMAT_VERSION",
    "CATALOG_SCOPE_CHECKPOINT_PROTOCOL",
    "CatalogOutputUriTemplates",
    "CatalogRunPlan",
    "CatalogRunPlanError",
    "CatalogRunSettings",
    "CatalogScopeAssignment",
    "RootEnumerationNotAcknowledged",
    "plan_catalog_run",
]
