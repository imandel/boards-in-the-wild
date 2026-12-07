"""CLI construction and rendering for the core catalog-run plan.

There is no CLI-owned plan model here.  The CLI selects structurally validated catalog
settings, binds an explicitly supplied runtime root for acknowledged top-level planning,
and renders the resulting :class:`ecad_corpus.catalog.CatalogRunPlan`.
"""

from __future__ import annotations

import json
import os
import shlex
from collections.abc import Mapping
from typing import Any

from ecad_corpus.catalog import (
    CatalogRunPlan,
    CatalogRunPlanError,
    CatalogRunSettings,
    RootEnumerationNotAcknowledged,
    ScanConfig,
    plan_catalog_run,
)
from ecad_corpus.execution.fingerprints import canonical_json

# Retain the prior public exception spelling as an alias while the CLI no longer owns a
# distinct CatalogPlan/CatalogShardPlan representation.
CatalogPlanError = CatalogRunPlanError


def build_catalog_plan(
    config: Mapping[str, Any],
    *,
    root: os.PathLike[str] | str,
    snapshot_id: str,
    logical_root_id: str,
    acknowledge_root_enumeration: bool = False,
    batch_size: int | None = None,
    config_path: os.PathLike[str] | str | None = None,
) -> CatalogRunPlan:
    """Build the core canonical plan from one explicit acknowledged runtime root.

    ``config_path`` is accepted for source compatibility but deliberately ignored: it
    is runtime display provenance and must not enter the canonical plan.
    """

    del config_path
    if not acknowledge_root_enumeration:
        raise RootEnumerationNotAcknowledged(
            "root enumeration requires --acknowledge-root-enumeration; no source root was accessed"
        )
    settings = catalog_run_settings_from_config(config, batch_size=batch_size)
    return plan_catalog_run(
        ScanConfig(
            root=root,
            snapshot_id=snapshot_id,
            logical_root_id=logical_root_id,
            batch_size=settings.batch_size,
        ),
        settings=settings,
        acknowledge_root_enumeration=acknowledge_root_enumeration,
    )


def catalog_run_settings_from_config(
    config: Mapping[str, Any],
    *,
    batch_size: int | None = None,
) -> CatalogRunSettings:
    """Extract the catalog-only canonical settings without probing configured paths."""

    catalog = config.get("catalog", {})
    if not isinstance(catalog, Mapping):
        raise CatalogRunPlanError("catalog must be a table when provided")
    configured_batch_size = catalog.get("batch_size", 1_000)
    if type(configured_batch_size) is not int or configured_batch_size < 1:
        raise CatalogRunPlanError("catalog.batch_size must be a positive integer")
    effective_batch_size = configured_batch_size if batch_size is None else batch_size
    if type(effective_batch_size) is not int or effective_batch_size < 1:
        raise CatalogRunPlanError("batch size must be a positive integer")
    execution_shard_count = catalog.get("execution_shard_count")
    if execution_shard_count is not None and (
        type(execution_shard_count) is not int or execution_shard_count < 1
    ):
        raise CatalogRunPlanError("catalog.execution_shard_count must be a positive integer")
    return CatalogRunSettings(
        batch_size=effective_batch_size,
        execution_shard_count=execution_shard_count,
    )


def runtime_display_provenance(
    *,
    root: os.PathLike[str] | str,
    config_path: os.PathLike[str] | str | None,
    plan: CatalogRunPlan,
) -> dict[str, str]:
    """Build opt-in noncanonical display data for a human CLI response."""

    runtime_root = os.fsdecode(os.fspath(root))
    runtime_config = (
        "<not supplied>" if config_path is None else os.fsdecode(os.fspath(config_path))
    )
    return {
        "source_root": runtime_root,
        "config_path": runtime_config,
        "root_enumeration": "top-level directory entries enumerated for catalog scope planning",
        "reproduce_command": (
            "ecad catalog plan"
            f" --config {shlex.quote(runtime_config)}"
            f" --root {shlex.quote(runtime_root)}"
            f" --snapshot-id {plan.snapshot_id}"
            f" --logical-root-id {plan.logical_root_id}"
            f" --batch-size {plan.settings.batch_size}"
            " --acknowledge-root-enumeration --format json"
        ),
    }


def render_catalog_plan_json(
    plan: CatalogRunPlan,
    *,
    runtime: Mapping[str, Any] | None = None,
) -> str:
    """Serialize a core plan, optionally attaching explicitly labelled runtime display data."""

    value = plan.canonical_mapping()
    if runtime is not None:
        value["runtime_only_noncanonical"] = dict(runtime)
    return canonical_json(value)


def render_catalog_plan_text(
    plan: CatalogRunPlan,
    *,
    runtime: Mapping[str, Any] | None = None,
) -> str:
    """Render a concise plan view while clearly segregating runtime paths."""

    lines = [
        "Catalog run plan (read-only metadata enumeration)",
        f"plan_id: {plan.plan_id}",
        f"plan_fingerprint: {plan.plan_fingerprint}",
        f"snapshot_id: {plan.snapshot_id}",
        f"logical_root_id: {plan.logical_root_id}",
        f"catalog scopes: {len(plan.catalog_shard_plan.shards)}",
        f"numeric execution shards: {plan.execution_shard_count}",
        "execution ownership:",
    ]
    for index in range(plan.execution_shard_count):
        scope_ids = [
            assignment.catalog_shard.shard_id
            for assignment in plan.assignments_for_execution_shard(index)
        ]
        lines.append(f"  - {index}: {', '.join(scope_ids)}")
    lines.extend(("outputs (canonical URI templates):",))
    for name, uri in plan.output_uri_templates.to_mapping().items():
        lines.append(f"  - {name}: {uri}")
    if runtime is not None:
        lines.append(f"runtime-only (noncanonical) source root: {runtime['source_root']}")
        lines.append(f"runtime-only (noncanonical) config path: {runtime['config_path']}")
        lines.append(
            f"runtime-only (noncanonical) reproduce command: {runtime['reproduce_command']}"
        )
    return "\n".join(lines)


def parse_json(value: str) -> dict[str, Any]:
    """Parse a rendered plan JSON string in tests or downstream display adapters."""

    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("catalog plan JSON must contain an object")
    return parsed


__all__ = [
    "CatalogPlanError",
    "RootEnumerationNotAcknowledged",
    "build_catalog_plan",
    "catalog_run_settings_from_config",
    "parse_json",
    "render_catalog_plan_json",
    "render_catalog_plan_text",
    "runtime_display_provenance",
]
