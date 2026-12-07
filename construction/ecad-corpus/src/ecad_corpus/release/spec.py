"""Git-trackable release specification with no runtime paths or credentials."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RELEASE_SPEC_VERSION = "ecad-corpus.release-spec/v1"


@dataclass(frozen=True, slots=True)
class ReleaseScope:
    include_all_board_candidates: bool
    include_complete_project_assets: bool
    include_rejected_candidates: bool
    include_unattempted_candidates: bool


@dataclass(frozen=True, slots=True)
class ReleasePublishTarget:
    provider: str
    bucket: str
    object_prefix: str
    release_prefix: str
    storage_class: str
    public_base_url: str | None


@dataclass(frozen=True, slots=True)
class ReleaseAssetPolicy:
    mode: str
    include_asset_roles: tuple[str, ...]
    exclude_asset_roles: tuple[str, ...]
    include_claim_roles: tuple[str, ...]
    include_extensions: tuple[str, ...]
    include_filename_prefixes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReleaseExpectations:
    board_candidates: int
    processed_candidate_locations: int
    normalization_rows: int
    effective_materializations: int


@dataclass(frozen=True, slots=True)
class ReleaseSpec:
    release_id: str
    snapshot_id: str
    normalization_version_id: str
    required_tables: tuple[str, ...]
    expectations: ReleaseExpectations
    asset_policy: ReleaseAssetPolicy
    accepted_drift_deltas: tuple[str, ...]
    scope: ReleaseScope
    bundle_types: tuple[str, ...]
    publish: ReleasePublishTarget


def _table(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"release spec {name} must be a table")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"release spec {name} must be a nonempty string")
    return value.strip()


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"release spec {name} must be boolean")
    return value


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"release spec {name} must be a positive integer")
    return value


def _safe_prefix(value: str, name: str) -> str:
    value = value.strip("/")
    if not value or any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError(f"release spec {name} is not a safe object-key prefix")
    return value


def load_release_spec(path: Path) -> ReleaseSpec:
    raw = tomllib.loads(path.read_text())
    if raw.get("schema_version") != RELEASE_SPEC_VERSION:
        raise ValueError(f"release spec must use {RELEASE_SPEC_VERSION}")
    allowed = {
        "schema_version",
        "release_id",
        "snapshot_id",
        "normalization_version_id",
        "required_tables",
        "scope",
        "expectations",
        "asset_policy",
        "accepted_drift_deltas",
        "bundles",
        "publish",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"unknown release spec keys: {unknown}")
    required = raw.get("required_tables")
    if (
        not isinstance(required, list)
        or not required
        or not all(isinstance(x, str) for x in required)
    ):
        raise ValueError("release spec required_tables must be a nonempty string list")
    if len(set(required)) != len(required):
        raise ValueError("release spec required_tables contains duplicates")
    scope = _table(raw.get("scope"), "scope")
    expectations = _table(raw.get("expectations"), "expectations")
    asset_policy = _table(raw.get("asset_policy"), "asset_policy")
    accepted_deltas = raw.get("accepted_drift_deltas", [])
    if not isinstance(accepted_deltas, list) or not all(
        isinstance(value, str) and value for value in accepted_deltas
    ):
        raise ValueError("release spec accepted_drift_deltas must be a string list")
    if len(set(accepted_deltas)) != len(accepted_deltas):
        raise ValueError("release spec accepted_drift_deltas contains duplicates")
    bundles = _table(raw.get("bundles"), "bundles")
    bundle_types = bundles.get("types")
    allowed_bundles = {"board-only", "ecad-project", "complete-source-record"}
    if (
        not isinstance(bundle_types, list)
        or not bundle_types
        or not all(isinstance(x, str) and x in allowed_bundles for x in bundle_types)
    ):
        raise ValueError("release spec bundles.types contains an unsupported bundle type")
    publish = _table(raw.get("publish"), "publish")
    provider = _string(publish.get("provider"), "publish.provider")
    if provider != "r2":
        raise ValueError("release spec currently supports only publish.provider='r2'")
    storage_class = _string(publish.get("storage_class"), "publish.storage_class")
    if storage_class not in {"Standard", "InfrequentAccess"}:
        raise ValueError("R2 storage class must be Standard or InfrequentAccess")
    public_base = publish.get("public_base_url")
    if public_base is not None and not isinstance(public_base, str):
        raise ValueError("publish.public_base_url must be a string when supplied")
    policy_lists: dict[str, tuple[str, ...]] = {}
    for key in (
        "include_asset_roles",
        "exclude_asset_roles",
        "include_claim_roles",
        "include_extensions",
        "include_filename_prefixes",
    ):
        value = asset_policy.get(key)
        if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
            raise ValueError(f"release spec asset_policy.{key} must be a string list")
        normalized = tuple(sorted({item.lower() for item in value}))
        policy_lists[key] = normalized

    policy_mode = _string(asset_policy.get("mode"), "asset_policy.mode")
    if policy_mode != "ecad-only-v1":
        raise ValueError("release-plan/v1 requires asset_policy.mode='ecad-only-v1'")
    if any(not value.startswith(".") for value in policy_lists["include_extensions"]):
        raise ValueError("asset_policy.include_extensions values must start with '.'")

    return ReleaseSpec(
        release_id=_string(raw.get("release_id"), "release_id"),
        snapshot_id=_string(raw.get("snapshot_id"), "snapshot_id"),
        normalization_version_id=_string(
            raw.get("normalization_version_id"), "normalization_version_id"
        ),
        required_tables=tuple(required),
        expectations=ReleaseExpectations(
            board_candidates=_positive_integer(
                expectations.get("board_candidates"), "expectations.board_candidates"
            ),
            processed_candidate_locations=_positive_integer(
                expectations.get("processed_candidate_locations"),
                "expectations.processed_candidate_locations",
            ),
            normalization_rows=_positive_integer(
                expectations.get("normalization_rows"), "expectations.normalization_rows"
            ),
            effective_materializations=_positive_integer(
                expectations.get("effective_materializations"),
                "expectations.effective_materializations",
            ),
        ),
        accepted_drift_deltas=tuple(sorted(accepted_deltas)),
        asset_policy=ReleaseAssetPolicy(
            mode=policy_mode,
            include_asset_roles=policy_lists["include_asset_roles"],
            exclude_asset_roles=policy_lists["exclude_asset_roles"],
            include_claim_roles=policy_lists["include_claim_roles"],
            include_extensions=policy_lists["include_extensions"],
            include_filename_prefixes=policy_lists["include_filename_prefixes"],
        ),
        scope=ReleaseScope(
            include_all_board_candidates=_boolean(
                scope.get("include_all_board_candidates"), "scope.include_all_board_candidates"
            ),
            include_complete_project_assets=_boolean(
                scope.get("include_complete_project_assets"),
                "scope.include_complete_project_assets",
            ),
            include_rejected_candidates=_boolean(
                scope.get("include_rejected_candidates"), "scope.include_rejected_candidates"
            ),
            include_unattempted_candidates=_boolean(
                scope.get("include_unattempted_candidates"),
                "scope.include_unattempted_candidates",
            ),
        ),
        bundle_types=tuple(bundle_types),
        publish=ReleasePublishTarget(
            provider=provider,
            bucket=_string(publish.get("bucket"), "publish.bucket"),
            object_prefix=_safe_prefix(
                _string(publish.get("object_prefix"), "publish.object_prefix"),
                "publish.object_prefix",
            ),
            release_prefix=_safe_prefix(
                _string(publish.get("release_prefix"), "publish.release_prefix"),
                "publish.release_prefix",
            ),
            storage_class=storage_class,
            public_base_url=public_base.strip().rstrip("/") if public_base else None,
        ),
    )
