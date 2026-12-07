"""Metadata-only release planning and R2 object-layout dry runs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.storage import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from .spec import RELEASE_SPEC_VERSION, ReleaseAssetPolicy, load_release_spec

RELEASE_PLAN_VERSION = "ecad-corpus.release-plan/v4"
_REQUIRED_PLANNER_TABLES = {
    "normalization_input",
    "normalization_attempts",
    "normalization_content_aliases",
    "normalization_work_items",
    "normalization_shards",
    "source_records",
    "file_claims",
    "source_record_relations",
    "asset_classifications",
    "catalog_legacy_hw",
    "catalog_legacy_oshwa",
}
_EFFECTIVE = {"validated", "materialized"}


@dataclass(frozen=True, slots=True)
class ReleasePlanSummary:
    output_root: Path
    release_id: str
    board_candidates: int
    effective_materializations: int
    raw_assets: int
    raw_bytes_upper_bound: int
    known_objects: int
    known_bytes: int
    unresolved_raw_hashes: int
    project_groups: int
    plan_fingerprint: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parquet_bytes(rows: list[dict[str, Any]]) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows), sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def _object_key(prefix: str, digest: str) -> str:
    return f"{prefix}/{digest[:2]}/{digest}"


def _safe_relative(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or not value or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"artifact reference is not lexically contained: {value!r}")
    return path


def _artifact_uri(value: str) -> tuple[str, str]:
    prefix = "artifact-root://"
    if not value.startswith(prefix):
        raise ValueError(f"unsupported artifact URI: {value}")
    remainder = value[len(prefix) :]
    root_id, separator, relative = remainder.partition("/")
    if not separator or not root_id:
        raise ValueError(f"invalid artifact URI: {value}")
    _safe_relative(relative)
    return root_id, relative


def _catalog(tables: dict[str, Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    columns = [
        "file_location_id",
        "snapshot_id",
        "logical_root_id",
        "relative_path",
        "path_bytes_b64",
        "size_bytes",
        "mtime_ns",
        "entry_type",
        "stat_status",
    ]
    for table_id in ("catalog_legacy_hw", "catalog_legacy_oshwa"):
        for row in pq.read_table(tables[table_id], columns=columns).to_pylist():
            if row["entry_type"] != "file" or row["stat_status"] != "ok":
                continue
            location = row["file_location_id"]
            if location in result:
                raise ValueError(f"duplicate catalog file location: {location}")
            result[location] = row
    return result


def _parent_artifacts(
    *,
    descriptors: Path,
    parent_root: Path,
) -> dict[str, tuple[str, int]]:
    result: dict[str, tuple[str, int]] = {}
    for descriptor in pq.read_table(descriptors).to_pylist():
        shard_id = int(descriptor["shard_id"])
        shard_relative = Path("shards") / f"{shard_id:05d}"
        attempts_path = parent_root / shard_relative / "attempts.parquet"
        if not attempts_path.is_file():
            raise ValueError(f"missing parent normalization shard: {attempts_path}")
        for row in pq.read_table(attempts_path).to_pylist():
            board_relative = shard_relative / "items" / row["attempt_id"] / "board.kicad_pcb"
            board = parent_root / board_relative
            if board.is_file():
                result[row["attempt_id"]] = (board_relative.as_posix(), board.stat().st_size)
    return result


def _source_scope(
    *,
    candidates: set[str],
    claims: list[dict[str, Any]],
    relations: list[dict[str, Any]],
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    records_by_location: dict[str, set[str]] = defaultdict(set)
    roles_by_location: dict[str, set[str]] = defaultdict(set)
    locations_by_record: dict[str, set[str]] = defaultdict(set)
    for claim in claims:
        location = claim.get("file_location_id")
        if claim["match_status"] != "matched" or not location:
            continue
        record = claim["source_record_id"]
        records_by_location[location].add(record)
        roles_by_location[location].add(claim["claim_role"])
        locations_by_record[record].add(location)
    direct_records: set[str] = set()
    for location in candidates:
        direct_records.update(records_by_location.get(location, ()))
    adjacency: dict[str, set[str]] = defaultdict(set)
    for relation in relations:
        left = relation["from_source_record_id"]
        right = relation["to_source_record_id"]
        adjacency[left].add(right)
        adjacency[right].add(left)
    included = set(direct_records)
    queue = deque(sorted(direct_records))
    while queue:
        record = queue.popleft()
        for related in sorted(adjacency.get(record, ())):
            if related not in included:
                included.add(related)
                queue.append(related)
    included_locations: dict[str, set[str]] = defaultdict(set)
    for record in included:
        for location in locations_by_record.get(record, ()):
            included_locations[location].add(record)
    return included, included_locations, roles_by_location, adjacency


def _ecad_selection_reasons(
    *,
    catalog_row: dict[str, Any],
    classification: dict[str, Any] | None,
    claim_roles: set[str],
    policy: ReleaseAssetPolicy,
) -> list[str]:
    reasons = []
    asset_role = str((classification or {}).get("asset_role") or "").lower()
    excluded_role = asset_role in policy.exclude_asset_roles
    if asset_role in policy.include_asset_roles:
        reasons.append(f"asset_role:{asset_role}")
    normalized_roles = {role.lower() for role in claim_roles}
    for role in sorted(normalized_roles & set(policy.include_claim_roles)):
        reasons.append(f"claim_role:{role}")
    relative = PurePosixPath(catalog_row["relative_path"])
    suffix = relative.suffix.lower()
    if suffix in policy.include_extensions:
        reasons.append(f"extension:{suffix}")
    filename = relative.name.lower()
    for prefix in policy.include_filename_prefixes:
        if filename.startswith(prefix):
            reasons.append(f"filename_prefix:{prefix}")
    # Image/archive classifications are broad heuristics. They cannot suppress an exact
    # ECAD extension or explicit board/schematic/license claim, but filename-only matches
    # inside an archive/image classification are deliberately not sufficient.
    if excluded_role and not any(
        reason.startswith("extension:") or reason.startswith("claim_role:") for reason in reasons
    ):
        return []
    return reasons


def _components(
    records: set[str], adjacency: dict[str, set[str]]
) -> tuple[dict[str, str], list[list[str]]]:
    record_group: dict[str, str] = {}
    groups: list[list[str]] = []
    unseen = set(records)
    while unseen:
        start = min(unseen)
        component: list[str] = []
        queue = [start]
        unseen.remove(start)
        while queue:
            current = queue.pop()
            component.append(current)
            for related in sorted(adjacency.get(current, ()), reverse=True):
                if related in unseen:
                    unseen.remove(related)
                    queue.append(related)
        component.sort()
        group_id = stable_fingerprint(component, domain="ecad-corpus.release-project-group/v1")
        for record in component:
            record_group[record] = group_id
        groups.append(component)
    groups.sort(key=lambda values: record_group[values[0]])
    return record_group, groups


def build_release_plan(
    *,
    spec_path: Path,
    tables: dict[str, Path],
    artifact_roots: dict[str, Path],
    parent_normalization_root: Path,
    output_root: Path,
    materialization_merge_root: Path | None = None,
    accepted_deltas: dict[str, Path] | None = None,
) -> ReleasePlanSummary:
    """Build an immutable metadata-only plan; never open a legacy source asset."""

    accepted_deltas = accepted_deltas or {}
    spec = load_release_spec(spec_path)
    if tuple(sorted(accepted_deltas)) != spec.accepted_drift_deltas:
        raise ValueError("runtime accepted deltas do not match the Git-tracked release spec")
    if not spec.scope.include_all_board_candidates:
        raise ValueError("release-plan/v1 requires scope.include_all_board_candidates=true")
    missing_required = sorted(set(spec.required_tables) - set(tables))
    missing_planner = sorted(_REQUIRED_PLANNER_TABLES - set(tables))
    if missing_required or missing_planner:
        raise ValueError(
            f"missing release input tables: spec={missing_required} planner={missing_planner}"
        )
    extra = sorted(set(tables) - set(spec.required_tables))
    if extra:
        raise ValueError(f"release input tables are not declared by spec: {extra}")
    if spec.normalization_version_id == "":
        raise ValueError("normalization version is required")
    input_checksums = {table_id: _sha256_file(tables[table_id]) for table_id in sorted(tables)}
    materialized_by_location: dict[str, dict[str, Any]] = {}
    materialization_checksum = None
    if materialization_merge_root is not None:
        materialization_success = json.loads(
            (materialization_merge_root / "success.json").read_text()
        )
        materialization_path = materialization_merge_root / "raw_asset_materializations.parquet"
        materialization_checksum = _sha256_file(materialization_path)
        if (
            materialization_success.get("artifact_checksums", {}).get(
                "raw_asset_materializations.parquet"
            )
            != materialization_checksum
        ):
            raise ValueError("materialization merge checksum mismatch")
        materialized_by_location = {
            row["file_location_id"]: row
            for row in pq.read_table(materialization_path).to_pylist()
            if row["status"] == "succeeded"
        }
    accepted_by_location: dict[str, tuple[str, dict[str, Any]]] = {}
    delta_checksums: dict[str, str] = {}
    for delta_id, acceptance_path in sorted(accepted_deltas.items()):
        acceptance = json.loads(acceptance_path.read_text())
        if acceptance.get("status") != "accepted" or acceptance.get("delta_id") != delta_id:
            raise ValueError(f"invalid accepted delta: {delta_id}")
        execution_root = acceptance_path.parent / "execution"
        results_path = execution_root / "refresh_results.parquet"
        checksum = _sha256_file(results_path)
        if checksum != acceptance.get("refresh_execution_checksums", {}).get(
            "refresh_results.parquet"
        ):
            raise ValueError(f"accepted delta result checksum mismatch: {delta_id}")
        delta_checksums[delta_id] = checksum
        for row in pq.read_table(results_path).to_pylist():
            if row["status"] != "succeeded":
                raise ValueError(f"accepted delta contains a failed row: {delta_id}")
            location = row["file_location_id"]
            if location in accepted_by_location:
                raise ValueError(f"accepted deltas overlap at location: {location}")
            accepted_by_location[location] = (delta_id, row)
    spec_checksum = _sha256_file(spec_path)
    if output_root.exists():
        success_path = output_root / "success.json"
        if not success_path.is_file():
            raise ValueError(f"existing release plan lacks success manifest: {output_root}")
        manifest = json.loads(success_path.read_text())
        if (
            manifest.get("implementation_version") != RELEASE_PLAN_VERSION
            or manifest.get("spec_checksum") != spec_checksum
            or manifest.get("input_checksums") != input_checksums
            or manifest.get("materialization_checksum") != materialization_checksum
            or manifest.get("accepted_delta_checksums") != delta_checksums
        ):
            raise ValueError("existing release plan has another input fingerprint")
        return ReleasePlanSummary(
            output_root=output_root,
            release_id=manifest["release_id"],
            board_candidates=manifest["board_candidates"],
            effective_materializations=manifest["effective_materializations"],
            raw_assets=manifest["raw_assets"],
            raw_bytes_upper_bound=manifest["raw_bytes_upper_bound"],
            known_objects=manifest["known_objects"],
            known_bytes=manifest["known_bytes"],
            unresolved_raw_hashes=manifest["unresolved_raw_hashes"],
            project_groups=manifest["project_groups"],
            plan_fingerprint=manifest["plan_fingerprint"],
        )

    normalization_input = pq.read_table(tables["normalization_input"]).to_pylist()
    if len(normalization_input) != spec.expectations.board_candidates:
        raise ValueError(
            f"board candidate expectation mismatch: expected "
            f"{spec.expectations.board_candidates}, got {len(normalization_input)}"
        )
    normalization = {
        row["content_sha256"]: row
        for row in pq.read_table(tables["normalization_attempts"]).to_pylist()
    }
    if len(normalization) != spec.expectations.normalization_rows:
        raise ValueError(
            f"normalization row expectation mismatch: expected "
            f"{spec.expectations.normalization_rows}, got {len(normalization)}"
        )
    effective_contents = sum(
        row["effective_status"] in _EFFECTIVE for row in normalization.values()
    )
    if effective_contents != spec.expectations.effective_materializations:
        raise ValueError(
            f"effective materialization expectation mismatch: expected "
            f"{spec.expectations.effective_materializations}, got {effective_contents}"
        )
    aliases = pq.read_table(tables["normalization_content_aliases"]).to_pylist()
    content_by_location = {row["file_location_id"]: row["content_sha256"] for row in aliases}
    if len(content_by_location) != spec.expectations.processed_candidate_locations:
        raise ValueError(
            f"processed candidate expectation mismatch: expected "
            f"{spec.expectations.processed_candidate_locations}, got {len(content_by_location)}"
        )
    work = {
        row["content_sha256"]: row
        for row in pq.read_table(tables["normalization_work_items"]).to_pylist()
    }
    catalog = _catalog(tables)
    candidate_locations = {row["file_location_id"] for row in normalization_input}
    missing_catalog = candidate_locations - set(catalog)
    if missing_catalog:
        raise ValueError(f"board candidates missing from accepted catalog: {len(missing_catalog)}")

    claims = pq.read_table(tables["file_claims"]).to_pylist()
    relations = pq.read_table(tables["source_record_relations"]).to_pylist()
    included_records, claimed_assets, claim_roles, adjacency = _source_scope(
        candidates=candidate_locations,
        claims=claims,
        relations=relations,
    )
    record_group, components = _components(included_records, adjacency)
    asset_class = {
        row["file_location_id"]: row
        for row in pq.read_table(tables["asset_classifications"]).to_pylist()
    }
    raw_locations = set(candidate_locations)
    ecad_reasons: dict[str, list[str]] = {}
    if spec.scope.include_complete_project_assets:
        for location in claimed_assets:
            if location not in catalog:
                raise ValueError(f"claimed release asset missing from accepted catalog: {location}")
            reasons = _ecad_selection_reasons(
                catalog_row=catalog[location],
                classification=asset_class.get(location),
                claim_roles=claim_roles.get(location, set()),
                policy=spec.asset_policy,
            )
            if reasons:
                raw_locations.add(location)
                ecad_reasons[location] = reasons
    raw_assets = []
    for location in sorted(raw_locations):
        if location not in catalog:
            raise ValueError(f"release asset missing from accepted catalog: {location}")
        row = catalog[location]
        records = sorted(claimed_assets.get(location, ()))
        roles = set(claim_roles.get(location, ()))
        if location in candidate_locations:
            roles.add("board_candidate")
        classification = asset_class.get(location)
        if classification:
            roles.add(classification["asset_role"])
        content = content_by_location.get(location)
        materialization = materialized_by_location.get(location)
        accepted = accepted_by_location.get(location)
        object_source = None
        object_relative_path = None
        if accepted:
            delta_id, delta_row = accepted
            content = delta_row["content_sha256"]
            object_source = f"accepted_delta:{delta_id}"
            object_relative_path = delta_row["object_relative_path"]
            hash_status = "accepted_delta"
        elif materialization:
            content = materialization["content_sha256"]
            object_source = "materialization"
            object_relative_path = materialization["object_relative_path"]
            hash_status = "materialized"
        else:
            hash_status = "known_catalog_content" if content else "requires_materialization"
        raw_assets.append(
            {
                "file_location_id": location,
                "snapshot_id": row["snapshot_id"],
                "logical_root_id": row["logical_root_id"],
                "relative_path": row["relative_path"],
                "path_bytes_b64": row.get("path_bytes_b64"),
                "size_bytes": int(row["size_bytes"]),
                "mtime_ns": int(row["mtime_ns"]),
                "roles": sorted(roles),
                "source_record_ids": records,
                "project_group_ids": sorted({record_group[x] for x in records}),
                "board_candidate": location in candidate_locations,
                "asset_role": classification.get("asset_role") if classification else None,
                "probable_format": classification.get("probable_format")
                if classification
                else None,
                "selection_reasons": (
                    ["board_candidate"]
                    if location in candidate_locations
                    else ecad_reasons[location]
                ),
                "content_sha256": content,
                "hash_status": hash_status,
                "object_source": object_source,
                "object_relative_path": object_relative_path,
                "object_key": _object_key(spec.publish.object_prefix, content) if content else None,
            }
        )

    parent_locations = _parent_artifacts(
        descriptors=tables["normalization_shards"], parent_root=parent_normalization_root
    )
    normalized_by_hash: dict[str, dict[str, Any]] = {}
    candidates = []
    for candidate in sorted(normalization_input, key=lambda row: row["normalization_input_id"]):
        location = candidate["file_location_id"]
        content = content_by_location.get(location)
        attempt = normalization.get(content) if content else None
        effective_status = attempt["effective_status"] if attempt else "unattempted"
        if effective_status == "rejected" and not spec.scope.include_rejected_candidates:
            continue
        if effective_status == "unattempted" and not spec.scope.include_unattempted_candidates:
            continue
        normalized_sha = None
        normalized_key = None
        if attempt and effective_status in _EFFECTIVE:
            normalized_sha = attempt.get("normalized_sha256") or content
            normalized_key = _object_key(spec.publish.object_prefix, normalized_sha)
            if normalized_sha not in normalized_by_hash:
                artifact_uri = attempt["artifact_uri"]
                if attempt["effective_source"] == "recovery":
                    root_id, relative = _artifact_uri(artifact_uri)
                    if root_id not in artifact_roots:
                        raise ValueError(f"missing runtime artifact root: {root_id}")
                    path = artifact_roots[root_id] / _safe_relative(relative)
                    if not path.is_file():
                        raise ValueError(f"missing normalized recovery artifact: {path}")
                    size = path.stat().st_size
                    source_kind = "project_artifact"
                else:
                    attempt_id = attempt["parent_attempt_id"]
                    if not artifact_uri.endswith(f"/attempt/{attempt_id}"):
                        raise ValueError(
                            f"parent artifact URI does not match attempt: {artifact_uri}"
                        )
                    if attempt_id in parent_locations:
                        relative, size = parent_locations[attempt_id]
                        root_id = "normalization_parent"
                        source_kind = "project_artifact"
                    else:
                        source = work[content]
                        root_id = source["logical_root_id"]
                        relative = source["relative_path"]
                        size = int(source["size_bytes"])
                        source_kind = "manifested_legacy_source"
                normalized_by_hash[normalized_sha] = {
                    "normalized_sha256": normalized_sha,
                    "object_key": normalized_key,
                    "size_bytes": size,
                    "artifact_root_id": root_id,
                    "artifact_relative_path": relative,
                    "source_kind": source_kind,
                    "verification": "upstream_sha256",
                    "subject_count": 0,
                }
            normalized_by_hash[normalized_sha]["subject_count"] += 1
        records = sorted(claimed_assets.get(location, ()))
        candidates.append(
            {
                "normalization_input_id": candidate["normalization_input_id"],
                "file_location_id": location,
                "logical_root_id": candidate["logical_root_id"],
                "relative_path": candidate["relative_path"],
                "probable_format": candidate["probable_format"],
                "legacy_candidate": candidate["legacy_candidate"],
                "content_sha256": content,
                "processing_status": "processed" if content else "unattempted",
                "effective_status": effective_status,
                "effective_reason_code": attempt["effective_reason_code"]
                if attempt
                else "not_attempted",
                "normalized_sha256": normalized_sha,
                "normalized_object_key": normalized_key,
                "source_record_ids": records,
                "project_group_ids": sorted({record_group[x] for x in records}),
            }
        )

    canonical_objects = []
    for table_id in sorted(tables):
        digest = input_checksums[table_id]
        canonical_objects.append(
            {
                "object_kind": "canonical_table",
                "table_id": table_id,
                "sha256": digest,
                "size_bytes": tables[table_id].stat().st_size,
                "object_key": _object_key(spec.publish.object_prefix, digest),
                "content_type": "application/vnd.apache.parquet",
            }
        )
    source_record_scope = []
    direct_records = set()
    for row in candidates:
        direct_records.update(row["source_record_ids"])
    for record in sorted(included_records):
        source_record_scope.append(
            {
                "source_record_id": record,
                "project_group_id": record_group[record],
                "direct_board_candidate_relation": record in direct_records,
            }
        )
    group_rows = []
    candidate_groups = Counter(
        group_id for row in candidates for group_id in row["project_group_ids"]
    )
    asset_groups = Counter(group_id for row in raw_assets for group_id in row["project_group_ids"])
    for component in components:
        group_id = record_group[component[0]]
        group_rows.append(
            {
                "project_group_id": group_id,
                "source_record_count": len(component),
                "board_candidate_relations": candidate_groups[group_id],
                "raw_asset_relations": asset_groups[group_id],
            }
        )

    normalized_objects = [normalized_by_hash[key] for key in sorted(normalized_by_hash)]
    known_object_map: dict[str, int] = {}
    for row in canonical_objects:
        known_object_map.setdefault(row["sha256"], int(row["size_bytes"]))
    for row in normalized_objects:
        size = int(row["size_bytes"])
        prior = known_object_map.setdefault(row["normalized_sha256"], size)
        if prior != size:
            raise ValueError(f"content hash has conflicting sizes: {row['normalized_sha256']}")
    for row in raw_assets:
        if row["hash_status"] not in {"materialized", "accepted_delta"}:
            continue
        digest = row["content_sha256"]
        size = int(row["size_bytes"])
        prior = known_object_map.setdefault(digest, size)
        if prior != size:
            raise ValueError(f"raw content hash has conflicting sizes: {digest}")
    raw_bytes = sum(int(row["size_bytes"]) for row in raw_assets)
    unresolved = sum(row["hash_status"] == "requires_materialization" for row in raw_assets)
    raw_role_counts = Counter((row["asset_role"] or "unclassified") for row in raw_assets)
    raw_role_bytes = Counter()
    for row in raw_assets:
        raw_role_bytes[row["asset_role"] or "unclassified"] += int(row["size_bytes"])
    plan_fingerprint = stable_fingerprint(
        {
            "implementation": RELEASE_PLAN_VERSION,
            "spec_version": RELEASE_SPEC_VERSION,
            "spec_checksum": spec_checksum,
            "inputs": input_checksums,
            "materialization_checksum": materialization_checksum,
            "accepted_delta_checksums": delta_checksums,
            "candidate_ids": [row["normalization_input_id"] for row in candidates],
            "raw_locations": [row["file_location_id"] for row in raw_assets],
            "normalized_objects": [row["normalized_sha256"] for row in normalized_objects],
        },
        domain="ecad-corpus.release-plan/v1",
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    files = {
        "board_candidates.parquet": candidates,
        "raw_assets.parquet": raw_assets,
        "normalized_objects.parquet": normalized_objects,
        "canonical_objects.parquet": canonical_objects,
        "source_record_scope.parquet": source_record_scope,
        "project_groups.parquet": group_rows,
    }
    try:
        for name, rows in files.items():
            (staging / name).write_bytes(_parquet_bytes(rows))
        artifact_checksums = {name: _sha256_file(staging / name) for name in files}
        status_counts = Counter(row["effective_status"] for row in candidates)
        summary = {
            "implementation_version": RELEASE_PLAN_VERSION,
            "dry_run": True,
            "release_id": spec.release_id,
            "snapshot_id": spec.snapshot_id,
            "normalization_version_id": spec.normalization_version_id,
            "plan_fingerprint": plan_fingerprint,
            "spec_checksum": spec_checksum,
            "input_checksums": input_checksums,
            "board_candidates": len(candidates),
            "processed_candidate_locations": sum(
                row["processing_status"] == "processed" for row in candidates
            ),
            "unattempted_candidate_locations": sum(
                row["processing_status"] == "unattempted" for row in candidates
            ),
            "candidate_status_counts": dict(sorted(status_counts.items())),
            "effective_materializations": sum(
                row["effective_status"] in _EFFECTIVE for row in candidates
            ),
            "raw_assets": len(raw_assets),
            "raw_bytes_upper_bound": raw_bytes,
            "raw_asset_role_counts": dict(sorted(raw_role_counts.items())),
            "raw_asset_role_bytes": dict(sorted(raw_role_bytes.items())),
            "source_scoped_assets_excluded_by_policy": len(set(claimed_assets) - raw_locations),
            "asset_policy": {
                "mode": spec.asset_policy.mode,
                "include_asset_roles": list(spec.asset_policy.include_asset_roles),
                "exclude_asset_roles": list(spec.asset_policy.exclude_asset_roles),
                "include_claim_roles": list(spec.asset_policy.include_claim_roles),
                "include_extensions": list(spec.asset_policy.include_extensions),
                "include_filename_prefixes": list(spec.asset_policy.include_filename_prefixes),
            },
            "unresolved_raw_hashes": unresolved,
            "normalized_objects": len(normalized_objects),
            "canonical_objects": len(canonical_objects),
            "known_objects": len(known_object_map),
            "known_bytes": sum(known_object_map.values()),
            "source_records": len(included_records),
            "project_groups": len(group_rows),
            "bundle_counts": {
                bundle_type: {
                    "board-only": len(candidates),
                    "ecad-project": len(group_rows),
                    "complete-source-record": len(included_records),
                }[bundle_type]
                for bundle_type in spec.bundle_types
            },
            "publish_target": {
                "provider": spec.publish.provider,
                "bucket": spec.publish.bucket,
                "object_prefix": spec.publish.object_prefix,
                "release_prefix": spec.publish.release_prefix,
                "storage_class": spec.publish.storage_class,
                "public_base_url": spec.publish.public_base_url,
            },
            "materialization_ready": unresolved == 0,
            "publish_ready": False,
            "publish_blockers": (["raw_assets_require_hash_materialization"] if unresolved else [])
            + ["release_build_not_created", "r2_target_not_preflighted"],
            "materialization_checksum": materialization_checksum,
            "accepted_delta_checksums": delta_checksums,
            "safety": {
                "legacy_source_files_opened": False,
                "legacy_directories_enumerated": False,
                "uploads_performed": False,
                "source_writes": False,
            },
            "artifact_checksums": artifact_checksums,
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        summary["artifact_checksums"]["summary.json"] = _sha256_file(staging / "summary.json")
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_root)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return ReleasePlanSummary(
        output_root=output_root,
        release_id=spec.release_id,
        board_candidates=len(candidates),
        effective_materializations=sum(row["effective_status"] in _EFFECTIVE for row in candidates),
        raw_assets=len(raw_assets),
        raw_bytes_upper_bound=raw_bytes,
        known_objects=len(known_object_map),
        known_bytes=sum(known_object_map.values()),
        unresolved_raw_hashes=unresolved,
        project_groups=len(group_rows),
        plan_fingerprint=plan_fingerprint,
    )
