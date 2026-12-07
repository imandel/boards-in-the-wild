"""Immutable plan, shard, and merge APIs for the conservative Stage 8 slice."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.schema.ids import derive_id
from ecad_corpus.storage.atomic import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from .additive_relations import (
    ADDITIVE_ACCEPTED_POLICY,
    validate_additive_artifact,
)
from .contracts import SCHEMAS, write_table
from .geometry import (
    BOARD_EXTENT_VERSION,
    GEOMETRY_COORDINATE_CONVENTION,
    GEOMETRY_IMPLEMENTATION_VERSION,
    PAD_ATTRIBUTE_VERSION,
    component_mapping,
    edge_bbox_with_source,
    geometry_mapping,
    graphic_edge_bbox,
    parse_component_geometry_with_pads,
)
from .marker_transform import (
    KICAD_APPIMAGE_ARTIFACT_CONTRACT,
    KICAD_APPIMAGE_INVOCATION_CONTRACT,
    KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
    MARKER_FALLBACK_CONTRACT,
    PINNED_KICAD_APPIMAGE_SHA256,
    PINNED_KICAD_CLI_VERSION,
    MarkerRuntime,
    derive_marker_board_to_render_transform,
    prepare_marker_runtime,
)
from .transforms import (
    _viewbox,
    board_to_render_matrix,
    homography_from_json,
    multiply,
    project_polygon,
)

# Plan v3 (2026-09-28, decision 0036): the photo frame is the matcher's EXIF-applied decode,
# protected roles/sealing come from a checksum-bound protection selection, and a
# region-boardfit render may be routed to the marker fallback instead of abstaining.
# Shard v5 / merge v5 consume only plan v3; merge v5 also carries the plan's work items.
PLAN_VERSION = "stage8-canonical-component-plan/v3"
# Shard v6 / merge v6 (2026-09-29): marker contract v4, board extent v2, latin-1 fallback for
# non-UTF-8 normalized boards, region renders without any outline laid out from their frame.
SHARD_VERSION = "stage8-canonical-component-shard/v6"
MERGE_VERSION = "stage8-canonical-component-merge/v6"
ACCEPTED_POLICY = "paper-accepted-mappings/v2"
PAPER_ACCEPTED_RECEIPT_SCHEMAS = {
    "paper-accepted-mappings/v2": "stage7-accepted-mappings/v2-success",
    "paper-accepted-mappings/v3": "stage7-accepted-mappings/v3-success",
}
ACCEPTED_POLICIES = frozenset({*PAPER_ACCEPTED_RECEIPT_SCHEMAS, ADDITIVE_ACCEPTED_POLICY})
ACCESS_AUTHORITY = "stage8_manifested_read/v1"
MATCHER_PHOTO_FRAME = "matcher_cv2_imread_color_exif_applied/v1"
# v1 sealed a census-derived set; v2 (decision 0035) seals no corpus relation and carries
# the former evaluation role as metadata. In both, the table's ``sealed`` flag is what seals.
PROTECTION_SELECTION_SCHEMAS = frozenset(
    {
        "stage8-paper-protection-selection/v1-success",
        "stage8-paper-protection-selection/v2-success",
        "stage8-paper-protection-selection/v3-success",
    }
)
UNASSESSED_ROLE = "not_assessed"
REGION_BOARDFIT_ROUTES = frozenset({"abstain", "marker_fallback"})
MARKER_FALLBACK_MANIFEST_VERSION = "stage8-marker-render-fallback-manifest/v3"
MARKER_FALLBACK_POLICY = "render_frame_edge_extrema_mismatch_only"

_SHA256_CHARACTERS = frozenset("0123456789abcdef")


def _validate_sha256(value: Any, *, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _SHA256_CHARACTERS for character in value)
    ):
        raise ValueError(f"{field}_invalid_sha256")
    return value


def _strict_bool(value: Any, *, field: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field}_must_be_boolean")
    return value


def _identity_list(row: dict[str, Any], field: str) -> list[str]:
    values = row.get(field)
    if not isinstance(values, list) or not all(
        isinstance(value, str) and value for value in values
    ):
        raise ValueError(f"{field} must be a list of nonempty strings")
    return sorted(set(values))


def _refuse_sealed_path(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field}_must_be_nonempty_path")
    sentinel_form = "".join(character for character in value.lower() if character.isalnum())
    if "final50" in sentinel_form:
        raise ValueError(f"{field}_contains_prohibited_final50_sentinel")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _completed(root: Path, fingerprint: str) -> dict[str, Any]:
    success_path = root / "success.json"
    if not success_path.is_file():
        raise FileExistsError(f"refusing incomplete Stage 8 output: {root}")
    success = json.loads(success_path.read_text())
    if success.get("request_fingerprint") != fingerprint:
        raise FileExistsError(f"completed Stage 8 output has another fingerprint: {root}")
    for relative, expected in success.get("outputs", {}).items():
        path = root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"completed Stage 8 output checksum mismatch: {path}")
    return {**success, "no_op": True}


def _required(row: dict[str, Any], names: tuple[str, ...], *, subject: str) -> None:
    missing = [name for name in names if name not in row or row[name] is None]
    if missing:
        raise ValueError(f"{subject} missing required fields: {missing}")


def _list_json(value: Any) -> str:
    if value is None:
        return "[]"
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("identity groups must be lists of strings")
    return _json(sorted(set(value)))


def family_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Close over complete stable CAD/photo/project/source evidence."""
    relation_ids = sorted(str(row["relation_id"]) for row in rows)
    parent = {relation_id: relation_id for relation_id in relation_ids}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(first: str, second: str) -> None:
        first, second = find(first), find(second)
        if first != second:
            parent[max(first, second)] = min(first, second)

    by_identity: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        relation_id = str(row["relation_id"])
        normalized_sha = _validate_sha256(row.get("normalized_sha256"), field="normalized_sha256")
        raw_cad_sha256s = _identity_list(row, "raw_content_sha256s")
        cad_locations = _identity_list(row, "cad_file_location_ids")
        if not raw_cad_sha256s or not cad_locations:
            raise ValueError("family requires raw CAD hashes and CAD locations")
        identities = [
            f"normalized_sha256:{normalized_sha}",
            f"photo_location:{row['photo_file_location_id']}",
        ]
        for value in raw_cad_sha256s:
            identities.append(
                f"raw_cad_sha256:{_validate_sha256(value, field='raw_content_sha256s')}"
            )
        identities.extend(f"cad_location:{value}" for value in cad_locations)
        for prefix, field in (
            ("project", "project_group_ids"),
            ("source", "source_record_ids"),
        ):
            identities.extend(f"{prefix}:{value}" for value in _identity_list(row, field))
        identities = sorted(set(identities))
        for identity in identities:
            by_identity[identity].append(relation_id)
    for members in by_identity.values():
        for member in members[1:]:
            union(members[0], member)
    groups: dict[str, list[str]] = defaultdict(list)
    for relation_id in relation_ids:
        groups[find(relation_id)].append(relation_id)
    output = []
    for members in groups.values():
        members.sort()
        basis = sorted(
            identity
            for identity, identity_members in by_identity.items()
            if set(identity_members) & set(members)
        )
        family_id = derive_id("component_family", *(identity.encode() for identity in basis))
        for relation_id in members:
            output.append(
                {
                    "relation_id": relation_id,
                    "family_id": family_id,
                    "member_count": len(members),
                    "identity_basis_json": _json(basis),
                }
            )
    return sorted(output, key=lambda row: row["relation_id"])


RENDER_POLICIES = frozenset({"mask_silk_edge_boardfit_v1", "mask_silk_region_boardfit_v1"})


def _load_protection(
    *,
    protection_table: Path | None,
    protection_table_sha256: str | None,
    protection_receipt: Path | None,
    protection_receipt_sha256: str | None,
    accepted_mappings_sha256: str,
    accepted_ids: set[str],
) -> tuple[dict[str, str], set[str], dict[str, Any] | None]:
    """Return relation -> protected role from a checksum-bound protection selection."""
    if protection_table is None:
        return {}, set(), None
    assert protection_table_sha256 is not None and protection_receipt is not None
    assert protection_receipt_sha256 is not None
    _validate_sha256(protection_table_sha256, field="protection_table_sha256")
    _validate_sha256(protection_receipt_sha256, field="protection_receipt_sha256")
    if sha256_file(protection_receipt) != protection_receipt_sha256:
        raise ValueError("protection_receipt_checksum_mismatch")
    if sha256_file(protection_table) != protection_table_sha256:
        raise ValueError("protection_table_checksum_mismatch")
    receipt = json.loads(protection_receipt.read_text())
    if receipt.get("schema_version") not in PROTECTION_SELECTION_SCHEMAS:
        raise ValueError("protection_receipt_schema_mismatch")
    if receipt.get("outputs", {}).get("protection.parquet") != protection_table_sha256:
        raise ValueError("protection_receipt_does_not_bind_table")
    if receipt.get("accepted_mappings_sha256") != accepted_mappings_sha256:
        raise ValueError("protection_accepted_mappings_mismatch")
    roles: dict[str, str] = {}
    sealed: set[str] = set()
    for row in pq.read_table(protection_table).to_pylist():
        relation_id = str(row["relation_id"])
        role = row["protected_role"]
        if not isinstance(role, str) or not role or relation_id in roles:
            raise ValueError("protection_row_invalid")
        if _strict_bool(row["sealed"], field="protection_sealed"):
            sealed.add(relation_id)
        roles[relation_id] = role
    if set(roles) != accepted_ids:
        raise ValueError("protection_table_does_not_cover_accepted_set")
    return roles, sealed, {
        "protection_receipt_sha256": protection_receipt_sha256,
        "protection_table_sha256": protection_table_sha256,
        "census_relations_sha256": receipt.get("census_relations_sha256"),
        "hq250_manifest_sha256": receipt.get("hq250_manifest_sha256"),
        "protection_schema": receipt.get("schema_version"),
        "sealed_relations": len(sealed),
        "protected_role_counts": dict(sorted(Counter(roles.values()).items())),
    }


def build_stage8_plan(
    *,
    accepted_mappings: Path,
    accepted_receipt: Path,
    explicit_inputs: Path,
    accepted_mappings_sha256: str,
    accepted_receipt_sha256: str,
    explicit_inputs_sha256: str,
    output_directory: Path,
    shard_count: int,
    accepted_policy: str = ACCEPTED_POLICY,
    protection_table: Path | None = None,
    protection_table_sha256: str | None = None,
    protection_receipt: Path | None = None,
    protection_receipt_sha256: str | None = None,
    region_boardfit_route: str = "abstain",
) -> dict[str, Any]:
    """Bind the complete frozen accepted set and a bounded exact-file input manifest.

    Planning reads only supplied tables/receipts. It never opens any path named by an
    input row. Sealed rows become abstentions before workers. Region-boardfit rows either
    abstain or, under ``region_boardfit_route="marker_fallback"``, become work items whose
    only admissible transform is the measured marker path (decisions 0029/0030/0036).
    """
    if not 1 <= shard_count <= 4096:
        raise ValueError("shard_count must be in [1, 4096]")
    if accepted_policy not in ACCEPTED_POLICIES:
        raise ValueError("unsupported_accepted_relation_policy")
    if region_boardfit_route not in REGION_BOARDFIT_ROUTES:
        raise ValueError("unsupported_region_boardfit_route")
    protection_arguments = (
        protection_table,
        protection_table_sha256,
        protection_receipt,
        protection_receipt_sha256,
    )
    if any(value is not None for value in protection_arguments) and not all(
        value is not None for value in protection_arguments
    ):
        raise ValueError("protection_arguments_must_be_supplied_together")
    _validate_sha256(accepted_mappings_sha256, field="accepted_mappings_sha256")
    _validate_sha256(accepted_receipt_sha256, field="accepted_receipt_sha256")
    _validate_sha256(explicit_inputs_sha256, field="explicit_inputs_sha256")
    if sha256_file(explicit_inputs) != explicit_inputs_sha256:
        raise ValueError("explicit_inputs_checksum_mismatch")
    if accepted_policy == ADDITIVE_ACCEPTED_POLICY:
        accepted, receipt = validate_additive_artifact(
            table_path=accepted_mappings,
            receipt_path=accepted_receipt,
            table_sha256=accepted_mappings_sha256,
            receipt_sha256=accepted_receipt_sha256,
        )
    else:
        if sha256_file(accepted_mappings) != accepted_mappings_sha256:
            raise ValueError("accepted_mappings_checksum_mismatch")
        if sha256_file(accepted_receipt) != accepted_receipt_sha256:
            raise ValueError("accepted_receipt_checksum_mismatch")
        receipt = json.loads(accepted_receipt.read_text())
        if receipt.get("schema_version") != PAPER_ACCEPTED_RECEIPT_SCHEMAS[accepted_policy]:
            raise ValueError("accepted_mappings_receipt_schema_mismatch")
        if receipt.get("accepted_set_policy_id") != accepted_policy:
            raise ValueError("accepted_mappings_receipt_policy_mismatch")
        if receipt.get("outputs", {}).get("accepted_mappings.parquet") != accepted_mappings_sha256:
            raise ValueError("accepted_mappings_receipt_checksum_mismatch")
        accepted = pq.read_table(accepted_mappings).to_pylist()
    request = {
        "implementation": PLAN_VERSION,
        "geometry_implementation_version": GEOMETRY_IMPLEMENTATION_VERSION,
        "geometry_coordinate_convention": GEOMETRY_COORDINATE_CONVENTION,
        "accepted_policy": accepted_policy,
        "accepted_mappings_sha256": accepted_mappings_sha256,
        "accepted_receipt_sha256": accepted_receipt_sha256,
        "explicit_inputs_sha256": explicit_inputs_sha256,
        "shard_count": shard_count,
        "photo_coordinate_frame": MATCHER_PHOTO_FRAME,
        "region_boardfit_route": region_boardfit_route,
        "protection_table_sha256": protection_table_sha256,
        "protection_receipt_sha256": protection_receipt_sha256,
    }
    fingerprint = stable_fingerprint(request, domain="ecad-corpus.stage8.plan/v3")
    if output_directory.exists():
        return _completed(output_directory, fingerprint)

    receipt_count = (
        receipt.get("relations")
        if accepted_policy == ADDITIVE_ACCEPTED_POLICY
        else receipt.get("accepted_mappings")
    )
    if receipt_count != len(accepted):
        raise ValueError("accepted_mappings_receipt_count_mismatch")
    inputs = pq.read_table(explicit_inputs).to_pylist()
    accepted_by_id: dict[str, dict[str, Any]] = {}
    for row in accepted:
        _required(
            row,
            (
                "relation_id",
                "pair_id",
                "normalized_object_id",
                "normalized_sha256",
                "side",
                "q75_homography_json",
                "photo_file_location_id",
                "stage7_instance_cluster_id",
                "source_format",
                "source_group",
                "project_group_ids",
                "source_record_ids",
                "cad_file_location_ids",
                "raw_content_sha256s",
                "render_meta_sha256",
                "accepted_set_policy_id",
                "accepted_mapping",
            ),
            subject="accepted mapping",
        )
        _strict_bool(row["accepted_mapping"], field="accepted_mapping")
        if row["accepted_mapping"] is not True or row["accepted_set_policy_id"] != accepted_policy:
            raise ValueError("accepted_mappings_contains_nonmember")
        if row["side"] not in {"F", "B"}:
            raise ValueError("accepted_mapping_invalid_side")
        for field in ("relation_id", "photo_file_location_id"):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"accepted_mapping_{field}_must_be_nonempty")
        _validate_sha256(row["normalized_sha256"], field="normalized_sha256")
        _validate_sha256(row["render_meta_sha256"], field="render_meta_sha256")
        raw_sha256s = _identity_list(row, "raw_content_sha256s")
        cad_locations = _identity_list(row, "cad_file_location_ids")
        if not raw_sha256s or not cad_locations:
            raise ValueError("accepted mapping requires raw CAD hashes and CAD locations")
        for value in raw_sha256s:
            _validate_sha256(value, field="raw_content_sha256s")
        for field in ("project_group_ids", "source_record_ids"):
            _identity_list(row, field)
        relation_id = str(row["relation_id"])
        if relation_id in accepted_by_id:
            raise ValueError("duplicate_accepted_relation_id")
        accepted_by_id[relation_id] = row
    protection_by_id, sealed_ids, protection_summary = _load_protection(
        protection_table=protection_table,
        protection_table_sha256=protection_table_sha256,
        protection_receipt=protection_receipt,
        protection_receipt_sha256=protection_receipt_sha256,
        accepted_mappings_sha256=accepted_mappings_sha256,
        accepted_ids=set(accepted_by_id),
    )
    input_by_id: dict[str, dict[str, Any]] = {}
    for row in inputs:
        _required(
            row,
            (
                "relation_id",
                "normalized_board_path",
                "normalized_size_bytes",
                "normalized_sha256",
                "render_metadata_path",
                "render_metadata_size_bytes",
                "render_metadata_sha256",
                "photo_sha256",
                "photo_width",
                "photo_height",
                "access_authority",
                "storage_scope",
                "sealed_holdout",
                "render_policy",
                "photo_coordinate_frame",
                "photo_exif_orientation",
            ),
            subject="explicit input",
        )
        if row["photo_coordinate_frame"] != MATCHER_PHOTO_FRAME:
            raise ValueError("explicit_input_photo_coordinate_frame_mismatch")
        if type(row["photo_exif_orientation"]) is not int:
            raise ValueError("photo_exif_orientation_must_be_integer")
        normalized_path = _refuse_sealed_path(
            row["normalized_board_path"], field="normalized_board_path"
        )
        metadata_path = _refuse_sealed_path(
            row["render_metadata_path"], field="render_metadata_path"
        )
        for field in ("normalized_sha256", "render_metadata_sha256", "photo_sha256"):
            _validate_sha256(row[field], field=field)
        for field in (
            "normalized_size_bytes",
            "render_metadata_size_bytes",
            "photo_width",
            "photo_height",
        ):
            if type(row[field]) is not int or row[field] <= 0:
                raise ValueError(f"{field}_must_be_positive_integer")
        _strict_bool(row["sealed_holdout"], field="sealed_holdout")
        prohibited = [
            name
            for name, value in row.items()
            if any(
                token in name.lower()
                for token in ("detector", "sam", "gemini", "gate_c", "final_50")
            )
            and value not in (None, False, "", 0)
        ]
        if prohibited:
            raise ValueError(f"prohibited_supervision_field: {sorted(prohibited)}")
        relation_id = str(row["relation_id"])
        if relation_id not in accepted_by_id:
            raise ValueError("explicit_input_outside_accepted_set")
        if relation_id in input_by_id:
            raise ValueError("duplicate_explicit_input_relation_id")
        if relation_id in sealed_ids:
            # A sealed relation's media must never have been read to build this row.
            raise ValueError("sealed_relation_present_in_explicit_inputs")
        if row["access_authority"] != ACCESS_AUTHORITY:
            raise ValueError("explicit_input_missing_access_authority")
        if row["storage_scope"] != "project_artifact":
            raise ValueError("explicit_input_not_persisted_project_artifact")
        if str(row["normalized_sha256"]) != str(accepted_by_id[relation_id]["normalized_sha256"]):
            raise ValueError("normalized_input_hash_crosswalk_mismatch")
        if str(row["render_metadata_sha256"]) != str(
            accepted_by_id[relation_id]["render_meta_sha256"]
        ):
            raise ValueError("render_metadata_hash_crosswalk_mismatch")
        if accepted_policy == ADDITIVE_ACCEPTED_POLICY and str(row["photo_sha256"]) != str(
            accepted_by_id[relation_id]["photo_sha256"]
        ):
            raise ValueError("photo_hash_crosswalk_mismatch")
        row["normalized_board_path"] = normalized_path
        row["render_metadata_path"] = metadata_path
        input_by_id[relation_id] = row

    work_items = []
    abstentions = []
    for relation_id, relation in sorted(accepted_by_id.items()):
        item = input_by_id.get(relation_id)
        role = protection_by_id.get(relation_id, UNASSESSED_ROLE)
        if relation_id in sealed_ids:
            abstentions.append(
                {
                    "relation_id": relation_id,
                    "reason_code": "sealed_holdout_no_access",
                    "sealed_holdout": True,
                    "protected_role": role,
                }
            )
            continue
        if item is None:
            abstentions.append(
                {
                    "relation_id": relation_id,
                    "reason_code": "no_explicit_checksummed_input",
                    "sealed_holdout": False,
                    "protected_role": role,
                }
            )
            continue
        if item["sealed_holdout"] is True:
            abstentions.append(
                {
                    "relation_id": relation_id,
                    "reason_code": "sealed_holdout_no_access",
                    "sealed_holdout": True,
                    "protected_role": role,
                }
            )
            continue
        if item["render_policy"] not in RENDER_POLICIES:
            abstentions.append(
                {
                    "relation_id": relation_id,
                    "reason_code": "unknown_render_policy_abstain",
                    "sealed_holdout": False,
                    "protected_role": role,
                }
            )
            continue
        if item["render_policy"] != "mask_silk_edge_boardfit_v1" and (
            region_boardfit_route == "abstain"
        ):
            abstentions.append(
                {
                    "relation_id": relation_id,
                    "reason_code": "region_boardfit_abstain",
                    "sealed_holdout": False,
                    "protected_role": role,
                }
            )
            continue
        shard_id = int(str(relation["normalized_sha256"])[:16], 16) % shard_count
        work_items.append(
            {
                "relation_id": relation_id,
                "pair_id": str(relation["pair_id"]),
                "normalized_object_id": str(relation["normalized_object_id"]),
                "normalized_sha256": str(item["normalized_sha256"]),
                "normalized_board_path": str(item["normalized_board_path"]),
                "normalized_size_bytes": int(item["normalized_size_bytes"]),
                "side": str(relation["side"]),
                "render_policy": str(item["render_policy"]),
                "render_metadata_path": str(item["render_metadata_path"]),
                "render_metadata_sha256": str(item["render_metadata_sha256"]),
                "render_metadata_size_bytes": int(item["render_metadata_size_bytes"]),
                "q75_homography_json": str(relation["q75_homography_json"]),
                "photo_file_location_id": str(relation["photo_file_location_id"]),
                "photo_sha256": str(item["photo_sha256"]),
                "photo_width": int(item["photo_width"]),
                "photo_height": int(item["photo_height"]),
                "photo_coordinate_frame": str(item["photo_coordinate_frame"]),
                "photo_exif_orientation": int(item["photo_exif_orientation"]),
                "protected_role": role,
                "stage7_instance_cluster_id": str(relation["stage7_instance_cluster_id"]),
                "source_format": str(relation["source_format"]),
                "source_group": str(relation["source_group"]),
                "project_group_ids_json": _list_json(relation["project_group_ids"]),
                "source_record_ids_json": _list_json(relation["source_record_ids"]),
                "cad_file_location_ids_json": _list_json(relation["cad_file_location_ids"]),
                "shard_id": shard_id,
            }
        )
    families = family_groups(accepted)
    staging = create_staging_directory(output_directory)
    try:
        write_table(staging / "work_items.parquet", "work_items", work_items)
        write_table(staging / "planning_abstentions.parquet", "planning_abstentions", abstentions)
        write_table(staging / "family_groups.parquet", "family_groups", families)
        outputs = {path.name: sha256_file(path) for path in staging.glob("*.parquet")}
        success = {
            "schema_version": f"{PLAN_VERSION}-success",
            "request_fingerprint": fingerprint,
            "geometry_implementation_version": GEOMETRY_IMPLEMENTATION_VERSION,
            "geometry_coordinate_convention": GEOMETRY_COORDINATE_CONVENTION,
            "accepted_set_policy_id": accepted_policy,
            "accepted_mappings": len(accepted),
            "work_items": len(work_items),
            "planning_abstentions": len(abstentions),
            "planning_abstention_reasons": dict(
                sorted(Counter(row["reason_code"] for row in abstentions).items())
            ),
            "photo_coordinate_frame": MATCHER_PHOTO_FRAME,
            "region_boardfit_route": region_boardfit_route,
            "protection": protection_summary,
            "sealed_holdout_accesses": 0,
            "outputs": dict(sorted(outputs.items())),
        }
        _write_json(staging / "request.json", {**request, "request_fingerprint": fingerprint})
        _write_json(staging / "success.json", success)
        promote_directory(staging, output_directory)
        return success
    except BaseException:
        discard_staging_directory(staging)
        raise


def _contained(path: Path, roots: tuple[Path, ...]) -> bool:
    absolute = Path(os.path.abspath(path))
    resolved = path.resolve(strict=True)
    for root in roots:
        absolute_root = Path(os.path.abspath(root))
        resolved_root = root.resolve(strict=True)
        try:
            absolute.relative_to(absolute_root)
            resolved.relative_to(resolved_root)
            return True
        except ValueError:
            pass
    return False


def _read_exact(path: Path, *, size: int, expected_sha: str, roots: tuple[Path, ...]) -> bytes:
    _validate_sha256(expected_sha, field="input_sha256")
    if not _contained(path, roots):
        raise ValueError("input_path_outside_allowed_project_roots")
    observed = os.lstat(path)
    if stat.S_ISLNK(observed.st_mode) or not stat.S_ISREG(observed.st_mode):
        raise ValueError("input_not_regular_file")
    if observed.st_size != size:
        raise ValueError("input_size_drift")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or opened.st_size != size:
            raise ValueError("input_size_drift")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            payload = stream.read()
    finally:
        os.close(descriptor)
    if hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError("input_sha256_drift")
    return payload


def _validated_plan(plan_directory: Path) -> dict[str, Any]:
    success = json.loads((plan_directory / "success.json").read_text())
    if success.get("schema_version") != f"{PLAN_VERSION}-success":
        raise ValueError("stage8_plan_schema_mismatch")
    if success.get("geometry_implementation_version") != GEOMETRY_IMPLEMENTATION_VERSION:
        raise ValueError("stage8_plan_geometry_implementation_mismatch")
    if success.get("geometry_coordinate_convention") != GEOMETRY_COORDINATE_CONVENTION:
        raise ValueError("stage8_plan_coordinate_convention_mismatch")
    expected_outputs = {
        "work_items.parquet",
        "planning_abstentions.parquet",
        "family_groups.parquet",
    }
    if set(success.get("outputs", {})) != expected_outputs:
        raise ValueError("stage8_plan_output_closure_mismatch")
    for relative, digest in success["outputs"].items():
        _validate_sha256(digest, field="stage8_plan_output")
        if sha256_file(plan_directory / relative) != digest:
            raise ValueError(f"stage8_plan_{Path(relative).stem}_checksum_mismatch")
    return success


def _read_marker_fallback_manifest(
    path: Path, *, expected_sha256: str, work_items: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    _validate_sha256(expected_sha256, field="marker_fallback_manifest_sha256")
    _refuse_sealed_path(str(path), field="marker_fallback_manifest_path")
    observed = os.lstat(path)
    if stat.S_ISLNK(observed.st_mode) or not stat.S_ISREG(observed.st_mode):
        raise ValueError("marker_fallback_manifest_not_regular")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino, opened.st_size) != (
            observed.st_dev,
            observed.st_ino,
            observed.st_size,
        ):
            raise ValueError("marker_fallback_manifest_identity_drift")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            payload = stream.read()
    finally:
        os.close(descriptor)
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("marker_fallback_manifest_checksum_mismatch")
    try:
        manifest = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("marker_fallback_manifest_invalid_json") from error
    required_root = {
        "schema_version",
        "fallback_policy",
        "renderer",
        "relations",
    }
    if not isinstance(manifest, dict) or set(manifest) != required_root:
        raise ValueError("marker_fallback_manifest_root_contract_mismatch")
    if manifest["schema_version"] != MARKER_FALLBACK_MANIFEST_VERSION:
        raise ValueError("marker_fallback_manifest_schema_mismatch")
    if manifest["fallback_policy"] != MARKER_FALLBACK_POLICY:
        raise ValueError("marker_fallback_manifest_policy_mismatch")
    renderer = manifest["renderer"]
    required_renderer = {
        "artifact_contract",
        "invocation_contract",
        "invocation_environment",
        "appimage_sha256",
        "kicad_cli_version",
    }
    if not isinstance(renderer, dict) or set(renderer) != required_renderer:
        raise ValueError("marker_fallback_renderer_contract_mismatch")
    if renderer["artifact_contract"] != KICAD_APPIMAGE_ARTIFACT_CONTRACT:
        raise ValueError("marker_fallback_renderer_artifact_contract_mismatch")
    if renderer["invocation_contract"] != KICAD_APPIMAGE_INVOCATION_CONTRACT:
        raise ValueError("marker_fallback_renderer_invocation_contract_mismatch")
    if renderer["invocation_environment"] != KICAD_APPIMAGE_INVOCATION_ENVIRONMENT:
        raise ValueError("marker_fallback_renderer_invocation_environment_mismatch")
    appimage_sha256 = _validate_sha256(
        renderer["appimage_sha256"], field="marker_fallback_kicad_appimage_sha256"
    )
    if appimage_sha256 != PINNED_KICAD_APPIMAGE_SHA256:
        raise ValueError("marker_fallback_kicad_appimage_identity_mismatch")
    cli_version = renderer["kicad_cli_version"]
    if cli_version != PINNED_KICAD_CLI_VERSION:
        raise ValueError("marker_fallback_kicad_cli_version_mismatch")
    relations = manifest["relations"]
    if not isinstance(relations, list):
        raise ValueError("marker_fallback_manifest_relations_invalid")
    work_by_id = {str(item["relation_id"]): item for item in work_items}
    rows: dict[str, dict[str, Any]] = {}
    required_row = {
        "relation_id",
        "normalized_sha256",
        "render_metadata_sha256",
        "side",
        "render_png_path",
        "render_png_size_bytes",
        "render_png_sha256",
    }
    for row in relations:
        if not isinstance(row, dict) or set(row) != required_row:
            raise ValueError("marker_fallback_manifest_relation_contract_mismatch")
        relation_id = row["relation_id"]
        if not isinstance(relation_id, str) or not relation_id or relation_id in rows:
            raise ValueError("marker_fallback_manifest_relation_id_invalid")
        item = work_by_id.get(relation_id)
        if item is None:
            raise ValueError("marker_fallback_manifest_relation_outside_plan")
        for field in ("normalized_sha256", "render_metadata_sha256", "render_png_sha256"):
            _validate_sha256(row[field], field=f"marker_fallback_{field}")
        if row["normalized_sha256"] != item["normalized_sha256"]:
            raise ValueError("marker_fallback_normalized_sha256_crosswalk_mismatch")
        if row["render_metadata_sha256"] != item["render_metadata_sha256"]:
            raise ValueError("marker_fallback_render_metadata_sha256_crosswalk_mismatch")
        if row["side"] != item["side"]:
            raise ValueError("marker_fallback_side_crosswalk_mismatch")
        if type(row["render_png_size_bytes"]) is not int or row["render_png_size_bytes"] <= 0:
            raise ValueError("marker_fallback_render_png_size_invalid")
        row["render_png_path"] = _refuse_sealed_path(
            row["render_png_path"], field="marker_fallback_render_png_path"
        )
        rows[relation_id] = row
    return rows, dict(renderer)


def run_stage8_shard(
    *,
    plan_directory: Path,
    shard_id: int,
    output_directory: Path,
    allowed_project_roots: tuple[Path, ...],
    marker_fallback_manifest: Path | None = None,
    marker_fallback_manifest_sha256: str | None = None,
    marker_fallback_kicad_appimage: Path | None = None,
) -> dict[str, Any]:
    if not allowed_project_roots:
        raise ValueError("at least one allowed project root is required")
    plan_success = _validated_plan(plan_directory)
    work_path = plan_directory / "work_items.parquet"
    plan_fingerprint = str(plan_success["request_fingerprint"])
    all_items = pq.read_table(work_path).to_pylist()
    supplied_fallback = (
        marker_fallback_manifest,
        marker_fallback_manifest_sha256,
        marker_fallback_kicad_appimage,
    )
    if any(value is not None for value in supplied_fallback) and not all(
        value is not None for value in supplied_fallback
    ):
        raise ValueError("marker_fallback_arguments_must_be_supplied_together")
    fallback_rows: dict[str, dict[str, Any]] = {}
    fallback_runtime: MarkerRuntime | None = None
    request = {
        "implementation": SHARD_VERSION,
        "board_extent_version": BOARD_EXTENT_VERSION,
        "marker_fallback_contract": MARKER_FALLBACK_CONTRACT,
        "pad_attribute_version": PAD_ATTRIBUTE_VERSION,
        "geometry_implementation_version": GEOMETRY_IMPLEMENTATION_VERSION,
        "geometry_coordinate_convention": GEOMETRY_COORDINATE_CONVENTION,
        "plan_fingerprint": plan_fingerprint,
        "shard_id": shard_id,
    }
    if marker_fallback_manifest is not None:
        assert marker_fallback_manifest_sha256 is not None
        assert marker_fallback_kicad_appimage is not None
        fallback_rows, renderer = _read_marker_fallback_manifest(
            marker_fallback_manifest,
            expected_sha256=marker_fallback_manifest_sha256,
            work_items=all_items,
        )
        fallback_runtime = prepare_marker_runtime(
            marker_fallback_kicad_appimage,
            expected_sha256=renderer["appimage_sha256"],
            expected_version=renderer["kicad_cli_version"],
            artifact_contract=renderer["artifact_contract"],
            invocation_contract=renderer["invocation_contract"],
            invocation_environment=renderer["invocation_environment"],
        )
        request["marker_transform_fallback"] = {
            "contract": MARKER_FALLBACK_CONTRACT,
            "manifest_sha256": marker_fallback_manifest_sha256,
            "policy": MARKER_FALLBACK_POLICY,
            "renderer": {
                "artifact_contract": fallback_runtime.artifact_contract,
                "invocation_contract": fallback_runtime.invocation_contract,
                "invocation_environment": fallback_runtime.invocation_environment,
                "appimage_sha256": fallback_runtime.appimage_sha256,
                "kicad_cli_version": fallback_runtime.kicad_version,
                "render_library_versions": fallback_runtime.library_versions,
            },
        }
    fingerprint = stable_fingerprint(request, domain="ecad-corpus.stage8.shard/v2")
    if output_directory.exists():
        return _completed(output_directory, fingerprint)
    items = [row for row in all_items if row["shard_id"] == shard_id]
    components: dict[str, dict[str, Any]] = {}
    geometries: dict[str, dict[str, Any]] = {}
    pads: dict[str, dict[str, Any]] = {}
    parse_attempts: dict[tuple[str, str], dict[str, Any]] = {}
    transforms = []
    projections = []
    occupancy: dict[str, dict[str, Any]] = {}
    eligibility = []
    review_rows = []
    failures = []
    parsed_cache: dict[
        tuple[str, str],
        tuple[
            bytes,
            list[dict[str, Any]],
            list[dict[str, Any]],
            tuple[float, float, float, float] | None,
            str,
            list[dict[str, Any]],
            str,
        ]
        | Exception,
    ] = {}

    for item in sorted(items, key=lambda row: row["relation_id"]):
        relation_id = str(item["relation_id"])
        normalized_sha = str(item["normalized_sha256"])
        source_format = str(item["source_format"])
        cache_key = (normalized_sha, source_format)
        attempt_id = derive_id(
            "geometry_attempt", bytes.fromhex(normalized_sha), source_format.encode("utf-8")
        )
        try:
            cached = parsed_cache.get(cache_key)
            if cached is None:
                board_bytes = _read_exact(
                    Path(item["normalized_board_path"]),
                    size=int(item["normalized_size_bytes"]),
                    expected_sha=normalized_sha,
                    roots=allowed_project_roots,
                )
                try:
                    try:
                        text = board_bytes.decode("utf-8", errors="strict")
                        text_encoding = "utf-8"
                    except UnicodeDecodeError:
                        # A few normalized Eagle boards carry single-byte (cp1252/latin-1)
                        # characters in text strings. Latin-1 maps bytes to characters 1:1, so
                        # every S-expression token and number parses identically (shard v6).
                        text = board_bytes.decode("latin-1")
                        text_encoding = "latin-1_fallback"
                    component_records, geometry_records, pad_records = (
                        parse_component_geometry_with_pads(
                            text, normalized_sha256=normalized_sha, source_format=source_format
                        )
                    )
                    if not component_records:
                        raise ValueError("no_components_parsed")
                    try:
                        bounds, bounds_contract = edge_bbox_with_source(text)
                    except ValueError as error:
                        if not str(error).startswith("edge_cuts_"):
                            raise
                        # A footprint-hosted outline is now placed and measured, so the
                        # fallback is reached only when some Edge.Cuts primitive is itself
                        # unsupported. It remains fail-closed because board_to_render_matrix()
                        # independently requires physical parity with the rendered SVG extent.
                        try:
                            bounds = graphic_edge_bbox(text)
                            bounds_contract = "board_graphics_with_svg_extent_validation"
                        except ValueError as graphic_error:
                            if not str(graphic_error).startswith("edge_cuts_"):
                                raise
                            # No supported outline at all. Only a region render can still be
                            # measured (marker layout from its own frame); decided below.
                            bounds = None
                            bounds_contract = "unavailable:" + str(graphic_error)
                    cached = (
                        board_bytes,
                        [component_mapping(row) for row in component_records],
                        [geometry_mapping(row) for row in geometry_records],
                        bounds,
                        bounds_contract,
                        pad_records,
                        text_encoding,
                    )
                except Exception as error:
                    cached = error
                parsed_cache[cache_key] = cached
            if isinstance(cached, Exception):
                raise cached
            (
                board_bytes,
                component_rows,
                geometry_rows,
                bounds,
                bounds_contract,
                pad_rows,
                text_encoding,
            ) = cached
            parse_attempts[cache_key] = {
                "attempt_id": attempt_id,
                "normalized_sha256": normalized_sha,
                "status": "succeeded",
                "reason_code": "parsed_normalized_kicad",
                "input_sha256": normalized_sha,
                "component_count": len(component_rows),
                "geometry_count": len(geometry_rows),
                "error_type": None,
                "error_message": None,
            }
            components.update((row["component_id"], row) for row in component_rows)
            geometries.update((row["geometry_id"], row) for row in geometry_rows)
            pads.update((row["geometry_id"], row) for row in pad_rows)

            metadata_bytes = _read_exact(
                Path(item["render_metadata_path"]),
                size=int(item["render_metadata_size_bytes"]),
                expected_sha=str(item["render_metadata_sha256"]),
                roots=allowed_project_roots,
            )
            metadata = json.loads(metadata_bytes)
            if bounds is None:
                if item["render_policy"] != "mask_silk_region_boardfit_v1":
                    raise ValueError(bounds_contract.split(":", 1)[1])
                # A region render omits the untrusted outline; its own frame (board mm, as the
                # marker affine measures) only places the markers. Every marker gate still
                # decides whether the mapping is admitted.
                view_x, view_y, view_width, view_height = _viewbox(metadata.get("svg_viewbox"))
                bounds = (view_x, view_y, view_x + view_width, view_y + view_height)
                bounds_contract = "region_render_svg_viewbox_marker_layout"
            marker_fallback_used = False
            try:
                board_to_render, details = board_to_render_matrix(
                    bounds, metadata, side=str(item["side"])
                )
            except ValueError as transform_error:
                fallback_row = fallback_rows.get(relation_id)
                if (
                    # A frame that is not the board extent, and a region-boardfit render, are
                    # both cases where the frame cannot be assumed. Neither is a reason to
                    # discard the board when the marker path can measure the mapping instead.
                    str(transform_error)
                    not in {"render_frame_edge_extrema_mismatch", "region_boardfit_abstain"}
                    or fallback_row is None
                    or fallback_runtime is None
                ):
                    raise
                receipt_render_png = _read_exact(
                    Path(fallback_row["render_png_path"]),
                    size=int(fallback_row["render_png_size_bytes"]),
                    expected_sha=str(fallback_row["render_png_sha256"]),
                    roots=allowed_project_roots,
                )
                board_to_render, details = derive_marker_board_to_render_transform(
                    board_bytes=board_bytes,
                    normalized_sha256=normalized_sha,
                    board_bbox=bounds,
                    metadata=metadata,
                    render_metadata_sha256=str(item["render_metadata_sha256"]),
                    receipt_render_png=receipt_render_png,
                    receipt_render_png_sha256=str(fallback_row["render_png_sha256"]),
                    side=str(item["side"]),
                    runtime=fallback_runtime,
                )
                marker_fallback_used = True
                details["marker_fallback_trigger"] = str(transform_error)
                # The marker module's own field predates region routing; record the real one.
                details["fallback_trigger"] = str(transform_error)
            details["board_extent_source"] = bounds_contract
            details["board_extent_version"] = BOARD_EXTENT_VERSION
            details["board_text_encoding"] = text_encoding
            render_to_photo = homography_from_json(str(item["q75_homography_json"]))
            board_to_photo = multiply(render_to_photo, board_to_render)
            side_components = [row for row in component_rows if row["side"] == item["side"]]
            if not side_components:
                raise ValueError("no_components_on_requested_side")
            transform_id = derive_id("component_transform", relation_id.encode())
            transforms.append(
                {
                    "transform_id": transform_id,
                    "relation_id": relation_id,
                    "status": "succeeded",
                    "reason_code": (
                        "validated_marker_derived_boardfit_transform"
                        if marker_fallback_used
                        else "validated_board_graphics_svg_extent_fallback"
                        if bounds_contract == "board_graphics_with_svg_extent_validation"
                        else "validated_edge_extrema_boardfit_transform"
                    ),
                    "normalized_sha256": normalized_sha,
                    "render_metadata_sha256": item["render_metadata_sha256"],
                    "photo_sha256": item["photo_sha256"],
                    "board_bbox_json": _json(bounds),
                    "board_to_render_matrix_json": _json(board_to_render),
                    "render_to_photo_matrix_json": _json(render_to_photo),
                    "board_to_photo_matrix_json": _json(board_to_photo),
                    "transform_details_json": _json(details),
                    "error_type": None,
                    "error_message": None,
                }
            )
            geometries_by_component: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in geometry_rows:
                geometries_by_component[row["component_id"]].append(row)
            for component in side_components:
                component_id = component["component_id"]
                occupancy_id = derive_id(
                    "occupancy_state", relation_id.encode(), component_id.encode()
                )
                occupancy[occupancy_id] = {
                    "occupancy_state_id": occupancy_id,
                    "relation_id": relation_id,
                    "component_id": component_id,
                    "cad_expected_population": component["cad_expected_population"],
                    "visually_verified_occupancy": "unknown",
                    "occupancy_authority": "none",
                }
                component_projection_ids = []
                valid_geometry = [
                    row for row in geometries_by_component[component_id] if row["geometry_valid"]
                ]
                if not valid_geometry:
                    failure_id = derive_id(
                        "stage8_failure",
                        relation_id.encode(),
                        component_id.encode(),
                        b"no_geometry",
                    )
                    failures.append(
                        {
                            "failure_id": failure_id,
                            "subject_id": component_id,
                            "stage": "component_geometry",
                            "reason_code": "no_valid_component_geometry",
                            "error_type": None,
                            "error_message": None,
                        }
                    )
                for geometry in valid_geometry:
                    projection_id = derive_id(
                        "component_projection",
                        relation_id.encode(),
                        geometry["geometry_id"].encode(),
                    )
                    component_projection_ids.append(projection_id)
                    base = {
                        "projection_id": projection_id,
                        "relation_id": relation_id,
                        "stage7_instance_cluster_id": item["stage7_instance_cluster_id"],
                        "component_id": component_id,
                        "geometry_id": geometry["geometry_id"],
                        "geometry_source": geometry["geometry_source"],
                        "electrical_pad_number": geometry["electrical_pad_number"],
                        "body_geometry_authority": geometry["body_geometry_authority"],
                        "side": item["side"],
                        "photo_file_location_id": item["photo_file_location_id"],
                        "photo_sha256": item["photo_sha256"],
                        "photo_width": item["photo_width"],
                        "photo_height": item["photo_height"],
                        "amodal": True,
                        "observed_occupancy": "unknown",
                        "detector_truth": False,
                        "annotation_eligible": False,
                    }
                    try:
                        polygon = [
                            tuple(point) for point in json.loads(geometry["polygon_mm_json"])
                        ]
                        projected = project_polygon(
                            polygon,
                            board_to_photo,
                            image_width=int(item["photo_width"]),
                            image_height=int(item["photo_height"]),
                        )
                        projections.append(
                            {
                                **base,
                                "status": "candidate",
                                "reason_code": "amodal_occupancy_unknown",
                                **projected,
                                "error_type": None,
                                "error_message": None,
                            }
                        )
                    except Exception as error:
                        reason = str(error) if isinstance(error, ValueError) else "projection_error"
                        projections.append(
                            {
                                **base,
                                "status": "failure",
                                "reason_code": reason,
                                "projected_polygon_json": None,
                                "projected_bbox_xywh_json": None,
                                "projected_area_px2": None,
                                "projected_in_frame_fraction": None,
                                "error_type": type(error).__name__,
                                "error_message": str(error)[:2000],
                            }
                        )
                        failures.append(
                            {
                                "failure_id": derive_id("stage8_failure", projection_id.encode()),
                                "subject_id": projection_id,
                                "stage": "projection",
                                "reason_code": reason,
                                "error_type": type(error).__name__,
                                "error_message": str(error)[:2000],
                            }
                        )
                    reason = (
                        "cad_expected_absent_dnp"
                        if component["cad_expected_population"] == "expected_absent_dnp"
                        else "visible_occupancy_and_projection_not_reviewed"
                    )
                    eligibility.append(
                        {
                            "eligibility_id": derive_id(
                                "annotation_eligibility", projection_id.encode()
                            ),
                            "projection_id": projection_id,
                            "eligible": False,
                            "decision": "abstain",
                            "reason_code": reason,
                            "requires_exhaustive_image_review": True,
                            "requires_visible_present_review": True,
                            "requires_projection_review": True,
                            "requires_body_geometry": True,
                        }
                    )
                review_rows.append(
                    {
                        "review_id": derive_id(
                            "component_review", relation_id.encode(), component_id.encode()
                        ),
                        "relation_id": relation_id,
                        "component_id": component_id,
                        "projection_ids_json": _json(sorted(component_projection_ids)),
                        "task": "component_projection_visibility_and_population/v1",
                        "current_occupancy": "unknown",
                        "candidate_semantics": "amodal_cad_candidate_not_detector_truth",
                    }
                )
        except Exception as error:
            reason = str(error) if isinstance(error, ValueError) else "stage8_relation_error"
            if cache_key not in parse_attempts:
                parse_attempts[cache_key] = {
                    "attempt_id": attempt_id,
                    "normalized_sha256": normalized_sha,
                    "status": "failure",
                    "reason_code": reason,
                    "input_sha256": normalized_sha,
                    "component_count": 0,
                    "geometry_count": 0,
                    "error_type": type(error).__name__,
                    "error_message": str(error)[:2000],
                }
            transform_id = derive_id("component_transform", relation_id.encode())
            transforms.append(
                {
                    "transform_id": transform_id,
                    "relation_id": relation_id,
                    "status": "failure",
                    "reason_code": reason,
                    "normalized_sha256": normalized_sha,
                    "render_metadata_sha256": item["render_metadata_sha256"],
                    "photo_sha256": item["photo_sha256"],
                    "board_bbox_json": None,
                    "board_to_render_matrix_json": None,
                    "render_to_photo_matrix_json": None,
                    "board_to_photo_matrix_json": None,
                    "transform_details_json": None,
                    "error_type": type(error).__name__,
                    "error_message": str(error)[:2000],
                }
            )
            failures.append(
                {
                    "failure_id": derive_id("stage8_failure", relation_id.encode()),
                    "subject_id": relation_id,
                    "stage": "relation_projection",
                    "reason_code": reason,
                    "error_type": type(error).__name__,
                    "error_message": str(error)[:2000],
                }
            )

    tables = {
        "parse_attempts": list(parse_attempts.values()),
        "components": list(components.values()),
        "component_geometries": list(geometries.values()),
        "pad_attributes": list(pads.values()),
        "transforms": transforms,
        "projection_attempts": projections,
        "occupancy_states": list(occupancy.values()),
        "annotation_eligibility": eligibility,
        "review_rows": review_rows,
        "failures": failures,
    }
    staging = create_staging_directory(output_directory)
    try:
        for name, rows in tables.items():
            write_table(staging / f"{name}.parquet", name, rows)
        outputs = {path.name: sha256_file(path) for path in staging.glob("*.parquet")}
        success = {
            "schema_version": f"{SHARD_VERSION}-success",
            "request_fingerprint": fingerprint,
            "geometry_implementation_version": GEOMETRY_IMPLEMENTATION_VERSION,
            "geometry_coordinate_convention": GEOMETRY_COORDINATE_CONVENTION,
            "plan_fingerprint": plan_fingerprint,
            "shard_id": shard_id,
            "work_items": len(items),
            "status_counts": {
                "failures": len(failures),
                "projection_candidates": sum(row["status"] == "candidate" for row in projections),
            },
            "outputs": dict(sorted(outputs.items())),
        }
        if fallback_runtime is not None:
            success["marker_transform_fallback"] = {
                "contract": MARKER_FALLBACK_CONTRACT,
                "manifest_relations": len(fallback_rows),
                "validated_transforms": sum(
                    row["reason_code"] == "validated_marker_derived_boardfit_transform"
                    for row in transforms
                ),
                "renderer": {
                    "artifact_contract": fallback_runtime.artifact_contract,
                    "invocation_contract": fallback_runtime.invocation_contract,
                    "invocation_environment": fallback_runtime.invocation_environment,
                    "appimage_sha256": fallback_runtime.appimage_sha256,
                    "kicad_cli_version": fallback_runtime.kicad_version,
                    "render_library_versions": fallback_runtime.library_versions,
                },
            }
        _write_json(staging / "request.json", {**request, "request_fingerprint": fingerprint})
        _write_json(staging / "success.json", success)
        promote_directory(staging, output_directory)
        return success
    except BaseException:
        discard_staging_directory(staging)
        raise


def merge_stage8_shards(
    *, plan_directory: Path, shard_directories: tuple[Path, ...], output_directory: Path
) -> dict[str, Any]:
    plan = _validated_plan(plan_directory)
    plan_fingerprint = str(plan["request_fingerprint"])
    work = pq.read_table(plan_directory / "work_items.parquet").to_pylist()
    expected_shards = sorted({int(row["shard_id"]) for row in work})
    supplied: dict[int, tuple[Path, dict[str, Any]]] = {}
    shard_hashes = []
    for root in shard_directories:
        success = json.loads((root / "success.json").read_text())
        if success.get("schema_version") != f"{SHARD_VERSION}-success":
            raise ValueError("stage8_shard_schema_mismatch")
        if success.get("geometry_implementation_version") != GEOMETRY_IMPLEMENTATION_VERSION:
            raise ValueError("stage8_shard_geometry_implementation_mismatch")
        if success.get("geometry_coordinate_convention") != GEOMETRY_COORDINATE_CONVENTION:
            raise ValueError("stage8_shard_coordinate_convention_mismatch")
        if success.get("plan_fingerprint") != plan_fingerprint:
            raise ValueError("stage8_shard_plan_mismatch")
        shard_id = int(success["shard_id"])
        if shard_id in supplied:
            raise ValueError("duplicate_stage8_shard")
        for relative, digest in success["outputs"].items():
            if sha256_file(root / relative) != digest:
                raise ValueError("stage8_shard_checksum_mismatch")
        supplied[shard_id] = (root, success)
        shard_hashes.append((str(shard_id), sha256_file(root / "success.json")))
    if sorted(supplied) != expected_shards:
        raise ValueError(
            f"stage8_shard_closure_mismatch: expected={expected_shards} supplied={sorted(supplied)}"
        )
    request = {
        "implementation": MERGE_VERSION,
        "pad_attribute_version": PAD_ATTRIBUTE_VERSION,
        "geometry_implementation_version": GEOMETRY_IMPLEMENTATION_VERSION,
        "geometry_coordinate_convention": GEOMETRY_COORDINATE_CONVENTION,
        "plan_fingerprint": plan_fingerprint,
        "shards": sorted(shard_hashes),
    }
    fingerprint = stable_fingerprint(request, domain="ecad-corpus.stage8.merge/v2")
    if output_directory.exists():
        return _completed(output_directory, fingerprint)
    table_names = [
        name
        for name in SCHEMAS
        if name not in {"work_items", "planning_abstentions", "family_groups"}
    ]
    merged: dict[str, list[dict[str, Any]]] = {name: [] for name in table_names}
    for root, _ in supplied.values():
        for name in table_names:
            merged[name].extend(pq.read_table(root / f"{name}.parquet").to_pylist())
    unique_keys = {
        "parse_attempts": "attempt_id",
        "components": "component_id",
        "component_geometries": "geometry_id",
        "pad_attributes": "geometry_id",
        "transforms": "transform_id",
        "projection_attempts": "projection_id",
        "occupancy_states": "occupancy_state_id",
        "annotation_eligibility": "eligibility_id",
        "review_rows": "review_id",
        "failures": "failure_id",
    }
    for name, key in unique_keys.items():
        by_key: dict[str, dict[str, Any]] = {}
        for row in merged[name]:
            value = str(row[key])
            if value in by_key and by_key[value] != row:
                raise ValueError(f"conflicting_duplicate_{name}")
            by_key[value] = row
        merged[name] = list(by_key.values())
    staging = create_staging_directory(output_directory)
    try:
        for name, rows in merged.items():
            write_table(staging / f"{name}.parquet", name, rows)
        # Copy canonical plan-level family and abstention tables into the merged product.
        for name in ("family_groups", "planning_abstentions", "work_items"):
            rows = pq.read_table(plan_directory / f"{name}.parquet").to_pylist()
            write_table(staging / f"{name}.parquet", name, rows)
        outputs = {path.name: sha256_file(path) for path in staging.glob("*.parquet")}
        success = {
            "schema_version": f"{MERGE_VERSION}-success",
            "request_fingerprint": fingerprint,
            "geometry_implementation_version": GEOMETRY_IMPLEMENTATION_VERSION,
            "geometry_coordinate_convention": GEOMETRY_COORDINATE_CONVENTION,
            "plan_fingerprint": plan_fingerprint,
            "work_items": len(work),
            "components": len(merged["components"]),
            "projection_attempts": len(merged["projection_attempts"]),
            "failures": len(merged["failures"]),
            "ordinary_detector_annotations": 0,
            "outputs": dict(sorted(outputs.items())),
        }
        _write_json(staging / "request.json", {**request, "request_fingerprint": fingerprint})
        _write_json(staging / "success.json", success)
        promote_directory(staging, output_directory)
        return success
    except BaseException:
        discard_staging_directory(staging)
        raise
