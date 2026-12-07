"""Shared fail-closed contract for additive Stage 8 accepted relations."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.schema.ids import derive_id, file_location_id, validate_canonical_id
from ecad_corpus.schema.paths import relative_path_bytes

ADDITIVE_ACCEPTED_POLICY = "stage8-additive-accepted-relations/v1"
ADDITIVE_RECEIPT_SCHEMA = f"{ADDITIVE_ACCEPTED_POLICY}-success"
ADDITIVE_RELATION_FILENAME = "accepted_relations.parquet"
ADDITIVE_RECEIPT_FILENAME = "success.json"
ADDITIVE_PRODUCER_ID = "adafruit-alternative-alignment:v1"

ADDITIVE_ACCEPTED_RELATIONS_SCHEMA = pa.schema(
    [
        pa.field("relation_id", pa.string()),
        pa.field("pair_id", pa.string()),
        pa.field("normalized_object_id", pa.string()),
        pa.field("normalized_sha256", pa.string()),
        pa.field("normalized_path_runtime", pa.string()),
        pa.field("side", pa.string()),
        pa.field("source_side", pa.string()),
        pa.field("q75_homography_json", pa.string()),
        pa.field("photo_file_location_id", pa.string()),
        pa.field("photo_sha256", pa.string()),
        pa.field("photo_path", pa.string()),
        pa.field("stage7_instance_cluster_id", pa.string()),
        pa.field("source_format", pa.string()),
        pa.field("source_group", pa.string()),
        pa.field("source_snapshot_id", pa.string()),
        pa.field("logical_root_id", pa.string()),
        pa.field("relative_path", pa.string()),
        pa.field("path_bytes_b64", pa.string()),
        pa.field("catalog_size_bytes", pa.int64()),
        pa.field("catalog_mtime_ns", pa.int64()),
        pa.field("project_group_ids", pa.list_(pa.string())),
        pa.field("source_record_ids", pa.list_(pa.string())),
        pa.field("cad_file_location_ids", pa.list_(pa.string())),
        pa.field("raw_content_sha256s", pa.list_(pa.string())),
        pa.field("render_meta_path", pa.string()),
        pa.field("render_meta_sha256", pa.string()),
        pa.field("family_id", pa.string()),
        pa.field("status", pa.string()),
        pa.field("authority", pa.bool_()),
        pa.field("accepted_set_policy_id", pa.string()),
        pa.field("accepted_mapping", pa.bool_()),
    ],
    metadata={
        b"ecad_corpus.table_name": b"additive_accepted_relations",
        b"ecad_corpus.table_schema_version": ADDITIVE_ACCEPTED_POLICY.encode(),
    },
)

_SHA256_CHARACTERS = frozenset("0123456789abcdef")
_PROTECTED_TOKENS = ("development_test", "gate_c", "final_50", "final50")


class AdditiveRelationError(ValueError):
    """Raised when additive relation authority cannot be proven exactly."""


def validate_sha256(value: Any, *, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _SHA256_CHARACTERS for character in value)
    ):
        raise AdditiveRelationError(f"{field}_invalid_sha256")
    return value


def _protected(value: Any) -> bool:
    normalized = str(value).casefold().replace(" ", "_").replace("-", "_")
    return any(token in normalized for token in _PROTECTED_TOKENS)


def _reject_protected(value: Any, *, field: str) -> None:
    values = (
        value.values() if isinstance(value, dict) else value if isinstance(value, list) else [value]
    )
    for item in values:
        if isinstance(item, (dict, list)):
            _reject_protected(item, field=field)
        elif isinstance(item, str) and _protected(item):
            raise AdditiveRelationError(f"{field}_contains_protected_marker")


def _reject_symlink_ancestors(path: Path, *, field: str) -> None:
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current /= part
        try:
            observed = os.lstat(current)
        except OSError as error:
            raise AdditiveRelationError(f"{field}_ancestry_unreadable") from error
        if stat.S_ISLNK(observed.st_mode):
            raise AdditiveRelationError(f"{field}_contains_symlink_ancestor")


def _identity(stat_result: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
        stat_result.st_nlink,
    )


def read_regular_file_fd(
    path: Path,
    *,
    expected_sha256: str | None,
    field: str,
    require_single_link: bool,
    reject_protected: bool = True,
    reject_symlink_ancestors: bool = True,
) -> tuple[bytes, os.stat_result, str]:
    """Read one no-follow regular file and prove path/descriptor identity did not drift."""
    if reject_protected:
        _reject_protected(str(path), field=f"{field}_path")
    if reject_symlink_ancestors:
        _reject_symlink_ancestors(path, field=f"{field}_path")
    try:
        before_path = os.lstat(path)
    except OSError as error:
        raise AdditiveRelationError(f"{field}_missing") from error
    if stat.S_ISLNK(before_path.st_mode) or not stat.S_ISREG(before_path.st_mode):
        raise AdditiveRelationError(f"{field}_not_regular_file")
    if require_single_link and before_path.st_nlink != 1:
        raise AdditiveRelationError(f"{field}_hardlink_refused")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise AdditiveRelationError(f"{field}_open_failed") from error
    try:
        before_fd = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before_fd.st_mode)
            or _identity(before_fd) != _identity(before_path)
            or (require_single_link and before_fd.st_nlink != 1)
        ):
            raise AdditiveRelationError(f"{field}_identity_drift")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        after_fd = os.fstat(descriptor)
        try:
            after_path = os.lstat(path)
        except OSError as error:
            raise AdditiveRelationError(f"{field}_identity_drift") from error
        if (
            _identity(after_fd) != _identity(before_fd)
            or _identity(after_path) != _identity(before_path)
            or stat.S_ISLNK(after_path.st_mode)
            or not stat.S_ISREG(after_path.st_mode)
        ):
            raise AdditiveRelationError(f"{field}_identity_drift")
    finally:
        os.close(descriptor)
    payload = b"".join(chunks)
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None:
        validate_sha256(expected_sha256, field=f"{field}_expected")
        if digest != expected_sha256:
            raise AdditiveRelationError(f"{field}_checksum_mismatch")
    return payload, before_fd, digest


def relation_identity_sha256(rows: list[dict[str, Any]]) -> str:
    """Hash every exact schema field for every canonical relation row."""
    ordered = [
        {name: row[name] for name in ADDITIVE_ACCEPTED_RELATIONS_SCHEMA.names} for row in rows
    ]
    payload = json.dumps(ordered, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def expected_normalized_object_id(row: dict[str, Any]) -> str:
    return derive_id("stage8_additive_object", bytes.fromhex(row["normalized_sha256"]))


def expected_pair_id(row: dict[str, Any]) -> str:
    return derive_id(
        "stage8_additive_pair",
        row["normalized_object_id"].encode(),
        row["side"].encode(),
        row["photo_file_location_id"].encode(),
        bytes.fromhex(row["render_meta_sha256"]),
        bytes.fromhex(row["photo_sha256"]),
    )


def expected_instance_cluster_id(row: dict[str, Any]) -> str:
    return derive_id(
        "stage8_additive_instance",
        row["pair_id"].encode(),
        row["photo_file_location_id"].encode(),
    )


def expected_relation_id(row: dict[str, Any]) -> str:
    return derive_id(
        "stage8_additive_relation",
        row["pair_id"].encode(),
        row["stage7_instance_cluster_id"].encode(),
    )


def _canonical_id(value: Any, *, field: str) -> str:
    try:
        return validate_canonical_id(value, field_name=field)
    except (TypeError, ValueError) as error:
        raise AdditiveRelationError(str(error)) from error


def _identity_list(row: dict[str, Any], field: str, *, required: bool) -> list[str]:
    values = row[field]
    if not isinstance(values, list) or not all(
        isinstance(value, str) and value for value in values
    ):
        raise AdditiveRelationError(f"{field}_must_be_nonempty_canonical_id_list")
    for value in values:
        _canonical_id(value, field=field)
    if values != sorted(set(values)) or (required and not values):
        raise AdditiveRelationError(f"{field}_must_be_sorted_unique")
    return values


def canonical_family_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute the Stage 8 transitive family closure from complete identity evidence."""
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
        identities = [
            f"normalized_sha256:{row['normalized_sha256']}",
            f"photo_location:{row['photo_file_location_id']}",
            *(f"raw_cad_sha256:{value}" for value in row["raw_content_sha256s"]),
            *(f"cad_location:{value}" for value in row["cad_file_location_ids"]),
            *(f"project:{value}" for value in row["project_group_ids"]),
            *(f"source:{value}" for value in row["source_record_ids"]),
        ]
        for identity in sorted(set(identities)):
            by_identity[identity].append(relation_id)
    for members in by_identity.values():
        for member in members[1:]:
            union(members[0], member)
    groups: dict[str, list[str]] = defaultdict(list)
    for relation_id in relation_ids:
        groups[find(relation_id)].append(relation_id)
    output: list[dict[str, Any]] = []
    for members in groups.values():
        members.sort()
        member_set = set(members)
        basis = sorted(
            identity
            for identity, identity_members in by_identity.items()
            if set(identity_members) & member_set
        )
        family_id = derive_id("component_family", *(identity.encode() for identity in basis))
        for relation_id in members:
            output.append(
                {
                    "relation_id": relation_id,
                    "family_id": family_id,
                    "member_count": len(members),
                    "identity_basis_json": json.dumps(
                        basis, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ),
                }
            )
    return sorted(output, key=lambda row: row["relation_id"])


def _validate_homography(value: Any) -> None:
    if not isinstance(value, str):
        raise AdditiveRelationError("q75_homography_json_invalid")
    try:
        matrix = json.loads(value)
    except json.JSONDecodeError as error:
        raise AdditiveRelationError("q75_homography_json_invalid") from error
    if (
        not isinstance(matrix, list)
        or len(matrix) != 3
        or any(not isinstance(line, list) or len(line) != 3 for line in matrix)
        or any(
            type(number) not in (int, float) or not math.isfinite(number)
            for line in matrix
            for number in line
        )
    ):
        raise AdditiveRelationError("q75_homography_json_invalid")


def validate_relation_rows(rows: list[dict[str, Any]], receipt: dict[str, Any]) -> None:
    if not rows or type(receipt["relations"]) is not int or receipt["relations"] != len(rows):
        raise AdditiveRelationError("additive_accepted_receipt_relation_count_mismatch")
    relation_ids = [row["relation_id"] for row in rows]
    if relation_ids != sorted(relation_ids):
        raise AdditiveRelationError("additive_accepted_relation_order_not_deterministic")
    unique_fields = (
        "relation_id",
        "pair_id",
        "photo_file_location_id",
        "photo_sha256",
        "stage7_instance_cluster_id",
    )
    for field in unique_fields:
        values = [row[field] for row in rows]
        if len(values) != len(set(values)):
            raise AdditiveRelationError(f"additive_accepted_{field}_not_unique")
    object_hashes: dict[str, str] = {}
    hash_objects: dict[str, str] = {}
    for row in rows:
        _reject_protected(row, field="additive_accepted_relation")
        for field in (
            "relation_id",
            "pair_id",
            "normalized_object_id",
            "photo_file_location_id",
            "stage7_instance_cluster_id",
            "family_id",
            "source_snapshot_id",
            "logical_root_id",
        ):
            _canonical_id(row[field], field=field)
        if (
            row["status"] != "accepted"
            or row["accepted_mapping"] is not True
            or row["accepted_set_policy_id"] != ADDITIVE_ACCEPTED_POLICY
            or row["authority"] is not False
        ):
            raise AdditiveRelationError("additive_accepted_relation_status_or_authority_mismatch")
        if (
            row["source_group"] != "adafruit"
            or row["side"] not in {"F", "B"}
            or row["source_side"] != row["side"]
        ):
            raise AdditiveRelationError("additive_accepted_family_source_side_mismatch")
        for field in ("normalized_sha256", "photo_sha256", "render_meta_sha256"):
            validate_sha256(row[field], field=field)
        _identity_list(row, "project_group_ids", required=False)
        _identity_list(row, "source_record_ids", required=False)
        _identity_list(row, "cad_file_location_ids", required=True)
        raw_hashes = row["raw_content_sha256s"]
        if (
            not isinstance(raw_hashes, list)
            or not raw_hashes
            or raw_hashes != sorted(set(raw_hashes))
        ):
            raise AdditiveRelationError("raw_content_sha256s_must_be_sorted_unique")
        for value in raw_hashes:
            validate_sha256(value, field="raw_content_sha256s")
        try:
            raw_relative = relative_path_bytes(row["relative_path"], row["path_bytes_b64"])
            expected_location = file_location_id(
                row["source_snapshot_id"], row["logical_root_id"], raw_relative
            )
        except (TypeError, ValueError) as error:
            raise AdditiveRelationError(str(error)) from error
        if row["photo_file_location_id"] != expected_location:
            raise AdditiveRelationError("photo_file_location_id_derivation_mismatch")
        if row["normalized_object_id"] != expected_normalized_object_id(row):
            raise AdditiveRelationError("normalized_object_id_derivation_mismatch")
        if row["pair_id"] != expected_pair_id(row):
            raise AdditiveRelationError("pair_id_derivation_mismatch")
        if row["stage7_instance_cluster_id"] != expected_instance_cluster_id(row):
            raise AdditiveRelationError("stage7_instance_cluster_id_derivation_mismatch")
        if row["relation_id"] != expected_relation_id(row):
            raise AdditiveRelationError("relation_id_derivation_mismatch")
        if type(row["catalog_size_bytes"]) is not int or row["catalog_size_bytes"] <= 0:
            raise AdditiveRelationError("catalog_size_bytes_invalid")
        if type(row["catalog_mtime_ns"]) is not int or row["catalog_mtime_ns"] < 0:
            raise AdditiveRelationError("catalog_mtime_ns_invalid")
        for field in ("normalized_path_runtime", "photo_path", "render_meta_path", "source_format"):
            if not isinstance(row[field], str) or not row[field]:
                raise AdditiveRelationError(f"{field}_must_be_nonempty")
        _validate_homography(row["q75_homography_json"])
        previous_hash = object_hashes.setdefault(
            row["normalized_object_id"], row["normalized_sha256"]
        )
        previous_object = hash_objects.setdefault(
            row["normalized_sha256"], row["normalized_object_id"]
        )
        if (
            previous_hash != row["normalized_sha256"]
            or previous_object != row["normalized_object_id"]
        ):
            raise AdditiveRelationError("normalized_object_sha_crosswalk_conflict")
    expected_families = {
        row["relation_id"]: row["family_id"] for row in canonical_family_groups(rows)
    }
    if any(row["family_id"] != expected_families[row["relation_id"]] for row in rows):
        raise AdditiveRelationError("additive_accepted_family_derivation_mismatch")
    if receipt["identity_sha256"] != relation_identity_sha256(rows):
        raise AdditiveRelationError("additive_accepted_identity_checksum_mismatch")


def _artifact_entries(root: Path) -> dict[str, os.stat_result]:
    try:
        with os.scandir(root) as stream:
            return {entry.name: entry.stat(follow_symlinks=False) for entry in stream}
    except OSError as error:
        raise AdditiveRelationError("additive_accepted_artifact_closure_unreadable") from error


def validate_additive_artifact(
    *,
    table_path: Path,
    receipt_path: Path,
    table_sha256: str,
    receipt_sha256: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate one exact two-file immutable additive relation artifact."""
    validate_sha256(table_sha256, field="accepted_relations")
    validate_sha256(receipt_sha256, field="accepted_receipt")
    if (
        table_path.name != ADDITIVE_RELATION_FILENAME
        or receipt_path.name != ADDITIVE_RECEIPT_FILENAME
    ):
        raise AdditiveRelationError("additive_accepted_artifact_filename_mismatch")
    if any(part in {".", ".."} for path in (table_path, receipt_path) for part in path.parts):
        raise AdditiveRelationError("additive_accepted_artifact_path_alias_refused")
    if table_path.parent.absolute() != receipt_path.parent.absolute():
        raise AdditiveRelationError("additive_accepted_artifact_path_containment_mismatch")
    root = table_path.parent
    _reject_symlink_ancestors(root, field="additive_accepted_artifact_root")
    try:
        root_stat = os.lstat(root)
    except OSError as error:
        raise AdditiveRelationError("additive_accepted_artifact_root_missing") from error
    if stat.S_ISLNK(root_stat.st_mode) or not stat.S_ISDIR(root_stat.st_mode):
        raise AdditiveRelationError("additive_accepted_artifact_root_not_directory")
    entries = _artifact_entries(root)
    if set(entries) != {ADDITIVE_RELATION_FILENAME, ADDITIVE_RECEIPT_FILENAME}:
        raise AdditiveRelationError("additive_accepted_artifact_output_closure_mismatch")
    for name, observed in entries.items():
        if stat.S_ISLNK(observed.st_mode) or not stat.S_ISREG(observed.st_mode):
            raise AdditiveRelationError(f"additive_accepted_{name}_not_regular_file")
        if observed.st_nlink != 1:
            raise AdditiveRelationError(f"additive_accepted_{name}_hardlink_refused")
    receipt_bytes, _, _ = read_regular_file_fd(
        receipt_path,
        expected_sha256=receipt_sha256,
        field="additive_accepted_receipt",
        require_single_link=True,
    )
    table_bytes, _, _ = read_regular_file_fd(
        table_path,
        expected_sha256=table_sha256,
        field="additive_accepted_table",
        require_single_link=True,
    )
    after_entries = _artifact_entries(root)
    if (
        set(after_entries) != set(entries)
        or any(_identity(after_entries[name]) != _identity(entries[name]) for name in entries)
        or _identity(os.lstat(root)) != _identity(root_stat)
    ):
        raise AdditiveRelationError("additive_accepted_artifact_closure_identity_drift")
    try:
        receipt = json.loads(receipt_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AdditiveRelationError("additive_accepted_receipt_invalid_json") from error
    required_receipt = {
        "schema_version",
        "status",
        "producer_id",
        "accepted_set_policy_id",
        "authority",
        "relations",
        "identity_sha256",
        "outputs",
    }
    if not isinstance(receipt, dict) or set(receipt) != required_receipt:
        raise AdditiveRelationError("additive_accepted_receipt_schema_mismatch")
    if (
        receipt["schema_version"] != ADDITIVE_RECEIPT_SCHEMA
        or receipt["status"] != "complete"
        or receipt["producer_id"] != ADDITIVE_PRODUCER_ID
        or receipt["accepted_set_policy_id"] != ADDITIVE_ACCEPTED_POLICY
        or receipt["authority"] is not False
        or receipt["outputs"] != {ADDITIVE_RELATION_FILENAME: table_sha256}
    ):
        raise AdditiveRelationError("additive_accepted_receipt_policy_authority_or_output_mismatch")
    validate_sha256(receipt["identity_sha256"], field="identity_sha256")
    try:
        parquet = pq.ParquetFile(pa.BufferReader(table_bytes))
        schema = parquet.schema_arrow
        rows = pq.read_table(pa.BufferReader(table_bytes)).to_pylist()
    except (OSError, pa.ArrowException) as error:
        raise AdditiveRelationError("additive_accepted_relation_table_invalid_parquet") from error
    if schema != ADDITIVE_ACCEPTED_RELATIONS_SCHEMA:
        raise AdditiveRelationError("additive_accepted_relation_table_schema_mismatch")
    validate_relation_rows(rows, receipt)
    return rows, receipt


def validate_source_photo_path(row: dict[str, Any], legacy_roots: dict[str, Path]) -> Path:
    """Derive and validate the one exact catalog-bound source path without opening it."""
    root = legacy_roots.get(row["logical_root_id"])
    if root is None:
        raise AdditiveRelationError("additive_source_logical_root_unconfigured")
    try:
        raw_relative = relative_path_bytes(row["relative_path"], row["path_bytes_b64"])
    except (TypeError, ValueError) as error:
        raise AdditiveRelationError(str(error)) from error
    if row["path_bytes_b64"] is not None:
        raise AdditiveRelationError("non_utf8_additive_source_path_requires_specialized_opener")
    try:
        relative_text = raw_relative.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise AdditiveRelationError(
            "non_utf8_additive_source_path_requires_specialized_opener"
        ) from error
    root_text = os.fspath(root)
    root_components = root_text.split("/")
    if (
        not root_text.startswith("/")
        or "\x00" in root_text
        or (root_text != "/" and root_text.endswith("/"))
        or any(component in {"", ".", ".."} for component in root_components[1:])
    ):
        raise AdditiveRelationError("additive_source_root_noncanonical_lexical_spelling")
    expected_text = f"/{relative_text}" if root_text == "/" else f"{root_text}/{relative_text}"
    manifested_text = row["photo_path"]
    if not isinstance(manifested_text, str) or manifested_text != expected_text:
        raise AdditiveRelationError("additive_source_photo_lexical_path_mismatch")
    expected = Path(expected_text)
    manifested = Path(manifested_text)
    _reject_symlink_ancestors(expected, field="additive_source_photo_path")
    try:
        resolved_root = root.resolve(strict=True)
        resolved_expected = expected.resolve(strict=True)
        resolved_manifested = manifested.resolve(strict=True)
        resolved_expected.relative_to(resolved_root)
    except (OSError, ValueError) as error:
        raise AdditiveRelationError("additive_source_photo_resolved_path_mismatch") from error
    if resolved_manifested != resolved_expected:
        raise AdditiveRelationError("additive_source_photo_resolved_path_mismatch")
    expected_location = file_location_id(
        row["source_snapshot_id"], row["logical_root_id"], raw_relative
    )
    if row["photo_file_location_id"] != expected_location:
        raise AdditiveRelationError("photo_file_location_id_derivation_mismatch")
    return expected
