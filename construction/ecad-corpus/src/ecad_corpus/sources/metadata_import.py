"""Import known source-native catalogs into flattened, crosswalked Stage 1 tables."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.schema import derive_id, escape_relative_path, validate_relative_path_bytes
from ecad_corpus.storage import (
    atomic_write_bytes,
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

SOURCE_METADATA_SCHEMA_VERSION = "ecad-corpus.source-metadata/v1"
SOURCE_METADATA_IMPORT_VERSION = "2"


@dataclass(frozen=True, slots=True)
class AcceptedCatalog:
    logical_root_id: str
    records_parquet: Path


@dataclass(frozen=True, slots=True)
class SourceMetadataImportSummary:
    fingerprint: str
    directory: Path
    source_count: int
    record_count: int
    claim_count: int
    matched_claim_count: int
    issue_count: int


_SCHEMAS = {
    "sources": pa.schema(
        [
            pa.field("source_id", pa.string(), False),
            pa.field("snapshot_id", pa.string(), False),
            pa.field("logical_root_id", pa.string(), False),
            pa.field("native_source_id", pa.string(), False),
            pa.field("metadata_json", pa.string(), False),
        ]
    ),
    "source_records": pa.schema(
        [
            pa.field("source_record_id", pa.string(), False),
            pa.field("snapshot_id", pa.string(), False),
            pa.field("source_id", pa.string(), False),
            pa.field("logical_root_id", pa.string(), False),
            pa.field("record_kind", pa.string(), False),
            pa.field("native_record_id", pa.string(), False),
            pa.field("title", pa.string()),
            pa.field("source_url", pa.string()),
            pa.field("native_payload_json", pa.string(), False),
        ]
    ),
    "source_record_relations": pa.schema(
        [
            pa.field("source_record_relation_id", pa.string(), False),
            pa.field("from_source_record_id", pa.string(), False),
            pa.field("to_source_record_id", pa.string(), False),
            pa.field("relation_type", pa.string(), False),
        ]
    ),
    "file_claims": pa.schema(
        [
            pa.field("file_claim_id", pa.string(), False),
            pa.field("source_record_id", pa.string(), False),
            pa.field("logical_root_id", pa.string(), False),
            pa.field("relative_path", pa.string(), False),
            pa.field("claim_role", pa.string(), False),
            pa.field("file_location_id", pa.string()),
            pa.field("match_status", pa.string(), False),
        ]
    ),
    "source_metadata_issues": pa.schema(
        [
            pa.field("source_metadata_issue_id", pa.string(), False),
            pa.field("source_record_id", pa.string(), False),
            pa.field("logical_root_id", pa.string(), False),
            pa.field("claimed_path", pa.string()),
            pa.field("reason_code", pa.string(), False),
            pa.field("detail", pa.string(), False),
        ]
    ),
}


def import_source_metadata(
    *,
    snapshot_id: str,
    hardware_root: Path,
    oshwa_root: Path,
    accepted_catalogs: Iterable[AcceptedCatalog],
    output_root: Path,
) -> SourceMetadataImportSummary:
    """Import the 23-style hardware catalogs and OSHWA project/repo/tree indexes."""

    documents = tuple(sorted(hardware_root.glob("*/catalog.json"))) + tuple(
        oshwa_root / name for name in ("oshwa.json", "repos.json", "trees.json")
    )
    if any(not path.is_file() for path in documents):
        raise ValueError("one or more required source metadata documents are missing")
    catalogs = tuple(accepted_catalogs)
    locations, catalog_inputs = _load_locations(catalogs)
    document_inputs = [(str(path), _sha256_file(path)) for path in documents]
    fingerprint = _fingerprint(
        {
            "snapshot_id": snapshot_id,
            "implementation_version": SOURCE_METADATA_IMPORT_VERSION,
            "documents": document_inputs,
            "catalogs": catalog_inputs,
        }
    )
    final = output_root / "source_metadata" / fingerprint
    if final.exists():
        return _summary_from_manifest(final)

    sources: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    relations: dict[str, dict[str, Any]] = {}
    claims: dict[str, dict[str, Any]] = {}
    issues: dict[str, dict[str, Any]] = {}
    project_by_uid: dict[str, list[str]] = {}
    repository_by_key: dict[tuple[str, str], list[str]] = {}
    record_occurrences: Counter[tuple[str, str, str, str]] = Counter()

    for path in sorted(hardware_root.glob("*/catalog.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        native_source = str(document.get("source") or path.parent.name)
        source_id = _id("source", snapshot_id, "legacy_hw", native_source)
        metadata = {key: value for key, value in document.items() if key != "designs"}
        sources[source_id] = _source_row(
            source_id, snapshot_id, "legacy_hw", native_source, metadata
        )
        for index, design in enumerate(document.get("designs") or []):
            if not isinstance(design, dict):
                continue
            native_id = str(design.get("id") or f"index-{index}")
            record_id = _native_record_id(
                snapshot_id,
                source_id,
                "design",
                native_id,
                design,
                record_occurrences,
            )
            records[record_id] = _record_row(
                record_id,
                snapshot_id,
                source_id,
                "legacy_hw",
                "design",
                native_id,
                design.get("title"),
                design.get("url"),
                design,
            )
            for raw_path, role in _walk_local_paths(design):
                _add_claim(
                    claims,
                    issues,
                    snapshot_id=snapshot_id,
                    record_id=record_id,
                    logical_root_id="legacy_hw",
                    raw_claim=raw_path,
                    role=role,
                    locations=locations["legacy_hw"],
                )

    oshwa_projects = json.loads((oshwa_root / "oshwa.json").read_text(encoding="utf-8"))
    oshwa_source = _id("source", snapshot_id, "legacy_oshwa", "oshwa_registry")
    sources[oshwa_source] = _source_row(
        oshwa_source, snapshot_id, "legacy_oshwa", "oshwa_registry", {}
    )
    for index, project in enumerate(oshwa_projects):
        uid = str(project.get("oshwaUid") or f"index-{index}")
        record_id = _native_record_id(
            snapshot_id,
            oshwa_source,
            "oshwa_project",
            uid,
            project,
            record_occurrences,
        )
        project_by_uid.setdefault(uid, []).append(record_id)
        records[record_id] = _record_row(
            record_id,
            snapshot_id,
            oshwa_source,
            "legacy_oshwa",
            "oshwa_project",
            uid,
            project.get("projectName"),
            project.get("projectWebsite"),
            project,
        )

    github_source = _id("source", snapshot_id, "legacy_oshwa", "github_repositories")
    sources[github_source] = _source_row(
        github_source, snapshot_id, "legacy_oshwa", "github_repositories", {}
    )
    repositories = json.loads((oshwa_root / "repos.json").read_text(encoding="utf-8"))
    for repo in repositories:
        owner, name = str(repo["owner"]), str(repo["repo"])
        native_id = f"{owner}/{name}"
        record_id = _native_record_id(
            snapshot_id,
            github_source,
            "repository",
            native_id,
            repo,
            record_occurrences,
        )
        repository_by_key.setdefault((owner, name), []).append(record_id)
        records[record_id] = _record_row(
            record_id,
            snapshot_id,
            github_source,
            "legacy_oshwa",
            "repository",
            native_id,
            native_id,
            f"https://github.com/{native_id}",
            repo,
        )

    trees = json.loads((oshwa_root / "trees.json").read_text(encoding="utf-8"))
    for tree in trees:
        owner, name = str(tree["owner"]), str(tree["repo"])
        native_id = f"{owner}/{name}"
        tree_id = _native_record_id(
            snapshot_id,
            github_source,
            "repository_tree",
            native_id,
            tree,
            record_occurrences,
        )
        records[tree_id] = _record_row(
            tree_id,
            snapshot_id,
            github_source,
            "legacy_oshwa",
            "repository_tree",
            native_id,
            native_id,
            f"https://github.com/{native_id}",
            tree,
        )
        for repository_id in repository_by_key.get((owner, name), []):
            _add_relation(relations, tree_id, repository_id, "describes_repository")
        uid = tree.get("oshwa_uid")
        for project_id in project_by_uid.get(str(uid), []) if uid else []:
            _add_relation(relations, tree_id, project_id, "associated_oshwa_project")
        for raw_path, role in _tree_paths(tree):
            _add_claim(
                claims,
                issues,
                snapshot_id=snapshot_id,
                record_id=tree_id,
                logical_root_id="legacy_oshwa",
                raw_claim=f"{owner}/{name}/{raw_path}",
                role=role,
                locations=locations["legacy_oshwa"],
            )

    tables = {
        "sources": tuple(sources.values()),
        "source_records": tuple(records.values()),
        "source_record_relations": tuple(relations.values()),
        "file_claims": tuple(claims.values()),
        "source_metadata_issues": tuple(issues.values()),
    }
    staging = create_staging_directory(final)
    try:
        artifacts = {}
        for name, rows in tables.items():
            ordered = sorted(rows, key=lambda row: next(iter(row.values())))
            path = staging / f"{name}.parquet"
            schema = _SCHEMAS[name].with_metadata(
                {
                    b"ecad_corpus.table_schema_version": SOURCE_METADATA_SCHEMA_VERSION.encode(),
                    b"ecad_corpus.table_name": name.encode(),
                }
            )
            pq.write_table(
                pa.Table.from_pylist(ordered, schema=schema),
                path,
                compression="zstd",
                use_dictionary=False,
                write_statistics=False,
            )
            artifacts[name] = {
                "relative_uri": path.name,
                "row_count": len(ordered),
                "content_sha256": _sha256_file(path),
            }
        matched = sum(row["match_status"] == "matched" for row in claims.values())
        manifest = {
            "schema_version": SOURCE_METADATA_SCHEMA_VERSION,
            "implementation_version": SOURCE_METADATA_IMPORT_VERSION,
            "fingerprint": fingerprint,
            "snapshot_id": snapshot_id,
            "artifacts": artifacts,
            "counts": {
                "sources": len(sources),
                "source_records": len(records),
                "source_record_relations": len(relations),
                "file_claims": len(claims),
                "matched_file_claims": matched,
                "source_metadata_issues": len(issues),
            },
            "inputs": {"documents": document_inputs, "catalogs": catalog_inputs},
        }
        atomic_write_bytes(staging / "success.json", _json_bytes(manifest))
        promote_directory(staging, final)
    except BaseException:
        discard_staging_directory(staging)
        raise
    return _summary_from_manifest(final)


def _load_locations(
    catalogs: tuple[AcceptedCatalog, ...],
) -> tuple[dict[str, dict[str, tuple[str, str]]], list[tuple[str, str]]]:
    locations: dict[str, dict[str, tuple[str, str]]] = {}
    inputs = []
    for catalog in catalogs:
        inputs.append((catalog.logical_root_id, _sha256_file(catalog.records_parquet)))
        table = pq.read_table(
            catalog.records_parquet,
            columns=["file_location_id", "relative_path", "entry_type"],
        )
        locations[catalog.logical_root_id] = {
            path: (location_id, entry_type)
            for location_id, path, entry_type in zip(
                table["file_location_id"].to_pylist(),
                table["relative_path"].to_pylist(),
                table["entry_type"].to_pylist(),
                strict=True,
            )
        }
    return locations, inputs


def _walk_local_paths(value: object, context: tuple[str, ...] = ()) -> Iterable[tuple[str, str]]:
    if isinstance(value, dict):
        for key, child in value.items():
            next_context = context + (str(key),)
            if key == "local_path" and isinstance(child, str) and child:
                yield child, ".".join(context) or "local_path"
            else:
                yield from _walk_local_paths(child, next_context)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_local_paths(child, context)


def _tree_paths(tree: Mapping[str, Any]) -> Iterable[tuple[str, str]]:
    for path in tree.get("license_files") or []:
        if isinstance(path, str) and path:
            yield path, "license_file"
    for board in tree.get("boards") or []:
        if not isinstance(board, dict):
            continue
        for key in ("board_file", "schematic_file"):
            path = board.get(key)
            if isinstance(path, str) and path:
                yield path, key
    for key, role in (("images", "image"), ("docs", "document")):
        for path in tree.get(key) or []:
            if isinstance(path, str) and path:
                yield path, role


def _add_claim(
    claims: dict[str, dict[str, Any]],
    issues: dict[str, dict[str, Any]],
    *,
    snapshot_id: str,
    record_id: str,
    logical_root_id: str,
    raw_claim: str,
    role: str,
    locations: Mapping[str, tuple[str, str]],
) -> None:
    try:
        raw = raw_claim.encode("utf-8")
        validate_relative_path_bytes(raw)
        display = escape_relative_path(raw)
    except (UnicodeError, ValueError) as error:
        _add_issue(
            issues, record_id, logical_root_id, raw_claim, "invalid_claimed_path", str(error)
        )
        return
    location = locations.get(display)
    if location is None:
        status, location_id = "missing", None
    elif location[1] != "file":
        status, location_id = "not_regular_file", location[0]
    else:
        status, location_id = "matched", location[0]
    claim_id = _id("file_claim", snapshot_id, record_id, role, display)
    claims[claim_id] = {
        "file_claim_id": claim_id,
        "source_record_id": record_id,
        "logical_root_id": logical_root_id,
        "relative_path": display,
        "claim_role": role,
        "file_location_id": location_id,
        "match_status": status,
    }
    if status != "matched":
        _add_issue(issues, record_id, logical_root_id, display, f"claimed_path_{status}", role)


def _add_issue(
    issues: dict[str, dict[str, Any]],
    record_id: str,
    root_id: str,
    path: str | None,
    reason: str,
    detail: str,
) -> None:
    issue_id = _id("source_metadata_issue", record_id, reason, path or "")
    issues[issue_id] = {
        "source_metadata_issue_id": issue_id,
        "source_record_id": record_id,
        "logical_root_id": root_id,
        "claimed_path": path,
        "reason_code": reason,
        "detail": detail,
    }


def _add_relation(
    relations: dict[str, dict[str, Any]], source: str, target: str, kind: str
) -> None:
    relation_id = _id("source_record_relation", source, target, kind)
    relations[relation_id] = {
        "source_record_relation_id": relation_id,
        "from_source_record_id": source,
        "to_source_record_id": target,
        "relation_type": kind,
    }


def _source_row(
    source_id: str, snapshot: str, root: str, native: str, metadata: object
) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "snapshot_id": snapshot,
        "logical_root_id": root,
        "native_source_id": native,
        "metadata_json": _json_text(metadata),
    }


def _record_row(
    record_id: str,
    snapshot: str,
    source_id: str,
    root: str,
    kind: str,
    native_id: str,
    title: object,
    url: object,
    payload: object,
) -> dict[str, Any]:
    return {
        "source_record_id": record_id,
        "snapshot_id": snapshot,
        "source_id": source_id,
        "logical_root_id": root,
        "record_kind": kind,
        "native_record_id": native_id,
        "title": title if isinstance(title, str) else None,
        "source_url": url if isinstance(url, str) else None,
        "native_payload_json": _json_text(payload),
    }


def _native_record_id(
    snapshot_id: str,
    source_id: str,
    kind: str,
    native_id: str,
    payload: object,
    occurrences: Counter[tuple[str, str, str, str]],
) -> str:
    payload_fingerprint = hashlib.sha256(_json_bytes(payload)).hexdigest()
    key = (source_id, kind, native_id, payload_fingerprint)
    ordinal = occurrences[key]
    occurrences[key] += 1
    return _id(
        "source_record",
        snapshot_id,
        source_id,
        kind,
        native_id,
        payload_fingerprint,
        str(ordinal),
    )


def _id(namespace: str, *parts: str) -> str:
    return derive_id(namespace, *(part.encode("utf-8") for part in parts))


def _json_text(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def _json_bytes(value: object) -> bytes:
    return _json_text(value).encode("utf-8")


def _fingerprint(value: object) -> str:
    return hashlib.sha256(
        b"ecad-corpus.source-metadata-import/v1\0" + _json_bytes(value)
    ).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _summary_from_manifest(directory: Path) -> SourceMetadataImportSummary:
    value = json.loads((directory / "success.json").read_text(encoding="utf-8"))
    counts = value["counts"]
    return SourceMetadataImportSummary(
        value["fingerprint"],
        directory,
        counts["sources"],
        counts["source_records"],
        counts["file_claims"],
        counts["matched_file_claims"],
        counts["source_metadata_issues"],
    )


__all__ = [
    "AcceptedCatalog",
    "SOURCE_METADATA_IMPORT_VERSION",
    "SOURCE_METADATA_SCHEMA_VERSION",
    "SourceMetadataImportSummary",
    "import_source_metadata",
]
