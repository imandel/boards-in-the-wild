"""Freeze canonical normalized board objects and F/B subjects for unified matching."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "unified-normalized-subject-snapshot/v1"
_EFFECTIVE = {"validated", "materialized"}
_OUTLINE_PRIORITY = {"validated": 0, "synthetic": 1, "missing": 2, "unknown": 3, "unusable": 4}
_REGION_PRIORITY = {"validated": 0, "synthetic": 1, "not_assessed": 2, "none": 3}
_RENDER_PRIORITY = {"validated": 0, "not_attempted": 1, "failed": 2, "invalid": 3}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _stable_id(prefix: str, *parts: str) -> str:
    return prefix + hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:24]


def _best(values: set[str], priority: dict[str, int], default: str) -> str:
    return min(values or {default}, key=lambda value: (priority.get(value, 999), value))


def _safe_path(root: Path, relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or not pure.parts or ".." in pure.parts:
        raise ValueError(f"unsafe artifact-relative path: {relative!r}")
    return root.joinpath(*pure.parts)


def _verified_release_tables(release_plan_dir: Path) -> dict[str, Path]:
    success_path = release_plan_dir / "success.json"
    success = json.loads(success_path.read_text(encoding="utf-8"))
    required = (
        "board_candidates.parquet",
        "normalized_objects.parquet",
        "source_record_scope.parquet",
        "project_groups.parquet",
    )
    tables = {}
    for name in required:
        path = release_plan_dir / name
        expected = success["artifact_checksums"].get(name)
        if not expected or sha256_file(path) != expected:
            raise ValueError(f"release-plan artifact checksum mismatch: {path}")
        tables[name] = path
    summary_path = release_plan_dir / "summary.json"
    if sha256_file(summary_path) != success["artifact_checksums"]["summary.json"]:
        raise ValueError("release-plan summary checksum mismatch")
    tables["success.json"] = success_path
    tables["summary.json"] = summary_path
    return tables


def _request(
    *,
    tables: dict[str, Path],
    normalization_attempts_path: Path,
    artifact_roots: dict[str, Path],
    object_store_root: Path,
) -> dict[str, Any]:
    inputs = {
        name: sha256_file(path)
        for name, path in sorted(tables.items())
        if name.endswith((".parquet", ".json"))
    }
    inputs["normalization_attempts.parquet"] = sha256_file(normalization_attempts_path)
    identity = {
        "version": VERSION,
        "inputs": inputs,
        "artifact_roots": {key: str(value) for key, value in sorted(artifact_roots.items())},
        "object_store_root": str(object_store_root),
    }
    identity["request_fingerprint"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return identity


def _completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    success_path = output_dir / "success.json"
    summary_path = output_dir / "summary.json"
    if not success_path.is_file() or not summary_path.is_file():
        raise FileExistsError(f"incomplete output exists: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if sha256_file(summary_path) != success["summary_sha256"]:
        raise ValueError("completed subject snapshot summary checksum mismatch")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("request_fingerprint") != fingerprint:
        raise FileExistsError(f"completed output has different inputs: {output_dir}")
    for name, key in (
        ("objects.parquet", "objects_sha256"),
        ("aliases.parquet", "aliases_sha256"),
        ("subjects.parquet", "subjects_sha256"),
    ):
        if sha256_file(output_dir / name) != success[key]:
            raise ValueError(f"completed subject snapshot checksum mismatch: {name}")
    return success


def build(
    *,
    release_plan_dir: Path,
    normalization_attempts_path: Path,
    artifact_roots: dict[str, Path],
    object_store_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    tables = _verified_release_tables(release_plan_dir)
    request = _request(
        tables=tables,
        normalization_attempts_path=normalization_attempts_path,
        artifact_roots=artifact_roots,
        object_store_root=object_store_root,
    )
    if output_dir.exists():
        return _completed(output_dir, request["request_fingerprint"])

    attempts = {
        str(row["content_sha256"]): row
        for row in pq.read_table(normalization_attempts_path).to_pylist()
    }
    board_candidates = [
        row
        for row in pq.read_table(tables["board_candidates.parquet"]).to_pylist()
        if row["effective_status"] in _EFFECTIVE
    ]
    normalized_objects = pq.read_table(tables["normalized_objects.parquet"]).to_pylist()
    objects_by_sha = {str(row["normalized_sha256"]): row for row in normalized_objects}
    if len(objects_by_sha) != len(normalized_objects):
        raise ValueError("release plan has duplicate normalized object hashes")

    aliases_by_object: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    aliases = []
    for candidate in board_candidates:
        normalized_sha = str(candidate["normalized_sha256"])
        if normalized_sha not in objects_by_sha:
            raise ValueError(f"candidate lacks normalized object: {normalized_sha}")
        content_sha = str(candidate["content_sha256"])
        attempt = attempts.get(content_sha)
        if attempt is None or attempt["effective_status"] not in _EFFECTIVE:
            raise ValueError(f"effective candidate lacks normalization attempt: {content_sha}")
        object_id = _stable_id("normalized_object_", normalized_sha)
        alias = {
            "alias_id": _stable_id(
                "normalized_alias_", object_id, str(candidate["file_location_id"])
            ),
            "normalized_object_id": object_id,
            "normalized_sha256": normalized_sha,
            "file_location_id": str(candidate["file_location_id"]),
            "logical_root_id": str(candidate["logical_root_id"]),
            "relative_path": str(candidate["relative_path"]),
            "raw_content_sha256": content_sha,
            "probable_format": str(candidate["probable_format"] or ""),
            "legacy_candidate": bool(candidate["legacy_candidate"]),
            "effective_status": str(attempt["effective_status"]),
            "effective_reason_code": str(attempt["effective_reason_code"]),
            "effective_source": str(attempt["effective_source"]),
            "normalization_implementation": str(attempt["implementation"] or "parent"),
            "normalization_implementation_version": str(
                attempt["implementation_version"] or "normalization_baseline_v1"
            ),
            "outline_status": str(attempt["outline_status"]),
            "region_status": str(attempt["region_status"]),
            "render_status": str(attempt["render_status"]),
            "footprint_count": int(attempt["footprint_count"] or 0),
            "pad_count": int(attempt["pad_count"] or 0),
            "source_record_ids": sorted(str(value) for value in candidate["source_record_ids"]),
            "project_group_ids": sorted(str(value) for value in candidate["project_group_ids"]),
        }
        aliases.append(alias)
        aliases_by_object[normalized_sha].append(alias)

    object_rows = []
    subject_rows = []
    for normalized_sha, source in sorted(objects_by_sha.items()):
        object_aliases = aliases_by_object.get(normalized_sha, [])
        if len(object_aliases) != int(source["subject_count"]):
            raise ValueError(f"normalized object alias-count mismatch: {normalized_sha}")
        root_id = str(source["artifact_root_id"])
        root = artifact_roots.get(root_id)
        if root is None:
            raise ValueError(f"missing artifact-root mapping: {root_id}")
        source_runtime_path = _safe_path(root, str(source["artifact_relative_path"]))
        materialized_path = object_store_root / normalized_sha[:2] / normalized_sha
        # Prefer the accepted content-addressed copy when one exists (notably for encoded
        # legacy native-source paths); otherwise use the exact checksummed project artifact.
        # No decoding, discovery, or guessed fallback is allowed.
        if materialized_path.is_file():
            runtime_path = materialized_path
            runtime_source = "release_materialization"
        else:
            runtime_path = source_runtime_path
            runtime_source = "normalization_artifact"
        try:
            observed = os.lstat(runtime_path)
        except OSError as exc:
            raise ValueError(f"normalized object lstat failed: {runtime_path}: {exc}") from exc
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError(f"normalized object is not a regular file: {runtime_path}")
        if observed.st_size != int(source["size_bytes"]):
            raise ValueError(f"normalized object size mismatch: {runtime_path}")
        outline_values = {row["outline_status"] for row in object_aliases}
        region_values = {row["region_status"] for row in object_aliases}
        render_values = {row["render_status"] for row in object_aliases}
        object_id = _stable_id("normalized_object_", normalized_sha)
        outline_status = _best(outline_values, _OUTLINE_PRIORITY, "unknown")
        region_status = _best(region_values, _REGION_PRIORITY, "none")
        prior_render_status = _best(render_values, _RENDER_PRIORITY, "not_attempted")
        if outline_status == "validated":
            render_policy = "mask_silk_edge_boardfit_v1"
        elif region_status in {"validated", "synthetic"}:
            render_policy = "mask_silk_region_boardfit_v1"
        else:
            render_policy = "no_registration_render"
        object_row = {
            "normalized_object_id": object_id,
            "normalization_version_id": "normalization_v2",
            "normalized_sha256": normalized_sha,
            "normalized_size_bytes": int(source["size_bytes"]),
            "artifact_root_id": root_id,
            "artifact_relative_path": str(source["artifact_relative_path"]),
            "normalized_path_runtime": str(runtime_path),
            "materialized_object_path": str(materialized_path)
            if materialized_path.is_file()
            else "",
            "runtime_source": runtime_source,
            "normalized_input_suffix": Path(source["artifact_relative_path"]).suffix.lower(),
            "source_kind": str(source["source_kind"]),
            "upstream_verification": str(source["verification"]),
            "alias_count": len(object_aliases),
            "raw_content_sha256s": sorted({row["raw_content_sha256"] for row in object_aliases}),
            "file_location_ids": sorted({row["file_location_id"] for row in object_aliases}),
            "source_record_ids": sorted(
                {value for row in object_aliases for value in row["source_record_ids"]}
            ),
            "project_group_ids": sorted(
                {value for row in object_aliases for value in row["project_group_ids"]}
            ),
            "probable_formats": sorted(
                {row["probable_format"] for row in object_aliases if row["probable_format"]}
            ),
            "effective_statuses": sorted({row["effective_status"] for row in object_aliases}),
            "outline_statuses": sorted(outline_values),
            "region_statuses": sorted(region_values),
            "prior_render_statuses": sorted(render_values),
            "outline_status": outline_status,
            "region_status": region_status,
            "prior_render_status": prior_render_status,
            "registration_render_policy": render_policy,
            "registration_render_eligible": render_policy != "no_registration_render",
        }
        object_rows.append(object_row)
        for side in ("F", "B"):
            subject_rows.append(
                {
                    "normalized_subject_id": f"{object_id}:{side}",
                    "normalized_object_id": object_id,
                    "normalized_sha256": normalized_sha,
                    "side": side,
                    "normalized_path_runtime": str(runtime_path),
                    "normalized_input_suffix": object_row["normalized_input_suffix"],
                    "registration_render_policy": render_policy,
                    "registration_render_eligible": render_policy != "no_registration_render",
                    "outline_status": outline_status,
                    "region_status": region_status,
                    "project_group_ids": object_row["project_group_ids"],
                    "raw_content_sha256s": object_row["raw_content_sha256s"],
                }
            )

    aliases.sort(key=lambda row: row["alias_id"])
    object_rows.sort(key=lambda row: row["normalized_object_id"])
    subject_rows.sort(key=lambda row: row["normalized_subject_id"])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    objects_path = stage / "objects.parquet"
    aliases_path = stage / "aliases.parquet"
    subjects_path = stage / "subjects.parquet"
    pq.write_table(pa.Table.from_pylist(object_rows), objects_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(aliases), aliases_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(subject_rows), subjects_path, compression="zstd")
    summary = {
        "schema_version": VERSION,
        "normalization_version_id": "normalization_v2",
        "normalized_objects": len(object_rows),
        "aliases": len(aliases),
        "side_subjects": len(subject_rows),
        "render_eligible_objects": sum(row["registration_render_eligible"] for row in object_rows),
        "render_blocked_objects": sum(
            not row["registration_render_eligible"] for row in object_rows
        ),
        "render_policy_counts": dict(
            sorted(Counter(row["registration_render_policy"] for row in object_rows).items())
        ),
        "outline_status_counts": dict(
            sorted(Counter(row["outline_status"] for row in object_rows).items())
        ),
        "region_status_counts": dict(
            sorted(Counter(row["region_status"] for row in object_rows).items())
        ),
        "artifact_root_counts": dict(
            sorted(Counter(row["artifact_root_id"] for row in object_rows).items())
        ),
        "runtime_source_counts": dict(
            sorted(Counter(row["runtime_source"] for row in object_rows).items())
        ),
        "request_fingerprint": request["request_fingerprint"],
        "inputs": request["inputs"],
        "artifact_roots": request["artifact_roots"],
        "object_store_root": request["object_store_root"],
        "safety": {
            "legacy_directories_enumerated": False,
            "legacy_source_content_read": False,
            "release_materialized_object_lstat_only": True,
            "source_writes": False,
        },
    }
    summary_path = stage / "summary.json"
    _write_json(summary_path, summary)
    success = {
        "schema_version": "unified-normalized-subject-snapshot-success/v1",
        "objects_sha256": sha256_file(objects_path),
        "aliases_sha256": sha256_file(aliases_path),
        "subjects_sha256": sha256_file(subjects_path),
        "summary_sha256": sha256_file(summary_path),
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def _parse_roots(values: list[str]) -> dict[str, Path]:
    return {key: Path(path) for key, path in (value.split("=", 1) for value in values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-plan-dir", type=Path, required=True)
    parser.add_argument("--normalization-attempts", type=Path, required=True)
    parser.add_argument("--artifact-root", action="append", required=True, metavar="ID=PATH")
    parser.add_argument("--object-store-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                release_plan_dir=args.release_plan_dir,
                normalization_attempts_path=args.normalization_attempts,
                artifact_roots=_parse_roots(args.artifact_root),
                object_store_root=args.object_store_root,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
