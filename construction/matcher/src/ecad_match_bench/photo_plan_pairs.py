"""Translate a reconciled Stage 5 photo plan into deterministic Stage 6 pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.photo_plan_preflight import PLAN_VERSION

SCHEMA_VERSION = "stage5-stage6-pair-manifest/v2"
PAIR_ID_VERSION = "plan-pair-v2"
_REQUIRED_SUBJECT_COLUMNS = {
    "normalized_board_id",
    "side",
    "board_group_id",
    "board_side_group_id",
    "candidate_count",
    "required_for_matching",
    "normalized_board_path",
    "cad_asset_id",
    "canonical_format",
    "registration_recipe",
    "registration_render_path",
    "registration_render_sha256",
    "registration_render_origin",
    "registration_status",
}
_REQUIRED_FILE_COLUMNS = {
    "file_location_id",
    "source_snapshot_id",
    "logical_root_id",
    "relative_path",
    "path_bytes_b64",
    "absolute_path_runtime",
    "catalog_size_bytes",
    "catalog_mtime_ns",
    "catalog_content_sha256",
    "content_media_sha256_768",
    "legacy_file_id",
    "status",
}


class TranslationBlockedError(ValueError):
    """Raised when preflight evidence cannot support a complete pair manifest."""


def _require_columns(path: Path, required: set[str]) -> None:
    available = set(pq.read_schema(path).names)
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def plan_pair_id(
    *,
    normalized_board_id: str,
    side: str,
    render_variant: str,
    registration_render_sha256: str,
    photo_file_location_id: str,
) -> str:
    fields = (
        PAIR_ID_VERSION,
        normalized_board_id,
        side,
        render_variant,
        registration_render_sha256,
        photo_file_location_id,
    )
    return "plan_pair_" + hashlib.sha256("\0".join(fields).encode("utf-8")).hexdigest()[:24]


def _tier(score: float) -> str:
    if score < 25:
        return "accepted_below_25"
    if score < 75:
        return "accepted_25_75"
    if score < 150:
        return "accepted_75_150"
    return "accepted_150_plus"


def media_quality_score_v1(*, photo_path: str, catalog_size_bytes: int) -> float:
    path = photo_path.lower()
    name = Path(path).name
    score = math.log1p(catalog_size_bytes)
    if "/_product_images/" in path:
        score += 6.0
    if any(token in name for token in ("feature", "product", "hero")):
        score += 4.0
    if any(token in name for token in ("front", "back", "top", "bottom")):
        score += 2.0
    if any(token in name for token in ("schematic", "diagram", "hookup_guide")):
        score -= 5.0
    return score


def media_quality_score_v2(
    *,
    catalog_size_bytes: int,
    predicted_route: str,
    sam_max_score: float,
    design_promiscuous_3plus: bool,
) -> float:
    return (
        math.log1p(catalog_size_bytes)
        + 6.0 * (predicted_route == "PRIMARY")
        + 4.0 * sam_max_score
        - 5.0 * design_promiscuous_3plus
    )


def _legacy_index(path: Path) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    required = {
        "match_candidate_id",
        "photo_file_id",
        "normalized_board_id",
        "side",
        "design_id",
        "score",
    }
    _require_columns(path, required)
    rows = pq.read_table(path, columns=sorted(required)).to_pylist()
    grouped: defaultdict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["normalized_board_id"]),
                str(row["side"]),
                str(row["photo_file_id"]),
            )
        ].append(row)
    for values in grouped.values():
        values.sort(key=lambda row: (-float(row["score"]), str(row["match_candidate_id"])))
    return dict(grouped)


def _read_preflight_summary(preflight_dir: Path) -> dict[str, Any]:
    success_path = preflight_dir / "success.json"
    summary_path = preflight_dir / "summary.json"
    if not success_path.is_file() or not summary_path.is_file():
        raise ValueError(f"preflight output is incomplete: {preflight_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if sha256_file(summary_path) != success["summary_sha256"]:
        raise ValueError("preflight summary checksum mismatch")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for name, key in (
        ("subjects.parquet", "subjects_sha256"),
        ("input_files.parquet", "input_files_sha256"),
        ("evaluation_subjects.parquet", "evaluation_subjects_sha256"),
    ):
        if sha256_file(preflight_dir / name) != success[key]:
            raise ValueError(f"preflight artifact checksum mismatch: {name}")
    return summary


def readiness(preflight_dir: Path) -> dict[str, Any]:
    summary = _read_preflight_summary(preflight_dir)
    subjects_path = preflight_dir / "subjects.parquet"
    files_path = preflight_dir / "input_files.parquet"
    _require_columns(subjects_path, _REQUIRED_SUBJECT_COLUMNS)
    _require_columns(files_path, _REQUIRED_FILE_COLUMNS)
    subjects = pq.read_table(subjects_path).to_pylist()
    files = pq.read_table(files_path, columns=["status", "reason_code"]).to_pylist()
    blocked = Counter(
        row["registration_status"]
        for row in subjects
        if row["required_for_matching"] and not row["registration_status"].startswith("ready_")
    )
    failed_files = Counter(row["reason_code"] for row in files if row["status"] != "succeeded")
    return {
        "ready": not blocked and not failed_files and bool(summary["ready_for_translation"]),
        "blocked_subjects": sum(blocked.values()),
        "blocked_subject_reason_counts": dict(sorted(blocked.items())),
        "failed_input_files": sum(failed_files.values()),
        "failed_input_reason_counts": dict(sorted(failed_files.items())),
    }


def _translation_request(
    *,
    plan_path: Path,
    artifact_manifest_path: Path,
    preflight_dir: Path,
    legacy_accepted_path: Path,
) -> dict[str, Any]:
    inputs = {
        "plan_sha256": sha256_file(plan_path),
        "artifact_manifest_sha256": sha256_file(artifact_manifest_path),
        "preflight_success_sha256": sha256_file(preflight_dir / "success.json"),
        "preflight_subjects_sha256": sha256_file(preflight_dir / "subjects.parquet"),
        "preflight_input_files_sha256": sha256_file(preflight_dir / "input_files.parquet"),
        "legacy_accepted_sha256": sha256_file(legacy_accepted_path),
    }
    identity = {"schema_version": SCHEMA_VERSION, "inputs": inputs}
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {**identity, "request_fingerprint": fingerprint}


def _completed_result(output_dir: Path, request_fingerprint: str) -> dict[str, Any]:
    success_path = output_dir / "success.json"
    summary_path = output_dir / "summary.json"
    if not success_path.is_file() or not summary_path.is_file():
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if sha256_file(summary_path) != success["summary_sha256"]:
        raise ValueError(f"completed output summary checksum mismatch: {output_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("request_fingerprint") != request_fingerprint:
        raise FileExistsError(f"completed output belongs to different inputs: {output_dir}")
    for name, key in (
        ("pairs.parquet", "pairs_sha256"),
        ("input_files.parquet", "input_files_sha256"),
        ("subjects.parquet", "subjects_sha256"),
    ):
        if sha256_file(output_dir / name) != success[key]:
            raise ValueError(f"completed output checksum mismatch: {output_dir / name}")
    return success


def build(
    *,
    plan_path: Path,
    artifact_manifest_path: Path,
    preflight_dir: Path,
    legacy_accepted_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build a complete pair manifest or refuse before writing partial output."""

    plan_manifest = json.loads(artifact_manifest_path.read_text(encoding="utf-8"))
    expected_plan = plan_manifest["outputs"][plan_path.name]
    plan_sha256 = sha256_file(plan_path)
    if plan_sha256 != expected_plan["sha256"]:
        raise ValueError("plan checksum does not match artifact manifest")
    if pq.ParquetFile(plan_path).metadata.num_rows != int(expected_plan["rows"]):
        raise ValueError("plan row count does not match artifact manifest")
    preflight_summary = _read_preflight_summary(preflight_dir)
    if preflight_summary["inputs"]["plan_sha256"] != plan_sha256:
        raise ValueError("preflight and translator plan checksums differ")
    if preflight_summary["plan_config_fingerprint"] != plan_manifest["config_fingerprint"]:
        raise ValueError("preflight and translator config fingerprints differ")
    request = _translation_request(
        plan_path=plan_path,
        artifact_manifest_path=artifact_manifest_path,
        preflight_dir=preflight_dir,
        legacy_accepted_path=legacy_accepted_path,
    )
    if output_dir.exists():
        return _completed_result(output_dir, request["request_fingerprint"])
    state = readiness(preflight_dir)
    if not state["ready"]:
        raise TranslationBlockedError(
            "translation requires complete preflight/render coverage: "
            + json.dumps(state, sort_keys=True)
        )

    subjects_path = preflight_dir / "subjects.parquet"
    files_path = preflight_dir / "input_files.parquet"
    subjects = {
        (str(row["normalized_board_id"]), str(row["side"])): row
        for row in pq.read_table(subjects_path).to_pylist()
    }
    files = {
        str(row["file_location_id"]): row for row in pq.read_table(files_path).to_pylist()
    }
    legacy = _legacy_index(legacy_accepted_path)
    pairs: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()
    for batch in pq.ParquetFile(plan_path).iter_batches(batch_size=16_384):
        for plan in batch.to_pylist():
            key = (str(plan["normalized_board_id"]), str(plan["side"]))
            subject = subjects.get(key)
            if subject is None:
                raise ValueError(f"plan row has no reconciled subject: {key}")
            if not subject["registration_status"].startswith("ready_"):
                raise TranslationBlockedError(f"subject became unready during translation: {key}")
            location_id = str(plan["file_location_id"])
            file_row = files.get(location_id)
            if file_row is None or file_row["status"] != "succeeded":
                raise TranslationBlockedError(f"photo became unready during translation: {location_id}")
            pair_id = plan_pair_id(
                normalized_board_id=key[0],
                side=key[1],
                render_variant=str(subject["registration_recipe"]),
                registration_render_sha256=str(subject["registration_render_sha256"]),
                photo_file_location_id=location_id,
            )
            if pair_id in seen_pair_ids:
                raise ValueError(f"duplicate deterministic pair ID: {pair_id}")
            seen_pair_ids.add(pair_id)
            legacy_rows = legacy.get((key[0], key[1], str(plan["legacy_file_id"])), [])
            best_legacy = legacy_rows[0] if legacy_rows else None
            legacy_designs = sorted({str(row["design_id"]) for row in legacy_rows})
            cross_design = bool(legacy_rows) and str(plan["design_id"]) not in legacy_designs
            catalog_size = int(file_row["catalog_size_bytes"])
            pair = {
                "pair_id": pair_id,
                "pair_identity_version": PAIR_ID_VERSION,
                "board_group_id": key[0],
                "board_side_group_id": f"{key[0]}:{key[1]}",
                "normalized_board_id": key[0],
                "normalized_board_path": str(subject["normalized_board_path"]),
                "design_id": str(plan["design_id"]),
                "cad_asset_id": str(subject["cad_asset_id"]),
                "canonical_format": str(subject["canonical_format"]),
                "side": key[1],
                "render_variant": str(subject["registration_recipe"]),
                "render_path": str(subject["registration_render_path"]),
                "render_sha256": str(subject["registration_render_sha256"]),
                "render_origin": str(subject["registration_render_origin"]),
                "photo_file_id_legacy": str(plan["legacy_file_id"]),
                "photo_file_location_id": location_id,
                "photo_path": str(file_row["absolute_path_runtime"]),
                "source_snapshot_id": str(file_row["source_snapshot_id"]),
                "logical_root_id": str(file_row["logical_root_id"]),
                "relative_path": str(file_row["relative_path"]),
                "path_bytes_b64": str(file_row["path_bytes_b64"] or ""),
                "catalog_size_bytes": catalog_size,
                "catalog_mtime_ns": int(file_row["catalog_mtime_ns"]),
                "catalog_content_sha256": str(file_row["catalog_content_sha256"] or ""),
                "plan_version": PLAN_VERSION,
                "example_id": str(plan["example_id"]),
                "candidate_rank": int(plan["candidate_rank"]),
                "matcher_batch_index": int(plan["matcher_batch_index"]),
                "predicted_route": str(plan["predicted_route"]),
                "predicted_label": str(plan["predicted_label"]),
                "sam_max_score": float(plan["sam_max_score"]),
                "sam_instance_count": int(plan["sam_instance_count"]),
                "top_boxes_xyxy_normalized": plan["top_boxes_xyxy_normalized"],
                "top_box_scores": plan["top_box_scores"],
                "content_media_sha256_768": str(plan["content_media_sha256_768"]),
                "content_design_count": int(plan["content_design_count"]),
                "design_promiscuous_3plus": bool(plan["design_promiscuous_3plus"]),
                "source_dataset": str(plan["source_dataset"]),
                "source_format": str(plan["source_format"]),
                "prefilter_policy_reason": f"{PLAN_VERSION}:{plan['predicted_route']}",
                "edge_family": "design_scoped_candidate",
                "provenance_strength": 1.0,
                "selection_strata": PLAN_VERSION,
                "legacy_accepted_target": best_legacy is not None,
                "legacy_score": float(best_legacy["score"]) if best_legacy else None,
                "legacy_score_tier": _tier(float(best_legacy["score"]))
                if best_legacy
                else "plan_candidate",
                "legacy_relation_count": len(legacy_rows),
                "legacy_match_candidate_ids": [
                    str(row["match_candidate_id"]) for row in legacy_rows
                ],
                "legacy_relation_design_ids": legacy_designs,
                "legacy_cross_design_warning": cross_design,
                "reviewed_task": "",
                "review_label": "",
                "source_pair_id": "",
                "source_render_variant": "base",
                "media_quality_score_v1": media_quality_score_v1(
                    photo_path=str(file_row["absolute_path_runtime"]),
                    catalog_size_bytes=catalog_size,
                ),
                "media_quality_score_v2": media_quality_score_v2(
                    catalog_size_bytes=catalog_size,
                    predicted_route=str(plan["predicted_route"]),
                    sam_max_score=float(plan["sam_max_score"]),
                    design_promiscuous_3plus=bool(plan["design_promiscuous_3plus"]),
                ),
            }
            pairs.append(pair)

    pairs.sort(key=lambda row: row["pair_id"])
    if len(pairs) != int(expected_plan["rows"]):
        raise ValueError(f"translated pair count mismatch: {len(pairs)}/{expected_plan['rows']}")
    used_locations = {row["photo_file_location_id"] for row in pairs}
    input_files = [files[location_id] for location_id in sorted(used_locations)]
    subject_rows = sorted(subjects.values(), key=lambda row: row["board_side_group_id"])

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pairs_output = stage / "pairs.parquet"
    files_output = stage / "input_files.parquet"
    subjects_output = stage / "subjects.parquet"
    pq.write_table(pa.Table.from_pylist(pairs), pairs_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(input_files), files_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(subject_rows), subjects_output, compression="zstd")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "pair_identity_version": PAIR_ID_VERSION,
        "plan_version": PLAN_VERSION,
        "plan_config_fingerprint": str(plan_manifest["config_fingerprint"]),
        "pairs": len(pairs),
        "subjects": len(subject_rows),
        "subjects_with_candidates": sum(bool(row["required_for_matching"]) for row in subject_rows),
        "subjects_no_candidates": sum(not row["required_for_matching"] for row in subject_rows),
        "unique_photos": len(input_files),
        "pairs_by_route": dict(sorted(Counter(row["predicted_route"] for row in pairs).items())),
        "pairs_by_batch": dict(
            sorted(Counter(str(row["matcher_batch_index"]) for row in pairs).items(), key=lambda item: int(item[0]))
        ),
        "pairs_by_format": dict(sorted(Counter(row["canonical_format"] for row in pairs).items())),
        "legacy_targets": sum(row["legacy_accepted_target"] for row in pairs),
        "legacy_cross_design_warnings": sum(row["legacy_cross_design_warning"] for row in pairs),
        "media_quality_implementations": ["media_quality_score_v1", "media_quality_score_v2"],
        "media_quality_promotion_pending_calibration": True,
        "inputs": request["inputs"],
        "request_fingerprint": request["request_fingerprint"],
        "safety": {
            "legacy_source_files_opened": False,
            "directory_enumeration": False,
            "source_writes": False,
            "all_photos_preflight_succeeded": True,
            "all_candidate_subject_renders_ready": True,
        },
        "matcher_defaults": {"loma_keypoints": 4096, "profile": "windowed_profile_b"},
        "experiment_not_promoted": True,
    }
    summary_output = stage / "summary.json"
    _write_json(summary_output, summary)
    success = {
        "schema_version": "stage5-stage6-pair-manifest-success/v2",
        "pairs_sha256": sha256_file(pairs_output),
        "input_files_sha256": sha256_file(files_output),
        "subjects_sha256": sha256_file(subjects_output),
        "summary_sha256": sha256_file(summary_output),
    }
    _write_json(stage / "success.json", success)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--artifact-manifest", type=Path, required=True)
    parser.add_argument("--preflight-dir", type=Path, required=True)
    parser.add_argument("--legacy-accepted", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--readiness-only", action="store_true")
    args = parser.parse_args()
    if args.readiness_only:
        print(json.dumps(readiness(args.preflight_dir), indent=2, sort_keys=True))
        return
    print(
        json.dumps(
            build(
                plan_path=args.plan,
                artifact_manifest_path=args.artifact_manifest,
                preflight_dir=args.preflight_dir,
                legacy_accepted_path=args.legacy_accepted,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
