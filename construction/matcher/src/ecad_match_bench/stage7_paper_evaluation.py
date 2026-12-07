"""Freeze and materialize a blinded Stage 7 paper evaluation cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.stage7_pilot import (
    _as_bgr,
    _derive_geometry,
    _exact_source_path,
    _matrix_json,
    _polygon_json,
)

VERSION = "stage7-paper-evaluation/v1"
SEED = "stage7-paper-evaluation-v1"
POLICY_ID = "primary-single-populated-delta002-singleton/v1"
DEFAULT_ALLOCATIONS = {
    ("eagle", "F"): 100,
    ("eagle", "B"): 50,
    ("hw_altium", "F"): 100,
    ("hw_altium", "B"): 50,
    ("kicad", "F"): 100,
    ("kicad", "B"): 50,
    ("hw_allegro", "F"): 100,
    ("hw_allegro", "B"): 50,
}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _stable_id(prefix: str, version: str, *parts: str) -> str:
    digest = hashlib.sha256((version + "\0" + "\0".join(parts)).encode()).hexdigest()[:24]
    return f"{prefix}_{digest}"


def _hash_order(seed: str, purpose: str, *parts: str) -> str:
    return hashlib.sha256((seed + "\0" + purpose + "\0" + "\0".join(parts)).encode()).hexdigest()


def _allocation_config(allocations: dict[tuple[str, str], int]) -> list[dict[str, Any]]:
    return [
        {"source_format": source_format, "side": side, "count": count}
        for (source_format, side), count in sorted(allocations.items())
    ]


def _build_sampling_frame(
    *,
    candidates: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    crosswalk: list[dict[str, Any]],
    dispositions: list[dict[str, Any]],
    development_rows: list[dict[str, Any]],
    allocations: dict[tuple[str, str], int],
    seed: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    cluster_by_id = {str(row["stage7_instance_cluster_id"]): row for row in clusters}
    cluster_by_pair = {
        str(row["pair_id"]): str(row["stage7_instance_cluster_id"]) for row in crosswalk
    }
    disposition_by_pair = {str(row["pair_id"]): row for row in dispositions}
    candidate_by_pair = {str(row["pair_id"]): row for row in candidates}
    if len(candidate_by_pair) != len(candidates):
        raise ValueError("Stage 7 candidates contain duplicate pair IDs")

    development_pair_ids = {str(row["pair_id"]) for row in development_rows}
    development_objects = {str(row["normalized_object_id"]) for row in development_rows}
    development_photos = {str(row["photo_file_location_id"]) for row in development_rows}
    development_hints = {
        str(cluster_by_id[cluster_by_pair[pair]]["content_media_sha256_768_hint"])
        for pair in development_pair_ids
        if pair in cluster_by_pair
    }
    development_project_groups: set[str] = set()
    for pair_id in development_pair_ids:
        candidate = candidate_by_pair.get(pair_id)
        if candidate is not None:
            development_project_groups.update(
                str(value) for value in (candidate.get("project_group_ids") or [])
            )

    reason_counts: Counter[str] = Counter()
    eligible = []
    for candidate in candidates:
        pair_id = str(candidate["pair_id"])
        cluster_id = cluster_by_pair.get(pair_id)
        disposition = disposition_by_pair.get(pair_id)
        cluster = cluster_by_id.get(cluster_id or "")
        reasons = []
        if cluster is None or disposition is None:
            reasons.append("missing_stage7_cluster_or_disposition")
        else:
            if float(candidate["loma_roma_corner_delta"]) > 0.02:
                reasons.append("above_development_threshold")
            if str(candidate["predicted_route"]) != "PRIMARY":
                reasons.append("not_primary")
            if str(candidate["predicted_label"]) != "single_populated_matchable":
                reasons.append("not_single_populated_prediction")
            if int(cluster["relation_count"]) != 1:
                reasons.append("spatial_cluster_has_competing_mapping")
            if int(cluster["reviewed_relation_count"]) != 0:
                reasons.append("previously_human_reviewed_cluster")
            if str(candidate["normalized_object_id"]) in development_objects:
                reasons.append("development_normalized_object")
            if str(candidate["photo_file_location_id"]) in development_photos:
                reasons.append("development_photo_location")
            hint = str(cluster["content_media_sha256_768_hint"] or "")
            if not hint:
                reasons.append("missing_visual_identity_hint")
            elif hint in development_hints:
                reasons.append("development_visual_identity_hint")
            candidate_groups = {
                str(value) for value in (candidate.get("project_group_ids") or [])
            }
            if candidate_groups & development_project_groups:
                reasons.append("development_project_group")
        if reasons:
            reason_counts.update(reasons)
            continue
        eligible.append(
            {
                **candidate,
                "stage7_instance_cluster_id": cluster_id,
                "source_format": str(disposition["source_format"]),
                "content_media_sha256_768_hint": str(
                    cluster["content_media_sha256_768_hint"]
                ),
                "path_bytes_b64": str(cluster.get("path_bytes_b64") or ""),
            }
        )

    by_visual: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_visual[str(row["content_media_sha256_768_hint"])].append(row)
    representatives = []
    for visual_id, rows in sorted(by_visual.items()):
        representatives.append(
            min(
                rows,
                key=lambda row: _hash_order(
                    seed, "visual-representative", visual_id, str(row["pair_id"])
                ),
            )
        )

    by_stratum: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in representatives:
        by_stratum[(str(row["source_format"]), str(row["side"]))].append(row)
    selected_pair_ids: set[str] = set()
    for stratum, quota in sorted(allocations.items()):
        available = by_stratum[stratum]
        if quota < 1:
            raise ValueError(f"evaluation allocation must be positive: {stratum}")
        if len(available) < quota:
            raise ValueError(
                f"evaluation stratum {stratum} has {len(available)} rows for quota {quota}"
            )
        ordered = sorted(
            available,
            key=lambda row: _hash_order(
                seed,
                "stratified-sample",
                stratum[0],
                stratum[1],
                str(row["content_media_sha256_768_hint"]),
                str(row["pair_id"]),
            ),
        )
        selected_pair_ids.update(str(row["pair_id"]) for row in ordered[:quota])

    frame = []
    selected = []
    for row in representatives:
        pair_id = str(row["pair_id"])
        stratum = (str(row["source_format"]), str(row["side"]))
        stratum_size = len(by_stratum[stratum])
        quota = int(allocations.get(stratum, 0))
        frame_row = {
            "pair_id": pair_id,
            "stage7_instance_cluster_id": row["stage7_instance_cluster_id"],
            "normalized_subject_id": row["normalized_subject_id"],
            "normalized_object_id": row["normalized_object_id"],
            "photo_file_location_id": row["photo_file_location_id"],
            "content_media_sha256_768_hint": row["content_media_sha256_768_hint"],
            "source_format": row["source_format"],
            "side": row["side"],
            "stratum_size": stratum_size,
            "stratum_quota": quota,
            "inclusion_probability": quota / stratum_size if quota else 0.0,
            "selected": pair_id in selected_pair_ids,
        }
        frame.append(frame_row)
        if pair_id in selected_pair_ids:
            selected.append(row)
    frame.sort(key=lambda row: (row["source_format"], row["side"], row["pair_id"]))
    selected.sort(key=lambda row: str(row["pair_id"]))
    if len(selected) != sum(allocations.values()):
        raise ValueError("selected evaluation cohort does not match allocations")
    for field in ("pair_id", "stage7_instance_cluster_id", "photo_file_location_id"):
        if len({str(row[field]) for row in selected}) != len(selected):
            raise ValueError(f"selected evaluation cohort is not unique by {field}")
    if len({str(row["content_media_sha256_768_hint"]) for row in selected}) != len(selected):
        raise ValueError("selected evaluation cohort repeats a visual-identity group")

    summary = {
        "candidate_relations_considered": len(candidates),
        "eligible_relations_before_visual_deduplication": len(eligible),
        "visual_identity_groups_in_sampling_frame": len(representatives),
        "visual_duplicate_relations_removed_from_frame": len(eligible) - len(representatives),
        "selected_relations": len(selected),
        "selected_by_format_side": {
            f"{key[0]}:{key[1]}": count
            for key, count in sorted(
                Counter((str(row["source_format"]), str(row["side"])) for row in selected).items()
            )
        },
        "development_exclusion_counts_nonexclusive": dict(sorted(reason_counts.items())),
        "development_pair_ids": len(development_pair_ids),
        "development_normalized_objects": len(development_objects),
        "development_photo_locations": len(development_photos),
        "development_visual_identity_hints": len(development_hints),
        "development_project_groups": len(development_project_groups),
    }
    return frame, selected, summary


def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)


def _overlay(photo: np.ndarray, render: np.ndarray, homography: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(render, cv2.COLOR_BGR2GRAY)
    warped = cv2.warpPerspective(gray, homography, (photo.shape[1], photo.shape[0]))
    alpha = np.clip(warped.astype(np.float32) / 170.0, 0, 0.72)[..., None]
    magenta = np.zeros_like(photo, dtype=np.float32)
    magenta[:] = (230, 20, 235)
    return np.clip(photo * (1 - alpha) + magenta * alpha, 0, 255).astype(np.uint8)


def _panel(image: np.ndarray, title: str, width: int = 700, height: int = 560) -> np.ndarray:
    header = 36
    fitted = _fit(image, width, height)
    panel = np.full((header + height, width, 3), 250, dtype=np.uint8)
    x = (width - fitted.shape[1]) // 2
    y = header + (height - fitted.shape[0]) // 2
    panel[y : y + fitted.shape[0], x : x + fitted.shape[1]] = fitted
    cv2.putText(
        panel,
        title,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (25, 25, 25),
        1,
        cv2.LINE_AA,
    )
    return panel


def _blinded_overview(
    photo: np.ndarray, render: np.ndarray, geometry: dict[str, Any]
) -> np.ndarray:
    context = photo.copy()
    polygon = np.rint(geometry["clipped"]).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(
        context,
        [polygon],
        True,
        (255, 0, 255),
        max(2, round(min(photo.shape[:2]) / 300)),
    )
    crop_x1, crop_y1, crop_x2, crop_y2 = geometry["crop_bbox"]
    crop = photo[crop_y1:crop_y2, crop_x1:crop_x2]
    overlay = _overlay(photo, render, geometry["homography"])
    top = np.hstack((_panel(render, "CAD reference"), _panel(context, "Candidate in context")))
    bottom = np.hstack((_panel(crop, "Candidate crop"), _panel(overlay, "Registration overlay")))
    return np.vstack((top, bottom))


def _preflight_and_hash_sources(
    rows: list[dict[str, Any]], source_roots: dict[str, Path], workers: int
) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    if workers < 1:
        raise ValueError("hash workers must be positive")
    paths = {}
    for row in rows:
        location = str(row["photo_file_location_id"])
        if location in paths:
            raise ValueError(f"evaluation sample repeats photo location: {location}")
        paths[location] = _exact_source_path(row, source_roots)

    def one(row: dict[str, Any]) -> dict[str, Any]:
        location = str(row["photo_file_location_id"])
        path = paths[location]
        observed = os.lstat(path)
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError(f"evaluation photo is not a regular file: {location}")
        if observed.st_size != int(row["catalog_size_bytes"]):
            raise ValueError(f"evaluation photo size drift: {location}")
        if observed.st_mtime_ns != int(row["catalog_mtime_ns"]):
            raise ValueError(f"evaluation photo mtime drift: {location}")
        return {
            "source_snapshot_id": str(row["source_snapshot_id"]),
            "photo_file_location_id": location,
            "logical_root_id": str(row["logical_root_id"]),
            "relative_path": str(row["relative_path"]),
            "path_bytes_b64": str(row.get("path_bytes_b64") or ""),
            "catalog_size_bytes": int(row["catalog_size_bytes"]),
            "catalog_mtime_ns": int(row["catalog_mtime_ns"]),
            "content_sha256": sha256_file(path),
            "purpose": "stage7_paper_evaluation_v1",
            "preflight_status": "catalog_stat_match_and_content_hashed",
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        evidence = list(executor.map(one, rows))
    evidence.sort(key=lambda row: row["photo_file_location_id"])
    return paths, evidence


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request_path = output_dir / "request.json"
    success_path = output_dir / "success.json"
    if not request_path.is_file() or not success_path.is_file():
        raise FileExistsError(f"incomplete Stage 7 paper evaluation exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed Stage 7 paper evaluation has another fingerprint")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success["outputs"].items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"paper evaluation output checksum mismatch: {path}")
    for row in pq.read_table(output_dir / "media_manifest.parquet").to_pylist():
        path = output_dir / str(row["relative_path"])
        if not path.is_file() or sha256_file(path) != str(row["sha256"]):
            raise ValueError(f"paper evaluation media checksum mismatch: {path}")
    return success


def run(
    *,
    stage7_candidates_path: Path,
    candidate_clusters_path: Path,
    relation_crosswalk_path: Path,
    relation_dispositions_path: Path,
    development_rows_path: Path,
    development_success_path: Path,
    freeze_plan_success_path: Path,
    review_spec_path: Path,
    guidelines_path: Path,
    source_roots: dict[str, Path],
    output_dir: Path,
    code_revision: str,
    allocations: dict[tuple[str, str], int] | None = None,
    hash_workers: int = 8,
) -> dict[str, Any]:
    allocations = dict(allocations or DEFAULT_ALLOCATIONS)
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    input_paths = {
        "stage7_candidates": stage7_candidates_path,
        "candidate_clusters": candidate_clusters_path,
        "relation_crosswalk": relation_crosswalk_path,
        "relation_dispositions": relation_dispositions_path,
        "development_rows": development_rows_path,
        "development_success": development_success_path,
        "freeze_plan_success": freeze_plan_success_path,
        "review_spec": review_spec_path,
        "guidelines": guidelines_path,
    }
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    candidates = pq.read_table(stage7_candidates_path).to_pylist()
    clusters = pq.read_table(candidate_clusters_path).to_pylist()
    crosswalk = pq.read_table(relation_crosswalk_path).to_pylist()
    dispositions = pq.read_table(relation_dispositions_path).to_pylist()
    development_rows = pq.read_table(development_rows_path).to_pylist()
    frame, selected, sampling_summary = _build_sampling_frame(
        candidates=candidates,
        clusters=clusters,
        crosswalk=crosswalk,
        dispositions=dispositions,
        development_rows=development_rows,
        allocations=allocations,
        seed=SEED,
    )
    source_paths, source_evidence = _preflight_and_hash_sources(
        selected, source_roots, hash_workers
    )
    source_content_fingerprint = hashlib.sha256(
        json.dumps(
            [
                (row["photo_file_location_id"], row["content_sha256"])
                for row in source_evidence
            ],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    config = {
        "seed": SEED,
        "policy_id": POLICY_ID,
        "policy": {
            "window_status": "primary_accepted",
            "maximum_loma_roma_corner_delta": 0.02,
            "predicted_label": "single_populated_matchable",
            "spatial_cluster_relation_count": 1,
        },
        "development_exclusions": [
            "prior pair",
            "prior normalized object",
            "prior photo location",
            "prior visual identity hint",
            "prior project group",
        ],
        "visual_deduplication": "one deterministic representative per content_media_sha256_768 hint",
        "allocations": _allocation_config(allocations),
        "source_root_ids": sorted(source_roots),
        "photo_coordinate_frame": "matcher_cv2_raw_decode_no_exif_transpose/v1",
        "reviewer_assignments": ["reviewer1", "reviewer2"],
        "blinding": "scores_routes_formats_strata_prior_decisions_hidden/v1",
        "code_revision": code_revision,
    }
    fingerprint_payload = {
        "implementation": VERSION,
        "inputs": inputs,
        "config": config,
        "source_content_fingerprint": source_content_fingerprint,
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media_dir = stage / "media"
    media_dir.mkdir(parents=True)
    media_manifest = []
    evaluation_rows = []
    for row in selected:
        pair_id = str(row["pair_id"])
        review_id = _stable_id("stage7_eval", "stage7-paper-evaluation-subject/v1", pair_id)
        photo = cv2.imread(
            str(source_paths[str(row["photo_file_location_id"])]), cv2.IMREAD_UNCHANGED
        )
        if photo is None:
            raise ValueError(f"could not decode evaluation photo: {row['photo_file_location_id']}")
        render_path = Path(str(row["render_path"]))
        observed = os.lstat(render_path)
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError(f"evaluation render is not regular: {pair_id}")
        if sha256_file(render_path) != str(row["render_sha256"]):
            raise ValueError(f"evaluation render checksum mismatch: {pair_id}")
        render = cv2.imread(str(render_path), cv2.IMREAD_UNCHANGED)
        if render is None:
            raise ValueError(f"could not decode evaluation render: {pair_id}")
        photo_bgr = _as_bgr(photo)
        render_bgr = _as_bgr(render)
        geometry = _derive_geometry(row, photo_bgr, render_bgr)
        overview = _blinded_overview(photo_bgr, render_bgr, geometry)
        relative = Path("media") / f"{review_id}.jpg"
        destination = stage / relative
        if not cv2.imwrite(str(destination), overview, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError(f"could not write evaluation media: {destination}")
        media_digest = sha256_file(destination)
        media_manifest.append(
            {
                "review_id": review_id,
                "pair_id": pair_id,
                "media_role": "blinded_overview",
                "relative_path": str(relative),
                "sha256": media_digest,
                "size_bytes": destination.stat().st_size,
            }
        )
        crop_x1, crop_y1, crop_x2, crop_y2 = geometry["crop_bbox"]
        evaluation_rows.append(
            {
                **row,
                "review_id": review_id,
                "paper_policy_id": POLICY_ID,
                "board_polygon_json": _polygon_json(geometry["clipped"]),
                "unclipped_projected_polygon_json": _polygon_json(geometry["projected"]),
                "visible_polygon_fraction": geometry["visible_fraction"],
                "photo_width": photo_bgr.shape[1],
                "photo_height": photo_bgr.shape[0],
                "crop_x": crop_x1,
                "crop_y": crop_y1,
                "crop_width": crop_x2 - crop_x1,
                "crop_height": crop_y2 - crop_y1,
                "rectified_crop_to_photo_homography_json": _matrix_json(
                    geometry["rectified_crop_to_photo"]
                ),
                "overview_uri": f"media://stage7-paper-eval/{relative.as_posix()}",
                "overview_sha256": media_digest,
            }
        )
    evaluation_rows.sort(key=lambda row: str(row["review_id"]))
    media_manifest.sort(key=lambda row: str(row["review_id"]))

    assignments = {}
    for assignment_id in ("reviewer1", "reviewer2"):
        ordered = sorted(
            evaluation_rows,
            key=lambda row: _hash_order(
                SEED, f"{assignment_id}-blinded-order", str(row["review_id"])
            ),
        )
        assignments[assignment_id] = [
            {
                "review_id": row["review_id"],
                "overview_uri": row["overview_uri"],
                "review_status": "unresolved",
                "review_order": index,
            }
            for index, row in enumerate(ordered, 1)
        ]

    pq.write_table(pa.Table.from_pylist(frame), stage / "sampling_frame.parquet", compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(evaluation_rows),
        stage / "evaluation_candidates.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(assignments["reviewer1"]),
        stage / "reviewer1_assignment.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(assignments["reviewer2"]),
        stage / "reviewer2_assignment.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(source_evidence),
        stage / "source_preflight.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(media_manifest),
        stage / "media_manifest.parquet",
        compression="zstd",
    )
    shutil.copyfile(review_spec_path, stage / "review_spec.json")
    shutil.copyfile(guidelines_path, stage / "review_guidelines.md")
    _write_json(
        stage / "policy.json",
        {
            "schema_version": "stage7-paper-evaluation-policy/v1",
            **config,
            "sampling_estimand": (
                "format-and-side-stratified precision of previously unseen, visual-group-unique "
                "candidates satisfying the frozen conservative acceptance policy"
            ),
            "primary_endpoint": (
                "correct board/revision, correct side, populated physical board instance, usable "
                "homography, and no unresolved competing spatial mapping"
            ),
            "unclear_primary_endpoint_treatment": "failure_conservative",
        },
    )
    summary = {
        "schema_version": VERSION,
        "request_fingerprint": fingerprint,
        "source_content_fingerprint": source_content_fingerprint,
        "sampling": sampling_summary,
        "selected_unique_normalized_objects": len(
            {str(row["normalized_object_id"]) for row in evaluation_rows}
        ),
        "selected_unique_project_groups": len(
            {
                str(group)
                for row in evaluation_rows
                for group in (row.get("project_group_ids") or [])
            }
        ),
        "selected_unique_source_photos": len(source_evidence),
        "selected_unique_visual_identity_hints": len(
            {str(row["content_media_sha256_768_hint"]) for row in evaluation_rows}
        ),
        "selected_by_source_root": dict(
            sorted(Counter(str(row["logical_root_id"]) for row in evaluation_rows).items())
        ),
        "selected_by_format": dict(
            sorted(Counter(str(row["source_format"]) for row in evaluation_rows).items())
        ),
        "selected_by_side": dict(
            sorted(Counter(str(row["side"]) for row in evaluation_rows).items())
        ),
        "reviewers_required": 2,
        "adjudication_required_for_disagreements": True,
        "model_outputs_hidden_from_reviewers": True,
        "legacy_directories_enumerated": False,
        "source_writes": False,
        "component_projection_included": False,
        "coco_included": False,
        "inputs": inputs,
        "config": config,
    }
    _write_json(stage / "summary.json", summary)
    report = "\n".join(
        [
            "# Stage 7 paper evaluation v1",
            "",
            f"- Frozen blinded candidates: {len(evaluation_rows):,}.",
            f"- Sampling-frame visual groups: {len(frame):,}.",
            "- Allocation: 100 front and 50 back candidates for each of four ECAD formats.",
            "- Previous Stage 6 pairs, objects, photos, visual groups, and project groups are excluded.",
            "- Two fully overlapping reviewer assignments use independent deterministic orders.",
            "- Matcher scores, routes, format, strata, and previous decisions are hidden in review rows/media.",
            "- This evaluates precision of a frozen acceptance policy; it does not estimate recall.",
            "",
        ]
    )
    (stage / "report.md").write_text(report, encoding="utf-8")
    request = {
        "schema_version": "stage7-paper-evaluation-request/v1",
        **fingerprint_payload,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)
    output_names = [
        "sampling_frame.parquet",
        "evaluation_candidates.parquet",
        "reviewer1_assignment.parquet",
        "reviewer2_assignment.parquet",
        "source_preflight.parquet",
        "media_manifest.parquet",
        "review_spec.json",
        "review_guidelines.md",
        "policy.json",
        "summary.json",
        "report.md",
        "request.json",
    ]
    outputs = {name: sha256_file(stage / name) for name in output_names}
    success = {
        "schema_version": "stage7-paper-evaluation-success/v1",
        "request_fingerprint": fingerprint,
        "source_content_fingerprint": source_content_fingerprint,
        "outputs": outputs,
        "media_files": len(media_manifest),
        "review_rows_per_assignment": len(evaluation_rows),
        "reviewer_assignments": 2,
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def _root(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source root must be LOGICAL_ROOT_ID=PATH")
    root_id, path = value.split("=", 1)
    if not root_id or not path:
        raise argparse.ArgumentTypeError("source root must be LOGICAL_ROOT_ID=PATH")
    return root_id, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage7-candidates", type=Path, required=True)
    parser.add_argument("--candidate-clusters", type=Path, required=True)
    parser.add_argument("--relation-crosswalk", type=Path, required=True)
    parser.add_argument("--relation-dispositions", type=Path, required=True)
    parser.add_argument("--development-rows", type=Path, required=True)
    parser.add_argument("--development-success", type=Path, required=True)
    parser.add_argument("--freeze-plan-success", type=Path, required=True)
    parser.add_argument("--review-spec", type=Path, required=True)
    parser.add_argument("--guidelines", type=Path, required=True)
    parser.add_argument("--source-root", action="append", type=_root, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--hash-workers", type=int, default=8)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                stage7_candidates_path=args.stage7_candidates,
                candidate_clusters_path=args.candidate_clusters,
                relation_crosswalk_path=args.relation_crosswalk,
                relation_dispositions_path=args.relation_dispositions,
                development_rows_path=args.development_rows,
                development_success_path=args.development_success,
                freeze_plan_success_path=args.freeze_plan_success,
                review_spec_path=args.review_spec,
                guidelines_path=args.guidelines,
                source_roots=dict(args.source_root),
                output_dir=args.output_dir,
                code_revision=args.code_revision,
                hash_workers=args.hash_workers,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
