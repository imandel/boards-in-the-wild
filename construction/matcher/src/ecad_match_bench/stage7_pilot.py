"""Materialize a bounded, human-adjudicated Stage 7 board-instance pilot."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import stat
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "stage7-population-instance-pilot/v2"
_GOOD = "correct_populated_board_instance"
_REJECTION = {
    "correct_identity_bare_or_unpopulated": "bare_or_unpopulated",
    "correct_identity_render_or_ecad_image": "render_or_ecad_media",
    "wrong_board_or_revision": "wrong_board_or_revision",
    "wrong_side": "wrong_side",
    "bad_homography": "bad_homography",
    "no_visible_candidate_board": "no_visible_candidate_board",
}
_UNRESOLVED = {"unclear", "correct_registration_population_unclear"}
_REOPENABLE_PHYSICAL_LABELS = {
    "single_populated_matchable",
    "multiple_populated_matchable",
    "mixed_populated_and_nonprimary",
    "bare_sparse_physical_only",
}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _stable_id(prefix: str, version: str, *parts: str) -> str:
    digest = hashlib.sha256((version + "\0" + "\0".join(parts)).encode()).hexdigest()[:24]
    return f"{prefix}_{digest}"


def _request_fingerprint(inputs: dict[str, str], config: dict[str, Any]) -> str:
    payload = json.dumps(
        {"implementation": VERSION, "inputs": inputs, "config": config},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _safe_relative_bytes(row: dict[str, Any]) -> bytes:
    encoded = str(row.get("path_bytes_b64") or "")
    raw = base64.b64decode(encoded) if encoded else os.fsencode(str(row["relative_path"]))
    if raw.startswith(b"/") or b"\x00" in raw:
        raise ValueError(f"unsafe source relative path: {row['photo_file_location_id']}")
    normalized = os.path.normpath(raw)
    if normalized in {b"", b"."} or normalized == b".." or normalized.startswith(b"../"):
        raise ValueError(f"source relative path escapes root: {row['photo_file_location_id']}")
    return normalized


def _exact_source_path(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    root_id = str(row["logical_root_id"])
    root = roots.get(root_id)
    if root is None:
        raise ValueError(f"unregistered logical source root: {root_id}")
    raw_path = os.path.join(os.fsencode(root), _safe_relative_bytes(row))
    expected = os.fsencode(str(row["photo_path"]))
    if raw_path != expected:
        raise ValueError(
            f"runtime path does not match frozen logical path: {row['photo_file_location_id']}"
        )
    return Path(os.fsdecode(raw_path))


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"unsupported decoded image shape: {image.shape}")


def _polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return abs(float(0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))))


def _clip_edge(
    points: list[tuple[float, float]],
    inside: Any,
    intersection: Any,
) -> list[tuple[float, float]]:
    if not points:
        return []
    output: list[tuple[float, float]] = []
    previous = points[-1]
    previous_inside = inside(previous)
    for current in points:
        current_inside = inside(current)
        if current_inside:
            if not previous_inside:
                output.append(intersection(previous, current))
            output.append(current)
        elif previous_inside:
            output.append(intersection(previous, current))
        previous = current
        previous_inside = current_inside
    return output


def _clip_polygon(
    points: np.ndarray, width: int, height: int
) -> np.ndarray:
    polygon = [(float(x), float(y)) for x, y in points]

    def vertical(bound: float, first: tuple[float, float], second: tuple[float, float]) -> tuple[float, float]:
        delta = second[0] - first[0]
        if abs(delta) <= 1e-12:
            return bound, first[1]
        ratio = (bound - first[0]) / delta
        return bound, first[1] + ratio * (second[1] - first[1])

    def horizontal(bound: float, first: tuple[float, float], second: tuple[float, float]) -> tuple[float, float]:
        delta = second[1] - first[1]
        if abs(delta) <= 1e-12:
            return first[0], bound
        ratio = (bound - first[1]) / delta
        return first[0] + ratio * (second[0] - first[0]), bound

    polygon = _clip_edge(polygon, lambda p: p[0] >= 0, lambda a, b: vertical(0, a, b))
    polygon = _clip_edge(
        polygon, lambda p: p[0] <= width, lambda a, b: vertical(float(width), a, b)
    )
    polygon = _clip_edge(polygon, lambda p: p[1] >= 0, lambda a, b: horizontal(0, a, b))
    polygon = _clip_edge(
        polygon, lambda p: p[1] <= height, lambda a, b: horizontal(float(height), a, b)
    )
    deduplicated: list[tuple[float, float]] = []
    for point in polygon:
        if not deduplicated or math.dist(point, deduplicated[-1]) > 1e-6:
            deduplicated.append(point)
    if len(deduplicated) > 1 and math.dist(deduplicated[0], deduplicated[-1]) <= 1e-6:
        deduplicated.pop()
    return np.asarray(deduplicated, dtype=np.float64).reshape(-1, 2)


def _matrix_json(matrix: np.ndarray) -> str:
    return json.dumps([[float(value) for value in row] for row in matrix], separators=(",", ":"))


def _polygon_json(points: np.ndarray) -> str:
    return json.dumps([[float(x), float(y)] for x, y in points], separators=(",", ":"))


def _derive_geometry(
    row: dict[str, Any],
    photo: np.ndarray,
    render: np.ndarray,
) -> dict[str, Any]:
    homography = np.asarray(json.loads(str(row["q75_homography_json"])), dtype=np.float64)
    if homography.shape != (3, 3) or not np.isfinite(homography).all():
        raise ValueError("homography_not_finite_3x3")
    determinant = float(np.linalg.det(homography))
    if not math.isfinite(determinant) or abs(determinant) <= 1e-12:
        raise ValueError("homography_singular")
    gray = cv2.cvtColor(render, cv2.COLOR_BGR2GRAY)
    nonzero_y, nonzero_x = np.nonzero(gray > 0)
    if len(nonzero_x) < 16:
        raise ValueError("render_support_too_sparse")
    support_x1 = int(nonzero_x.min())
    support_y1 = int(nonzero_y.min())
    support_x2 = int(nonzero_x.max()) + 1
    support_y2 = int(nonzero_y.max()) + 1
    support = np.asarray(
        [
            [support_x1, support_y1],
            [support_x2, support_y1],
            [support_x2, support_y2],
            [support_x1, support_y2],
        ],
        dtype=np.float64,
    )
    projected = cv2.perspectiveTransform(support.reshape(1, -1, 2), homography)[0]
    if not np.isfinite(projected).all():
        raise ValueError("projected_polygon_nonfinite")
    raw_area = _polygon_area(projected)
    if raw_area < 16:
        raise ValueError("projected_polygon_degenerate")
    photo_height, photo_width = photo.shape[:2]
    clipped = _clip_polygon(projected, photo_width, photo_height)
    if len(clipped) < 3:
        raise ValueError("projected_polygon_outside_photo")
    clipped_area = _polygon_area(clipped)
    if clipped_area < 16:
        raise ValueError("visible_polygon_degenerate")
    crop_x1 = max(0, int(math.floor(float(clipped[:, 0].min()))))
    crop_y1 = max(0, int(math.floor(float(clipped[:, 1].min()))))
    crop_x2 = min(photo_width, int(math.ceil(float(clipped[:, 0].max()))))
    crop_y2 = min(photo_height, int(math.ceil(float(clipped[:, 1].max()))))
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        raise ValueError("visible_crop_empty")
    crop_to_photo = np.asarray(
        [[1.0, 0.0, crop_x1], [0.0, 1.0, crop_y1], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rectified_local_to_render = np.asarray(
        [[1.0, 0.0, support_x1], [0.0, 1.0, support_y1], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return {
        "homography": homography,
        "support_bbox": (support_x1, support_y1, support_x2, support_y2),
        "projected": projected,
        "clipped": clipped,
        "raw_area": raw_area,
        "clipped_area": clipped_area,
        "visible_fraction": clipped_area / raw_area,
        "crop_bbox": (crop_x1, crop_y1, crop_x2, crop_y2),
        "crop_to_photo": crop_to_photo,
        "rectified_crop_to_photo": homography @ rectified_local_to_render,
    }


def _media_for_geometry(
    *,
    row: dict[str, Any],
    photo: np.ndarray,
    render: np.ndarray,
    geometry: dict[str, Any],
    media_dir: Path,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    board_instance_id = str(row["board_instance_id"])
    crop_x1, crop_y1, crop_x2, crop_y2 = geometry["crop_bbox"]
    support_x1, support_y1, support_x2, support_y2 = geometry["support_bbox"]
    axis_crop = photo[crop_y1:crop_y2, crop_x1:crop_x2]
    photo_to_render = np.linalg.inv(geometry["homography"])
    rectified_full = cv2.warpPerspective(
        photo,
        photo_to_render,
        (render.shape[1], render.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    rectified_crop = rectified_full[support_y1:support_y2, support_x1:support_x2]
    context = photo.copy()
    polygon = np.rint(geometry["clipped"]).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(context, [polygon], True, (255, 0, 255), max(2, round(min(photo.shape[:2]) / 300)))
    media = {
        "axis_crop": media_dir / f"{board_instance_id}__axis.jpg",
        "rectified_crop": media_dir / f"{board_instance_id}__rectified.jpg",
        "polygon_context": media_dir / f"{board_instance_id}__context.jpg",
    }
    images = {
        "axis_crop": axis_crop,
        "rectified_crop": rectified_crop,
        "polygon_context": context,
    }
    manifest = []
    result = {}
    for role, destination in media.items():
        if images[role].size == 0 or not cv2.imwrite(
            str(destination), images[role], [cv2.IMWRITE_JPEG_QUALITY, 90]
        ):
            raise RuntimeError(f"could not write Stage 7 media: {destination}")
        digest = sha256_file(destination)
        result[f"{role}_path"] = str(destination.relative_to(media_dir.parent))
        result[f"{role}_sha256"] = digest
        manifest.append(
            {
                "board_instance_id": board_instance_id,
                "media_role": role,
                "relative_path": str(destination.relative_to(media_dir.parent)),
                "sha256": digest,
                "size_bytes": destination.stat().st_size,
            }
        )
    return result, manifest


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request_path = output_dir / "request.json"
    success_path = output_dir / "success.json"
    if not request_path.is_file() or not success_path.is_file():
        raise FileExistsError(f"incomplete Stage 7 pilot exists: {output_dir}")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError(f"completed Stage 7 pilot has a different request: {output_dir}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    for name, digest in success.get("outputs", {}).items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"completed Stage 7 output checksum mismatch: {path}")
    for row in pq.read_table(output_dir / "media_manifest.parquet").to_pylist():
        path = output_dir / str(row["relative_path"])
        if not path.is_file() or sha256_file(path) != str(row["sha256"]):
            raise ValueError(f"completed Stage 7 media checksum mismatch: {path}")
    return success


def _label_disposition(label: str) -> tuple[str, str]:
    if label == _GOOD:
        return "accepted", "human_verified_populated_physical_board_instance"
    if label in _REJECTION:
        return "rejected", _REJECTION[label]
    if label in _UNRESOLVED:
        return "unresolved", "human_review_unclear"
    raise ValueError(f"unknown Stage 7 pilot label: {label}")


def _reopen_action(row: dict[str, Any], reason: str) -> tuple[str, bool]:
    same_photo_refinement = bool(
        reason == "bare_or_unpopulated"
        and (
            int(row.get("sam_instance_count") or 0) > 1
            or str(row.get("predicted_label") or "").startswith("mixed_")
        )
    )
    if same_photo_refinement:
        return "refine_same_photo_instances_then_continue_candidate_window", True
    if reason == "human_review_unclear":
        return "continue_candidate_window_and_re_adjudicate", False
    return "continue_candidate_window_excluding_rejected_pair", False


def _build_reopen_plan(
    *,
    requests: list[dict[str, Any]],
    pair_manifest_path: Path,
    final_rankings_path: Path,
    max_pairs_per_subject: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not requests:
        return requests, []
    subjects = sorted({str(row["normalized_subject_id"]) for row in requests})
    table = pq.read_table(
        pair_manifest_path,
        filters=[("normalized_subject_id", "in", subjects)],
    )
    executed = set(
        pq.read_table(final_rankings_path, columns=["pair_id"])["pair_id"].to_pylist()
    )
    candidates: dict[str, list[dict[str, Any]]] = {subject: [] for subject in subjects}
    rejected_photo = {
        str(row["normalized_subject_id"]): str(row["rejected_photo_file_location_id"])
        for row in requests
    }
    for row in table.to_pylist():
        subject = str(row["normalized_subject_id"])
        if str(row["pair_id"]) in executed:
            continue
        if str(row["photo_file_location_id"]) == rejected_photo[subject]:
            continue
        if str(row["predicted_label"]) not in _REOPENABLE_PHYSICAL_LABELS:
            continue
        candidates[subject].append(row)
    updated_requests = []
    plan = []
    for request in requests:
        subject = str(request["normalized_subject_id"])
        ordered = sorted(
            candidates[subject],
            key=lambda row: (
                0 if row["predicted_route"] == "PRIMARY" else 1,
                int(row["candidate_rank"]),
                str(row["pair_id"]),
            ),
        )
        selected = ordered[:max_pairs_per_subject]
        status = (
            "planned_manifested_continuation"
            if selected
            else "no_remaining_manifested_matchable_candidates"
        )
        updated_requests.append(
            {
                **request,
                "reopen_planning_status": status,
                "planned_pair_count": len(selected),
                "remaining_eligible_pair_count": len(ordered),
            }
        )
        for index, pair in enumerate(selected, 1):
            plan.append(
                {
                    **pair,
                    "stage7_reopen_request_id": request["stage7_reopen_request_id"],
                    "stage7_rejection_reason": request["stage7_rejection_reason"],
                    "stage7_reopen_action": request["stage7_reopen_action"],
                    "reopen_order": index,
                }
            )
    updated_requests.sort(key=lambda row: row["stage7_reopen_request_id"])
    plan.sort(key=lambda row: (row["stage7_reopen_request_id"], row["reopen_order"]))
    return updated_requests, plan


def run(
    *,
    stage7_candidates_path: Path,
    stage6_adjudicated_path: Path,
    stage6_decision_success_path: Path,
    pair_manifest_path: Path,
    pair_manifest_success_path: Path,
    final_rankings_path: Path,
    source_roots: dict[str, Path],
    output_dir: Path,
    max_reopen_pairs_per_subject: int = 8,
) -> dict[str, Any]:
    inputs = {
        "stage7_candidates": sha256_file(stage7_candidates_path),
        "stage6_adjudicated": sha256_file(stage6_adjudicated_path),
        "stage6_decision_success": sha256_file(stage6_decision_success_path),
        "pair_manifest": sha256_file(pair_manifest_path),
        "pair_manifest_success": sha256_file(pair_manifest_success_path),
        "final_rankings": sha256_file(final_rankings_path),
    }
    config = {
        "cohort": "all_human_reviewed_accepted_primary_relations/v1",
        "population_evidence": "stage6_human_relation_review/v2",
        "geometry_derivation": "homography_projected_render_nonzero_bbox_clipped/v1",
        "photo_coordinate_frame": "matcher_cv2_raw_decode_no_exif_transpose/v1",
        "max_reopen_pairs_per_subject": max_reopen_pairs_per_subject,
        "source_root_ids": sorted(source_roots),
    }
    config_fingerprint = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    fingerprint = _request_fingerprint(inputs, config)
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    candidate_index = {
        str(row["pair_id"]): row for row in pq.read_table(stage7_candidates_path).to_pylist()
    }
    adjudicated = [
        row
        for row in pq.read_table(stage6_adjudicated_path).to_pylist()
        if row["selection_status"] == "accepted" and row["predicted_route"] == "PRIMARY"
    ]
    if not adjudicated:
        raise ValueError("Stage 7 pilot cohort is empty")
    if len({str(row["pair_id"]) for row in adjudicated}) != len(adjudicated):
        raise ValueError("Stage 7 pilot cohort contains duplicate pairs")
    missing = sorted(
        str(row["pair_id"]) for row in adjudicated if str(row["pair_id"]) not in candidate_index
    )
    if missing:
        raise ValueError(f"reviewed PRIMARY pairs missing from Stage 7 handoff: {len(missing)}")

    rows = []
    for review in sorted(adjudicated, key=lambda row: str(row["pair_id"])):
        candidate = candidate_index[str(review["pair_id"])]
        label = str(review["review_label"])
        status, reason = _label_disposition(label)
        board_instance_id = _stable_id(
            "board_instance", "stage7-board-instance-pilot/v1", str(review["pair_id"])
        )
        rows.append(
            {
                **candidate,
                "path_bytes_b64": str(review.get("path_bytes_b64") or ""),
                "source_format": str(review["source_format"]),
                "stage6_review_id": str(review["review_id"]),
                "stage6_decision_id": str(review["decision_id"]),
                "stage6_review_label": label,
                "stage7_status": status,
                "stage7_reason_code": reason,
                "board_instance_id": board_instance_id,
            }
        )

    source_by_location: dict[str, dict[str, Any]] = {}
    for row in rows:
        location = str(row["photo_file_location_id"])
        frozen = source_by_location.get(location)
        if frozen is not None and (
            frozen["logical_root_id"] != row["logical_root_id"]
            or frozen["relative_path"] != row["relative_path"]
            or frozen["catalog_size_bytes"] != row["catalog_size_bytes"]
            or frozen["catalog_mtime_ns"] != row["catalog_mtime_ns"]
        ):
            raise ValueError(f"conflicting manifested photo rows: {location}")
        source_by_location[location] = row

    source_paths: dict[str, Path] = {}
    preflight = []
    for location, row in sorted(source_by_location.items()):
        path = _exact_source_path(row, source_roots)
        observed = os.lstat(path)
        if not stat.S_ISREG(observed.st_mode):
            raise ValueError(f"manifested Stage 7 photo is not regular: {location}")
        if observed.st_size != int(row["catalog_size_bytes"]):
            raise ValueError(f"Stage 7 source size drift: {location}")
        if observed.st_mtime_ns != int(row["catalog_mtime_ns"]):
            raise ValueError(f"Stage 7 source mtime drift: {location}")
        source_paths[location] = path
        preflight.append(
            {
                "source_snapshot_id": str(row["source_snapshot_id"]),
                "photo_file_location_id": location,
                "logical_root_id": str(row["logical_root_id"]),
                "relative_path": str(row["relative_path"]),
                "path_bytes_b64": str(row.get("path_bytes_b64") or ""),
                "catalog_size_bytes": int(row["catalog_size_bytes"]),
                "catalog_mtime_ns": int(row["catalog_mtime_ns"]),
                "purpose": "stage7_population_instance_pilot_v2",
                "output_namespace": output_dir.name,
                "preflight_status": "catalog_stat_match",
            }
        )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media_dir = stage / "media"
    media_dir.mkdir(parents=True)
    photo_cache: dict[str, np.ndarray] = {}
    render_cache: dict[str, np.ndarray] = {}
    attempts = []
    instance_candidates = []
    accepted_instances = []
    accepted_relations = []
    outcomes = []
    reopen_requests = []
    media_manifest = []
    run_created_at = datetime.now(UTC).isoformat()
    tool_versions = json.dumps(
        {"opencv": cv2.__version__, "numpy": np.__version__},
        sort_keys=True,
        separators=(",", ":"),
    )
    for row in rows:
        pair_id = str(row["pair_id"])
        attempt_started = time.perf_counter()
        error_type = ""
        error_message = ""
        try:
            location = str(row["photo_file_location_id"])
            photo = photo_cache.get(location)
            if photo is None:
                decoded = cv2.imread(str(source_paths[location]), cv2.IMREAD_UNCHANGED)
                if decoded is None:
                    raise ValueError("photo_decode_failed")
                photo = _as_bgr(decoded)
                photo_cache[location] = photo
            render_digest = str(row["render_sha256"])
            render = render_cache.get(render_digest)
            if render is None:
                render_path = Path(str(row["render_path"]))
                observed = os.lstat(render_path)
                if not stat.S_ISREG(observed.st_mode):
                    raise ValueError("render_not_regular")
                if sha256_file(render_path) != render_digest:
                    raise ValueError("render_checksum_mismatch")
                decoded_render = cv2.imread(str(render_path), cv2.IMREAD_UNCHANGED)
                if decoded_render is None:
                    raise ValueError("render_decode_failed")
                render = _as_bgr(decoded_render)
                render_cache[render_digest] = render
            geometry = _derive_geometry(row, photo, render)
            media, manifest_rows = _media_for_geometry(
                row=row,
                photo=photo,
                render=render,
                geometry=geometry,
                media_dir=media_dir,
            )
            media_manifest.extend(manifest_rows)
            crop_x1, crop_y1, crop_x2, crop_y2 = geometry["crop_bbox"]
            instance = {
                "board_instance_id": row["board_instance_id"],
                "photo_file_location_id": row["photo_file_location_id"],
                "photo_coordinate_frame": config["photo_coordinate_frame"],
                "board_polygon_json": _polygon_json(geometry["clipped"]),
                "unclipped_projected_polygon_json": _polygon_json(geometry["projected"]),
                "polygon_derivation": config["geometry_derivation"],
                "polygon_area_pixels": geometry["clipped_area"],
                "unclipped_polygon_area_pixels": geometry["raw_area"],
                "visible_polygon_fraction": geometry["visible_fraction"],
                "photo_width": photo.shape[1],
                "photo_height": photo.shape[0],
                "crop_x": crop_x1,
                "crop_y": crop_y1,
                "crop_width": crop_x2 - crop_x1,
                "crop_height": crop_y2 - crop_y1,
                "crop_to_photo_homography_json": _matrix_json(geometry["crop_to_photo"]),
                "rectified_crop_to_photo_homography_json": _matrix_json(
                    geometry["rectified_crop_to_photo"]
                ),
                **media,
            }
            instance_candidates.append({**instance, "stage7_status": row["stage7_status"]})
            attempt_status = "success"
            attempt_reason = "geometry_materialized"
            if row["stage7_status"] == "accepted":
                accepted_instances.append(instance)
                accepted_relations.append(
                    {
                        "accepted_relation_id": _stable_id(
                            "accepted_board_relation",
                            "stage7-accepted-relation-pilot/v1",
                            str(row["relation_id"]),
                            str(row["board_instance_id"]),
                        ),
                        "candidate_relation_id": row["relation_id"],
                        "pair_id": pair_id,
                        "normalized_subject_id": row["normalized_subject_id"],
                        "normalized_object_id": row["normalized_object_id"],
                        "side": row["side"],
                        "board_instance_id": row["board_instance_id"],
                        "population_verified": True,
                        "physical_media_verified": True,
                        "board_identity_verified": True,
                        "side_verified": True,
                        "registration_verified": True,
                        "decision_observation_id": row["stage6_decision_id"],
                    }
                )
        except (cv2.error, json.JSONDecodeError, OSError, ValueError, np.linalg.LinAlgError) as error:
            attempt_status = "failed"
            attempt_reason = str(error) or type(error).__name__
            error_type = type(error).__name__
            error_message = str(error)
            if row["stage7_status"] == "accepted":
                row["stage7_status"] = "blocked_geometry_materialization"
                row["stage7_reason_code"] = attempt_reason
        attempts.append(
            {
                "attempt_id": _stable_id(
                    "stage7_attempt", "stage7-instance-materialization-attempt/v2", pair_id
                ),
                "subject_id": pair_id,
                "implementation": "ecad_match_bench.stage7_pilot",
                "implementation_version": VERSION,
                "input_fingerprint": fingerprint,
                "config_fingerprint": config_fingerprint,
                "status": attempt_status,
                "reason_code": attempt_reason,
                "error_type": error_type,
                "error_message": error_message,
                "artifact_uri": (
                    f"media/{row['board_instance_id']}__rectified.jpg"
                    if attempt_status == "success"
                    else ""
                ),
                "created_at": run_created_at,
                "runtime_seconds": time.perf_counter() - attempt_started,
                "tool_versions": tool_versions,
            }
        )
        outcome = {
            "relation_id": row["relation_id"],
            "pair_id": pair_id,
            "normalized_subject_id": row["normalized_subject_id"],
            "normalized_object_id": row["normalized_object_id"],
            "side": row["side"],
            "source_format": row["source_format"],
            "photo_file_location_id": row["photo_file_location_id"],
            "board_instance_id": row["board_instance_id"],
            "stage6_review_id": row["stage6_review_id"],
            "stage6_decision_id": row["stage6_decision_id"],
            "stage6_review_label": row["stage6_review_label"],
            "stage7_status": row["stage7_status"],
            "stage7_reason_code": row["stage7_reason_code"],
            "geometry_materialization_status": attempt_status,
            "geometry_materialization_reason": attempt_reason,
            "population_verified": row["stage7_status"] == "accepted",
            "board_instance_verified": row["stage7_status"] == "accepted",
            "component_projection_verified": False,
        }
        outcomes.append(outcome)
        if row["stage7_status"] != "accepted":
            action, same_photo = _reopen_action(row, str(row["stage7_reason_code"]))
            reopen_requests.append(
                {
                    "stage7_reopen_request_id": _stable_id(
                        "stage7_reopen", "stage7-reopen-request/v1", pair_id
                    ),
                    "normalized_subject_id": row["normalized_subject_id"],
                    "normalized_object_id": row["normalized_object_id"],
                    "side": row["side"],
                    "rejected_pair_id": pair_id,
                    "rejected_photo_file_location_id": row["photo_file_location_id"],
                    "stage7_rejection_reason": row["stage7_reason_code"],
                    "stage7_reopen_action": action,
                    "same_photo_instance_refinement_required": same_photo,
                }
            )

    reopen_requests, reopen_plan = _build_reopen_plan(
        requests=reopen_requests,
        pair_manifest_path=pair_manifest_path,
        final_rankings_path=final_rankings_path,
        max_pairs_per_subject=max_reopen_pairs_per_subject,
    )
    attempts.sort(key=lambda row: row["attempt_id"])
    instance_candidates.sort(key=lambda row: row["board_instance_id"])
    accepted_instances.sort(key=lambda row: row["board_instance_id"])
    accepted_relations.sort(key=lambda row: row["accepted_relation_id"])
    outcomes.sort(key=lambda row: row["relation_id"])
    media_manifest.sort(key=lambda row: (row["board_instance_id"], row["media_role"]))

    tables = {
        "input_files.parquet": preflight,
        "instance_attempts.parquet": attempts,
        "board_instance_candidates.parquet": instance_candidates,
        "accepted_board_instances.parquet": accepted_instances,
        "accepted_relations.parquet": accepted_relations,
        "relation_outcomes.parquet": outcomes,
        "reopen_requests.parquet": reopen_requests,
        "reopen_pair_plan.parquet": reopen_plan,
        "media_manifest.parquet": media_manifest,
    }
    for name, values in tables.items():
        pq.write_table(pa.Table.from_pylist(values), stage / name, compression="zstd")
    status_counts = Counter(row["stage7_status"] for row in outcomes)
    reason_counts = Counter(row["stage7_reason_code"] for row in outcomes)
    summary = {
        "schema_version": VERSION,
        "supersedes": (
            "stage7_population_instance_pilot_v1, whose attempt table omitted required "
            "implementation/configuration/runtime fields; v1 remains invalid evidence only"
        ),
        "pilot_scope": "all_human_reviewed_accepted_primary_relations/v1",
        "pilot_relations": len(outcomes),
        "unique_source_photos": len(source_paths),
        "source_preflight_rows": len(preflight),
        "source_preflight_status_counts": dict(
            sorted(Counter(row["preflight_status"] for row in preflight).items())
        ),
        "stage7_status_counts": dict(sorted(status_counts.items())),
        "stage7_reason_counts": dict(sorted(reason_counts.items())),
        "geometry_attempt_status_counts": dict(
            sorted(Counter(row["status"] for row in attempts).items())
        ),
        "accepted_board_instances": len(accepted_instances),
        "accepted_relations": len(accepted_relations),
        "reopen_requests": len(reopen_requests),
        "reopen_planning_status_counts": dict(
            sorted(Counter(row["reopen_planning_status"] for row in reopen_requests).items())
        ),
        "reopen_pair_plan_rows": len(reopen_plan),
        "same_photo_instance_refinement_requests": sum(
            row["same_photo_instance_refinement_required"] for row in reopen_requests
        ),
        "component_projection_pilot_allowed": bool(accepted_relations),
        "stage7_scaleout_allowed": False,
        "scaleout_blocker": (
            "The risk-stratified pilot establishes human-verified board-instance materialization "
            "but does not validate an automated population verifier on an unseen cohort."
        ),
        "sample_prevalence_warning": (
            "The input is the Stage 6 risk-stratified reviewed PRIMARY subset and is not a "
            "corpus prevalence estimate."
        ),
        "legacy_directories_enumerated": False,
        "source_writes": False,
        "inputs": inputs,
        "config": config,
        "request_fingerprint": fingerprint,
    }
    request = {
        "schema_version": "stage7-population-instance-pilot-request/v2",
        "implementation": VERSION,
        "inputs": inputs,
        "config": config,
        "request_fingerprint": fingerprint,
    }
    _write_json(stage / "request.json", request)
    _write_json(stage / "summary.json", summary)
    report = "\n".join(
        [
            "# Stage 7 population and board-instance pilot",
            "",
            f"- Reviewed PRIMARY relations: {len(outcomes):,}.",
            f"- Accepted populated board instances: {len(accepted_instances):,}.",
            f"- Reopen requests: {len(reopen_requests):,}; planned continuation pairs: {len(reopen_plan):,}.",
            f"- Geometry attempts: {dict(sorted(Counter(row['status'] for row in attempts).items()))}.",
            "- Coordinate frame: raw OpenCV decode, with no EXIF transpose, matching Stage 6 homographies.",
            "",
            "The accepted subset may proceed to a bounded component-projection pilot. Full Stage 7 scale-out remains blocked until an automated population/instance policy is validated on unseen candidates.",
            "",
        ]
    )
    (stage / "report.md").write_text(report, encoding="utf-8")
    output_names = [*tables, "request.json", "summary.json", "report.md"]
    outputs = {name: sha256_file(stage / name) for name in output_names}
    success = {
        "schema_version": "stage7-population-instance-pilot-success/v2",
        "request_fingerprint": fingerprint,
        "outputs": outputs,
    }
    _write_json(stage / "success.json", success)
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
    parser.add_argument("--stage6-adjudicated", type=Path, required=True)
    parser.add_argument("--stage6-decision-success", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--pair-manifest-success", type=Path, required=True)
    parser.add_argument("--final-rankings", type=Path, required=True)
    parser.add_argument("--source-root", action="append", type=_root, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-reopen-pairs-per-subject", type=int, default=8)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                stage7_candidates_path=args.stage7_candidates,
                stage6_adjudicated_path=args.stage6_adjudicated,
                stage6_decision_success_path=args.stage6_decision_success,
                pair_manifest_path=args.pair_manifest,
                pair_manifest_success_path=args.pair_manifest_success,
                final_rankings_path=args.final_rankings,
                source_roots=dict(args.source_root),
                output_dir=args.output_dir,
                max_reopen_pairs_per_subject=args.max_reopen_pairs_per_subject,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
