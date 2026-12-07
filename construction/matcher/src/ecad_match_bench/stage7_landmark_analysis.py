"""Analyze blinded registration landmarks and their repeated annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

VERSION = "stage7-registration-landmark-analysis/v1"
CAD_SUPPORT_THRESHOLD = 5
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20260725


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _latest_decisions(
    rows: list[dict[str, Any]], *, expected_subjects: int
) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        subject_id = str(row["subject_id"])
        prior = latest.get(subject_id)
        if prior is None or int(row["revision"]) > int(prior["revision"]):
            latest[subject_id] = row
    if len(latest) != expected_subjects:
        raise ValueError(f"expected {expected_subjects} final subjects, observed {len(latest)}")
    if any(str(row["conflict_status"]) != "none" for row in latest.values()):
        raise ValueError("latest landmark decisions contain open conflicts")
    return latest


def _payload(row: dict[str, Any]) -> list[dict[str, Any]]:
    if str(row["label"]) != "complete":
        raise ValueError("point payload requested for an incomplete subject")
    value = json.loads(str(row["comment"]))
    if value.get("schema_version") != "point-correspondence/v1":
        raise ValueError("unexpected point-correspondence payload version")
    points = value.get("points") or []
    if len(points) < 4:
        raise ValueError("complete point annotation has fewer than four landmarks")
    return points


def _point_arrays(
    points: list[dict[str, Any]],
    *,
    cad_width: int,
    cad_height: int,
    photo_width: int,
    photo_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    cad = np.asarray([[float(row["cad_x"]), float(row["cad_y"])] for row in points])
    photo = np.asarray([[float(row["photo_x"]), float(row["photo_y"])] for row in points])
    if not np.isfinite(cad).all() or not np.isfinite(photo).all():
        raise ValueError("landmark coordinates must be finite")
    if (
        (cad[:, 0] < 0).any()
        or (cad[:, 0] > cad_width).any()
        or (cad[:, 1] < 0).any()
        or (cad[:, 1] > cad_height).any()
    ):
        raise ValueError("CAD landmark lies outside its coordinate frame")
    if (
        (photo[:, 0] < 0).any()
        or (photo[:, 0] > photo_width).any()
        or (photo[:, 1] < 0).any()
        or (photo[:, 1] > photo_height).any()
    ):
        raise ValueError("photo landmark lies outside its coordinate frame")
    return cad, photo


def _homography(value: str) -> np.ndarray:
    result = np.asarray(json.loads(value), dtype=np.float64)
    if result.shape != (3, 3) or not np.isfinite(result).all():
        raise ValueError("invalid predicted homography")
    if abs(np.linalg.det(result)) < 1e-12:
        raise ValueError("singular predicted homography")
    return result


def _project(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ homography.T
    denominator = homogeneous[:, 2]
    if not np.isfinite(homogeneous).all() or (np.abs(denominator) < 1e-12).any():
        raise ValueError("homography projection is non-finite")
    return homogeneous[:, :2] / denominator[:, None]


def _fit_human_homography(cad: np.ndarray, photo: np.ndarray) -> np.ndarray:
    result, _ = cv2.findHomography(cad, photo, method=0)
    if result is None or result.shape != (3, 3) or not np.isfinite(result).all():
        raise ValueError("could not fit human-reference homography")
    if abs(np.linalg.det(result)) < 1e-12:
        raise ValueError("human-reference homography is singular")
    return result


def _support_corners(path: Path, expected_sha256: str) -> np.ndarray:
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"CAD annotation frame checksum mismatch: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"could not decode CAD annotation frame: {path}")
    y, x = np.where(image > CAD_SUPPORT_THRESHOLD)
    if len(x) < 4:
        raise ValueError(f"CAD annotation frame lacks visible support: {path}")
    return np.asarray(
        [
            [float(x.min()), float(y.min())],
            [float(x.max()), float(y.min())],
            [float(x.max()), float(y.max())],
            [float(x.min()), float(y.max())],
        ]
    )


def _diagonal(projected_corners: np.ndarray) -> float:
    result = max(
        float(np.linalg.norm(projected_corners[first] - projected_corners[second]))
        for first in range(4)
        for second in range(first)
    )
    if not math.isfinite(result) or result <= 0:
        raise ValueError("human-reference board diagonal is invalid")
    return result


def _stats(values: list[float] | np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("cannot summarize empty or non-finite values")
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "rmse": float(np.sqrt(np.mean(np.square(array)))),
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
        "q90": float(np.quantile(array, 0.90)),
        "q95": float(np.quantile(array, 0.95)),
        "q99": float(np.quantile(array, 0.99)),
        "maximum": float(array.max()),
    }


def _bootstrap_median_ci(values: list[float], *, seed_offset: int = 0) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED + seed_offset)
    indices = rng.integers(0, len(array), size=(BOOTSTRAP_REPLICATES, len(array)))
    estimates = np.median(array[indices], axis=1)
    return {
        "estimate": float(np.median(array)),
        "confidence_level": 0.95,
        "lower": float(np.quantile(estimates, 0.025)),
        "upper": float(np.quantile(estimates, 0.975)),
        "bootstrap_unit": "relation",
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED + seed_offset,
    }


def _uri_path(primary_dir: Path, uri: str) -> Path:
    prefix = "media://registration-landmarks/"
    if not uri.startswith(prefix):
        raise ValueError(f"unexpected landmark media URI: {uri}")
    relative = uri.removeprefix(prefix)
    path = primary_dir / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"landmark media is not a direct regular file: {path}")
    return path


def _verify_authority(completion: dict[str, Any], decisions_root: Path) -> None:
    for name, expected in completion["decision_authority_checksums"].items():
        path = decisions_root / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"landmark decision authority checksum mismatch: {path}")


def _primary_analysis(
    *,
    primary_dir: Path,
    primary_decisions_root: Path,
    primary_completion: dict[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    _verify_authority(primary_completion, primary_decisions_root)
    context_rows = pq.read_table(primary_dir / "coordinator_context.parquet").to_pylist()
    assignment_rows = pq.read_table(primary_dir / "review_assignment.parquet").to_pylist()
    context = {str(row["subject_id"]): row for row in context_rows}
    assignment = {str(row["subject_id"]): row for row in assignment_rows}
    if len(context) != 80 or len(assignment) != 80 or set(context) != set(assignment):
        raise ValueError("primary landmark assignment/context closure mismatch")
    decisions = _latest_decisions(
        pq.read_table(primary_decisions_root / "decisions.parquet").to_pylist(),
        expected_subjects=80,
    )
    primary_success = json.loads((primary_dir / "success.json").read_text(encoding="utf-8"))

    point_rows: list[dict[str, Any]] = []
    relation_rows: list[dict[str, Any]] = []
    unusable_rows: list[dict[str, Any]] = []
    fitted: dict[str, dict[str, Any]] = {}
    for subject_id, decision in sorted(decisions.items()):
        coordinator = context[subject_id]
        shared = {
            "subject_id": subject_id,
            "review_id": str(coordinator["review_id"]),
            "relation_id": str(coordinator["relation_id"]),
            "pair_id": str(coordinator["pair_id"]),
            "normalized_subject_id": str(coordinator["normalized_subject_id"]),
            "source_format": str(coordinator["source_format"]),
            "side": str(coordinator["side"]),
            "decision_id": str(decision["decision_id"]),
            "decision_created_at": str(decision["created_at"]),
        }
        if str(decision["label"]) == "unusable":
            unusable_rows.append({**shared, "status": "unusable", "reason": decision.get("comment")})
            continue
        points = _payload(decision)
        cad, photo = _point_arrays(
            points,
            cad_width=int(coordinator["cad_width"]),
            cad_height=int(coordinator["cad_height"]),
            photo_width=int(coordinator["photo_width"]),
            photo_height=int(coordinator["photo_height"]),
        )
        predicted_h = _homography(str(coordinator["predicted_q75_homography_json"]))
        human_h = _fit_human_homography(cad, photo)
        cad_uri = str(assignment[subject_id]["cad_uri"])
        cad_path = _uri_path(primary_dir, cad_uri)
        relative = cad_uri.removeprefix("media://registration-landmarks/")
        expected_cad_sha = str(primary_success["outputs"].get(relative) or "")
        corners = _support_corners(cad_path, expected_cad_sha)
        human_corners = _project(human_h, corners)
        predicted_corners = _project(predicted_h, corners)
        human_diagonal = _diagonal(human_corners)
        predicted_diagonal = _diagonal(predicted_corners)
        predicted_points = _project(predicted_h, cad)
        human_fit_points = _project(human_h, cad)
        errors = np.linalg.norm(predicted_points - photo, axis=1)
        normalized = errors / human_diagonal * 100.0
        fit_errors = np.linalg.norm(human_fit_points - photo, axis=1)
        for index, point in enumerate(points):
            point_rows.append(
                {
                    **shared,
                    "landmark_id": str(point["landmark_id"]),
                    "landmark_type": str(point.get("landmark_type") or ""),
                    "cad_x": float(cad[index, 0]),
                    "cad_y": float(cad[index, 1]),
                    "photo_x": float(photo[index, 0]),
                    "photo_y": float(photo[index, 1]),
                    "predicted_photo_x": float(predicted_points[index, 0]),
                    "predicted_photo_y": float(predicted_points[index, 1]),
                    "error_px": float(errors[index]),
                    "error_percent_human_board_diagonal": float(normalized[index]),
                    "human_fit_residual_px": float(fit_errors[index]),
                }
            )
        error_stats = _stats(errors)
        normalized_stats = _stats(normalized)
        fit_stats = _stats(fit_errors)
        relation = {
            **shared,
            "status": "complete",
            "landmark_count": len(points),
            "human_board_diagonal_px": human_diagonal,
            "predicted_board_diagonal_px": predicted_diagonal,
            "human_to_predicted_diagonal_ratio": human_diagonal / predicted_diagonal,
            **{f"error_px_{key}": value for key, value in error_stats.items() if key != "count"},
            **{
                f"error_percent_diagonal_{key}": value
                for key, value in normalized_stats.items()
                if key != "count"
            },
            **{
                f"human_fit_residual_px_{key}": value
                for key, value in fit_stats.items()
                if key != "count"
            },
        }
        relation_rows.append(relation)
        fitted[subject_id] = {
            "human_homography": human_h,
            "predicted_homography": predicted_h,
            "cad": cad,
            "photo": photo,
            "support_corners": corners,
            "human_corners": human_corners,
            "human_diagonal": human_diagonal,
            "relation": relation,
            "decision": decision,
        }
    if len(relation_rows) != 76 or len(unusable_rows) != 4 or len(point_rows) != 457:
        raise ValueError("primary landmark analysis does not match frozen completion counts")
    return point_rows, relation_rows, unusable_rows, fitted, context


def _repeat_analysis(
    *,
    repeat_dir: Path,
    repeat_decisions_root: Path,
    repeat_completion: dict[str, Any],
    primary_fitted: dict[str, dict[str, Any]],
    primary_context: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    _verify_authority(repeat_completion, repeat_decisions_root)
    crosswalk = pq.read_table(repeat_dir / "repeat_crosswalk.parquet").to_pylist()
    decisions = _latest_decisions(
        pq.read_table(repeat_decisions_root / "decisions.parquet").to_pylist(),
        expected_subjects=16,
    )
    if len(crosswalk) != 16:
        raise ValueError("repeat crosswalk must contain 16 subjects")
    relation_rows: list[dict[str, Any]] = []
    cross_annotation_rows: list[dict[str, Any]] = []
    corner_rows: list[dict[str, Any]] = []
    for link in sorted(crosswalk, key=lambda row: str(row["repeat_subject_id"])):
        repeat_subject_id = str(link["repeat_subject_id"])
        primary_subject_id = str(link["primary_subject_id"])
        primary = primary_fitted.get(primary_subject_id)
        if primary is None:
            raise ValueError(f"repeat subject lacks usable primary annotation: {primary_subject_id}")
        decision = decisions[repeat_subject_id]
        if str(decision["label"]) != "complete":
            raise ValueError(f"repeat subject is not complete: {repeat_subject_id}")
        coordinator = primary_context[primary_subject_id]
        repeat_points = _payload(decision)
        repeat_cad, repeat_photo = _point_arrays(
            repeat_points,
            cad_width=int(coordinator["cad_width"]),
            cad_height=int(coordinator["cad_height"]),
            photo_width=int(coordinator["photo_width"]),
            photo_height=int(coordinator["photo_height"]),
        )
        repeat_h = _fit_human_homography(repeat_cad, repeat_photo)
        repeat_human_corners = _project(repeat_h, primary["support_corners"])
        repeat_diagonal = _diagonal(repeat_human_corners)
        symmetric_diagonal = (primary["human_diagonal"] + repeat_diagonal) / 2.0
        repeat_predicted = _project(primary["predicted_homography"], repeat_cad)
        repeat_model_errors = np.linalg.norm(repeat_predicted - repeat_photo, axis=1)
        repeat_model_normalized = repeat_model_errors / repeat_diagonal * 100.0

        primary_on_repeat = np.linalg.norm(
            _project(primary["human_homography"], repeat_cad) - repeat_photo,
            axis=1,
        )
        repeat_on_primary = np.linalg.norm(
            _project(repeat_h, primary["cad"]) - primary["photo"],
            axis=1,
        )
        cross_errors = np.concatenate((primary_on_repeat, repeat_on_primary))
        cross_normalized = cross_errors / symmetric_diagonal * 100.0
        for direction, values in (
            ("primary_h_on_repeat_points", primary_on_repeat),
            ("repeat_h_on_primary_points", repeat_on_primary),
        ):
            for index, value in enumerate(values):
                cross_annotation_rows.append(
                    {
                        "repeat_subject_id": repeat_subject_id,
                        "primary_subject_id": primary_subject_id,
                        "source_format": str(link["source_format"]),
                        "side": str(link["side"]),
                        "direction": direction,
                        "point_index": index,
                        "error_px": float(value),
                        "error_percent_symmetric_human_board_diagonal": float(
                            value / symmetric_diagonal * 100.0
                        ),
                    }
                )
        corner_errors = np.linalg.norm(primary["human_corners"] - repeat_human_corners, axis=1)
        corner_normalized = corner_errors / symmetric_diagonal * 100.0
        for index, value in enumerate(corner_errors):
            corner_rows.append(
                {
                    "repeat_subject_id": repeat_subject_id,
                    "primary_subject_id": primary_subject_id,
                    "source_format": str(link["source_format"]),
                    "side": str(link["side"]),
                    "corner_index": index,
                    "error_px": float(value),
                    "error_percent_symmetric_human_board_diagonal": float(
                        corner_normalized[index]
                    ),
                }
            )
        primary_relation = primary["relation"]
        repeat_error_stats = _stats(repeat_model_errors)
        repeat_normalized_stats = _stats(repeat_model_normalized)
        cross_stats = _stats(cross_errors)
        cross_normalized_stats = _stats(cross_normalized)
        corner_stats = _stats(corner_errors)
        corner_normalized_stats = _stats(corner_normalized)
        primary_time = datetime.fromisoformat(
            str(primary["decision"]["created_at"]).replace("Z", "+00:00")
        )
        repeat_time = datetime.fromisoformat(str(decision["created_at"]).replace("Z", "+00:00"))
        relation_rows.append(
            {
                "repeat_subject_id": repeat_subject_id,
                "primary_subject_id": primary_subject_id,
                "review_id": str(link["review_id"]),
                "relation_id": str(link["relation_id"]),
                "pair_id": str(link["pair_id"]),
                "source_format": str(link["source_format"]),
                "side": str(link["side"]),
                "primary_landmark_count": int(primary_relation["landmark_count"]),
                "repeat_landmark_count": len(repeat_points),
                "primary_decision_created_at": str(primary["decision"]["created_at"]),
                "repeat_decision_created_at": str(decision["created_at"]),
                "repeat_delay_hours": (repeat_time - primary_time).total_seconds() / 3600.0,
                "primary_human_board_diagonal_px": primary["human_diagonal"],
                "repeat_human_board_diagonal_px": repeat_diagonal,
                "symmetric_human_board_diagonal_px": symmetric_diagonal,
                "primary_model_error_px_median": float(primary_relation["error_px_median"]),
                "repeat_model_error_px_median": repeat_error_stats["median"],
                "absolute_model_error_px_median_delta": abs(
                    float(primary_relation["error_px_median"]) - repeat_error_stats["median"]
                ),
                "primary_model_error_percent_diagonal_median": float(
                    primary_relation["error_percent_diagonal_median"]
                ),
                "repeat_model_error_percent_diagonal_median": repeat_normalized_stats["median"],
                "absolute_model_error_percent_diagonal_median_delta": abs(
                    float(primary_relation["error_percent_diagonal_median"])
                    - repeat_normalized_stats["median"]
                ),
                **{
                    f"cross_annotation_error_px_{key}": value
                    for key, value in cross_stats.items()
                    if key != "count"
                },
                **{
                    f"cross_annotation_error_percent_diagonal_{key}": value
                    for key, value in cross_normalized_stats.items()
                    if key != "count"
                },
                **{
                    f"corner_transform_error_px_{key}": value
                    for key, value in corner_stats.items()
                    if key != "count"
                },
                **{
                    f"corner_transform_error_percent_diagonal_{key}": value
                    for key, value in corner_normalized_stats.items()
                    if key != "count"
                },
            }
        )
    if len(relation_rows) != 16 or len(cross_annotation_rows) != 192 or len(corner_rows) != 64:
        raise ValueError("repeat landmark analysis row counts are inconsistent")
    return relation_rows, cross_annotation_rows, corner_rows


def _format_side_summary(
    relation_rows: list[dict[str, Any]], unusable_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    usable: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    unusable = Counter((str(row["source_format"]), str(row["side"])) for row in unusable_rows)
    for row in relation_rows:
        usable[(str(row["source_format"]), str(row["side"]))].append(row)
    result = []
    for source_format, side in sorted(set(usable) | set(unusable)):
        rows = usable[(source_format, side)]
        px = [float(row["error_px_median"]) for row in rows]
        normalized = [float(row["error_percent_diagonal_median"]) for row in rows]
        result.append(
            {
                "source_format": source_format,
                "side": side,
                "selected_relations": len(rows) + unusable[(source_format, side)],
                "usable_relations": len(rows),
                "unusable_relations": unusable[(source_format, side)],
                "median_relation_median_error_px": float(np.median(px)),
                "median_relation_median_error_percent_diagonal": float(np.median(normalized)),
                "q90_relation_median_error_percent_diagonal": float(np.quantile(normalized, 0.9)),
                "maximum_relation_median_error_percent_diagonal": float(max(normalized)),
            }
        )
    return result


def _pearson(first: list[float], second: list[float]) -> float:
    value = float(np.corrcoef(np.asarray(first), np.asarray(second))[0, 1])
    if not math.isfinite(value):
        raise ValueError("repeatability correlation is not finite")
    return value


def _summary(
    point_rows: list[dict[str, Any]],
    relation_rows: list[dict[str, Any]],
    unusable_rows: list[dict[str, Any]],
    repeat_rows: list[dict[str, Any]],
    cross_rows: list[dict[str, Any]],
    corner_rows: list[dict[str, Any]],
    format_side_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    relation_median_px = [float(row["error_px_median"]) for row in relation_rows]
    relation_median_normalized = [
        float(row["error_percent_diagonal_median"]) for row in relation_rows
    ]
    primary_repeat = [float(row["primary_model_error_percent_diagonal_median"]) for row in repeat_rows]
    repeated = [float(row["repeat_model_error_percent_diagonal_median"]) for row in repeat_rows]
    return {
        "schema_version": VERSION,
        "metric_definitions": {
            "point_error_px": "Euclidean distance between predicted-homography projection and human-clicked photo landmark",
            "human_board_diagonal": "maximum corner distance after projecting the CAD render support bounding box through an all-point human-reference homography",
            "cad_render_support": f"grayscale intensity > {CAD_SUPPORT_THRESHOLD} in the checksum-bound 1200x1200 CAD frame",
            "normalized_error": "100 * point error / human-reference board diagonal",
            "primary_relation_summary": "relation-balanced distribution of each relation's median landmark error",
            "cross_annotation_error": "symmetric errors from applying each human-reference homography to the other annotation's clicked CAD landmarks",
            "corner_transform_error": "difference between primary and repeat human-reference homographies at four CAD support-box corners; diagnostic extrapolation metric",
        },
        "primary": {
            "selected_relations": 80,
            "usable_relations": len(relation_rows),
            "unusable_relations": len(unusable_rows),
            "usability_rate": len(relation_rows) / 80,
            "annotated_landmark_pairs": len(point_rows),
            "pooled_point_error_px": _stats([float(row["error_px"]) for row in point_rows]),
            "pooled_point_error_percent_diagonal": _stats(
                [float(row["error_percent_human_board_diagonal"]) for row in point_rows]
            ),
            "relation_median_error_px": _stats(relation_median_px),
            "relation_median_error_percent_diagonal": _stats(relation_median_normalized),
            "relation_median_error_px_bootstrap_ci": _bootstrap_median_ci(relation_median_px),
            "relation_median_error_percent_diagonal_bootstrap_ci": _bootstrap_median_ci(
                relation_median_normalized, seed_offset=1
            ),
            "relations_with_median_error_at_most_1_percent": sum(
                value <= 1.0 for value in relation_median_normalized
            ),
            "relations_with_median_error_at_most_2_percent": sum(
                value <= 2.0 for value in relation_median_normalized
            ),
            "format_side": format_side_rows,
        },
        "repeatability": {
            "relations": len(repeat_rows),
            "repeat_delay_hours": _stats([float(row["repeat_delay_hours"]) for row in repeat_rows]),
            "cross_annotation_point_error_px": _stats(
                [float(row["error_px"]) for row in cross_rows]
            ),
            "cross_annotation_point_error_percent_diagonal": _stats(
                [float(row["error_percent_symmetric_human_board_diagonal"]) for row in cross_rows]
            ),
            "relation_median_cross_annotation_error_px": _stats(
                [float(row["cross_annotation_error_px_median"]) for row in repeat_rows]
            ),
            "relation_median_cross_annotation_error_percent_diagonal": _stats(
                [
                    float(row["cross_annotation_error_percent_diagonal_median"])
                    for row in repeat_rows
                ]
            ),
            "relation_median_cross_annotation_error_percent_diagonal_bootstrap_ci": _bootstrap_median_ci(
                [
                    float(row["cross_annotation_error_percent_diagonal_median"])
                    for row in repeat_rows
                ],
                seed_offset=2,
            ),
            "absolute_repeated_model_error_median_delta_px": _stats(
                [float(row["absolute_model_error_px_median_delta"]) for row in repeat_rows]
            ),
            "absolute_repeated_model_error_median_delta_percent_diagonal": _stats(
                [
                    float(row["absolute_model_error_percent_diagonal_median_delta"])
                    for row in repeat_rows
                ]
            ),
            "primary_repeat_model_error_pearson_r": _pearson(primary_repeat, repeated),
            "corner_transform_error_percent_diagonal": _stats(
                [
                    float(row["error_percent_symmetric_human_board_diagonal"])
                    for row in corner_rows
                ]
            ),
            "relation_mean_corner_transform_error_percent_diagonal": _stats(
                [float(row["corner_transform_error_percent_diagonal_mean"]) for row in repeat_rows]
            ),
            "scope": "same-annotator blinded within-session repeat; not independent inter-annotator reliability",
        },
    }


def _report(summary: dict[str, Any]) -> str:
    primary = summary["primary"]
    repeat = summary["repeatability"]
    px_ci = primary["relation_median_error_px_bootstrap_ci"]
    normalized_ci = primary["relation_median_error_percent_diagonal_bootstrap_ci"]
    repeat_ci = repeat[
        "relation_median_cross_annotation_error_percent_diagonal_bootstrap_ci"
    ]
    return "\n".join(
        [
            "# Stage 7 registration-landmark analysis v1",
            "",
            f"- Usable annotations: {primary['usable_relations']}/80; {primary['annotated_landmark_pairs']} landmarks.",
            "- Relation-balanced median landmark error: "
            f"{px_ci['estimate']:.3f} px (95% bootstrap CI {px_ci['lower']:.3f}–{px_ci['upper']:.3f}) "
            f"or {normalized_ci['estimate']:.3f}% of the human-reference board diagonal "
            f"(95% CI {normalized_ci['lower']:.3f}–{normalized_ci['upper']:.3f}%).",
            "- Pooled 95th-percentile landmark error: "
            f"{primary['pooled_point_error_px']['q95']:.3f} px / "
            f"{primary['pooled_point_error_percent_diagonal']['q95']:.3f}% of board diagonal.",
            f"- Relation medians <=1%: {primary['relations_with_median_error_at_most_1_percent']}/{primary['usable_relations']}; <=2%: {primary['relations_with_median_error_at_most_2_percent']}/{primary['usable_relations']}.",
            "- Sixteen blinded repeats: median relation-level cross-annotation error "
            f"{repeat_ci['estimate']:.3f}% of board diagonal "
            f"(95% CI {repeat_ci['lower']:.3f}–{repeat_ci['upper']:.3f}%).",
            "- Median absolute change in repeated model-error estimate: "
            f"{repeat['absolute_repeated_model_error_median_delta_px']['median']:.3f} px / "
            f"{repeat['absolute_repeated_model_error_median_delta_percent_diagonal']['median']:.3f}% of board diagonal; "
            f"Pearson r={repeat['primary_repeat_model_error_pearson_r']:.3f}.",
            "- Repeatability is same-annotator, blinded, within-session evidence; it is not independent inter-annotator reliability.",
            "",
        ]
    )


def _verify_completed(output_dir: Path, fingerprint: str) -> dict[str, Any]:
    request = json.loads((output_dir / "request.json").read_text(encoding="utf-8"))
    if request.get("request_fingerprint") != fingerprint:
        raise ValueError("completed landmark analysis has another fingerprint")
    success = json.loads((output_dir / "success.json").read_text(encoding="utf-8"))
    for relative, expected in success["outputs"].items():
        path = output_dir / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"landmark analysis checksum mismatch: {path}")
    return success


def run(
    *,
    primary_dir: Path,
    primary_completion_dir: Path,
    primary_decisions_root: Path,
    repeat_dir: Path,
    repeat_completion_dir: Path,
    repeat_decisions_root: Path,
    output_dir: Path,
    code_revision: str,
) -> dict[str, Any]:
    if not code_revision or any(character not in "0123456789abcdef" for character in code_revision):
        raise ValueError("code revision must be a lowercase hexadecimal commit ID")
    input_paths = {
        "primary_success": primary_dir / "success.json",
        "primary_context": primary_dir / "coordinator_context.parquet",
        "primary_assignment": primary_dir / "review_assignment.parquet",
        "primary_completion_summary": primary_completion_dir / "summary.json",
        "primary_completion_success": primary_completion_dir / "success.json",
        "primary_decisions": primary_decisions_root / "decisions.parquet",
        "repeat_success": repeat_dir / "success.json",
        "repeat_crosswalk": repeat_dir / "repeat_crosswalk.parquet",
        "repeat_completion_summary": repeat_completion_dir / "summary.json",
        "repeat_completion_success": repeat_completion_dir / "success.json",
        "repeat_decisions": repeat_decisions_root / "decisions.parquet",
    }
    inputs = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    config = {
        "cad_support_intensity_threshold": CAD_SUPPORT_THRESHOLD,
        "human_homography_fit": "OpenCV findHomography method=0 using all clicked pairs",
        "normalization": "human-reference projected CAD-support diagonal",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "code_revision": code_revision,
    }
    payload = {"implementation": VERSION, "inputs": inputs, "config": config}
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if output_dir.exists():
        return _verify_completed(output_dir, fingerprint)

    primary_completion = json.loads(
        input_paths["primary_completion_summary"].read_text(encoding="utf-8")
    )
    repeat_completion = json.loads(
        input_paths["repeat_completion_summary"].read_text(encoding="utf-8")
    )
    point_rows, relation_rows, unusable_rows, fitted, context = _primary_analysis(
        primary_dir=primary_dir,
        primary_decisions_root=primary_decisions_root,
        primary_completion=primary_completion,
    )
    repeat_rows, cross_rows, corner_rows = _repeat_analysis(
        repeat_dir=repeat_dir,
        repeat_decisions_root=repeat_decisions_root,
        repeat_completion=repeat_completion,
        primary_fitted=fitted,
        primary_context=context,
    )
    format_side_rows = _format_side_summary(relation_rows, unusable_rows)
    summary = _summary(
        point_rows,
        relation_rows,
        unusable_rows,
        repeat_rows,
        cross_rows,
        corner_rows,
        format_side_rows,
    )
    summary.update(
        {
            "request_fingerprint": fingerprint,
            "inputs": inputs,
            "config": config,
            "source_files_read": False,
            "predicted_homography_was_hidden_during_annotation": True,
        }
    )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    tables = {
        "primary_landmark_errors.parquet": point_rows,
        "primary_relation_metrics.parquet": relation_rows,
        "primary_unusable_subjects.parquet": unusable_rows,
        "format_side_metrics.parquet": format_side_rows,
        "repeat_relation_metrics.parquet": repeat_rows,
        "repeat_cross_annotation_errors.parquet": cross_rows,
        "repeat_corner_transform_errors.parquet": corner_rows,
    }
    for name, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), stage / name, compression="zstd")
    _write_json(stage / "summary.json", summary)
    (stage / "report.md").write_text(_report(summary), encoding="utf-8")
    _write_json(
        stage / "request.json",
        {"schema_version": f"{VERSION}-request", **payload, "request_fingerprint": fingerprint},
    )
    output_names = [*tables, "summary.json", "report.md", "request.json"]
    success = {
        "schema_version": f"{VERSION}-success",
        "request_fingerprint": fingerprint,
        "outputs": {name: sha256_file(stage / name) for name in output_names},
        "rows": {name: len(rows) for name, rows in tables.items()},
    }
    _write_json(stage / "success.json", success)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-dir", type=Path, required=True)
    parser.add_argument("--primary-completion-dir", type=Path, required=True)
    parser.add_argument("--primary-decisions-root", type=Path, required=True)
    parser.add_argument("--repeat-dir", type=Path, required=True)
    parser.add_argument("--repeat-completion-dir", type=Path, required=True)
    parser.add_argument("--repeat-decisions-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                primary_dir=args.primary_dir,
                primary_completion_dir=args.primary_completion_dir,
                primary_decisions_root=args.primary_decisions_root,
                repeat_dir=args.repeat_dir,
                repeat_completion_dir=args.repeat_completion_dir,
                repeat_decisions_root=args.repeat_decisions_root,
                output_dir=args.output_dir,
                code_revision=args.code_revision,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
