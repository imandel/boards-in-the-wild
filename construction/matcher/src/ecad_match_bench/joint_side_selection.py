"""Joint F/B selection with projected-mask conflicts and post-identity directness."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

MASK_INTERSECTION_OVER_MIN_THRESHOLD = 0.30
IDENTITY_COVERAGE_MARGIN = 0.125
IDENTITY_INLIER_FRACTION = 0.35
WHITE_OVERLAY_FRACTION_THRESHOLD = 0.30
WHITE_OVERLAY_SATURATION_THRESHOLD = 0.20
WHITE_OVERLAY_VALUE_STD_THRESHOLD = 0.20
PHOTO_VISIBILITY_MAX_DISTORTION_INCREASE = 0.03
PHOTO_IMAGE_CACHE_SIZE = 8


def _render_hull(path: str, cache: dict[str, np.ndarray]) -> np.ndarray:
    if path not in cache:
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"render decode failed: {path}")
        points = np.column_stack(np.nonzero(image > 8))[:, ::-1].astype(np.float32)
        if len(points) < 3:
            raise ValueError(f"render has no usable content hull: {path}")
        cache[path] = cv2.convexHull(points).reshape(-1, 2)
    return cache[path]


def _projected_hull(row: dict[str, Any], pair: dict[str, Any], cache: dict[str, np.ndarray]):
    if not row["q75_homography_json"]:
        return None
    hull = _render_hull(pair["render_path"], cache).reshape(1, -1, 2)
    homography = np.asarray(json.loads(row["q75_homography_json"]), dtype=np.float64)
    projected = cv2.perspectiveTransform(hull, homography)[0]
    return projected if np.isfinite(projected).all() else None


def _intersection(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    left_area = abs(cv2.contourArea(left))
    right_area = abs(cv2.contourArea(right))
    if min(left_area, right_area) <= 1e-6:
        return 0.0, 0.0
    intersection, _ = cv2.intersectConvexConvex(left, right)
    union = left_area + right_area - intersection
    return float(intersection / min(left_area, right_area)), float(intersection / union)


def _identity_strength(row: dict[str, Any]) -> tuple[float, float, float, float]:
    inliers = min(int(row["loma_inlier_count"] or 0), int(row["q75_inlier_count"] or 0))
    return (
        float(row["joint_source_coverage"] or 0),
        math.log1p(inliers),
        -float(row["q75_symmetric_error_median"] or 1000),
        float(row["cascade_score"]),
    )


def _accepted(row: dict[str, Any]) -> bool:
    consensus = row.get("consensus_accepted", row.get("consensus_within_2pct", False))
    return bool(consensus and row["geometry_gate"])


def _best_render_hypotheses(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_photo: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_photo[row["photo_file_location_id"]].append(row)
    return [
        min(
            rows,
            key=lambda row: (
                float(row["loma_roma_corner_delta"])
                if row["loma_roma_corner_delta"] is not None
                else math.inf,
                -float(row["joint_source_coverage"] or 0),
                -min(int(row["loma_inlier_count"] or 0), int(row["q75_inlier_count"] or 0)),
                row["pair_id"],
            ),
        )
        for _, rows in sorted(by_photo.items())
    ]


def _directness_equivalent(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_coverage = max(float(row["joint_source_coverage"] or 0) for row in candidates)
    coverage_eligible = [
        row
        for row in candidates
        if float(row["joint_source_coverage"] or 0) >= best_coverage - IDENTITY_COVERAGE_MARGIN
    ]
    best_inliers = max(
        min(int(row["loma_inlier_count"] or 0), int(row["q75_inlier_count"] or 0))
        for row in coverage_eligible
    )
    return [
        row
        for row in coverage_eligible
        if min(int(row["loma_inlier_count"] or 0), int(row["q75_inlier_count"] or 0))
        >= best_inliers * IDENTITY_INLIER_FRACTION
    ]


def _photo_board_appearance(
    row: dict[str, Any],
    pair: dict[str, Any],
    hull_cache: dict[str, np.ndarray],
    image_cache: OrderedDict[str, np.ndarray],
) -> dict[str, Any]:
    missing = {
        "photo_board_mean_saturation": None,
        "photo_board_bright_low_saturation_fraction": None,
        "photo_board_value_std": None,
        "photo_board_visibility_score": None,
        "photo_strong_white_overlay_detected": False,
        "photo_white_overlay_detected": False,
    }
    projected = _projected_hull(row, pair, hull_cache)
    if projected is None:
        return missing
    photo_path = pair["photo_path"]
    if photo_path not in image_cache:
        image = cv2.imread(photo_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"photo decode failed: {photo_path}")
        while len(image_cache) >= PHOTO_IMAGE_CACHE_SIZE:
            image_cache.popitem(last=False)
        image_cache[photo_path] = image
    else:
        image_cache.move_to_end(photo_path)
    image = image_cache[photo_path]
    polygon = np.rint(projected).astype(np.int32)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pixels = hsv[mask > 0]
    if len(pixels) == 0:
        return missing
    saturation = pixels[:, 1].astype(np.float32) / 255.0
    value = pixels[:, 2].astype(np.float32) / 255.0
    mean_saturation = float(np.mean(saturation))
    bright_low_saturation_fraction = float(np.mean((saturation < 0.18) & (value > 0.75)))
    value_std = float(np.std(value))
    return {
        "photo_board_mean_saturation": mean_saturation,
        "photo_board_bright_low_saturation_fraction": bright_low_saturation_fraction,
        "photo_board_value_std": value_std,
        "photo_board_visibility_score": mean_saturation
        + value_std
        - bright_low_saturation_fraction,
        "photo_strong_white_overlay_detected": bool(
            bright_low_saturation_fraction >= 0.75
            and mean_saturation <= 0.12
            and value_std <= WHITE_OVERLAY_VALUE_STD_THRESHOLD
        ),
        "photo_white_overlay_detected": bool(
            bright_low_saturation_fraction >= WHITE_OVERLAY_FRACTION_THRESHOLD
            and mean_saturation <= WHITE_OVERLAY_SATURATION_THRESHOLD
            and value_std <= WHITE_OVERLAY_VALUE_STD_THRESHOLD
        ),
    }


def run(*, pairs_path: Path, rankings_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    pairs = {row["pair_id"]: row for row in pq.read_table(pairs_path).to_pylist()}
    rankings = pq.read_table(rankings_path).to_pylist()
    ranking_index = {row["pair_id"]: row for row in rankings}
    by_board_photo: defaultdict[tuple[str, str], defaultdict[str, list[dict[str, Any]]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    for row in rankings:
        if _accepted(row):
            by_board_photo[(row["board_group_id"], row["photo_file_location_id"])][
                row["side"]
            ].append(row)
    suppressed: dict[str, dict[str, Any]] = {}
    conflicts = []
    hull_cache: dict[str, np.ndarray] = {}
    for (board_id, photo_id), sides in sorted(by_board_photo.items()):
        if not sides.get("F") or not sides.get("B"):
            continue
        for front in sides["F"]:
            for back in sides["B"]:
                front_hull = _projected_hull(front, pairs[front["pair_id"]], hull_cache)
                back_hull = _projected_hull(back, pairs[back["pair_id"]], hull_cache)
                if front_hull is None or back_hull is None:
                    continue
                intersection_over_min, iou = _intersection(front_hull, back_hull)
                if intersection_over_min < MASK_INTERSECTION_OVER_MIN_THRESHOLD:
                    continue
                winner, loser = (
                    (front, back)
                    if _identity_strength(front) >= _identity_strength(back)
                    else (back, front)
                )
                evidence = {
                    "suppressed_by_pair_id": winner["pair_id"],
                    "mask_intersection_over_min": intersection_over_min,
                    "mask_iou": iou,
                    "reason_code": "cross_side_overlapping_higher_identity_mask",
                }
                existing = suppressed.get(loser["pair_id"])
                if existing is None or _identity_strength(winner) > _identity_strength(
                    ranking_index[existing["suppressed_by_pair_id"]]
                ):
                    suppressed[loser["pair_id"]] = evidence
                conflicts.append(
                    {
                        "board_group_id": board_id,
                        "photo_file_location_id": photo_id,
                        "winner_pair_id": winner["pair_id"],
                        "winner_side": winner["side"],
                        "suppressed_pair_id": loser["pair_id"],
                        "suppressed_side": loser["side"],
                        "mask_intersection_over_min": intersection_over_min,
                        "mask_iou": iou,
                        "winner_joint_source_coverage": winner["joint_source_coverage"],
                        "suppressed_joint_source_coverage": loser["joint_source_coverage"],
                        "reason_code": evidence["reason_code"],
                    }
                )
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    annotated = []
    for row in rankings:
        evidence = suppressed.get(row["pair_id"])
        enriched = {
            **row,
            "cross_side_suppressed": evidence is not None,
            "cross_side_suppressed_by_pair_id": evidence["suppressed_by_pair_id"]
            if evidence
            else "",
            "cross_side_mask_intersection_over_min": evidence["mask_intersection_over_min"]
            if evidence
            else None,
            "cross_side_mask_iou": evidence["mask_iou"] if evidence else None,
            "joint_reason_code": evidence["reason_code"] if evidence else "",
            "photo_board_mean_saturation": None,
            "photo_board_bright_low_saturation_fraction": None,
            "photo_board_value_std": None,
            "photo_board_visibility_score": None,
            "photo_strong_white_overlay_detected": False,
            "photo_white_overlay_detected": False,
            "photo_white_overlay_deprioritized": False,
        }
        groups[row["board_side_group_id"]].append(enriched)
        annotated.append(enriched)
    selections = []
    directness_changes = []
    photo_cache: OrderedDict[str, np.ndarray] = OrderedDict()
    white_overlay_deprioritized_pairs: set[str] = set()
    render_hypotheses_collapsed = 0
    for group_id, rows in sorted(groups.items()):
        original = min(rows, key=lambda row: row["cascade_rank"])
        valid = [row for row in rows if _accepted(row) and not row["cross_side_suppressed"]]
        if valid:
            collapsed = _best_render_hypotheses(valid)
            render_hypotheses_collapsed += len(valid) - len(collapsed)
            equivalent = _directness_equivalent(collapsed)
            for row in equivalent:
                row.update(
                    _photo_board_appearance(row, pairs[row["pair_id"]], hull_cache, photo_cache)
                )
            non_overlay = [row for row in equivalent if not row["photo_white_overlay_detected"]]
            utility_candidates = non_overlay or equivalent
            if (
                original in equivalent
                and original["photo_white_overlay_detected"]
                and not original["photo_strong_white_overlay_detected"]
                and non_overlay
            ):
                most_direct_visible = min(
                    non_overlay,
                    key=lambda row: float(row["projective_distortion"] or math.inf),
                )
                if (
                    float(most_direct_visible["projective_distortion"] or math.inf)
                    > float(original["projective_distortion"] or math.inf)
                    + PHOTO_VISIBILITY_MAX_DISTORTION_INCREASE
                ):
                    utility_candidates = equivalent
            for row in equivalent:
                if row not in utility_candidates:
                    row["photo_white_overlay_deprioritized"] = True
                    white_overlay_deprioritized_pairs.add(row["pair_id"])
            selected = min(
                utility_candidates,
                key=lambda row: (
                    float(row["projective_distortion"])
                    if row["projective_distortion"] is not None
                    else math.inf,
                    -float(row["media_quality_score"]),
                    -float(row["joint_source_coverage"] or 0),
                    row["pair_id"],
                ),
            )
            status = "accepted"
            if selected["pair_id"] == original["pair_id"]:
                reason = "identity_leader_retained"
            elif original.get("photo_white_overlay_deprioritized"):
                reason = "white_overlay_deprioritized_within_identity_margin"
            else:
                reason = "directness_reranked_within_identity_margin"
        else:
            unsuppressed = [row for row in rows if not row["cross_side_suppressed"]]
            selected = min(unsuppressed or rows, key=lambda row: row["cascade_rank"])
            status = "uncertain" if selected["geometry_gate"] else "no_plausible_match"
            reason = (
                "cross_side_conflict_abstention"
                if any(row["cross_side_suppressed"] and _accepted(row) for row in rows)
                else "matcher_consensus_absent"
                if status == "uncertain"
                else "geometry_absent"
            )
        selection = {
            **selected,
            "selection_status": status,
            "joint_selection_reason": reason,
            "original_pair_id": original["pair_id"],
            "selection_changed": selected["pair_id"] != original["pair_id"],
            "original_selection_status": (
                "accepted"
                if _accepted(original)
                else "uncertain"
                if original["geometry_gate"]
                else "no_plausible_match"
            ),
        }
        selections.append(selection)
        if status == "accepted" and selected["pair_id"] != original["pair_id"]:
            directness_changes.append(
                {
                    "board_side_group_id": group_id,
                    "original_pair_id": original["pair_id"],
                    "selected_pair_id": selected["pair_id"],
                    "original_projective_distortion": original["projective_distortion"],
                    "selected_projective_distortion": selected["projective_distortion"],
                    "original_joint_source_coverage": original["joint_source_coverage"],
                    "selected_joint_source_coverage": selected["joint_source_coverage"],
                    "reason_code": reason,
                }
            )
    selections.sort(key=lambda row: row["board_side_group_id"])
    annotated.sort(key=lambda row: (row["board_side_group_id"], row["cascade_rank"]))
    conflicts.sort(key=lambda row: (row["board_group_id"], row["photo_file_location_id"]))
    directness_changes.sort(key=lambda row: row["board_side_group_id"])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    outputs = {
        "rankings": stage / "rankings.parquet",
        "selections": stage / "selections.parquet",
        "cross_side_conflicts": stage / "cross_side_conflicts.parquet",
        "directness_changes": stage / "directness_changes.parquet",
    }
    pq.write_table(pa.Table.from_pylist(annotated), outputs["rankings"], compression="zstd")
    pq.write_table(pa.Table.from_pylist(selections), outputs["selections"], compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(conflicts), outputs["cross_side_conflicts"], compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(directness_changes), outputs["directness_changes"], compression="zstd"
    )
    summary = {
        "schema_version": "joint-side-directness-selection/v1",
        "board_side_groups": len(selections),
        "selection_status_counts": dict(
            sorted(Counter(row["selection_status"] for row in selections).items())
        ),
        "cross_side_conflicts": len(conflicts),
        "cross_side_suppressed_pairs": len(suppressed),
        "cross_side_conflict_abstentions": sum(
            row["joint_selection_reason"] == "cross_side_conflict_abstention" for row in selections
        ),
        "directness_reranked_sides": len(directness_changes),
        "render_hypotheses_collapsed": render_hypotheses_collapsed,
        "white_overlay_deprioritized_pairs": len(white_overlay_deprioritized_pairs),
        "white_overlay_deprioritized_sides": len(
            {
                row["board_side_group_id"]
                for row in annotated
                if row["photo_white_overlay_deprioritized"]
            }
        ),
        "selection_changes": sum(row["selection_changed"] for row in selections),
        "mask_contract": {
            "shape": "convex hull of nonzero CAD render pixels projected by q75 homography",
            "intersection_over_min_threshold": MASK_INTERSECTION_OVER_MIN_THRESHOLD,
            "scope": "opposite sides of one board on one exact photo",
        },
        "directness_contract": {
            "identity_source_coverage_margin": IDENTITY_COVERAGE_MARGIN,
            "minimum_fraction_of_best_joint_inliers": IDENTITY_INLIER_FRACTION,
            "objective": "minimum projective distortion only after identity equivalence",
        },
        "photo_overlay_contract": {
            "scope": "deprioritize only within an identity-equivalent accepted set when an alternative is not detected as washed out",
            "bright_low_saturation_fraction_threshold": WHITE_OVERLAY_FRACTION_THRESHOLD,
            "mean_saturation_threshold": WHITE_OVERLAY_SATURATION_THRESHOLD,
            "value_std_threshold": WHITE_OVERLAY_VALUE_STD_THRESHOLD,
            "relative_visibility_score": "mean saturation + value std - bright low-saturation fraction",
            "maximum_projective_distortion_increase": PHOTO_VISIBILITY_MAX_DISTORTION_INCREASE,
            "decoded_photo_cache_size": PHOTO_IMAGE_CACHE_SIZE,
        },
        "pairs_sha256": sha256_file(pairs_path),
        "input_rankings_sha256": sha256_file(rankings_path),
        "consensus_threshold": (
            rankings[0].get("consensus_threshold") if rankings else None
        ),
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "joint-side-directness-selection-success/v1",
        **{f"{key}_sha256": sha256_file(path) for key, path in outputs.items()},
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(pairs_path=args.pairs, rankings_path=args.rankings, output_dir=args.output_dir),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
