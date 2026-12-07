from __future__ import annotations

import cv2
import numpy as np

from ecad_match_bench.joint_side_selection import (
    _best_render_hypotheses,
    _directness_equivalent,
    _intersection,
    _photo_board_appearance,
)


def test_projected_mask_intersection_distinguishes_overlap() -> None:
    left = np.asarray([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    overlap = np.asarray([[2, 0], [12, 0], [12, 10], [2, 10]], dtype=np.float32)
    separate = np.asarray([[20, 0], [30, 0], [30, 10], [20, 10]], dtype=np.float32)
    intersection_over_min, iou = _intersection(left, overlap)
    assert abs(intersection_over_min - 0.8) < 1e-6
    assert abs(iou - (80 / 120)) < 1e-6
    assert _intersection(left, separate) == (0.0, 0.0)


def test_directness_candidates_must_remain_identity_equivalent() -> None:
    candidates = [
        {
            "joint_source_coverage": 1.0,
            "loma_inlier_count": 100,
            "q75_inlier_count": 80,
        },
        {
            "joint_source_coverage": 0.875,
            "loma_inlier_count": 60,
            "q75_inlier_count": 50,
        },
        {
            "joint_source_coverage": 0.75,
            "loma_inlier_count": 200,
            "q75_inlier_count": 200,
        },
        {
            "joint_source_coverage": 0.9375,
            "loma_inlier_count": 20,
            "q75_inlier_count": 20,
        },
    ]
    assert _directness_equivalent(candidates) == candidates[:2]


def test_photo_board_appearance_detects_washed_out_overlay(tmp_path) -> None:
    render = np.zeros((100, 100), dtype=np.uint8)
    render[10:90, 10:90] = 255
    washed = np.full((100, 100, 3), 245, dtype=np.uint8)
    colored = np.zeros((100, 100, 3), dtype=np.uint8)
    colored[:, :] = (170, 80, 20)
    render_path = tmp_path / "render.png"
    washed_path = tmp_path / "washed.png"
    colored_path = tmp_path / "colored.png"
    assert cv2.imwrite(str(render_path), render)
    assert cv2.imwrite(str(washed_path), washed)
    assert cv2.imwrite(str(colored_path), colored)
    row = {"q75_homography_json": "[[1,0,0],[0,1,0],[0,0,1]]"}
    washed_metrics = _photo_board_appearance(
        row,
        {"render_path": str(render_path), "photo_path": str(washed_path)},
        {},
        {},
    )
    colored_metrics = _photo_board_appearance(
        row,
        {"render_path": str(render_path), "photo_path": str(colored_path)},
        {},
        {},
    )
    assert washed_metrics["photo_white_overlay_detected"]
    assert not colored_metrics["photo_white_overlay_detected"]


def test_render_hypotheses_collapse_to_strongest_consensus_per_photo() -> None:
    candidates = [
        {
            "photo_file_location_id": "same-photo",
            "loma_roma_corner_delta": 0.019,
            "joint_source_coverage": 1.0,
            "loma_inlier_count": 100,
            "q75_inlier_count": 100,
            "pair_id": "clean",
        },
        {
            "photo_file_location_id": "same-photo",
            "loma_roma_corner_delta": 0.002,
            "joint_source_coverage": 0.5,
            "loma_inlier_count": 50,
            "q75_inlier_count": 50,
            "pair_id": "baseline",
        },
        {
            "photo_file_location_id": "other-photo",
            "loma_roma_corner_delta": 0.005,
            "joint_source_coverage": 0.5,
            "loma_inlier_count": 50,
            "q75_inlier_count": 50,
            "pair_id": "other",
        },
    ]
    assert {row["pair_id"] for row in _best_render_hypotheses(candidates)} == {
        "baseline",
        "other",
    }
