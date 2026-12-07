from __future__ import annotations

import cv2
import numpy as np

from ecad_match_bench.stage7_landmark_analysis import (
    _diagonal,
    _fit_human_homography,
    _latest_decisions,
    _project,
    _stats,
)


def test_human_homography_recovers_known_projection() -> None:
    cad = np.asarray([[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0], [45.0, 20.0]])
    expected = np.asarray(
        [[1.7, 0.05, 12.0], [-0.03, 1.4, 8.0], [0.0002, -0.0001, 1.0]]
    )
    photo = _project(expected, cad)
    fitted = _fit_human_homography(cad, photo)
    assert np.allclose(_project(fitted, cad), photo, atol=1e-6)
    corners = _project(fitted, cad[:4])
    assert _diagonal(corners) > 100


def test_latest_decisions_replays_highest_revision() -> None:
    rows = [
        {"subject_id": "a", "revision": 1, "label": "in_progress", "conflict_status": "none"},
        {"subject_id": "a", "revision": 2, "label": "complete", "conflict_status": "none"},
        {"subject_id": "b", "revision": 1, "label": "unusable", "conflict_status": "none"},
    ]
    latest = _latest_decisions(rows, expected_subjects=2)
    assert latest["a"]["label"] == "complete"
    assert latest["b"]["label"] == "unusable"


def test_error_statistics_include_rmse_and_quantiles() -> None:
    result = _stats([0.0, 1.0, 2.0, 3.0])
    assert result["count"] == 4
    assert result["median"] == 1.5
    assert result["rmse"] == np.sqrt(3.5)
    assert result["q95"] > result["q90"]


def test_opencv_dependency_is_available_for_analysis() -> None:
    assert cv2.__version__
