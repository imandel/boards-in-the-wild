"""The shared crop utility. Both text tracks depend on these properties."""

from __future__ import annotations

import numpy as np
import pytest

from ecad_corpus.crops import (
    CROP_IMPLEMENTATION_VERSION,
    crop_polygon,
    local_scale_px_per_mm,
    project_point,
    project_polygon,
)

# 10 px per mm, offset by (100, 50).
SCALE_10 = [[10.0, 0.0, 100.0], [0.0, 10.0, 50.0], [0.0, 0.0, 1.0]]
BOX_MM = [[1.0, 1.0], [3.0, 1.0], [3.0, 2.0], [1.0, 2.0]]


def image(width: int = 400, height: int = 300) -> np.ndarray:
    return np.tile(np.arange(width, dtype=np.uint8), (height, 1))


def test_projection_and_scale_are_consistent() -> None:
    assert project_point((1.0, 1.0), SCALE_10) == (110.0, 60.0)
    assert local_scale_px_per_mm(SCALE_10) == pytest.approx(10.0)
    assert len(project_polygon(BOX_MM, SCALE_10)) == 4


def test_a_degenerate_transform_is_refused_not_approximated() -> None:
    singular = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    with pytest.raises(ValueError):
        local_scale_px_per_mm(singular)
    crop, result = crop_polygon(
        image(), subject_id="s", polygon_mm=BOX_MM, matrix=singular
    )
    assert crop is None and result.status == "refused"


def test_crop_is_cut_from_native_pixels() -> None:
    """The crop must come from the original array, never a resized copy."""
    source = image()
    crop, result = crop_polygon(
        source, subject_id="s", polygon_mm=BOX_MM, matrix=SCALE_10, margin_fraction=0.0
    )
    assert result.status == "ok"
    # 2 mm x 1 mm at 10 px/mm is 20 x 10 px.
    assert result.pixel_box == [110.0, 60.0, 20.0, 10.0]
    assert crop.shape[:2] == (10, 20)
    # Same pixels as the source region: nothing was resampled.
    assert np.array_equal(crop, source[60:70, 110:130])
    assert result.px_per_mm == pytest.approx(10.0)
    assert result.implementation_version == CROP_IMPLEMENTATION_VERSION


def test_margin_expands_the_box_without_moving_the_content() -> None:
    crop, result = crop_polygon(
        image(), subject_id="s", polygon_mm=BOX_MM, matrix=SCALE_10, margin_fraction=0.5
    )
    assert result.status == "ok"
    assert crop.shape[1] > 20 and crop.shape[0] > 10
    assert result.content_width_px == pytest.approx(20.0)
    assert result.content_height_px == pytest.approx(10.0)


def test_content_size_uses_the_oriented_extent_not_the_bounding_box() -> None:
    """A rotated string's axis-aligned box overstates its height, which would make a
    legibility estimate optimistic exactly where it matters."""
    diagonal = [[0.0, 0.0], [2.0, 2.0], [1.9, 2.1], [-0.1, 0.1]]
    _, result = crop_polygon(
        image(), subject_id="s", polygon_mm=diagonal, matrix=SCALE_10
    )
    assert result.status == "ok"
    # Content is a long thin bar: about 28 px long and 1.4 px tall, not 20 x 21.
    assert result.content_width_px == pytest.approx(28.28, abs=0.2)
    assert result.content_height_px == pytest.approx(1.41, abs=0.2)


def test_a_polygon_outside_the_frame_is_refused() -> None:
    away = [[500.0, 500.0], [502.0, 500.0], [502.0, 501.0], [500.0, 501.0]]
    crop, result = crop_polygon(image(), subject_id="s", polygon_mm=away, matrix=SCALE_10)
    assert crop is None
    assert result.reason_code == "polygon_outside_frame"
    # The scale is still reported: the transform was fine, the geometry was not.
    assert result.px_per_mm == pytest.approx(10.0)


def test_a_partly_visible_polygon_is_cropped_and_flagged() -> None:
    # -20 mm maps to -100 px, so this genuinely straddles the left edge of the frame.
    edge = [[-20.0, 1.0], [1.0, 1.0], [1.0, 2.0], [-20.0, 2.0]]
    crop, result = crop_polygon(
        image(), subject_id="s", polygon_mm=edge, matrix=SCALE_10, margin_fraction=0.0
    )
    assert result.status == "ok"
    assert result.clamped_to_frame is True
    assert crop.shape[0] > 0


def test_a_sliver_is_refused_rather_than_returned_empty() -> None:
    sliver = [[1.0, 1.0], [1.02, 1.0], [1.02, 1.01], [1.0, 1.01]]
    crop, result = crop_polygon(
        image(), subject_id="s", polygon_mm=sliver, matrix=SCALE_10, margin_fraction=0.0
    )
    assert crop is None
    assert result.reason_code == "crop_below_minimum_side"


def test_deskew_rotates_the_long_axis_horizontal() -> None:
    pytest.importorskip("PIL")
    diagonal = [[1.0, 1.0], [3.0, 3.0], [2.9, 3.1], [0.9, 1.1]]
    upright, plain = crop_polygon(
        image(), subject_id="s", polygon_mm=diagonal, matrix=SCALE_10, deskew=False
    )
    turned, spun = crop_polygon(
        image(), subject_id="s", polygon_mm=diagonal, matrix=SCALE_10, deskew=True
    )
    assert plain.rotation_applied_deg is None
    assert spun.rotation_applied_deg == pytest.approx(45.0, abs=1.0)
    # Deskewing a diagonal bar makes it wider than tall.
    assert turned.shape[1] / turned.shape[0] > upright.shape[1] / upright.shape[0]


def test_refusals_carry_a_reason_and_serialise() -> None:
    _, result = crop_polygon(
        image(), subject_id="subject-1", polygon_mm=[[0.0, 0.0], [1.0, 0.0]], matrix=SCALE_10
    )
    assert result.status == "refused"
    assert result.reason_code == "polygon_needs_three_points"
    assert "subject-1" in result.to_json()
