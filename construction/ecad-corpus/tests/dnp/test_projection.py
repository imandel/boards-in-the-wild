import pytest

from ecad_corpus.dnp.projection import (
    board_mm_to_legacy_render_px,
    project_component,
    transform_homography,
)


def test_composes_board_render_and_photo_transforms() -> None:
    component = {
        "geometry_valid": True,
        "bbox_min_x_mm": 10.0,
        "bbox_min_y_mm": 20.0,
        "bbox_max_x_mm": 12.0,
        "bbox_max_y_mm": 21.0,
    }
    metadata = {
        "width": 1200,
        "crop_x": 0,
        "crop_y": 0,
        "crop_scale": 1,
        "pad_xo": 0,
        "pad_yo": 0,
        "px_per_mm_svg": 10,
        "px_per_mm_y_svg": 10,
        "vb_origin_x_mm": 0,
        "vb_origin_y_mm": 0,
        "flip_x": False,
    }
    homography = [[2, 0, 5], [0, 2, 7], [0, 0, 1]]
    result = project_component(
        component,
        render_metadata=metadata,
        homography=homography,
        image_width=1000,
        image_height=1000,
    )
    assert result["projected_polygon_xy"][0] == [205.0, 407.0]
    assert result["projected_short_edge_px"] == pytest.approx(20)
    assert result["projected_long_edge_px"] == pytest.approx(40)
    assert result["projected_in_frame_fraction"] == pytest.approx(1)


def test_reports_partially_off_frame_geometry() -> None:
    component = {
        "geometry_valid": True,
        "bbox_min_x_mm": -1.0,
        "bbox_min_y_mm": 2.0,
        "bbox_max_x_mm": 1.0,
        "bbox_max_y_mm": 4.0,
    }
    metadata = {"px_per_mm_svg": 10, "px_per_mm_y_svg": 10}
    result = project_component(
        component,
        render_metadata=metadata,
        homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        image_width=100,
        image_height=100,
    )
    assert result["projected_in_frame_fraction"] == pytest.approx(0.5)


def test_back_flip_and_singular_homography() -> None:
    assert board_mm_to_legacy_render_px(
        10,
        5,
        {"width": 1200, "px_per_mm_svg": 10, "px_per_mm_y_svg": 10, "flip_x": True},
    ) == (1100.0, 50.0)
    with pytest.raises(ValueError, match="singular_projected_point"):
        transform_homography((1, 2), [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
