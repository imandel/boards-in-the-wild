"""Validated edge-extrema board-mm to Stage-7 raw-photo transform reconstruction."""

from __future__ import annotations

import json
import math
import re
from typing import Any

_VIEWBOX = re.compile(
    r"^\s*([-+\d.eE]+)[ ,]+([-+\d.eE]+)[ ,]+([-+\d.eE]+)[ ,]+([-+\d.eE]+)\s*$"
)
Matrix = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
Point = tuple[float, float]

# A Stage-7 render frame is a page size quantized to whole mils: every observed `svg_viewbox`
# extent across the accepted registrations is an integer number of mils. A metric board's
# frame is therefore legitimately up to one mil smaller than its own edge extrema, while an
# inch-designed board lands exactly, so exact parity silently selected for imperial boards.
# The marker fallback measured the recovered transforms independently and agreed with this
# tolerance to 1.2e-3 render pixels; see docs/decisions/0027.
RENDER_FRAME_MIL_TOLERANCE_MM = 0.0254
RENDER_FRAME_TOLERANCE_MM = RENDER_FRAME_MIL_TOLERANCE_MM
# The pre-2026-09-03 gate. Two extents taken from the same SVG are not quantized against each
# other, so that parity check stays exact; this also reproduces the older behaviour on demand.
RENDER_FRAME_EXACT_TOLERANCE_MM = 1e-3


def _finite(values: list[float], reason: str) -> None:
    if not all(math.isfinite(value) for value in values):
        raise ValueError(reason)


def determinant(matrix: Matrix) -> float:
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def validate_matrix(matrix: Matrix, *, reason: str) -> Matrix:
    _finite([value for row in matrix for value in row], f"{reason}_nonfinite")
    value = determinant(matrix)
    if not math.isfinite(value) or abs(value) <= 1e-12:
        raise ValueError(f"{reason}_singular")
    return matrix


def multiply(first: Matrix, second: Matrix) -> Matrix:
    result = tuple(
        tuple(sum(first[row][index] * second[index][column] for index in range(3)) for column in range(3))
        for row in range(3)
    )
    return validate_matrix(result, reason="composed_transform")  # type: ignore[arg-type]


def _viewbox(value: Any) -> tuple[float, float, float, float]:
    if isinstance(value, (list, tuple)) and len(value) == 4:
        result = tuple(float(item) for item in value)
    else:
        match = _VIEWBOX.match(str(value))
        if match is None:
            raise ValueError("render_metadata_invalid_svg_viewbox")
        result = tuple(float(item) for item in match.groups())
    _finite(list(result), "render_metadata_nonfinite_svg_viewbox")
    if result[2] <= 0 or result[3] <= 0:
        raise ValueError("render_metadata_invalid_svg_viewbox_extent")
    return result  # type: ignore[return-value]


def _svg_mm_extent(value: Any, *, field: str) -> float:
    match = re.fullmatch(r"\s*([-+\d.eE]+)mm\s*", str(value))
    if match is None:
        raise ValueError(f"render_metadata_invalid_{field}")
    result = float(match[1])
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"render_metadata_invalid_{field}")
    return result


def _render_geometry(metadata: dict[str, Any], *, side: str) -> dict[str, Any]:
    if metadata.get("schema_version") != "unified-registration-render-metadata/v1":
        raise ValueError("unsupported_render_metadata_schema")
    # Deliberately no render-policy gate here. This geometry serves the marker path, which
    # measures board-mm to SVG from injected markers and requires the re-render to be
    # decoded-pixel identical to the frozen render. A region-boardfit render therefore
    # survives only when its frame really is the board fit, and fails closed otherwise.
    # The assuming path, board_to_render_matrix(), keeps its own abstain because it takes
    # frame-equals-extent on trust.
    if side not in {"F", "B"} or metadata.get("side") != side:
        raise ValueError("render_side_mismatch")
    flip = metadata.get("flip_x")
    if not isinstance(flip, bool) or flip != (side == "B"):
        raise ValueError("render_flip_contract_mismatch")
    view_x, view_y, view_width, view_height = _viewbox(metadata.get("svg_viewbox"))
    svg_width_mm = _svg_mm_extent(metadata.get("svg_width"), field="svg_width")
    svg_height_mm = _svg_mm_extent(metadata.get("svg_height"), field="svg_height")
    try:
        source_width, source_height = (float(value) for value in metadata["source_raster_size"])
        crop_x, crop_y, crop_width, crop_height = (
            float(value) for value in metadata["content_crop_xywh"]
        )
        resize_scale = float(metadata["resize_scale"])
        resized_width, resized_height = (float(value) for value in metadata["resized_size"])
        pad_x, pad_y = (float(value) for value in metadata["pad_xy"])
        canvas = float(metadata["canvas_size"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("render_metadata_missing_geometry") from error
    values = [
        source_width,
        source_height,
        crop_x,
        crop_y,
        crop_width,
        crop_height,
        resize_scale,
        resized_width,
        resized_height,
        pad_x,
        pad_y,
        canvas,
    ]
    _finite(values, "render_metadata_nonfinite_geometry")
    if min(
        source_width,
        source_height,
        crop_width,
        crop_height,
        resize_scale,
        resized_width,
        resized_height,
        canvas,
    ) <= 0:
        raise ValueError("render_metadata_nonpositive_geometry")
    if crop_x < 0 or crop_y < 0 or pad_x < 0 or pad_y < 0:
        raise ValueError("render_metadata_negative_geometry_origin")
    if (
        crop_x + crop_width > source_width + 1e-9
        or crop_y + crop_height > source_height + 1e-9
        or pad_x + resized_width > canvas + 1e-9
        or pad_y + resized_height > canvas + 1e-9
    ):
        raise ValueError("render_metadata_geometry_out_of_bounds")
    if abs(resized_width - crop_width * resize_scale) > 1.01 or abs(
        resized_height - crop_height * resize_scale
    ) > 1.01:
        raise ValueError("render_metadata_resize_inconsistent")
    meet_scale = min(source_width / view_width, source_height / view_height)
    return {
        "flip": flip,
        "view_x": view_x,
        "view_y": view_y,
        "view_width": view_width,
        "view_height": view_height,
        "svg_width_mm": svg_width_mm,
        "svg_height_mm": svg_height_mm,
        "source_width": source_width,
        "source_height": source_height,
        "crop_x": crop_x,
        "crop_y": crop_y,
        "crop_width": crop_width,
        "crop_height": crop_height,
        "resize_scale": resize_scale,
        "resized_width": resized_width,
        "resized_height": resized_height,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "canvas": canvas,
        "meet_scale": meet_scale,
        "meet_offset_x": (source_width - view_width * meet_scale) / 2.0,
        "meet_offset_y": (source_height - view_height * meet_scale) / 2.0,
    }


def _compose_svg_affine_to_render(
    board_to_svg: Matrix, geometry: dict[str, Any]
) -> Matrix:
    board_to_svg = validate_matrix(board_to_svg, reason="marker_board_to_svg")
    if any(abs(value) > 1e-12 for value in board_to_svg[2][:2]) or abs(
        board_to_svg[2][2] - 1.0
    ) > 1e-12:
        raise ValueError("marker_board_to_svg_not_affine")
    meet_scale = geometry["meet_scale"]
    svg_to_source: Matrix = (
        (
            meet_scale,
            0.0,
            geometry["meet_offset_x"] - geometry["view_x"] * meet_scale,
        ),
        (
            0.0,
            meet_scale,
            geometry["meet_offset_y"] - geometry["view_y"] * meet_scale,
        ),
        (0.0, 0.0, 1.0),
    )
    source_to_canvas: Matrix = (
        (
            geometry["resize_scale"],
            0.0,
            geometry["pad_x"] - geometry["resize_scale"] * geometry["crop_x"],
        ),
        (
            0.0,
            geometry["resize_scale"],
            geometry["pad_y"] - geometry["resize_scale"] * geometry["crop_y"],
        ),
        (0.0, 0.0, 1.0),
    )
    matrix = multiply(source_to_canvas, multiply(svg_to_source, board_to_svg))
    if geometry["flip"]:
        # Pixel-center convention matches cv2.flip used to create the Stage-7 render.
        flip_matrix: Matrix = (
            (-1.0, 0.0, geometry["canvas"] - 1.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
        matrix = multiply(flip_matrix, matrix)
    return matrix


def board_svg_affine_to_render_matrix(
    board_to_svg: Matrix, metadata: dict[str, Any], *, side: str
) -> tuple[Matrix, dict[str, Any]]:
    """Compose a separately validated board-mm to SVG affine into Stage-7 pixels."""
    geometry = _render_geometry(metadata, side=side)
    if (
        abs(geometry["svg_width_mm"] - geometry["view_width"])
        > RENDER_FRAME_EXACT_TOLERANCE_MM
        or abs(geometry["svg_height_mm"] - geometry["view_height"])
        > RENDER_FRAME_EXACT_TOLERANCE_MM
    ):
        raise ValueError("marker_svg_physical_viewbox_extent_mismatch")
    matrix = _compose_svg_affine_to_render(board_to_svg, geometry)
    details = {
        "transform_contract": "normalized-board-mm_to_stage7-render/marker-affine-v1",
        "render_frame_validation": "marker_affine_rerender_parity/v1",
        "svg_viewbox_xywh": [
            geometry["view_x"],
            geometry["view_y"],
            geometry["view_width"],
            geometry["view_height"],
        ],
        "svg_physical_extent_mm": [
            geometry["svg_width_mm"],
            geometry["svg_height_mm"],
        ],
        "board_to_svg_matrix": [list(row) for row in board_to_svg],
        "cairosvg_preserve_aspect_ratio": "xMidYMid meet",
        "meet_scale": geometry["meet_scale"],
        "meet_offset_xy": [geometry["meet_offset_x"], geometry["meet_offset_y"]],
        "content_crop_xywh": [
            geometry["crop_x"],
            geometry["crop_y"],
            geometry["crop_width"],
            geometry["crop_height"],
        ],
        "resize_scale": geometry["resize_scale"],
        "pad_xy": [geometry["pad_x"], geometry["pad_y"]],
        "canvas_size": geometry["canvas"],
        "b_side_flip_count": 1 if geometry["flip"] else 0,
        "matrix": [list(row) for row in matrix],
    }
    return matrix, details


def board_to_render_matrix(
    board_bbox: tuple[float, float, float, float],
    metadata: dict[str, Any],
    *,
    side: str,
    render_frame_tolerance_mm: float = RENDER_FRAME_TOLERANCE_MM,
) -> tuple[Matrix, dict[str, Any]]:
    """Compose CairoSVG xMidYMid meet, crop, resize, pad, and one B flip."""
    if metadata.get("schema_version") != "unified-registration-render-metadata/v1":
        raise ValueError("unsupported_render_metadata_schema")
    if metadata.get("render_policy") != "mask_silk_edge_boardfit_v1":
        raise ValueError("region_boardfit_abstain")
    if side not in {"F", "B"} or metadata.get("side") != side:
        raise ValueError("render_side_mismatch")
    flip = metadata.get("flip_x")
    if not isinstance(flip, bool) or flip != (side == "B"):
        raise ValueError("render_flip_contract_mismatch")
    view_x, view_y, view_width, view_height = _viewbox(metadata.get("svg_viewbox"))
    svg_width_mm = _svg_mm_extent(metadata.get("svg_width"), field="svg_width")
    svg_height_mm = _svg_mm_extent(metadata.get("svg_height"), field="svg_height")
    try:
        source_width, source_height = (float(value) for value in metadata["source_raster_size"])
        crop_x, crop_y, crop_width, crop_height = (
            float(value) for value in metadata["content_crop_xywh"]
        )
        resize_scale = float(metadata["resize_scale"])
        resized_width, resized_height = (float(value) for value in metadata["resized_size"])
        pad_x, pad_y = (float(value) for value in metadata["pad_xy"])
        canvas = float(metadata["canvas_size"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("render_metadata_missing_geometry") from error
    values = [
        source_width,
        source_height,
        crop_x,
        crop_y,
        crop_width,
        crop_height,
        resize_scale,
        resized_width,
        resized_height,
        pad_x,
        pad_y,
        canvas,
        *board_bbox,
    ]
    _finite(values, "render_metadata_nonfinite_geometry")
    if min(
        source_width, source_height, crop_width, crop_height, resize_scale,
        resized_width, resized_height, canvas,
    ) <= 0:
        raise ValueError("render_metadata_nonpositive_geometry")
    if crop_x < 0 or crop_y < 0 or pad_x < 0 or pad_y < 0:
        raise ValueError("render_metadata_negative_geometry_origin")
    if (
        crop_x + crop_width > source_width + 1e-9
        or crop_y + crop_height > source_height + 1e-9
        or pad_x + resized_width > canvas + 1e-9
        or pad_y + resized_height > canvas + 1e-9
    ):
        raise ValueError("render_metadata_geometry_out_of_bounds")
    if abs(resized_width - crop_width * resize_scale) > 1.01 or abs(
        resized_height - crop_height * resize_scale
    ) > 1.01:
        raise ValueError("render_metadata_resize_inconsistent")
    minimum_x, minimum_y, maximum_x, maximum_y = board_bbox
    if maximum_x <= minimum_x or maximum_y <= minimum_y:
        raise ValueError("board_bbox_degenerate")

    board_width = maximum_x - minimum_x
    board_height = maximum_y - minimum_y
    if (
        abs(board_width - view_width) > render_frame_tolerance_mm
        or abs(board_height - view_height) > render_frame_tolerance_mm
        # The physical extent and the viewBox come from the same SVG and are not quantized
        # against each other, so their parity stays exact whatever the frame tolerance is.
        or abs(svg_width_mm - view_width) > RENDER_FRAME_EXACT_TOLERANCE_MM
        or abs(svg_height_mm - view_height) > RENDER_FRAME_EXACT_TOLERANCE_MM
    ):
        raise ValueError("render_frame_edge_extrema_mismatch")

    meet_scale = min(source_width / view_width, source_height / view_height)
    meet_offset_x = (source_width - view_width * meet_scale) / 2.0
    meet_offset_y = (source_height - view_height * meet_scale) / 2.0
    board_to_source: Matrix = (
        (meet_scale, 0.0, meet_offset_x - minimum_x * meet_scale),
        (0.0, meet_scale, meet_offset_y - minimum_y * meet_scale),
        (0.0, 0.0, 1.0),
    )
    source_to_canvas: Matrix = (
        (resize_scale, 0.0, pad_x - resize_scale * crop_x),
        (0.0, resize_scale, pad_y - resize_scale * crop_y),
        (0.0, 0.0, 1.0),
    )
    matrix = multiply(source_to_canvas, board_to_source)
    if flip:
        # Pixel-center convention matches cv2.flip used to create the Stage-7 render.
        flip_matrix: Matrix = ((-1.0, 0.0, canvas - 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        matrix = multiply(flip_matrix, matrix)
    details = {
        "transform_contract": "normalized-board-mm_to_stage7-render/v1",
        "render_frame_validation": "edge_extrema_svg_physical_parity/v1",
        "render_frame_tolerance_mm": render_frame_tolerance_mm,
        "render_frame_extent_residual_mm": [board_width - view_width, board_height - view_height],
        "edge_extent_mm": [board_width, board_height],
        "svg_viewbox_xywh": [view_x, view_y, view_width, view_height],
        "svg_physical_extent_mm": [svg_width_mm, svg_height_mm],
        "cairosvg_preserve_aspect_ratio": "xMidYMid meet",
        "meet_scale": meet_scale,
        "meet_offset_xy": [meet_offset_x, meet_offset_y],
        "content_crop_xywh": [crop_x, crop_y, crop_width, crop_height],
        "resize_scale": resize_scale,
        "pad_xy": [pad_x, pad_y],
        "canvas_size": canvas,
        "b_side_flip_count": 1 if flip else 0,
        "matrix": [list(row) for row in matrix],
    }
    return matrix, details


def homography_from_json(value: str | list[list[float]]) -> Matrix:
    try:
        raw = json.loads(value) if isinstance(value, str) else value
        if len(raw) != 3 or any(len(row) != 3 for row in raw):
            raise ValueError
        matrix: Matrix = tuple(tuple(float(item) for item in row) for row in raw)  # type: ignore[assignment]
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError("accepted_homography_invalid_shape") from error
    return validate_matrix(matrix, reason="accepted_homography")


def transform_point(matrix: Matrix, point: Point) -> Point:
    x, y = point
    denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if not math.isfinite(denominator) or abs(denominator) <= 1e-12:
        raise ValueError("projected_point_at_infinity")
    result = (
        (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator,
        (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator,
    )
    _finite(list(result), "projected_point_nonfinite")
    return result


def polygon_area(points: list[Point]) -> float:
    if len(points) < 3:
        return 0.0
    return abs(
        sum(
            points[index][0] * points[(index + 1) % len(points)][1]
            - points[(index + 1) % len(points)][0] * points[index][1]
            for index in range(len(points))
        )
        / 2.0
    )


def clip_polygon(points: list[Point], width: float, height: float) -> list[Point]:
    def clip(current: list[Point], inside, intersection) -> list[Point]:
        output: list[Point] = []
        if not current:
            return output
        for point, previous in zip(current, current[-1:] + current[:-1]):
            point_in, previous_in = inside(point), inside(previous)
            if point_in != previous_in:
                output.append(intersection(previous, point))
            if point_in:
                output.append(point)
        return output

    result = points
    boundaries = (
        (lambda p: p[0] >= 0, lambda a, b: (0.0, a[1] + (b[1] - a[1]) * -a[0] / (b[0] - a[0]))),
        (lambda p: p[0] <= width, lambda a, b: (width, a[1] + (b[1] - a[1]) * (width - a[0]) / (b[0] - a[0]))),
        (lambda p: p[1] >= 0, lambda a, b: (a[0] + (b[0] - a[0]) * -a[1] / (b[1] - a[1]), 0.0)),
        (lambda p: p[1] <= height, lambda a, b: (a[0] + (b[0] - a[0]) * (height - a[1]) / (b[1] - a[1]), height)),
    )
    for inside, intersection in boundaries:
        result = clip(result, inside, intersection)
    return result


def project_polygon(
    polygon: list[Point], matrix: Matrix, *, image_width: int, image_height: int
) -> dict[str, Any]:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("photo_dimensions_invalid")
    denominators = [
        matrix[2][0] * point[0] + matrix[2][1] * point[1] + matrix[2][2]
        for point in polygon
    ]
    _finite(denominators, "projected_polygon_nonfinite_denominator")
    if any(abs(value) <= 1e-12 for value in denominators) or min(denominators) < 0 < max(denominators):
        raise ValueError("projected_polygon_crosses_horizon")
    projected = [transform_point(matrix, point) for point in polygon]
    area = polygon_area(projected)
    if not math.isfinite(area) or area <= 1e-9:
        raise ValueError("projected_geometry_degenerate")
    clipped = clip_polygon(projected, float(image_width), float(image_height))
    clipped_area = polygon_area(clipped)
    fraction = clipped_area / area
    if fraction < 1.0 - 1e-9:
        raise ValueError("projected_geometry_out_of_frame")
    xs = [point[0] for point in projected]
    ys = [point[1] for point in projected]
    return {
        "projected_polygon_json": json.dumps([[x, y] for x, y in projected], separators=(",", ":"), allow_nan=False),
        "projected_bbox_xywh_json": json.dumps(
            [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
            separators=(",", ":"),
            allow_nan=False,
        ),
        "projected_area_px2": area,
        "projected_in_frame_fraction": fraction,
    }
