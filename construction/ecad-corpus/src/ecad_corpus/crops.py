"""Project CAD geometry into a photograph and cut crops at native resolution.

Both text-recognition tracks need the same operation: take a polygon known in board
millimetres, place it in a photograph through an accepted board-to-photo homography, and
produce an image crop plus enough provenance to know what was cut and how big the content
really was. Two implementations of this would diverge and one would silently be wrong, so
it lives here and is consumed by both.

Two properties are load-bearing and are the reason this is not three lines of slicing:

**Crop at native resolution.** Recognition pipelines commonly resize a whole photograph to
a fixed working size before reading it. Doing that discards resolution the sensor captured:
on a 4000 px photograph handed to a 1024 px pipeline, text arrives about four times smaller
than it was recorded. Cropping from the original pixels and handing the recogniser a small
sharp crop costs nothing and is usually a larger gain than any model change.

**Refuse rather than return something plausible.** A polygon that lands outside the frame,
or degenerates to a sliver, yields a refusal with a reason code. An empty or silently
clamped array that still looks like an image is how a bad transform becomes a bad metric.

Nothing here assumes a cluster, an executor, or a particular image library beyond a lazily
imported ``PIL`` for the optional deskew.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

CROP_IMPLEMENTATION_VERSION = "ecad-crop-projection/v1"

Point = tuple[float, float]
Matrix = list[list[float]]


@dataclass(frozen=True, slots=True)
class CropResult:
    """A crop and the provenance needed to interpret or reproduce it."""

    subject_id: str
    status: str
    reason_code: str
    # Axis-aligned pixel box actually cut, as (left, top, width, height).
    pixel_box: list[float] | None = None
    polygon_px: list[list[float]] = field(default_factory=list)
    px_per_mm: float | None = None
    content_height_px: float | None = None
    content_width_px: float | None = None
    rotation_applied_deg: float | None = None
    clamped_to_frame: bool = False
    implementation_version: str = CROP_IMPLEMENTATION_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def project_point(point: Point, matrix: Matrix) -> Point:
    """Apply a 3x3 homography to one point in board millimetres."""
    (a, b, c), (d, e, f), (g, h, i) = matrix
    x, y = point
    denominator = g * x + h * y + i
    if not math.isfinite(denominator) or abs(denominator) < 1e-12:
        raise ValueError("degenerate_homography_denominator")
    return (a * x + b * y + c) / denominator, (d * x + e * y + f) / denominator


def project_polygon(polygon_mm: list[list[float]] | list[Point], matrix: Matrix) -> list[list[float]]:
    if len(polygon_mm) < 3:
        raise ValueError("polygon_needs_three_points")
    return [list(project_point((float(p[0]), float(p[1])), matrix)) for p in polygon_mm]


def local_scale_px_per_mm(matrix: Matrix) -> float:
    """First-order millimetre-to-pixel scale of a board-to-photo homography.

    The affine part's area scale. Under mild perspective this is the right single number and
    it does not pretend to be exact; callers needing per-point accuracy should project the
    polygon and measure it directly, which is what :func:`crop_polygon` does.
    """
    (a, b, _), (c, d, _), *_ = matrix
    determinant = abs(a * d - b * c)
    if not math.isfinite(determinant) or determinant <= 0:
        raise ValueError("degenerate_homography_scale")
    return determinant**0.5


def _oriented_extent(polygon: list[list[float]]) -> tuple[float, float, float]:
    """Return (width, height, angle_deg) of the polygon's dominant orientation.

    Text and package markings are rotated with their part, and the axis-aligned bounding box
    of a rotated string overstates its height badly -- which would make a legibility estimate
    optimistic exactly where it matters. The longest edge defines the reading direction.
    """
    longest = 0.0
    angle = 0.0
    count = len(polygon)
    for index in range(count):
        x0, y0 = polygon[index]
        x1, y1 = polygon[(index + 1) % count]
        length = math.hypot(x1 - x0, y1 - y0)
        if length > longest:
            longest, angle = length, math.degrees(math.atan2(y1 - y0, x1 - x0))
    radians = math.radians(-angle)
    cos, sin = math.cos(radians), math.sin(radians)
    spun = [(x * cos - y * sin, x * sin + y * cos) for x, y in polygon]
    xs = [p[0] for p in spun]
    ys = [p[1] for p in spun]
    return max(xs) - min(xs), max(ys) - min(ys), angle


def _deskew(
    crop: Any,
    polygon_px: list[list[float]],
    origin: tuple[int, int],
    angle: float,
    margin_fraction: float,
) -> tuple[Any, float]:
    """Rotate ``crop`` so the polygon's long axis is horizontal, then cut it tight.
    Rotating alone is not enough: expanding the canvas of a diagonal bar leaves a square
    image with the content lying across it, which is not what a recogniser wants and makes
    the returned shape meaningless. The polygon is therefore rotated by the same transform
    ``PIL`` applies and the tight box around it is cut from the rotated canvas.
    """
    import numpy as np
    from PIL import Image
    turned = Image.fromarray(crop).rotate(angle, resample=Image.BILINEAR, expand=True)
    radians = math.radians(angle)
    cos, sin = math.cos(radians), math.sin(radians)
    old_centre = (crop.shape[1] / 2.0, crop.shape[0] / 2.0)
    new_centre = (turned.width / 2.0, turned.height / 2.0)
    moved = []
    for x, y in polygon_px:
        local_x = x - origin[0] - old_centre[0]
        local_y = y - origin[1] - old_centre[1]
        moved.append(
            (
                local_x * cos + local_y * sin + new_centre[0],
                -local_x * sin + local_y * cos + new_centre[1],
            )
        )
    xs = [p[0] for p in moved]
    ys = [p[1] for p in moved]
    pad_x = (max(xs) - min(xs)) * margin_fraction
    pad_y = (max(ys) - min(ys)) * margin_fraction
    x0 = max(int(math.floor(min(xs) - pad_x)), 0)
    y0 = max(int(math.floor(min(ys) - pad_y)), 0)
    x1 = min(int(math.ceil(max(xs) + pad_x)), turned.width)
    y1 = min(int(math.ceil(max(ys) + pad_y)), turned.height)
    tight = np.asarray(turned)[y0:y1, x0:x1]
    # A degenerate tight box means the rotation mapping disagreed with the content; keep the
    # rotated canvas rather than returning nothing, and let the caller see the rotation.
    return (tight if tight.size and min(tight.shape[:2]) >= 1 else np.asarray(turned)), angle


def crop_polygon(
    image: Any,
    *,
    subject_id: str,
    polygon_mm: list[list[float]] | list[Point],
    matrix: Matrix,
    margin_fraction: float = 0.15,
    min_side_px: float = 4.0,
    deskew: bool = False,
) -> tuple[Any | None, CropResult]:
    """Cut ``polygon_mm`` out of ``image`` at native resolution.

    ``image`` is any ``numpy``-style array indexed ``[row, column]``; nothing about its dtype
    or channel count is assumed. Returns ``(crop, result)``, where ``crop`` is ``None``
    whenever ``result.status`` is not ``"ok"`` -- there is deliberately no partial success.

    Set ``deskew`` to rotate the crop so the polygon's long axis is horizontal, which is what
    a text recogniser expects. It costs a resample, so it is opt-in.
    """
    try:
        polygon_px = project_polygon(polygon_mm, matrix)
        scale = local_scale_px_per_mm(matrix)
    except ValueError as error:
        return None, CropResult(subject_id, "refused", str(error))

    width, height, angle = _oriented_extent(polygon_px)
    if not all(math.isfinite(value) for point in polygon_px for value in point):
        return None, CropResult(subject_id, "refused", "projected_polygon_nonfinite")

    frame_height, frame_width = image.shape[0], image.shape[1]
    xs = [p[0] for p in polygon_px]
    ys = [p[1] for p in polygon_px]
    pad_x = (max(xs) - min(xs)) * margin_fraction
    pad_y = (max(ys) - min(ys)) * margin_fraction
    left, top = min(xs) - pad_x, min(ys) - pad_y
    right, bottom = max(xs) + pad_x, max(ys) + pad_y

    if right <= 0 or bottom <= 0 or left >= frame_width or top >= frame_height:
        return None, CropResult(subject_id, "refused", "polygon_outside_frame", px_per_mm=scale)

    clamped = left < 0 or top < 0 or right > frame_width or bottom > frame_height
    x0, y0 = max(int(math.floor(left)), 0), max(int(math.floor(top)), 0)
    x1, y1 = min(int(math.ceil(right)), frame_width), min(int(math.ceil(bottom)), frame_height)
    if x1 - x0 < min_side_px or y1 - y0 < min_side_px:
        return None, CropResult(
            subject_id, "refused", "crop_below_minimum_side", px_per_mm=scale, clamped_to_frame=clamped
        )

    crop = image[y0:y1, x0:x1]
    rotation = None
    if deskew and abs(angle) > 0.5:
        crop, rotation = _deskew(crop, polygon_px, (x0, y0), angle, margin_fraction)

    return crop, CropResult(
        subject_id=subject_id,
        status="ok",
        reason_code="ok",
        pixel_box=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
        polygon_px=polygon_px,
        px_per_mm=scale,
        # Oriented extent, not the axis-aligned box: this is the size of the *content*.
        content_height_px=height,
        content_width_px=width,
        rotation_applied_deg=rotation,
        clamped_to_frame=clamped,
    )


__all__ = [
    "CROP_IMPLEMENTATION_VERSION",
    "CropResult",
    "crop_polygon",
    "local_scale_px_per_mm",
    "project_point",
    "project_polygon",
]
