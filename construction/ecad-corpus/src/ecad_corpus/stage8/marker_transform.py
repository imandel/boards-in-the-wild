"""Fail-closed marker-derived board-mm to Stage-7 render transform recovery.

This module intentionally reproduces the Stage-7 registration render recipe.  It first
proves that an unmodified temporary board copy regenerates the receipt-bound pixels and
metadata.  Only then does it export a second temporary copy with four interior User.1
markers and recover a board-mm to SVG affine from their uniquely sized circles.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .transforms import (
    Matrix,
    Point,
    board_svg_affine_to_render_matrix,
    transform_point,
    validate_matrix,
)

# v4 (2026-09-29): the four markers must be the last four children of their black-filled
# group, but the group may also hold earlier same-style plot items (KiCad merges consecutive
# same-style items across layers into one <g>). v3 refused any such group outright; the
# held-out residual, radius-scale agreement, radius-collision refusal and pixel-identical
# re-render are unchanged and are what identify the markers.
MARKER_FALLBACK_CONTRACT = "stage8-marker-derived-render-transform/v4"
KICAD_APPIMAGE_ARTIFACT_CONTRACT = "self-contained-kicad-appimage/v1"
KICAD_APPIMAGE_INVOCATION_CONTRACT = "appimage-extract-run-local-tmp-kicad-cli/v1"
KICAD_APPIMAGE_INVOCATION_ENVIRONMENT = {"APPIMAGE_EXTRACT_AND_RUN": "1"}
PINNED_KICAD_APPIMAGE_SHA256 = "637e3826fee924071a740c9e029c523936096700df08295e360acf979928a349"
PINNED_KICAD_CLI_VERSION = "10.0.3"
KICAD_APPIMAGE_VERSION_TIMEOUT_SECONDS = 180
KICAD_APPIMAGE_EXPORT_TIMEOUT_SECONDS = 300
SOURCE_RASTER_SIZE = 1600
CANVAS_SIZE = 1200
CONTENT_SIZE = 1120
MARKER_LAYER = "User.1"
# The two Stage-7 render recipes, each pinned to the exact layer set it plots. A region
# recovery render omits Edge.Cuts because its outline was not trusted, so reproducing it
# requires plotting what it actually plotted. Deriving the layer set from the policy, rather
# than trusting the receipt's own string or hardcoding one recipe, keeps an unknown policy
# and a receipt whose layers disagree with its policy both refusable.
RENDER_RECIPE_LAYERS = {
    "mask_silk_edge_boardfit_v1": ("Edge.Cuts", "{side}.Mask", "{side}.SilkS"),
    "mask_silk_region_boardfit_v1": ("{side}.Mask", "{side}.SilkS"),
}
MARKER_RESIDUAL_TOLERANCE_SVG = 2e-4
_RADIUS_TOLERANCE_SVG = 7.5e-5
_SHA256 = frozenset("0123456789abcdef")
_TRANSFORM_COMMAND = re.compile(r"([A-Za-z]+)\s*\(([^)]*)\)")
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass(frozen=True, slots=True)
class Marker:
    marker_id: str
    center: Point
    radius: float


@dataclass(frozen=True, slots=True)
class MarkerRuntime:
    """Validated self-contained renderer bytes and deterministic provenance."""

    appimage_bytes: bytes
    appimage_sha256: str
    kicad_version: str
    artifact_contract: str
    invocation_contract: str
    invocation_environment: dict[str, str]
    library_versions: dict[str, str]


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _validate_sha256(value: str, *, reason: str) -> str:
    if len(value) != 64 or any(character not in _SHA256 for character in value):
        raise ValueError(reason)
    return value


def _render_dependencies() -> tuple[Any, Any, Any, dict[str, str]]:
    try:
        import cairocffi
        import cairosvg
        import cv2
        import numpy as np
    except ImportError as error:
        raise ValueError("marker_fallback_render_dependencies_unavailable") from error
    versions = {
        "cairosvg": str(cairosvg.__version__),
        "cairo": str(cairocffi.cairo_version_string()),
        "opencv": str(cv2.__version__),
        "numpy": str(np.__version__),
    }
    return cairosvg, cv2, np, versions


def _open_regular_executable(path: Path) -> int:
    observed = os.lstat(path)
    if stat.S_ISLNK(observed.st_mode) or not stat.S_ISREG(observed.st_mode):
        raise ValueError("marker_fallback_kicad_appimage_not_regular")
    if observed.st_mode & 0o111 == 0:
        raise ValueError("marker_fallback_kicad_appimage_not_executable")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    opened = os.fstat(descriptor)
    if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino, opened.st_size) != (
        observed.st_dev,
        observed.st_ino,
        observed.st_size,
    ):
        os.close(descriptor)
        raise ValueError("marker_fallback_kicad_appimage_identity_drift")
    return descriptor


def _validate_appimage_header(header: bytes) -> None:
    if (
        len(header) < 11
        or header[:4] != b"\x7fELF"
        or header[8:10] != b"AI"
        or header[10]
        not in {
            1,
            2,
        }
    ):
        raise ValueError("marker_fallback_renderer_not_appimage")


def _read_appimage(path: Path) -> bytes:
    descriptor = _open_regular_executable(path)
    try:
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            payload = stream.read()
    finally:
        os.close(descriptor)
    _validate_appimage_header(payload[:16])
    return payload


def _appimage_sha256(path: Path) -> str:
    descriptor = _open_regular_executable(path)
    digest = hashlib.sha256()
    try:
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            header = stream.read(16)
            _validate_appimage_header(header)
            digest.update(header)
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    finally:
        os.close(descriptor)
    return digest.hexdigest()


def _write_runtime_appimage(root: Path, runtime: MarkerRuntime) -> Path:
    destination = root / "validated-kicad.AppImage"
    destination.write_bytes(runtime.appimage_bytes)
    destination.chmod(0o700)
    if _appimage_sha256(destination) != runtime.appimage_sha256:
        raise ValueError("marker_fallback_kicad_appimage_copy_mismatch")
    return destination


def _appimage_cli_command(appimage: Path, *arguments: str) -> list[str]:
    return [str(appimage), "kicad-cli", *arguments]


def _appimage_cli_environment(extract_tmpdir: Path) -> dict[str, str]:
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("APPIMAGE_")
    }
    environment.update(KICAD_APPIMAGE_INVOCATION_ENVIRONMENT)
    environment["TMPDIR"] = str(extract_tmpdir)
    return environment


def _run_version(appimage: Path) -> str:
    try:
        with tempfile.TemporaryDirectory(prefix="ecad-appimage-extract-", dir="/tmp") as temporary:
            result = subprocess.run(
                _appimage_cli_command(appimage, "--version"),
                check=True,
                capture_output=True,
                text=True,
                timeout=KICAD_APPIMAGE_VERSION_TIMEOUT_SECONDS,
                env=_appimage_cli_environment(Path(temporary)),
            )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("marker_fallback_kicad_version_probe_failed") from error
    return result.stdout.strip()


def prepare_marker_runtime(
    kicad_appimage: Path,
    *,
    expected_sha256: str,
    expected_version: str,
    artifact_contract: str,
    invocation_contract: str,
    invocation_environment: dict[str, str],
) -> MarkerRuntime:
    """Validate the exact caller-supplied AppImage and freeze its bytes for the shard."""
    _validate_sha256(expected_sha256, reason="marker_fallback_kicad_appimage_invalid_sha256")
    if artifact_contract != KICAD_APPIMAGE_ARTIFACT_CONTRACT:
        raise ValueError("marker_fallback_renderer_artifact_contract_mismatch")
    if invocation_contract != KICAD_APPIMAGE_INVOCATION_CONTRACT:
        raise ValueError("marker_fallback_renderer_invocation_contract_mismatch")
    if invocation_environment != KICAD_APPIMAGE_INVOCATION_ENVIRONMENT:
        raise ValueError("marker_fallback_renderer_invocation_environment_mismatch")
    if not expected_version or expected_version.strip() != expected_version:
        raise ValueError("marker_fallback_kicad_version_invalid")
    appimage_bytes = _read_appimage(kicad_appimage)
    if _digest(appimage_bytes) != expected_sha256:
        raise ValueError("marker_fallback_kicad_appimage_sha256_mismatch")
    _, _, _, versions = _render_dependencies()
    runtime = MarkerRuntime(
        appimage_bytes=appimage_bytes,
        appimage_sha256=expected_sha256,
        kicad_version=expected_version,
        artifact_contract=artifact_contract,
        invocation_contract=invocation_contract,
        invocation_environment=dict(invocation_environment),
        library_versions=versions,
    )
    with tempfile.TemporaryDirectory(prefix="ecad-marker-cli-") as temporary:
        observed_version = _run_version(_write_runtime_appimage(Path(temporary), runtime))
    if observed_version != expected_version:
        raise ValueError("marker_fallback_kicad_version_mismatch")
    return MarkerRuntime(
        appimage_bytes=appimage_bytes,
        appimage_sha256=expected_sha256,
        kicad_version=observed_version,
        artifact_contract=artifact_contract,
        invocation_contract=invocation_contract,
        invocation_environment=dict(invocation_environment),
        library_versions=versions,
    )


def marker_layout(board_bbox: tuple[float, float, float, float]) -> tuple[Marker, ...]:
    minimum_x, minimum_y, maximum_x, maximum_y = board_bbox
    values = list(board_bbox)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("marker_fallback_board_bbox_nonfinite")
    width, height = maximum_x - minimum_x, maximum_y - minimum_y
    if width <= 0 or height <= 0:
        raise ValueError("marker_fallback_board_bbox_degenerate")
    radius_unit = min(0.1, min(width, height) * 0.004)
    if radius_unit < 0.001:
        raise ValueError("marker_fallback_board_too_small")
    positions = ((0.23, 0.27), (0.73, 0.24), (0.28, 0.72), (0.67, 0.69))
    factors = (0.59, 0.73, 0.89, 1.0)
    markers = tuple(
        Marker(
            marker_id=f"marker_{index}",
            center=(minimum_x + fx * width, minimum_y + fy * height),
            radius=radius_unit * factor,
        )
        for index, ((fx, fy), factor) in enumerate(zip(positions, factors, strict=True))
    )
    for marker in markers:
        x, y = marker.center
        if not (
            minimum_x < x - marker.radius < x + marker.radius < maximum_x
            and minimum_y < y - marker.radius < y + marker.radius < maximum_y
        ):
            raise ValueError("marker_fallback_marker_outside_board_bbox")
    for index, marker in enumerate(markers):
        for other in markers[index + 1 :]:
            if math.dist(marker.center, other.center) <= marker.radius + other.radius:
                raise ValueError("marker_fallback_marker_collision")
    return markers


def _top_level_close(text: str) -> int:
    first = len(text) - len(text.lstrip())
    if not re.match(r"\(kicad_pcb(?=\s|\))", text[first:]):
        raise ValueError("marker_fallback_not_kicad_board")
    depth = 0
    quoted = escaped = False
    close = None
    for index in range(first, len(text)):
        character = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("marker_fallback_malformed_board")
            if depth == 0:
                close = index
                break
    if close is None or quoted or text[close + 1 :].strip():
        raise ValueError("marker_fallback_malformed_board")
    return close


def inject_markers(board_text: str, markers: tuple[Marker, ...]) -> str:
    """Append deterministic top-level markers before the board's final close."""
    if len(markers) != 4 or len({marker.radius for marker in markers}) != 4:
        raise ValueError("marker_fallback_marker_contract_invalid")
    close = _top_level_close(board_text)
    rows = []
    for marker in markers:
        x, y = marker.center
        rows.append(
            "  (gr_circle "
            f"(center {x:.9g} {y:.9g}) "
            f"(end {x + marker.radius:.9g} {y:.9g}) "
            "(stroke (width 0) (type default)) "
            f'(fill solid) (layer "{MARKER_LAYER}"))'
        )
    separator = "" if board_text[:close].endswith("\n") else "\n"
    return board_text[:close] + separator + "\n".join(rows) + "\n" + board_text[close:]


def _export_svg(*, board: Path, layers: str, destination: Path, appimage: Path) -> bytes:
    try:
        with tempfile.TemporaryDirectory(prefix="ecad-appimage-extract-", dir="/tmp") as temporary:
            subprocess.run(
                _appimage_cli_command(
                    appimage,
                    "pcb",
                    "export",
                    "svg",
                    "--layers",
                    layers,
                    "--black-and-white",
                    "--exclude-drawing-sheet",
                    "--mode-single",
                    "--fit-page-to-board",
                    "-o",
                    str(destination),
                    str(board),
                ),
                check=True,
                capture_output=True,
                timeout=KICAD_APPIMAGE_EXPORT_TIMEOUT_SECONDS,
                env=_appimage_cli_environment(Path(temporary)),
            )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("marker_fallback_kicad_export_failed") from error
    observed = os.lstat(destination)
    if stat.S_ISLNK(observed.st_mode) or not stat.S_ISREG(observed.st_mode):
        raise ValueError("marker_fallback_svg_not_regular")
    return destination.read_bytes()


def _svg_metadata(svg: bytes) -> dict[str, str]:
    if b"<!ENTITY" in svg.upper():
        raise ValueError("marker_fallback_svg_unsafe_xml")
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as error:
        raise ValueError("marker_fallback_svg_parse_failed") from error
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise ValueError("marker_fallback_svg_root_invalid")
    return {
        "svg_viewbox": root.attrib.get("viewBox", ""),
        "svg_width": root.attrib.get("width", ""),
        "svg_height": root.attrib.get("height", ""),
    }


def rasterize_boardfit(svg: bytes, *, side: str) -> tuple[Any, dict[str, Any]]:
    """Exact copy of the receipt-producing Stage-7 crop/resize/pad recipe."""
    if side not in {"F", "B"}:
        raise ValueError("marker_fallback_side_invalid")
    cairosvg, cv2, np, _ = _render_dependencies()
    try:
        png = cairosvg.svg2png(
            bytestring=svg,
            output_width=SOURCE_RASTER_SIZE,
            output_height=SOURCE_RASTER_SIZE,
            background_color="white",
        )
    except Exception as error:
        raise ValueError("marker_fallback_svg_rasterization_failed") from error
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("marker_fallback_svg_raster_decode_failed")
    feature = 255 - image
    ys, xs = np.nonzero(feature > 2)
    if len(xs) < 32:
        raise ValueError("marker_fallback_render_insufficient_pixels")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = feature[y0:y1, x0:x1]
    scale = CONTENT_SIZE / max(crop.shape)
    width = max(1, round(crop.shape[1] * scale))
    height = max(1, round(crop.shape[0] * scale))
    resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    output = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    pad_x = (CANVAS_SIZE - width) // 2
    pad_y = (CANVAS_SIZE - height) // 2
    output[pad_y : pad_y + height, pad_x : pad_x + width] = resized
    flip_x = side == "B"
    if flip_x:
        output = cv2.flip(output, 1)
    return output, {
        **_svg_metadata(svg),
        "source_raster_size": [SOURCE_RASTER_SIZE, SOURCE_RASTER_SIZE],
        "content_crop_xywh": [x0, y0, x1 - x0, y1 - y0],
        "resize_scale": scale,
        "resized_size": [width, height],
        "pad_xy": [pad_x, pad_y],
        "canvas_size": CANVAS_SIZE,
        "flip_x": flip_x,
        "nonzero_pixels": int(np.count_nonzero(output)),
    }


def _style(element: ET.Element) -> dict[str, str]:
    result: dict[str, str] = {}
    for declaration in element.attrib.get("style", "").split(";"):
        if ":" in declaration:
            key, value = declaration.split(":", 1)
            result[key.strip().lower()] = value.strip().lower()
    return result


def _identity_transform(value: str) -> bool:
    if not value.strip():
        return True
    cursor = 0
    for match in _TRANSFORM_COMMAND.finditer(value):
        if value[cursor : match.start()].strip(" ,\t\r\n"):
            return False
        cursor = match.end()
        name = match[1].lower()
        numbers = [float(number) for number in _NUMBER.findall(match[2])]
        if not all(math.isfinite(number) for number in numbers):
            return False
        if name == "translate" and len(numbers) in {1, 2}:
            valid = all(abs(number) <= 1e-12 for number in numbers)
        elif name == "scale" and len(numbers) in {1, 2}:
            valid = all(abs(number - 1.0) <= 1e-12 for number in numbers)
        elif name == "matrix" and len(numbers) == 6:
            valid = all(
                abs(number - expected) <= 1e-12
                for number, expected in zip(numbers, (1, 0, 0, 1, 0, 0), strict=True)
            )
        elif name == "rotate" and len(numbers) in {1, 3}:
            valid = abs(numbers[0]) <= 1e-12
        else:
            valid = False
        if not valid:
            return False
    return not value[cursor:].strip(" ,\t\r\n") and cursor > 0


def _circle(element: ET.Element) -> tuple[float, float, float]:
    if element.attrib.get("transform", "").strip():
        raise ValueError("marker_fallback_circle_transform_unsupported")
    try:
        result = tuple(float(element.attrib[name]) for name in ("cx", "cy", "r"))
    except (KeyError, ValueError) as error:
        raise ValueError("marker_fallback_circle_invalid") from error
    if not all(math.isfinite(value) for value in result) or result[2] <= 0:
        raise ValueError("marker_fallback_circle_invalid")
    return result  # type: ignore[return-value]


def _radius_fit(expected: list[float], observed: list[float]) -> tuple[float, float] | None:
    scale = sum(left * right for left, right in zip(expected, observed, strict=True)) / sum(
        value * value for value in expected
    )
    if not math.isfinite(scale) or scale <= 0:
        return None
    residual = max(
        abs(right - left * scale) for left, right in zip(expected, observed, strict=True)
    )
    tolerance = max(_RADIUS_TOLERANCE_SVG, max(observed) * 5e-4)
    return (scale, residual) if residual <= tolerance else None


def _viewbox_numbers(value: str) -> tuple[float, float, float, float]:
    numbers = [float(number) for number in _NUMBER.findall(value)]
    if len(numbers) != 4 or not all(math.isfinite(number) for number in numbers):
        raise ValueError("marker_fallback_svg_viewbox_invalid")
    if numbers[2] <= 0 or numbers[3] <= 0:
        raise ValueError("marker_fallback_svg_viewbox_invalid")
    return tuple(numbers)  # type: ignore[return-value]


def marker_svg_points(
    svg: bytes, markers: tuple[Marker, ...]
) -> tuple[tuple[Point, ...], dict[str, Any]]:
    """Identify exactly one black-filled group containing only the four marker circles."""
    if b"<!ENTITY" in svg.upper():
        raise ValueError("marker_fallback_svg_unsafe_xml")
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as error:
        raise ValueError("marker_fallback_svg_parse_failed") from error
    groups: list[tuple[int, ET.Element]] = []
    order = 0

    def visit(element: ET.Element, ancestors_identity: bool) -> None:
        nonlocal order
        identity = ancestors_identity and _identity_transform(element.attrib.get("transform", ""))
        if element.tag.rsplit("}", 1)[-1] == "g":
            order += 1
            if identity:
                groups.append((order, element))
        for child in element:
            visit(child, identity)

    visit(root, True)
    expected_radii = sorted(marker.radius for marker in markers)
    marker_by_radius = {marker.radius: marker for marker in markers}
    candidates: list[tuple[int, list[tuple[float, float, float]], float, float, int]] = []
    for group_order, group in groups:
        style = _style(group)
        if style.get("fill") not in {"#000", "#000000", "black"} or style.get("stroke") != "none":
            continue
        children = list(group)
        circles = [_circle(child) for child in children if child.tag.rsplit("}", 1)[-1] == "circle"]
        if len(circles) < 4:
            continue
        selected = circles[-4:]
        selected_sorted = sorted(selected, key=lambda circle: circle[2])
        fit = _radius_fit(expected_radii, [circle[2] for circle in selected_sorted])
        if fit is None:
            continue
        scale, radius_residual = fit
        tolerance = max(_RADIUS_TOLERANCE_SVG, max(circle[2] for circle in selected) * 5e-4)
        if any(
            abs(circle[2] - radius * scale) <= tolerance
            for circle in circles[:-4]
            for radius in expected_radii
        ):
            raise ValueError("marker_fallback_marker_radius_collision")
        tail = children[-4:]
        if len(tail) != 4 or any(child.tag.rsplit("}", 1)[-1] != "circle" for child in tail):
            # The markers are the last items plotted; anything drawn after them in the same
            # group means the tail is not the marker set.
            raise ValueError("marker_fallback_marker_group_unexpected_geometry")
        if len({circle[2] for circle in selected}) != 4:
            raise ValueError("marker_fallback_marker_radius_collision")
        candidates.append((group_order, selected_sorted, scale, radius_residual, len(circles)))
    if len(candidates) != 1:
        raise ValueError("marker_fallback_marker_group_ambiguous")
    group_order, selected, radius_scale, radius_residual, group_circle_count = candidates[0]
    view_x, view_y, view_width, view_height = _viewbox_numbers(root.attrib.get("viewBox", ""))
    points_by_id: dict[str, Point] = {}
    for expected_radius, circle in zip(expected_radii, selected, strict=True):
        marker = marker_by_radius[expected_radius]
        x, y, radius = circle
        if not (
            view_x <= x - radius <= x + radius <= view_x + view_width
            and view_y <= y - radius <= y + radius <= view_y + view_height
        ):
            raise ValueError("marker_fallback_marker_altered_extent")
        points_by_id[marker.marker_id] = (x, y)
    points = tuple(points_by_id[marker.marker_id] for marker in markers)
    for index, point in enumerate(points):
        for other in points[index + 1 :]:
            if math.dist(point, other) <= 1e-9:
                raise ValueError("marker_fallback_marker_center_collision")
    return points, {
        "svg_group_order": group_order,
        "svg_group_circle_count": group_circle_count,
        "svg_group_extra_circles": group_circle_count - 4,
        "radius_scale": radius_scale,
        "radius_max_residual_svg": radius_residual,
        "svg_marker_centers": [list(point) for point in points],
        "svg_marker_radii": [circle[2] for circle in selected],
    }


def solve_marker_affine(
    markers: tuple[Marker, ...], svg_points: tuple[Point, ...]
) -> tuple[Matrix, dict[str, Any]]:
    """Solve from the first three markers and validate the fourth independently."""
    if len(markers) != 4 or len(svg_points) != 4:
        raise ValueError("marker_fallback_marker_count_invalid")
    source = [marker.center for marker in markers]
    denominator = (
        source[0][0] * (source[1][1] - source[2][1])
        + source[1][0] * (source[2][1] - source[0][1])
        + source[2][0] * (source[0][1] - source[1][1])
    )
    if not math.isfinite(denominator) or abs(denominator) <= 1e-12:
        raise ValueError("marker_fallback_board_markers_degenerate")
    output_area2 = (svg_points[1][0] - svg_points[0][0]) * (svg_points[2][1] - svg_points[0][1]) - (
        svg_points[1][1] - svg_points[0][1]
    ) * (svg_points[2][0] - svg_points[0][0])
    if not math.isfinite(output_area2) or abs(output_area2) <= 1e-12:
        raise ValueError("marker_fallback_svg_markers_degenerate")

    def coefficients(values: list[float]) -> tuple[float, float, float]:
        first, second, third = source[:3]
        return (
            (
                values[0] * (second[1] - third[1])
                + values[1] * (third[1] - first[1])
                + values[2] * (first[1] - second[1])
            )
            / denominator,
            (
                values[0] * (third[0] - second[0])
                + values[1] * (first[0] - third[0])
                + values[2] * (second[0] - first[0])
            )
            / denominator,
            (
                values[0] * (second[0] * third[1] - third[0] * second[1])
                + values[1] * (third[0] * first[1] - first[0] * third[1])
                + values[2] * (first[0] * second[1] - second[0] * first[1])
            )
            / denominator,
        )

    x_coefficients = coefficients([point[0] for point in svg_points[:3]])
    y_coefficients = coefficients([point[1] for point in svg_points[:3]])
    matrix: Matrix = (
        x_coefficients,
        y_coefficients,
        (0.0, 0.0, 1.0),
    )
    validate_matrix(matrix, reason="marker_board_to_svg")
    held_out_prediction = transform_point(matrix, source[3])
    residual = math.dist(held_out_prediction, svg_points[3])
    if not math.isfinite(residual) or residual > MARKER_RESIDUAL_TOLERANCE_SVG:
        raise ValueError("marker_fallback_held_out_residual_exceeded")
    scale_x = math.hypot(matrix[0][0], matrix[1][0])
    scale_y = math.hypot(matrix[0][1], matrix[1][1])
    orthogonality = matrix[0][0] * matrix[0][1] + matrix[1][0] * matrix[1][1]
    similarity_tolerance = max(2e-4, max(scale_x, scale_y) * 2e-4)
    if abs(scale_x - scale_y) > similarity_tolerance or abs(orthogonality) > max(
        2e-4, scale_x * scale_y * 2e-4
    ):
        raise ValueError("marker_fallback_affine_not_similarity")
    return matrix, {
        "solve_marker_ids": [marker.marker_id for marker in markers[:3]],
        "held_out_marker_id": markers[3].marker_id,
        "held_out_prediction_svg": list(held_out_prediction),
        "held_out_observed_svg": list(svg_points[3]),
        "held_out_residual_svg": residual,
        "held_out_tolerance_svg": MARKER_RESIDUAL_TOLERANCE_SVG,
        "affine_scale_xy": [scale_x, scale_y],
        "affine_column_dot": orthogonality,
    }


def _validate_radius_affine_scale(
    markers: tuple[Marker, ...], marker_parse_details: dict[str, Any], solve_details: dict[str, Any]
) -> dict[str, float]:
    minimum_board_radius = min(marker.radius for marker in markers)
    radius_scale = float(marker_parse_details["radius_scale"])
    affine_scale = sum(float(value) for value in solve_details["affine_scale_xy"]) / 2.0
    difference = abs(radius_scale - affine_scale)
    # KiCad emits circle radii with four decimal places.  Convert the existing
    # absolute SVG-radius quantization bound into scale units using the smallest
    # marker, which is the strictest request-derived denominator.
    tolerance = _RADIUS_TOLERANCE_SVG / minimum_board_radius
    if not all(
        math.isfinite(value) for value in (radius_scale, affine_scale, difference, tolerance)
    ):
        raise ValueError("marker_fallback_radius_affine_scale_nonfinite")
    if difference > tolerance:
        raise ValueError("marker_fallback_radius_affine_scale_mismatch")
    return {
        "radius_scale": radius_scale,
        "affine_scale": affine_scale,
        "scale_difference": difference,
        "scale_tolerance_from_svg_radius_quantization": tolerance,
        "svg_radius_absolute_quantization_bound": _RADIUS_TOLERANCE_SVG,
        "minimum_board_marker_radius": minimum_board_radius,
    }


def _recipe_layers(metadata: dict[str, Any], side: str) -> str:
    """Return the layer set the frozen receipt's own render policy plots."""
    recipe = RENDER_RECIPE_LAYERS.get(str(metadata.get("render_policy")))
    if recipe is None:
        raise ValueError("marker_fallback_receipt_metadata_contract_mismatch")
    return ",".join(layer.format(side=side) for layer in recipe)


def _validate_receipt_metadata(
    metadata: dict[str, Any], regenerated: dict[str, Any], *, normalized_sha256: str, side: str
) -> None:
    layers = _recipe_layers(metadata, side)
    required = {
        "schema_version": "unified-registration-render-metadata/v1",
        "normalized_sha256": normalized_sha256,
        "side": side,
        "layers": layers,
    }
    if any(metadata.get(field) != value for field, value in required.items()):
        raise ValueError("marker_fallback_receipt_metadata_contract_mismatch")
    if (
        not isinstance(metadata.get("normalized_subject_id"), str)
        or not metadata["normalized_subject_id"]
    ):
        raise ValueError("marker_fallback_receipt_metadata_subject_invalid")
    receipt_svg_sha = str(metadata.get("svg_sha256") or "")
    _validate_sha256(receipt_svg_sha, reason="marker_fallback_receipt_svg_sha256_invalid")
    geometry_fields = (
        "svg_viewbox",
        "svg_width",
        "svg_height",
        "source_raster_size",
        "content_crop_xywh",
        "resize_scale",
        "resized_size",
        "pad_xy",
        "canvas_size",
        "flip_x",
        "nonzero_pixels",
    )
    if any(metadata.get(field) != regenerated.get(field) for field in geometry_fields):
        raise ValueError("marker_fallback_rerender_metadata_mismatch")


def derive_marker_board_to_render_transform(
    *,
    board_bytes: bytes,
    normalized_sha256: str,
    board_bbox: tuple[float, float, float, float],
    metadata: dict[str, Any],
    render_metadata_sha256: str,
    receipt_render_png: bytes,
    receipt_render_png_sha256: str,
    side: str,
    runtime: MarkerRuntime,
) -> tuple[Matrix, dict[str, Any]]:
    """Recover the fallback transform only after all independent parity gates pass."""
    _validate_sha256(normalized_sha256, reason="marker_fallback_normalized_sha256_invalid")
    _validate_sha256(
        render_metadata_sha256, reason="marker_fallback_render_metadata_sha256_invalid"
    )
    _validate_sha256(receipt_render_png_sha256, reason="marker_fallback_render_png_sha256_invalid")
    if _digest(board_bytes) != normalized_sha256:
        raise ValueError("marker_fallback_board_sha256_mismatch")
    if _digest(receipt_render_png) != receipt_render_png_sha256:
        raise ValueError("marker_fallback_render_png_sha256_mismatch")
    try:
        board_text = board_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise ValueError("marker_fallback_board_not_utf8") from error
    markers = marker_layout(board_bbox)
    layers = _recipe_layers(metadata, side)
    cairosvg, cv2, np, versions = _render_dependencies()
    del cairosvg
    if versions != runtime.library_versions:
        raise ValueError("marker_fallback_runtime_library_drift")
    if runtime.artifact_contract != KICAD_APPIMAGE_ARTIFACT_CONTRACT:
        raise ValueError("marker_fallback_renderer_artifact_contract_mismatch")
    if runtime.invocation_contract != KICAD_APPIMAGE_INVOCATION_CONTRACT:
        raise ValueError("marker_fallback_renderer_invocation_contract_mismatch")
    if runtime.invocation_environment != KICAD_APPIMAGE_INVOCATION_ENVIRONMENT:
        raise ValueError("marker_fallback_renderer_invocation_environment_mismatch")

    with tempfile.TemporaryDirectory(prefix="ecad-stage8-marker-") as temporary:
        root = Path(temporary)
        appimage = _write_runtime_appimage(root, runtime)
        if _run_version(appimage) != runtime.kicad_version:
            raise ValueError("marker_fallback_kicad_version_drift")
        unmarked_board = root / "unmarked.kicad_pcb"
        unmarked_board.write_bytes(board_bytes)
        if not stat.S_ISREG(os.lstat(unmarked_board).st_mode):
            raise ValueError("marker_fallback_temporary_board_not_regular")
        unmarked_svg = _export_svg(
            board=unmarked_board,
            layers=layers,
            destination=root / "unmarked.svg",
            appimage=appimage,
        )
        regenerated_pixels, regenerated_metadata = rasterize_boardfit(unmarked_svg, side=side)
        _validate_receipt_metadata(
            metadata, regenerated_metadata, normalized_sha256=normalized_sha256, side=side
        )
        receipt_pixels = cv2.imdecode(
            np.frombuffer(receipt_render_png, np.uint8), cv2.IMREAD_GRAYSCALE
        )
        if (
            receipt_pixels is None
            or receipt_pixels.shape != regenerated_pixels.shape
            or receipt_pixels.dtype != regenerated_pixels.dtype
            or not np.array_equal(receipt_pixels, regenerated_pixels)
        ):
            raise ValueError("marker_fallback_rerender_pixel_mismatch")

        marked_board = root / "marked.kicad_pcb"
        marked_board.write_text(inject_markers(board_text, markers), encoding="utf-8")
        if not stat.S_ISREG(os.lstat(marked_board).st_mode):
            raise ValueError("marker_fallback_temporary_board_not_regular")
        marked_svg = _export_svg(
            board=marked_board,
            layers=f"{layers},{MARKER_LAYER}",
            destination=root / "marked.svg",
            appimage=appimage,
        )

    unmarked_extent = _svg_metadata(unmarked_svg)
    marked_extent = _svg_metadata(marked_svg)
    if marked_extent != unmarked_extent:
        raise ValueError("marker_fallback_marked_svg_extent_changed")
    svg_points, marker_parse_details = marker_svg_points(marked_svg, markers)
    board_to_svg, solve_details = solve_marker_affine(markers, svg_points)
    radius_affine_details = _validate_radius_affine_scale(
        markers, marker_parse_details, solve_details
    )
    board_to_render, composition = board_svg_affine_to_render_matrix(
        board_to_svg, metadata, side=side
    )
    details = {
        **composition,
        "fallback_contract": MARKER_FALLBACK_CONTRACT,
        "fallback_trigger": "render_frame_edge_extrema_mismatch",
        "source_writes": False,
        "normalized_sha256": normalized_sha256,
        "render_metadata_sha256": render_metadata_sha256,
        "receipt_render_png_sha256": receipt_render_png_sha256,
        "receipt_svg_sha256": metadata["svg_sha256"],
        "unmarked_rerender_pixel_identity": True,
        "unmarked_rerender_metadata_identity": True,
        "marked_svg_extent_identity": True,
        "validated_layers": layers,
        "marked_layers": f"{layers},{MARKER_LAYER}",
        "renderer_provenance": {
            "artifact_contract": runtime.artifact_contract,
            "invocation_contract": runtime.invocation_contract,
            "invocation_environment": runtime.invocation_environment,
            "appimage_sha256": runtime.appimage_sha256,
            "kicad_cli_version": runtime.kicad_version,
            "render_library_versions": runtime.library_versions,
        },
        "marker_layer": MARKER_LAYER,
        "marker_board_centers": [list(marker.center) for marker in markers],
        "marker_board_radii": [marker.radius for marker in markers],
        "marker_parse": marker_parse_details,
        "marker_affine_validation": solve_details,
        "marker_radius_affine_validation": radius_affine_details,
    }
    return board_to_render, details
