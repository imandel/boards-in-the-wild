"""Fail-closed component geometry parsing for persisted normalized KiCad boards.

All source formats reach this parser only after normalization to KiCad.  Geometry from
Fab, courtyard, silkscreen, and pads remains separate; no source is substituted for
another.  Population intent is derived only through the existing exact DNP parser.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from ecad_corpus.dnp.parser import parse_kicad_dnp
from ecad_corpus.schema.ids import derive_id

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_AT = re.compile(rf"\(at\s+({_NUMBER})\s+({_NUMBER})(?:\s+({_NUMBER}))?")
_LAYER = re.compile(r'\(layer\s+"?([^"\s)]+)"?')
_PROPERTY = re.compile(r'\(property\s+"([^"]+)"\s+"((?:\\.|[^"])*)"')
_FP_TEXT = re.compile(r'\(fp_text\s+(reference|value)\s+"?([^"\s)]+)', re.I)
_XY = re.compile(rf"\(xy\s+({_NUMBER})\s+({_NUMBER})")
_POINT = re.compile(rf"\((start|end|mid|center)\s+({_NUMBER})\s+({_NUMBER})")
_SIZE = re.compile(rf"\(size\s+({_NUMBER})\s+({_NUMBER})")
_ANGLE = re.compile(rf"\(angle\s+({_NUMBER})\s*\)")
_PAD_NUMBER = re.compile(r'^\(pad\s+(?:"((?:\\.|[^"\\])*)"|([^\s()]+))')

# Board-frame convention for canonical polygons. KiCad SVG coordinates increase right/down;
# KiCad 10 plots both F/B footprint-local points with -footprint rotation, while pad
# orientation is already expressed in that board frame as -pad rotation. B-side render
# mirroring is deliberately not part of this parser.
# v4 (2026-09-28): the reference/value are the first non-text-variable properties (an
# Allegro import appends a hidden ``Reference "${REFERENCE}"`` that used to overwrite the
# real designator); a footprint on a renamed copper layer (KiCad 4 ``Front``/``Back``)
# resolves its side through the board's layer table; a footprint whose side still cannot be
# resolved is kept without geometry instead of failing the whole board. Component IDs keep
# the v3 key derivation, so they are unchanged; geometry IDs change with the version.
GEOMETRY_IMPLEMENTATION_VERSION = "stage8-kicad-component-geometry/v4"
# Board extent v2 (2026-09-29): a degenerate Edge.Cuts circle or arc contributes the points it
# is drawn as instead of failing the board; the extent is still validated against the render
# frame (one mil) or measured by the marker path.
BOARD_EXTENT_VERSION = "stage8-board-extent/v2"
# Pad electrical/physical attributes, emitted beside (never inside) geometry rows so that
# geometry IDs are unchanged. Copper membership is what decides a single-pad part is board
# hardware and what a non-plated hole is not.
PAD_ATTRIBUTE_VERSION = "stage8-kicad-pad-attributes/v2"
_LAYER_ENTRY = re.compile(
    r'\(\s*(\d+)\s+"?([^"\s()]+)"?\s+([A-Za-z_]+)(?:\s+"?([^"\s()]+)"?)?\s*\)'
)
_CANONICAL_COPPER = re.compile(r"^(F|B|In\d+)\.Cu$")
_TEXT_VARIABLE = re.compile(r"^\$\{[^}]*\}$")
_PAD_HEAD = re.compile(r'^\(pad\s+(?:"(?:\\.|[^"\\])*"|[^\s()]+)\s+([A-Za-z_]+)\s+([A-Za-z_]+)')
_PAD_LAYERS = re.compile(r"\(layers\s+([^()]*)\)")
_PAD_DRILL = re.compile(rf"\(drill\s+(?:oval\s+)?({_NUMBER})")
GEOMETRY_COORDINATE_CONVENTION = "kicad10_svg_board_frame_fp_minus_rotation_pad_board_angle_v3"


@dataclass(frozen=True, slots=True)
class ComponentRecord:
    component_id: str
    normalized_sha256: str
    source_component_key: str
    source_format: str
    reference: str
    value: str
    footprint: str
    side: str
    x_mm: float
    y_mm: float
    rotation_deg: float
    cad_expected_population: str
    population_evidence_type: str
    population_evidence_value: str | None
    category_name: None = None
    category_status: str = "unmapped_no_fallback"


@dataclass(frozen=True, slots=True)
class GeometryRecord:
    geometry_id: str
    component_id: str
    normalized_sha256: str
    source_format: str
    geometry_source: str
    source_layer: str
    source_primitive: str
    source_primitive_index: int
    source_primitive_sha256: str
    electrical_pad_number: str | None
    geometry_implementation_version: str
    coordinate_convention: str
    polygon_mm_json: str
    geometry_valid: bool
    geometry_reason: str
    body_geometry_authority: bool


def blocks(text: str, token: str) -> list[str]:
    """Return balanced S-expression blocks beginning with ``token``."""
    result: list[str] = []
    pattern = re.compile(rf"\({re.escape(token)}(?=\s|\))")
    start = 0
    while match := pattern.search(text, start):
        index = match.start()
        depth = 0
        quoted = escaped = False
        for cursor in range(index, len(text)):
            character = text[cursor]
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
                if depth == 0:
                    result.append(text[index : cursor + 1])
                    start = cursor + 1
                    break
        else:
            break
    return result


def _balanced(text: str) -> bool:
    depth = 0
    quoted = escaped = False
    for character in text:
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
                return False
    return depth == 0 and not quoted


def _at(block: str) -> tuple[float, float, float]:
    match = next(
        (candidate for candidate in _AT.finditer(block) if _nesting_depth(block, candidate.start()) == 1),
        None,
    )
    if match is None:
        raise ValueError("component_missing_at")
    values = (float(match[1]), float(match[2]), float(match[3] or 0.0))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("component_nonfinite_at")
    return values


def _nesting_depth(text: str, stop: int) -> int:
    depth = 0
    quoted = escaped = False
    for character in text[:stop]:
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
    return depth


def _rotate(x: float, y: float, degrees: float) -> tuple[float, float]:
    angle = math.radians(degrees)
    return (
        x * math.cos(angle) - y * math.sin(angle),
        x * math.sin(angle) + y * math.cos(angle),
    )


def _world(
    point: tuple[float, float], origin: tuple[float, float], rotation: float, *, side: str
) -> tuple[float, float]:
    """Apply KiCad footprint-local coordinates in the unmirrored board frame.

    KiCad 10 SVG export proves that normalized F/B ``fp_*`` coordinates use the
    opposite local rotation sign from this parser's board frame. The Stage-7 B render
    is mirrored exactly once later as a whole canvas; adding a local mirror here would
    double it.
    """
    if side not in {"F", "B"}:
        raise ValueError("component_geometry_unknown_side")
    # KiCad footprint-local Y coordinates are rendered with the opposite rotation
    # sign from the board-coordinate convention used by this parser.  The side does
    # not change this: B-side mirroring occurs once later at the render canvas.
    x, y = _rotate(point[0], point[1], -rotation)
    return origin[0] + x, origin[1] + y


def _polygon_area(points: list[tuple[float, float]]) -> float:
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


def _direct_layer(block: str) -> str:
    match = next(
        (
            candidate
            for candidate in _LAYER.finditer(block)
            if _nesting_depth(block, candidate.start()) == 1
        ),
        None,
    )
    return match[1] if match else ""


def _layer_source(layer: str) -> str | None:
    suffix = layer.split(".", 1)[-1].lower()
    if suffix == "fab":
        return "fab"
    if suffix in {"crtyd", "courtyard"}:
        return "courtyard"
    if suffix in {"silks", "silkscreen"}:
        return "silk"
    return None


def _primitive_points(block: str, primitive: str) -> list[tuple[float, float]]:
    points = [(float(match[2]), float(match[3])) for match in _POINT.finditer(block)]
    points.extend((float(match[1]), float(match[2])) for match in _XY.finditer(block))
    if primitive == "fp_rect" and len(points) >= 2:
        (x0, y0), (x1, y1) = points[:2]
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if primitive == "fp_circle" and len(points) >= 2:
        center, edge = points[:2]
        radius = math.dist(center, edge)
        return [
            (
                center[0] + radius * math.cos(2 * math.pi * index / 32),
                center[1] + radius * math.sin(2 * math.pi * index / 32),
            )
            for index in range(32)
        ]
    return points


def _pad_world_points(
    block: str, origin: tuple[float, float], footprint_rotation: float, *, side: str
) -> list[tuple[float, float]]:
    """Return KiCad 10 pad corners in the unmirrored board frame.

    A pad centre is footprint-local and therefore follows ``-footprint_rotation``.
    Its stored pad angle, however, is already the board-frame orientation KiCad 10
    plots: SVG's down-positive Y axis makes that ``-pad_rotation``. Applying the
    footprint rotation to those corner offsets compounds two distinct conventions.
    """
    at = _AT.search(block)
    size = _SIZE.search(block)
    if at is None or size is None:
        return []
    x, y = float(at[1]), float(at[2])
    rotation = float(at[3] or 0.0)
    width, height = float(size[1]), float(size[2])
    if not all(math.isfinite(value) for value in (x, y, rotation, width, height)):
        return []
    if width <= 0 or height <= 0:
        return []
    center = _world((x, y), origin, footprint_rotation, side=side)
    return [
        tuple(sum(pair) for pair in zip(center, _rotate(dx, dy, -rotation), strict=True))
        for dx, dy in (
            (-width / 2, -height / 2),
            (width / 2, -height / 2),
            (width / 2, height / 2),
            (-width / 2, height / 2),
        )
    ]


def _pad_number(block: str) -> str | None:
    """Return the physical pad's electrical designator without merging duplicates."""
    match = _PAD_NUMBER.match(block)
    if match is None:
        return None
    value = json.loads(f'"{match[1]}"') if match[1] is not None else match[2]
    return value or None


def _angle_on_sweep(angle: float, start: float, end: float, *, ccw: bool) -> bool:
    tau = 2.0 * math.pi
    if ccw:
        return (angle - start) % tau <= (end - start) % tau + 1e-12
    return (start - angle) % tau <= (start - end) % tau + 1e-12


def _arc_extrema(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) != 3:
        raise ValueError("edge_cuts_arc_unsupported_syntax")
    start, mid, end = points
    determinant_value = 2.0 * (
        start[0] * (mid[1] - end[1])
        + mid[0] * (end[1] - start[1])
        + end[0] * (start[1] - mid[1])
    )
    if abs(determinant_value) <= 1e-12:
        raise ValueError("edge_cuts_arc_degenerate")
    squares = [x * x + y * y for x, y in points]
    center_x = (
        squares[0] * (mid[1] - end[1])
        + squares[1] * (end[1] - start[1])
        + squares[2] * (start[1] - mid[1])
    ) / determinant_value
    center_y = (
        squares[0] * (end[0] - mid[0])
        + squares[1] * (start[0] - end[0])
        + squares[2] * (mid[0] - start[0])
    ) / determinant_value
    radius = math.dist((center_x, center_y), start)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("edge_cuts_arc_degenerate")
    angles = [math.atan2(y - center_y, x - center_x) for x, y in points]
    ccw = _angle_on_sweep(angles[1], angles[0], angles[2], ccw=True)
    output = list(points)
    for angle in (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0):
        if _angle_on_sweep(angle, angles[0], angles[2], ccw=ccw):
            output.append((center_x + radius * math.cos(angle), center_y + radius * math.sin(angle)))
    return output


def _legacy_arc_extrema(
    center: tuple[float, float], start: tuple[float, float], sweep: float
) -> list[tuple[float, float]]:
    """Return exact extrema for the pre-KiCad-6 centre/endpoint/sweep ``gr_arc`` form.
    The stored ``start`` is the arc centre, the stored ``end`` is one endpoint, and
    ``angle`` is the signed sweep in degrees, so the arc is fully determined and its
    extrema are analytic: the two endpoints plus every axis crossing inside the sweep.
    Both points arrive already placed in the board frame, and placement is a proper
    rotation, so it preserves the sweep's sign.
    The sweep direction is the one KiCad itself uses. Legacy pcbnew derives the far
    endpoint with ``RotatePoint(&end, centre, -angle)``, and ``RotatePoint`` applies
    ``x cos + y sin, y cos - x sin``, which is the negation of the mathematical rotation.
    The two negations cancel: in stored coordinates the sweep is a positive mathematical
    rotation by ``angle``. On screen, where KiCad's Y axis points down, that is the
    clockwise sense the format documents. Getting this backwards mirrors the bulge and
    moves the board extent by millimetres, so it is pinned by fixture.
    """
    if not all(math.isfinite(value) for value in (*center, *start, sweep)):
        raise ValueError("edge_cuts_missing_or_nonfinite")
    radius = math.dist(center, start)
    if radius <= 0 or abs(sweep) <= 1e-12:
        raise ValueError("edge_cuts_arc_degenerate")
    axis_crossings = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
    if abs(sweep) >= 360.0:
        return [
            (center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle))
            for angle in axis_crossings
        ]
    offset = _rotate(start[0] - center[0], start[1] - center[1], sweep)
    end = (center[0] + offset[0], center[1] + offset[1])
    first = math.atan2(start[1] - center[1], start[0] - center[0])
    last = first + math.radians(sweep)
    output = [start, end]
    for angle in axis_crossings:
        if _angle_on_sweep(angle, first, last, ccw=sweep > 0):
            output.append(
                (center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle))
            )
    return output


def _bezier_extrema(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) != 4:
        raise ValueError("edge_cuts_curve_unsupported_syntax")
    parameters = {0.0, 1.0}
    for coordinate in (0, 1):
        p0, p1, p2, p3 = (point[coordinate] for point in points)
        a = -p0 + 3 * p1 - 3 * p2 + p3
        b = 2 * (p0 - 2 * p1 + p2)
        c = p1 - p0
        if abs(a) <= 1e-15:
            if abs(b) > 1e-15:
                root = -c / b
                if 0 < root < 1:
                    parameters.add(root)
            continue
        discriminant = b * b - 4 * a * c
        if discriminant >= 0:
            for root in (
                (-b - math.sqrt(discriminant)) / (2 * a),
                (-b + math.sqrt(discriminant)) / (2 * a),
            ):
                if 0 < root < 1:
                    parameters.add(root)
    output = []
    for parameter in parameters:
        inverse = 1.0 - parameter
        output.append(tuple(
            inverse**3 * points[0][coordinate]
            + 3 * inverse**2 * parameter * points[1][coordinate]
            + 3 * inverse * parameter**2 * points[2][coordinate]
            + parameter**3 * points[3][coordinate]
            for coordinate in (0, 1)
        ))
    return output  # type: ignore[return-value]


def _edge_primitive_extrema(
    kind: str, block: str, place: Callable[[tuple[float, float]], tuple[float, float]]
) -> list[tuple[float, float]]:
    """Return exact board-frame extrema for one Edge.Cuts primitive.

    ``place`` maps the primitive's own stored coordinates into the board frame: the
    identity for board-level graphics, and the footprint's placement for a primitive that
    lives inside a footprint. It is always a proper rotation and translation, which is why
    each branch may compute its extrema after placement.

    Shape is resolved before placement wherever placement does not commute with it: a
    rectangle becomes its four corners first, because the corners of a rotated rectangle
    are not recoverable from two placed opposite points. A circle's radius and an arc's
    sweep are rotation invariant, so their axis crossings are taken in the board frame,
    where the extrema actually are.
    """
    labeled = [(match[1], (float(match[2]), float(match[3]))) for match in _POINT.finditer(block)]
    local_xy = [(float(match[1]), float(match[2])) for match in _XY.finditer(block)]
    local = [point for _, point in labeled] + local_xy
    if not local or not all(math.isfinite(value) for point in local for value in point):
        raise ValueError("edge_cuts_missing_or_nonfinite")
    ordered = [place(point) for _, point in labeled]
    named = {name: place(point) for name, point in labeled}
    xy = [place(point) for point in local_xy]
    degrees = _ANGLE.search(block)
    if kind == "circle":
        if len(ordered) != 2:
            raise ValueError("edge_cuts_circle_unsupported_syntax")
        center, edge = ordered
        radius = math.dist(center, edge)
        if radius <= 0:
            # A zero-radius outline circle is drawn as its centre point (board extent v2).
            return [center]
        return [
            (center[0] - radius, center[1]), (center[0] + radius, center[1]),
            (center[0], center[1] - radius), (center[0], center[1] + radius),
        ]
    if kind == "arc":
        if degrees is None:
            try:
                return _arc_extrema(ordered)
            except ValueError as error:
                if str(error) != "edge_cuts_arc_degenerate":
                    raise
                # Collinear start/mid/end: the arc is the straight path through its three
                # points, whose extrema are those points (board extent v2).
                return list(ordered)
        if set(named) != {"start", "end"}:
            raise ValueError("edge_cuts_arc_unsupported_syntax")
        try:
            return _legacy_arc_extrema(named["start"], named["end"], float(degrees[1]))
        except ValueError as error:
            if str(error) != "edge_cuts_arc_degenerate":
                raise
            # Zero radius: the centre; zero sweep: the single endpoint (board extent v2).
            return [named["end"]]
    if kind == "curve":
        return _bezier_extrema(xy)
    if kind == "rect":
        if len(labeled) != 2:
            raise ValueError("edge_cuts_rect_unsupported_syntax")
        (x0, y0), (x1, y1) = (point for _, point in labeled)
        return [place(point) for point in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    if kind == "line":
        if len(ordered) != 2:
            raise ValueError("edge_cuts_line_unsupported_syntax")
        return ordered
    if len(xy) < 3:
        raise ValueError("edge_cuts_poly_unsupported_syntax")
    return xy


def edge_bbox(text: str) -> tuple[float, float, float, float]:
    """Return exact centerline extrema for supported normalized Edge.Cuts.

    Circle, three-point arc, and cubic Bézier extrema are analytic. Any selected
    Edge.Cuts primitive whose extrema cannot be guaranteed fails closed.
    """
    return edge_bbox_with_source(text)[0]


def _bounds(extrema: list[tuple[float, float]], count: int) -> tuple[float, float, float, float]:
    if count == 0 or len(extrema) < 2:
        raise ValueError("edge_cuts_missing_or_nonfinite")
    xs = [point[0] for point in extrema]
    ys = [point[1] for point in extrema]
    bounds = min(xs), min(ys), max(xs), max(ys)
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError("edge_cuts_degenerate")
    return bounds


def _graphic_edge_extrema(text: str) -> tuple[list[tuple[float, float]], int]:
    extrema: list[tuple[float, float]] = []
    count = 0
    for kind in ("line", "rect", "arc", "circle", "poly", "curve"):
        for block in blocks(text, f"gr_{kind}"):
            layer = _LAYER.search(block)
            if layer is None or layer[1] != "Edge.Cuts":
                continue
            count += 1
            extrema.extend(_edge_primitive_extrema(kind, block, lambda point: point))
    return extrema, count


def _footprint_edge_extrema(text: str) -> tuple[list[tuple[float, float]], int]:
    """Return placed extrema for Edge.Cuts primitives that live inside footprints.

    Eagle conversion and outline-as-a-part board templates put the whole outline in a
    footprint, so refusing these lost the board entirely. Footprint-local coordinates are
    meaningless until placed, so each primitive is measured through the same ``_world``
    placement ``parse_component_geometry`` uses for component geometry; a rotated outline
    footprint is therefore measured where it actually sits.
    """
    extrema: list[tuple[float, float]] = []
    count = 0
    aliases = copper_layer_aliases(text)
    for token in ("footprint", "module"):
        for footprint in blocks(text, token):
            selected = [
                (kind, block)
                for kind in ("line", "rect", "arc", "circle", "poly", "curve")
                for block in blocks(footprint, f"fp_{kind}")
                if _direct_layer(block) == "Edge.Cuts"
            ]
            if not selected:
                continue
            x_mm, y_mm, rotation = _at(footprint)
            layer = _direct_layer(footprint)
            layer = aliases.get(layer, layer)
            if not layer.startswith(("F.", "B.")):
                raise ValueError("edge_cuts_footprint_unknown_side")
            side = layer[0]
            for kind, block in selected:
                count += 1
                extrema.extend(
                    _edge_primitive_extrema(
                        kind,
                        block,
                        lambda point, origin=(x_mm, y_mm), angle=rotation, side=side: _world(
                            point, origin, angle, side=side
                        ),
                    )
                )
    return extrema, count


def graphic_edge_bbox(text: str) -> tuple[float, float, float, float]:
    """Return exact extrema from board-level ``gr_*`` Edge.Cuts only.

    This bounded fallback ignores footprint-local cutouts. Callers must independently prove
    parity with the renderer's physical SVG extent before using the result.
    """
    return _bounds(*_graphic_edge_extrema(text))


def edge_bbox_with_source(text: str) -> tuple[tuple[float, float, float, float], str]:
    """Return the exact extent and the route that produced it.

    A board outline may be drawn at board level, inside footprints, or across both, and
    the extent is the union: a footprint-hosted outline is as real as a board-level one.
    The route is reported rather than inferred so a placed-footprint extent is never
    mistaken for a board-graphics one in stage evidence.
    """
    graphic, graphic_count = _graphic_edge_extrema(text)
    footprint, footprint_count = _footprint_edge_extrema(text)
    source = (
        "all_supported_edge_extrema"
        if footprint_count == 0
        else "placed_footprint_edge_extrema"
        if graphic_count == 0
        else "all_supported_edge_extrema_with_placed_footprint_outline"
    )
    return _bounds(graphic + footprint, graphic_count + footprint_count), source


def copper_layer_aliases(text: str) -> dict[str, str]:
    """Map every copper layer name used by this board to its canonical KiCad name.

    Boards may rename copper layers (KiCad 4 ``(0 Front signal)`` / ``(31 Back signal)``;
    KiCad 6+ keep the canonical name and add a user alias). Footprints and pads then name
    the user layer, so side and copper membership must be resolved through this table.
    """
    for match in re.finditer(r"\(layers(?=\s)", text):
        if _nesting_depth(text, match.start()) != 1:
            continue
        header = blocks(text[match.start() :], "layers")
        if not header:
            break
        aliases: dict[str, str] = {}
        for number, name, kind, user in _LAYER_ENTRY.findall(header[0]):
            if _CANONICAL_COPPER.match(name):
                canonical = name
            elif kind.lower() in {"signal", "power", "mixed", "jumper"} and number in {"0", "31"}:
                canonical = "F.Cu" if number == "0" else "B.Cu"
            else:
                continue
            aliases[name] = canonical
            if user:
                aliases[user] = canonical
        return aliases
    return {}


def _resolved_copper(layer: str, aliases: dict[str, str]) -> str | None:
    resolved = aliases.get(layer, layer)
    return resolved if resolved.endswith(".Cu") else None


def pad_attributes(block: str, aliases: dict[str, str] | None = None) -> dict[str, Any]:
    """Return the pad's declared type, shape, layers, copper layers, and drill."""
    aliases = aliases or {}
    head = _PAD_HEAD.match(block)
    layers_match = next(
        (m for m in _PAD_LAYERS.finditer(block) if _nesting_depth(block, m.start()) == 1),
        None,
    )
    layers = (
        [token.strip('"') for token in layers_match[1].split()] if layers_match is not None else []
    )
    drill = _PAD_DRILL.search(block)
    return {
        "pad_type": head[1] if head else None,
        "pad_shape": head[2] if head else None,
        "layers_json": json.dumps(layers, separators=(",", ":")),
        "copper_layers_json": json.dumps(
            [copper for layer in layers if (copper := _resolved_copper(layer, aliases))],
            separators=(",", ":"),
        ),
        "has_copper": any(_resolved_copper(layer, aliases) for layer in layers)
        and (head is None or head[1] != "np_thru_hole"),
        "drill_mm": float(drill[1]) if drill else None,
    }


def parse_component_geometry(
    text: str, *, normalized_sha256: str, source_format: str
) -> tuple[list[ComponentRecord], list[GeometryRecord]]:
    """Parse every footprint and retain source-separated candidate geometry.

    A malformed document raises instead of returning a partial positive set.  Unknown
    categories remain null; reference-prefix fallbacks are intentionally prohibited.
    """
    components, geometries, _ = parse_component_geometry_with_pads(
        text, normalized_sha256=normalized_sha256, source_format=source_format
    )
    return components, geometries


def parse_component_geometry_with_pads(
    text: str, *, normalized_sha256: str, source_format: str
) -> tuple[list[ComponentRecord], list[GeometryRecord], list[dict[str, Any]]]:
    """``parse_component_geometry`` plus one pad-attribute row per pad geometry row."""
    if "(kicad_pcb" not in text and "(PCBNEW-BOARD" not in text:
        raise ValueError("not_kicad_board")
    if not _balanced(text):
        raise ValueError("malformed_unbalanced_kicad")

    dnp_components = parse_kicad_dnp(text)
    dnp_keys = {
        (component.reference, component.side, component.x_mm, component.y_mm): component
        for component in dnp_components
    }
    aliases = copper_layer_aliases(text)
    component_rows: list[ComponentRecord] = []
    geometry_rows: list[GeometryRecord] = []
    pad_rows: list[dict[str, Any]] = []
    seen_keys: dict[str, int] = {}
    for token in ("footprint", "module"):
        for block_index, block in enumerate(blocks(text, token)):
            # v3 semantics (last property wins) are kept only as the identity/DNP join key.
            legacy_fields = {match[1].lower(): match[2] for match in _PROPERTY.finditer(block)}
            for match in _FP_TEXT.finditer(block):
                legacy_fields.setdefault(match[1].lower(), match[2])
            fields: dict[str, str] = {}
            for match in _PROPERTY.finditer(block):
                if not _TEXT_VARIABLE.match(match[2]):
                    fields.setdefault(match[1].lower(), match[2])
            for match in _FP_TEXT.finditer(block):
                if not _TEXT_VARIABLE.match(match[2]):
                    fields.setdefault(match[1].lower(), match[2])
            first_line = block.splitlines()[0]
            quoted = re.search(rf'\({token}\s+"([^"]+)"', first_line)
            bare = re.search(rf"\({token}\s+([^\s)]+)", first_line)
            footprint = quoted[1] if quoted else (bare[1] if bare else "")
            x_mm, y_mm, rotation = _at(block)
            layer = _direct_layer(block)
            legacy_side = (
                "B" if layer.startswith("B.") else "F" if layer.startswith("F.") else "UNKNOWN"
            )
            resolved_layer = aliases.get(layer, layer)
            side = (
                "B"
                if resolved_layer.startswith("B.")
                else "F"
                if resolved_layer.startswith("F.")
                else "UNKNOWN"
            )
            reference = fields.get("reference", "")
            legacy_reference = legacy_fields.get("reference", "")
            source_key = legacy_reference or f"{token}:{block_index}"
            seen_keys[source_key] = seen_keys.get(source_key, 0) + 1
            occurrence = seen_keys[source_key]
            component_id = derive_id(
                "component",
                bytes.fromhex(normalized_sha256),
                source_format.encode("utf-8"),
                source_key.encode("utf-8"),
                str(occurrence).encode("ascii"),
            )
            # The shared DNP parser keys on its own (v3) reference/side reading.
            dnp = dnp_keys.get((legacy_reference, legacy_side, x_mm, y_mm))
            component_rows.append(
                ComponentRecord(
                    component_id=component_id,
                    normalized_sha256=normalized_sha256,
                    source_component_key=source_key,
                    source_format=source_format,
                    reference=reference,
                    value=fields.get("value", ""),
                    footprint=footprint,
                    side=side,
                    x_mm=x_mm,
                    y_mm=y_mm,
                    rotation_deg=rotation,
                    cad_expected_population="expected_absent_dnp" if dnp else "expected_present",
                    population_evidence_type=dnp.evidence_type if dnp else "kicad_no_explicit_dnp",
                    population_evidence_value=dnp.evidence_value if dnp else None,
                )
            )
            if side == "UNKNOWN":
                # No copper side to place it on: keep the component, emit no geometry, and let
                # the rest of the board project (v3 failed the whole board here).
                continue
            primitive_index = 0
            for primitive in ("fp_rect", "fp_poly", "fp_circle", "fp_line", "fp_arc", "fp_curve"):
                for source_block in blocks(block, primitive):
                    source_layer = _direct_layer(source_block)
                    geometry_source = _layer_source(source_layer)
                    if geometry_source is None:
                        continue
                    primitive_index += 1
                    local = _primitive_points(source_block, primitive)
                    world = [
                        _world(point, (x_mm, y_mm), rotation, side=side) for point in local
                    ]
                    valid = (
                        primitive in {"fp_rect", "fp_poly", "fp_circle"}
                        and len(world) >= 3
                        and _polygon_area(world) > 1e-12
                    )
                    geometry_rows.append(
                        _geometry_record(
                            component_id,
                            normalized_sha256,
                            source_format,
                            geometry_source,
                            source_layer,
                            primitive,
                            primitive_index,
                            source_block,
                            world,
                            valid,
                        )
                    )
            for source_block in blocks(block, "pad"):
                primitive_index += 1
                world = _pad_world_points(
                    source_block, (x_mm, y_mm), rotation, side=side
                )
                valid = len(world) == 4 and _polygon_area(world) > 1e-12
                record = _geometry_record(
                    component_id,
                    normalized_sha256,
                    source_format,
                    "pad",
                    layer,
                    "pad",
                    primitive_index,
                    source_block,
                    world,
                    valid,
                    electrical_pad_number=_pad_number(source_block),
                )
                geometry_rows.append(record)
                pad_rows.append(
                    {
                        "geometry_id": record.geometry_id,
                        "component_id": component_id,
                        "normalized_sha256": normalized_sha256,
                        "pad_attribute_version": PAD_ATTRIBUTE_VERSION,
                        **pad_attributes(source_block, aliases),
                    }
                )
    component_rows.sort(key=lambda row: row.component_id)
    geometry_rows.sort(key=lambda row: row.geometry_id)
    pad_rows.sort(key=lambda row: row["geometry_id"])
    return component_rows, geometry_rows, pad_rows


def _geometry_record(
    component_id: str,
    normalized_sha256: str,
    source_format: str,
    geometry_source: str,
    source_layer: str,
    primitive: str,
    index: int,
    source_block: str,
    points: list[tuple[float, float]],
    valid: bool,
    electrical_pad_number: str | None = None,
) -> GeometryRecord:
    source_sha = hashlib.sha256(source_block.encode("utf-8")).hexdigest()
    geometry_id = derive_id(
        "component_geometry",
        GEOMETRY_IMPLEMENTATION_VERSION.encode("ascii"),
        GEOMETRY_COORDINATE_CONVENTION.encode("ascii"),
        component_id.encode("ascii"),
        geometry_source.encode("ascii"),
        primitive.encode("ascii"),
        str(index).encode("ascii"),
        bytes.fromhex(source_sha),
    )
    polygon = json.dumps([[x, y] for x, y in points], separators=(",", ":"), allow_nan=False)
    return GeometryRecord(
        geometry_id=geometry_id,
        component_id=component_id,
        normalized_sha256=normalized_sha256,
        source_format=source_format,
        geometry_source=geometry_source,
        source_layer=source_layer,
        source_primitive=primitive,
        source_primitive_index=index,
        source_primitive_sha256=source_sha,
        electrical_pad_number=electrical_pad_number,
        geometry_implementation_version=GEOMETRY_IMPLEMENTATION_VERSION,
        coordinate_convention=GEOMETRY_COORDINATE_CONVENTION,
        polygon_mm_json=polygon,
        geometry_valid=valid,
        geometry_reason="valid_closed_polygon" if valid else "not_closed_positive_area",
        # Syntax validity and Fab provenance make this a review candidate only.
        body_geometry_authority=False,
    )


def component_mapping(row: ComponentRecord) -> dict[str, Any]:
    return asdict(row)


def geometry_mapping(row: GeometryRecord) -> dict[str, Any]:
    return asdict(row)
