"""Conservative, versioned CAD extent candidates for F7 review only.

The selector operates solely on source-separated Stage 8 component geometry.  It never
claims visible occupancy, physical leads, or body authority; callers must retain refusal
rows and project its oriented board-space polygons before deriving image-space boxes.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from .geometry import GeometryRecord, _arc_extrema, _bezier_extrema

VERSION = "stage8-cad-extent-selector/v8"
BODY = "body_or_housing_extent"
INSTANCE = "body_plus_pad_land_envelope_candidate"
_CLOSED_PRIMITIVES = frozenset({"fp_rect", "fp_poly", "fp_circle"})
_OPEN_PRIMITIVES = frozenset({"fp_line", "fp_arc", "fp_curve"})
_ENDPOINT_TOLERANCE_MM = 1e-6
PAD_LAND_ONLY_SOURCE = "pad_land_only_proxy"


@dataclass(frozen=True, slots=True)
class ExtentCandidate:
    semantics: str
    status: str
    polygon_mm_json: str | None
    selector_source: str | None
    selector_checks: tuple[str, ...]
    refusal_reason: str | None
    body_geometry_authority: bool = False
    instance_geometry_authority: bool = False

    def mapping(self) -> dict[str, Any]:
        value = asdict(self)
        value["selector_checks"] = list(self.selector_checks)
        return value


def _points(row: GeometryRecord | dict[str, Any]) -> list[tuple[float, float]]:
    value = row.polygon_mm_json if isinstance(row, GeometryRecord) else row["polygon_mm_json"]
    points = [tuple(map(float, point)) for point in json.loads(value)]
    if not all(math.isfinite(value) for point in points for value in point):
        raise ValueError("fab_geometry_nonfinite")
    return points


def _value(row: GeometryRecord | dict[str, Any], name: str) -> Any:
    return getattr(row, name) if isinstance(row, GeometryRecord) else row[name]


def _bbox(points: Iterable[tuple[float, float]]) -> tuple[float, float, float, float]:
    points = list(points)
    return (
        min(x for x, _ in points),
        min(y for _, y in points),
        max(x for x, _ in points),
        max(y for _, y in points),
    )


def _convex_hull(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return a deterministic board-space polygon, preserving orientation for photo projection."""
    unique = sorted(set(points))
    if len(unique) <= 1:
        return unique

    def cross(
        origin: tuple[float, float], first: tuple[float, float], second: tuple[float, float]
    ) -> float:
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (first[1] - origin[1]) * (
            second[0] - origin[0]
        )

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _polygon(points: Iterable[tuple[float, float]]) -> str:
    return json.dumps(_convex_hull(points), separators=(",", ":"), allow_nan=False)


def _polygon_area(points: list[tuple[float, float]]) -> float:
    return abs(
        sum(
            point[0] * following[1] - point[1] * following[0]
            for point, following in zip(points, [*points[1:], points[0]], strict=True)
        )
        / 2
    )


def _contains_point(polygon: list[tuple[float, float]], point: tuple[float, float]) -> bool:
    """Return whether a point is inside or on one bounded Fab polygon."""
    inside = False
    for first, second in zip(polygon, [*polygon[1:], polygon[0]], strict=True):
        if (
            abs(
                (second[0] - first[0]) * (point[1] - first[1])
                - (second[1] - first[1]) * (point[0] - first[0])
            )
            <= _ENDPOINT_TOLERANCE_MM
            and min(first[0], second[0]) - _ENDPOINT_TOLERANCE_MM
            <= point[0]
            <= max(first[0], second[0]) + _ENDPOINT_TOLERANCE_MM
            and min(first[1], second[1]) - _ENDPOINT_TOLERANCE_MM
            <= point[1]
            <= max(first[1], second[1]) + _ENDPOINT_TOLERANCE_MM
        ):
            return True
        if (first[1] > point[1]) != (second[1] > point[1]):
            crossing_x = (second[0] - first[0]) * (point[1] - first[1]) / (
                second[1] - first[1]
            ) + first[0]
            if point[0] < crossing_x:
                inside = not inside
    return inside


MATED_RECEPTACLE_SOURCE = "pad_land_housing_mated_receptacle"
_MATED_RECEPTACLE_TOKENS = (
    "MICROSD",
    "MICRO-SD",
    "MICRO_SD",
    "SD-SOCKET",
    "SD_SOCKET",
    "SDCARD",
    "SD-CARD",
    "SIM",
    "M.2",
    "M2-CONNECTOR",
    "MINI-PCIE",
    "MINIPCIE",
    "COINCELL",
    "COIN-CELL",
    "BATTERY_HOLDER",
    "BATT-HOLDER",
    "ML414",
)


def _is_mated_receptacle(component: dict[str, Any]) -> bool:
    """True for receptacles whose Fab outline encloses a card or module that plugs in later.

    Their footprint is drawn around the mated part, so the Fab hull covers empty board and
    often neighbouring components. The copper pad lands sit under the physical receptacle,
    so they describe the part a photograph actually shows.
    """
    name = f"{component.get('footprint', '')} {component.get('value', '')}".upper()
    return any(token in name for token in _MATED_RECEPTACLE_TOKENS)


def _mated_receptacle_extents(
    component: dict[str, Any], pads: list[GeometryRecord | dict[str, Any]]
) -> tuple[ExtentCandidate, ExtentCandidate]:
    """Describe a card or module receptacle by its pad lands instead of its Fab outline."""
    checks = [
        "mated_receptacle_footprint",
        "mated_receptacle_fab_outline_encloses_mated_card_and_is_rejected",
        "pad_lands_proxy_not_physical_leads",
    ]
    if not pads:
        return _refused(None, checks, "mated_receptacle_no_pad_lands")
    try:
        pad_points = [point for pad in pads for point in _points(pad)]
        origin = (float(component["x_mm"]), float(component["y_mm"]))
    except (KeyError, TypeError, ValueError):
        return _refused(None, checks, "pad_land_geometry_invalid")
    hull = _convex_hull(pad_points)
    reason = _extent_refusal_reason(hull, origin, prefix="mated_receptacle_pad_land")
    if reason is not None:
        return _refused(None, checks, reason)
    polygon = _polygon(hull)
    return (
        ExtentCandidate(BODY, "candidate", polygon, MATED_RECEPTACLE_SOURCE, tuple(checks), None),
        ExtentCandidate(
            INSTANCE, "candidate", polygon, MATED_RECEPTACLE_SOURCE, tuple(checks), None
        ),
    )


def _fab_island_points(
    rows: list[tuple[list[tuple[float, float]], Any]],
    pads: list[GeometryRecord | dict[str, Any]],
    origin: tuple[float, float],
) -> tuple[list[tuple[float, float]], int]:
    """Keep the Fab primitives that touch the component, drop drawings placed beside it.

    A Fab layer carries the body outline and also drawings *about* the body: stroke
    rendered reference text, pin-1 dots, vendor logos. Those sit clear of the part, so a
    convex hull over everything reaches out and swallows them. The body is one connected
    region, so keep the primitives that overlap the pad envelope or the origin, then
    repeatedly admit anything touching what has been kept, and discard the rest.
    """
    if not rows:
        return [], 0
    try:
        pad_points = [point for pad in pads for point in _points(pad)]
    except (KeyError, TypeError, ValueError):
        pad_points = []
    boxes = [_bbox(points) for points, _ in rows]
    margin = 0.2

    def touches(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        return not (
            a[2] < b[0] - margin
            or a[0] > b[2] + margin
            or a[3] < b[1] - margin
            or a[1] > b[3] + margin
        )

    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if touches(boxes[i], boxes[j]):
                parent[find(i)] = find(j)

    clusters: dict[int, list[int]] = {}
    for index in range(len(rows)):
        clusters.setdefault(find(index), []).append(index)

    pad_box = _bbox(pad_points) if pad_points else None
    kept_points: list[tuple[float, float]] = []
    discarded = 0
    for members in clusters.values():
        hull = _bbox([point for index in members for point in rows[index][0]])
        holds_origin = hull[0] <= origin[0] <= hull[2] and hull[1] <= origin[1] <= hull[3]
        meets_pads = pad_box is not None and touches(hull, pad_box)
        if holds_origin or meets_pads or pad_box is None:
            kept_points.extend(point for index in members for point in rows[index][0])
        else:
            discarded += len(members)
    return kept_points, discarded


def _is_connector(component: dict[str, Any]) -> bool:
    name = f"{component.get('footprint', '')} {component.get('value', '')}".upper()
    return any(
        token in name
        for token in (
            "USB",
            "JST",
            "CONN",
            "HEADER",
            "SOCKET",
            "MOLEX",
            "JACK",
            "QWIIC",
            "STEMMA",
            "GROVE",
            "RJ45",
        )
    )


def _same_polygon(first: list[tuple[float, float]], second: list[tuple[float, float]]) -> bool:
    if len(first) != len(second):
        return False
    unmatched = list(second)
    for point in first:
        for index, candidate in enumerate(unmatched):
            if math.dist(point, candidate) <= _ENDPOINT_TOLERANCE_MM:
                unmatched.pop(index)
                break
        else:
            return False
    return True


def _is_pad_replica(
    row: GeometryRecord | dict[str, Any], pads: Iterable[GeometryRecord | dict[str, Any]]
) -> bool:
    # Eagle imports duplicate pad rectangles onto Fab.  Limit this exclusion to an
    # actual coincident rectangle, rather than treating a merely overlapping housing as
    # a replica.
    if _value(row, "source_primitive") != "fp_rect":
        return False
    points = _points(row)
    return any(_same_polygon(points, _points(pad)) for pad in pads)


def _open_extrema(
    row: GeometryRecord | dict[str, Any],
) -> tuple[list[tuple[float, float]], tuple[tuple[float, float], tuple[float, float]]]:
    primitive = _value(row, "source_primitive")
    points = _points(row)
    if primitive == "fp_line":
        if len(points) != 2:
            raise ValueError("fab_line_unsupported_syntax")
        if math.dist(*points) <= _ENDPOINT_TOLERANCE_MM:
            raise ValueError("fab_line_degenerate")
        return points, (points[0], points[1])
    try:
        if primitive == "fp_arc":
            if len(points) != 3:
                raise ValueError("fab_arc_unsupported_syntax")
            return _arc_extrema(points), (points[0], points[2])
        if primitive == "fp_curve":
            if len(points) != 4:
                raise ValueError("fab_curve_unsupported_syntax")
            return _bezier_extrema(points), (points[0], points[3])
    except ValueError as error:
        raise ValueError(str(error).replace("edge_cuts", "fab")) from error
    raise ValueError("fab_open_primitive_unsupported")


def _connector_closed_housing(
    rows: Iterable[GeometryRecord | dict[str, Any]],
    pads: Iterable[GeometryRecord | dict[str, Any]],
    origin: tuple[float, float],
) -> tuple[bool, str]:
    """Prove a closed connector housing without mistaking a marker for one.

    One closed Fab primitive must contain the footprint origin, have at least one pad
    land, and be materially larger than the largest pad land. This bounded test abstains
    for no-pad connectors rather than promoting a logo or pin-1 marker.
    """
    checks: list[str] = []
    for row in rows:
        valid, check = _connector_polygon_housing(_points(row), pads, origin, source="closed_fab")
        if valid:
            return valid, check
        checks.append(check)
    return False, checks[-1] if checks else "connector_closed_fab_housing_not_proven"


def _connector_polygon_housing(
    polygon: list[tuple[float, float]],
    pads: Iterable[GeometryRecord | dict[str, Any]],
    origin: tuple[float, float],
    *,
    source: str,
) -> tuple[bool, str]:
    """Apply the connector body proof to one closed primitive or open-Fab hull."""
    pad_polygons = [_points(pad) for pad in pads]
    if not pad_polygons:
        return False, f"connector_{source}_housing_no_pad_lands"
    if not _contains_point(polygon, origin):
        return False, f"connector_{source}_housing_origin_not_enclosed"
    pad_areas = [_polygon_area(pad) for pad in pad_polygons]
    if _polygon_area(polygon) < 2 * max(pad_areas):
        return False, f"connector_{source}_housing_not_larger_than_largest_pad_land"
    return (
        True,
        f"connector_housing_proven_by_{source}_encloses_origin_and_exceeds_largest_pad_land",
    )


def _extent_refusal_reason(
    hull: list[tuple[float, float]],
    origin: tuple[float, float],
    *,
    prefix: str,
) -> str | None:
    if len(hull) < 3:
        return f"{prefix}_geometry_insufficient"
    box = _bbox(hull)
    width, height = box[2] - box[0], box[3] - box[1]
    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    if (
        not all(math.isfinite(value) for value in (*origin, *box))
        or width < 0.2
        or height < 0.2
        or width > 80
        or height > 80
        or math.dist(center, origin) > 40
    ):
        return f"{prefix}_extent_implausible_or_far_away"
    return None


def _refused(
    source: str | None,
    checks: list[str],
    reason: str,
    *,
    component: dict[str, Any] | None = None,
    pads: Iterable[GeometryRecord | dict[str, Any]] = (),
) -> tuple[ExtentCandidate, ExtentCandidate]:
    body = ExtentCandidate(BODY, "refused", None, source, tuple(checks), reason)
    pad_rows = list(pads)
    if component is None or not pad_rows:
        instance = ExtentCandidate(INSTANCE, "refused", None, source, tuple(checks), reason)
        return body, instance

    instance_checks = [
        *checks,
        "pad_land_only_proxy",
        "pad_land_only_proxy_no_body_or_instance_authority",
        "pad_lands_not_visible_contacts_or_occupancy_truth",
    ]
    try:
        pad_points = [point for pad in pad_rows for point in _points(pad)]
        origin = (float(component["x_mm"]), float(component["y_mm"]))
    except (KeyError, TypeError, ValueError):
        instance_checks.append("pad_land_geometry_invalid")
        instance = ExtentCandidate(
            INSTANCE,
            "refused",
            None,
            PAD_LAND_ONLY_SOURCE,
            tuple(instance_checks),
            "pad_land_geometry_invalid",
        )
        return body, instance

    hull = _convex_hull(pad_points)
    pad_reason = _extent_refusal_reason(hull, origin, prefix="pad_land")
    if pad_reason is not None:
        instance_checks.append("pad_land_only_proxy_extent_rejected")
        instance = ExtentCandidate(
            INSTANCE,
            "refused",
            None,
            PAD_LAND_ONLY_SOURCE,
            tuple(instance_checks),
            pad_reason,
        )
        return body, instance

    instance_checks.append("pad_land_extent_finite_plausible_and_near_origin")
    instance = ExtentCandidate(
        INSTANCE,
        "candidate",
        _polygon(hull),
        PAD_LAND_ONLY_SOURCE,
        tuple(instance_checks),
        None,
    )
    return body, instance


def select_extents(
    component: dict[str, Any], geometries: Iterable[GeometryRecord | dict[str, Any]]
) -> tuple[ExtentCandidate, ExtentCandidate]:
    """Return body and pad-land-envelope candidates or explicit, preserved refusals.

    Non-replica closed Fab rows and supported open line/arc/curve rows are classified
    independently and pooled. This preserves open housing evidence when a footprint
    also contains closed Fab symbols. Copper pad lands are proxy evidence only, never
    physical-lead or visible-occupancy authority.
    """
    rows = list(geometries)
    pads = [
        row
        for row in rows
        if _value(row, "geometry_source") == "pad" and _value(row, "geometry_valid")
    ]
    fab = [row for row in rows if _value(row, "geometry_source") == "fab"]
    if _is_mated_receptacle(component):
        return _mated_receptacle_extents(component, pads)
    connector = _is_connector(component)
    if not fab:
        reason = "connector_no_fab_housing" if connector else "no_fab_geometry"
        return _refused(None, ["no_fab"], reason, component=component, pads=pads)

    checks: list[str] = ["fab_only", "courtyard_not_physical_truth"]
    non_replica_closed: list[GeometryRecord | dict[str, Any]] = []
    open_points: list[tuple[float, float]] = []
    fab_islands: list[tuple[list[tuple[float, float]], Any]] = []
    replica_count = 0
    for row in fab:
        primitive = _value(row, "source_primitive")
        if primitive in _CLOSED_PRIMITIVES:
            if not _value(row, "geometry_valid"):
                return _refused(
                    "invalid_closed_fab",
                    checks,
                    "fab_closed_primitive_invalid",
                    component=component,
                    pads=pads,
                )
            try:
                points = _points(row)
            except ValueError as error:
                return _refused(
                    "invalid_closed_fab", checks, str(error), component=component, pads=pads
                )
            if len(points) < 3:
                return _refused(
                    "invalid_closed_fab",
                    checks,
                    "fab_closed_primitive_invalid",
                    component=component,
                    pads=pads,
                )
            if _is_pad_replica(row, pads):
                replica_count += 1
            else:
                non_replica_closed.append(row)
        elif primitive in _OPEN_PRIMITIVES:
            try:
                extrema, _ = _open_extrema(row)
            except ValueError as error:
                return _refused(
                    "invalid_open_fab", checks, str(error), component=component, pads=pads
                )
            open_points.extend(extrema)
            fab_islands.append((list(extrema), row))
        else:
            return _refused(
                "unsupported_fab",
                checks,
                "fab_primitive_unsupported",
                component=component,
                pads=pads,
            )

    origin = (float(component["x_mm"]), float(component["y_mm"]))
    fab_islands.extend((_points(row), row) for row in non_replica_closed)
    selected, discarded_islands = _fab_island_points(fab_islands, pads, origin)
    if discarded_islands:
        checks.append("fab_primitives_disconnected_from_component_discarded")
    if replica_count:
        checks.append("closed_fab_pad_replica_rejected")
    if non_replica_closed:
        checks.append("non_pad_replica_closed_fab")
    if open_points:
        checks.append("supported_open_line_arc_curve_geometry")
    if not selected:
        reason = "connector_no_fab_housing" if connector else "fab_pad_replica_only"
        return _refused(
            "pad_replica_only" if replica_count else None,
            checks,
            reason,
            component=component,
            pads=pads,
        )

    has_closed_housing, closed_housing_check = (
        _connector_closed_housing(non_replica_closed, pads, origin) if connector else (False, "")
    )
    open_hull = _convex_hull(open_points)
    has_open_shell, open_check = (
        _connector_polygon_housing(open_hull, pads, origin, source="open_fab_hull")
        if len(open_hull) >= 3
        else (False, "connector_open_fab_hull_not_proven")
    )
    if connector and not (has_closed_housing or has_open_shell):
        checks.extend((closed_housing_check, open_check, "connector_housing_not_proven"))
        return _refused(
            "open_fab_fragment",
            checks,
            "connector_no_fab_housing",
            component=component,
            pads=pads,
        )
    if connector:
        checks.append(closed_housing_check if has_closed_housing else open_check)

    hull = _convex_hull(selected)
    fab_reason = _extent_refusal_reason(hull, origin, prefix="fab")
    if fab_reason is not None:
        return _refused("fab_evidence", checks, fab_reason, component=component, pads=pads)

    if non_replica_closed and open_points:
        body_source = "closed_fab_contour_plus_open_primitives"
    elif non_replica_closed:
        body_source = "closed_fab_contour"
    else:
        body_source = "open_fab_primitives"
    body = ExtentCandidate(BODY, "candidate", _polygon(hull), body_source, tuple(checks), None)

    if pads:
        pad_points = [point for pad in pads for point in _points(pad)]
        instance_polygon = _polygon([*hull, *pad_points])
        instance_source = (
            "housing_plus_pad_land_envelope" if connector else "body_plus_pad_land_envelope"
        )
        instance_checks = (*checks, "pad_lands_proxy_not_physical_leads")
    else:
        instance_polygon = _polygon(hull)
        instance_source = "housing_only_no_pad_lands" if connector else "body_only_no_pad_lands"
        instance_checks = (*checks, "no_pad_land_evidence")
    return body, ExtentCandidate(
        INSTANCE, "candidate", instance_polygon, instance_source, tuple(instance_checks), None
    )
