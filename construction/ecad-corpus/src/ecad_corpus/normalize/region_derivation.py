"""Derive populated board regions from KiCad board geometry.

Region derivation is conservative evidence.  Populated extent comes from non-DNP
footprints and their transformed pad centers, with nearby copper only as supplemental
extent.  Source ``Edge.Cuts`` closed loops may partition regions automatically.
Closed loops on any other layer are recorded as candidate evidence, but they can define
region geometry only when the caller supplies explicit per-subject approval.  Otherwise
we emit a clearly labeled synthetic populated bbox and never rewrite or relabel source
board geometry.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Protocol

REGION_DERIVATION_VERSION = "board-region-derivation/v5"

MIN_REGION_FOOTPRINTS = 2
MIN_REGION_PADS = 4
LOOP_CONTAINMENT_MIN = 0.90
LOOP_AREA_MAX_RATIO = 30.0
SYNTHETIC_MARGIN_MM = 2.0
SUPPORT_MARGIN_MM = 10.0
ARC_SEGMENTS = 24
CURVE_SEGMENTS = 24
CIRCLE_SEGMENTS = 64

_GRAPHIC_TOKENS = ("gr_line", "gr_arc", "gr_rect", "gr_poly", "gr_curve", "gr_circle")
_LAYER_RE = re.compile(r'\(layer\s+"?([^")\s]+)"?\s*\)')
_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_PT_RE = re.compile(rf"\((?:start|end|mid|center|xy)\s+({_NUM})\s+({_NUM})")
_AT_FULL_RE = re.compile(rf"\(at\s+({_NUM})\s+({_NUM})(?:\s+({_NUM}))?\s*\)")
_PAD_BLOCK_RE = re.compile(r"\(pad(?:\s|\))")
_VIA_RE = re.compile(rf"\(via\s+(?:\(locked\s*\)\s*)?\(at\s+({_NUM})\s+({_NUM})")
_SEGMENT_RE = re.compile(
    rf"\((?:segment|track)\s+\(start\s+({_NUM})\s+({_NUM})\)\s+\(end\s+({_NUM})\s+({_NUM})\)"
)
_DNP_ATTR_RE = re.compile(
    r"\(attr\b[^)]*\b(?:dnp|exclude_from_pos(?:_files)?)\b[^)]*\)", re.IGNORECASE
)
_DNP_PROPERTY_RE = re.compile(r'\(property\s+"DNP"\s+"(?:1|yes|true|dnp)"', re.IGNORECASE)


class PathLike(Protocol):
    def __fspath__(self) -> str: ...


@dataclass(frozen=True, slots=True)
class RegionDerivationConfig:
    min_footprints: int = MIN_REGION_FOOTPRINTS
    min_pads: int = MIN_REGION_PADS
    loop_containment_min: float = LOOP_CONTAINMENT_MIN
    loop_area_max_ratio: float = LOOP_AREA_MAX_RATIO
    synthetic_margin_mm: float = SYNTHETIC_MARGIN_MM
    support_margin_mm: float = SUPPORT_MARGIN_MM

    def validated(self) -> RegionDerivationConfig:
        if self.min_footprints < 1:
            raise ValueError("min_footprints must be at least 1")
        if self.min_pads < 0:
            raise ValueError("min_pads must be non-negative")
        if not 0 < self.loop_containment_min <= 1:
            raise ValueError("loop_containment_min must be in (0, 1]")
        if self.loop_area_max_ratio <= 0 or not math.isfinite(self.loop_area_max_ratio):
            raise ValueError("loop_area_max_ratio must be finite and positive")
        if self.synthetic_margin_mm < 0 or not math.isfinite(self.synthetic_margin_mm):
            raise ValueError("synthetic_margin_mm must be finite and non-negative")
        if self.support_margin_mm < 0 or not math.isfinite(self.support_margin_mm):
            raise ValueError("support_margin_mm must be finite and non-negative")
        return self

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AlternateLoopApproval:
    """Explicit approval bound to one exact board input and stable candidate loop IDs."""

    input_sha256: str
    loop_ids: tuple[str, ...]
    provenance: str

    def validated(self) -> AlternateLoopApproval:
        if not re.fullmatch(r"[0-9a-f]{64}", self.input_sha256):
            raise ValueError("approval input_sha256 must be 64 lowercase hexadecimal characters")
        loop_ids = tuple(sorted(set(self.loop_ids)))
        if not loop_ids or any(not re.fullmatch(r"[0-9a-f]{24}", value) for value in loop_ids):
            raise ValueError("approval requires one or more valid stable loop IDs")
        if not self.provenance.strip():
            raise ValueError("approval provenance must be non-empty")
        return replace(self, loop_ids=loop_ids, provenance=self.provenance.strip())

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BoundingBox:
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_y - self.min_y

    @property
    def area(self) -> float:
        return max(self.width, 0.0) * max(self.height, 0.0)

    def expanded(self, margin: float) -> BoundingBox:
        return BoundingBox(
            self.min_x - margin,
            self.min_y - margin,
            self.max_x + margin,
            self.max_y + margin,
        )

    def contains_point(self, x: float, y: float, *, margin: float = 0.0) -> bool:
        return (
            self.min_x - margin <= x <= self.max_x + margin
            and self.min_y - margin <= y <= self.max_y + margin
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Polygon:
    points: tuple[tuple[float, float], ...]

    @property
    def bbox(self) -> BoundingBox:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return BoundingBox(min(xs), min(ys), max(xs), max(ys))

    @property
    def area(self) -> float:
        return abs(_signed_area(self.points))

    def contains(self, point: tuple[float, float]) -> bool:
        return _point_in_polygon(point, self.points)

    def to_list(self) -> list[list[float]]:
        return [[x, y] for x, y in self.points]


@dataclass(frozen=True, slots=True)
class ClosedLoop:
    loop_id: str
    layer: str
    bbox: BoundingBox
    polygon: Polygon
    segment_count: int
    kind: str
    valid: bool = True
    reason_code: str = "closed_simple_polygon"

    def to_evidence(self, *, policy_status: str, containment: float | None) -> dict[str, object]:
        return {
            "loop_id": self.loop_id,
            "layer": self.layer,
            "kind": self.kind,
            "segment_count": self.segment_count,
            "bbox": self.bbox.to_dict(),
            "area": self.polygon.area,
            "valid": self.valid,
            "reason_code": self.reason_code,
            "policy_status": policy_status,
            "population_containment": containment,
        }


@dataclass(frozen=True, slots=True)
class DerivedRegion:
    region_id: int
    footprint_count: int
    pad_count: int
    point_count: int
    populated_bbox: BoundingBox
    bbox: BoundingBox
    outline_source: str  # auto_edge_cuts | approved_alternate_loop | synthetic_bbox
    reason_code: str
    matched_layer: str | None
    matched_loop_id: str | None
    matched_loop_bbox: BoundingBox | None
    matched_loop_kind: str | None
    loop_containment: float | None
    evidence: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "region_id": self.region_id,
            "footprint_count": self.footprint_count,
            "pad_count": self.pad_count,
            "point_count": self.point_count,
            "populated_bbox": self.populated_bbox.to_dict(),
            "bbox": self.bbox.to_dict(),
            "outline_source": self.outline_source,
            "reason_code": self.reason_code,
            "matched_layer": self.matched_layer,
            "matched_loop_id": self.matched_loop_id,
            "matched_loop_bbox": self.matched_loop_bbox.to_dict()
            if self.matched_loop_bbox
            else None,
            "matched_loop_kind": self.matched_loop_kind,
            "loop_containment": self.loop_containment,
            "evidence": dict(sorted(self.evidence.items())),
        }


@dataclass(frozen=True, slots=True)
class RegionDerivation:
    implementation_version: str
    status: str  # derived | no_populated_region | invalid_input
    reason_code: str
    input_sha256: str | None
    regions: tuple[DerivedRegion, ...]
    dominant_region_id: int | None
    panel_evidence: bool
    total_footprints: int
    total_pads: int
    closed_loops_by_layer: dict[str, int] = field(default_factory=dict)
    config: RegionDerivationConfig = field(default_factory=RegionDerivationConfig)
    candidate_loops: tuple[dict[str, object], ...] = ()
    alternate_loop_approval: dict[str, object] | None = None
    evidence: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "implementation_version": self.implementation_version,
            "status": self.status,
            "reason_code": self.reason_code,
            "input_sha256": self.input_sha256,
            "regions": [region.to_dict() for region in self.regions],
            "dominant_region_id": self.dominant_region_id,
            "panel_evidence": self.panel_evidence,
            "total_footprints": self.total_footprints,
            "total_pads": self.total_pads,
            "closed_loops_by_layer": dict(sorted(self.closed_loops_by_layer.items())),
            "config": self.config.to_dict(),
            "candidate_loops": list(self.candidate_loops),
            "alternate_loop_approval": self.alternate_loop_approval,
            "evidence": dict(sorted(self.evidence.items())),
        }


@dataclass(frozen=True, slots=True)
class _FootprintEvidence:
    x: float
    y: float
    pad_points: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class _PointEvidence:
    x: float
    y: float
    is_pad: bool
    is_footprint: bool = False


def _blocks(text: str, token: str) -> list[str]:
    blocks: list[str] = []
    start = 0
    needle = f"({token}"
    while True:
        index = text.find(needle, start)
        if index < 0:
            return blocks
        depth = 0
        quoted = False
        escaped = False
        for cursor in range(index, len(text)):
            char = text[cursor]
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
                continue
            if char == '"':
                quoted = True
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    blocks.append(text[index : cursor + 1])
                    start = cursor + 1
                    break
        else:
            return blocks


def _balanced_kicad_board(text: str) -> bool:
    stripped = text.lstrip("\ufeff\r\n\t ")
    return stripped.startswith("(kicad_pcb") and bool(_blocks(stripped, "kicad_pcb"))


def _finite(*values: str) -> tuple[float, ...] | None:
    try:
        floats = tuple(float(v) for v in values if v is not None)
    except ValueError:
        return None
    if all(math.isfinite(v) for v in floats):
        return floats
    return None


def _parse_at(block: str) -> tuple[float, float, float]:
    match = _AT_FULL_RE.search(block)
    if match is None:
        return (0.0, 0.0, 0.0)
    values = _finite(match.group(1), match.group(2), match.group(3) or "0")
    if values is None:
        return (0.0, 0.0, 0.0)
    return (values[0], values[1], values[2])


def _rotate_translate(
    local: tuple[float, float], origin: tuple[float, float], rotation_deg: float
) -> tuple[float, float]:
    angle = math.radians(rotation_deg)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    x, y = local
    return (origin[0] + x * cos_a - y * sin_a, origin[1] + x * sin_a + y * cos_a)


def _footprint_evidence(text: str) -> list[_FootprintEvidence]:
    footprints: list[_FootprintEvidence] = []
    for token in ("footprint", "module"):
        for block in _blocks(text, token):
            if _DNP_ATTR_RE.search(block) or _DNP_PROPERTY_RE.search(block):
                continue
            fx, fy, rotation = _parse_at(block)
            pad_points: list[tuple[float, float]] = []
            for pad in _blocks(block, "pad"):
                if not _PAD_BLOCK_RE.search(pad):
                    continue
                px, py, _ = _parse_at(pad)
                pad_points.append(_rotate_translate((px, py), (fx, fy), rotation))
            if pad_points:
                footprints.append(_FootprintEvidence(fx, fy, tuple(pad_points)))
    return footprints


def _support_points(text: str, limit: int = 4000) -> list[_PointEvidence]:
    points: list[_PointEvidence] = []
    for match in _VIA_RE.finditer(text):
        point = _finite(match.group(1), match.group(2))
        if point is not None:
            points.append(_PointEvidence(point[0], point[1], False))
        if len(points) >= limit:
            return points
    for match in _SEGMENT_RE.finditer(text):
        for x, y in ((match.group(1), match.group(2)), (match.group(3), match.group(4))):
            point = _finite(x, y)
            if point is not None:
                points.append(_PointEvidence(point[0], point[1], False))
        if len(points) >= limit:
            break
    return points[:limit]


def _population_points(footprints: list[_FootprintEvidence]) -> list[_PointEvidence]:
    points: list[_PointEvidence] = []
    for fp in footprints:
        points.append(_PointEvidence(fp.x, fp.y, False, True))
        points.extend(_PointEvidence(x, y, True) for x, y in fp.pad_points)
    return points


def _closed_loops(text: str) -> tuple[list[ClosedLoop], list[dict[str, object]]]:
    by_layer: dict[str, list[tuple[str, str]]] = {}
    for token in _GRAPHIC_TOKENS:
        for block in _blocks(text, token):
            layer_match = _LAYER_RE.search(block)
            if layer_match is None:
                continue
            by_layer.setdefault(layer_match.group(1), []).append((token, block))

    loops: list[ClosedLoop] = []
    rejected: list[dict[str, object]] = []
    for layer in sorted(by_layer):
        chains: list[
            tuple[tuple[float, float], tuple[float, float], tuple[tuple[float, float], ...]]
        ] = []
        for token, block in by_layer[layer]:
            polyline = _graphic_polyline(token, block)
            if not polyline:
                continue
            if token in {"gr_rect", "gr_poly", "gr_circle"}:
                loop = _make_loop(layer, token.removeprefix("gr_"), polyline, 1)
                if loop is None:
                    rejected.append(
                        {"layer": layer, "kind": token, "reason_code": "degenerate_polygon"}
                    )
                else:
                    loops.append(loop)
            else:
                chains.append((polyline[0], polyline[-1], tuple(polyline)))
        made, bad = _closed_chains(layer, chains)
        loops.extend(made)
        rejected.extend(bad)
    loops = sorted(
        loops,
        key=lambda loop: (loop.layer != "Edge.Cuts", loop.layer, loop.bbox.area, loop.loop_id),
    )
    return loops, rejected


def _graphic_polyline(token: str, block: str) -> tuple[tuple[float, float], ...]:
    points = tuple(p for p in (_finite(x, y) for x, y in _PT_RE.findall(block)) if p)
    if token == "gr_rect" and len(points) >= 2:
        (x1, y1), (x2, y2) = points[0], points[1]
        return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    if token == "gr_circle" and len(points) >= 2:
        center = points[0]
        radius = math.dist(points[0], points[1])
        if radius <= 0:
            return ()
        return tuple(
            (
                center[0] + math.cos(2 * math.pi * i / CIRCLE_SEGMENTS) * radius,
                center[1] + math.sin(2 * math.pi * i / CIRCLE_SEGMENTS) * radius,
            )
            for i in range(CIRCLE_SEGMENTS)
        )
    if token == "gr_arc" and len(points) >= 3:
        return _arc_points(points[0], points[1], points[2])
    if token == "gr_curve" and len(points) >= 4:
        return _bezier_points(points[0], points[1], points[2], points[3])
    return points


def _arc_points(
    start: tuple[float, float], mid: tuple[float, float], end: tuple[float, float]
) -> tuple[tuple[float, float], ...]:
    circle = _circle_from_three_points(start, mid, end)
    if circle is None:
        return (start, mid, end)
    cx, cy, radius = circle
    a0 = math.atan2(start[1] - cy, start[0] - cx)
    am = math.atan2(mid[1] - cy, mid[0] - cx)
    a1 = math.atan2(end[1] - cy, end[0] - cx)

    def norm(angle: float) -> float:
        while angle < 0:
            angle += 2 * math.pi
        while angle >= 2 * math.pi:
            angle -= 2 * math.pi
        return angle

    a0n, amn, a1n = norm(a0), norm(am), norm(a1)
    ccw_delta = (a1n - a0n) % (2 * math.pi)
    mid_delta = (amn - a0n) % (2 * math.pi)
    if mid_delta <= ccw_delta:
        angles = [a0 + ccw_delta * i / ARC_SEGMENTS for i in range(ARC_SEGMENTS + 1)]
    else:
        cw_delta = ccw_delta - 2 * math.pi
        angles = [a0 + cw_delta * i / ARC_SEGMENTS for i in range(ARC_SEGMENTS + 1)]
    return tuple((cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles)


def _bezier_points(
    start: tuple[float, float],
    control_1: tuple[float, float],
    control_2: tuple[float, float],
    end: tuple[float, float],
) -> tuple[tuple[float, float], ...]:
    """Approximate one KiCad cubic graphic curve deterministically."""

    points: list[tuple[float, float]] = []
    for index in range(CURVE_SEGMENTS + 1):
        t = index / CURVE_SEGMENTS
        inverse = 1.0 - t
        x = (
            inverse**3 * start[0]
            + 3 * inverse**2 * t * control_1[0]
            + 3 * inverse * t**2 * control_2[0]
            + t**3 * end[0]
        )
        y = (
            inverse**3 * start[1]
            + 3 * inverse**2 * t * control_1[1]
            + 3 * inverse * t**2 * control_2[1]
            + t**3 * end[1]
        )
        points.append((x, y))
    return tuple(points)


def _circle_from_three_points(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> tuple[float, float, float] | None:
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    ux = (
        (ax * ax + ay * ay) * (by - cy)
        + (bx * bx + by * by) * (cy - ay)
        + (cx * cx + cy * cy) * (ay - by)
    ) / d
    uy = (
        (ax * ax + ay * ay) * (cx - bx)
        + (bx * bx + by * by) * (ax - cx)
        + (cx * cx + cy * cy) * (bx - ax)
    ) / d
    radius = math.dist((ux, uy), a)
    return (ux, uy, radius) if radius > 0 and math.isfinite(radius) else None


def _make_loop(
    layer: str, kind: str, points: tuple[tuple[float, float], ...], segment_count: int
) -> ClosedLoop | None:
    cleaned = _clean_polygon(points)
    if len(cleaned) < 3 or abs(_signed_area(cleaned)) < 1e-9:
        return None
    if _self_intersects(cleaned):
        return None
    polygon = Polygon(tuple(cleaned))
    preimage = {
        "layer": layer,
        "kind": kind,
        "points": [[round(x, 6), round(y, 6)] for x, y in polygon.points],
    }
    loop_id = hashlib.sha256(
        json.dumps(preimage, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    return ClosedLoop(loop_id, layer, polygon.bbox, polygon, segment_count, kind)


def _clean_polygon(points: tuple[tuple[float, float], ...]) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for point in points:
        if not cleaned or math.dist(cleaned[-1], point) > 1e-7:
            cleaned.append(point)
    if len(cleaned) > 1 and math.dist(cleaned[0], cleaned[-1]) <= 1e-7:
        cleaned.pop()
    return cleaned


def _closed_chains(
    layer: str,
    chains: list[tuple[tuple[float, float], tuple[float, float], tuple[tuple[float, float], ...]]],
) -> tuple[list[ClosedLoop], list[dict[str, object]]]:
    if not chains:
        return [], []

    def q(point: tuple[float, float]) -> tuple[int, int]:
        return (round(point[0] * 100), round(point[1] * 100))

    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(node: tuple[int, int]) -> tuple[int, int]:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: tuple[int, int], b: tuple[int, int]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    adjacency: dict[tuple[int, int], list[int]] = {}
    for idx, (start, end, _) in enumerate(chains):
        qs, qe = q(start), q(end)
        union(qs, qe)
        adjacency.setdefault(qs, []).append(idx)
        adjacency.setdefault(qe, []).append(idx)

    components: dict[tuple[int, int], list[int]] = {}
    for idx, (start, _, _) in enumerate(chains):
        components.setdefault(find(q(start)), []).append(idx)

    loops: list[ClosedLoop] = []
    rejected: list[dict[str, object]] = []
    for root, edge_ids in components.items():
        nodes = {node for node in adjacency if find(node) == root}
        if len(edge_ids) < 3 or any(len(adjacency[node]) != 2 for node in nodes):
            rejected.append(
                {
                    "layer": layer,
                    "kind": "chain",
                    "reason_code": "not_simple_cycle",
                    "segments": len(edge_ids),
                }
            )
            continue
        ordered = _order_cycle(chains, edge_ids, q)
        if ordered is None:
            rejected.append(
                {
                    "layer": layer,
                    "kind": "chain",
                    "reason_code": "cycle_order_failed",
                    "segments": len(edge_ids),
                }
            )
            continue
        loop = _make_loop(layer, "closed_chain", tuple(ordered), len(edge_ids))
        if loop is None:
            rejected.append(
                {
                    "layer": layer,
                    "kind": "chain",
                    "reason_code": "degenerate_or_self_intersecting",
                    "segments": len(edge_ids),
                }
            )
        else:
            loops.append(loop)
    return loops, rejected


def _order_cycle(
    chains: list[tuple[tuple[float, float], tuple[float, float], tuple[tuple[float, float], ...]]],
    edge_ids: list[int],
    quantize,
) -> list[tuple[float, float]] | None:
    by_node: dict[tuple[int, int], list[int]] = {}
    for edge_id in edge_ids:
        start, end, _ = chains[edge_id]
        by_node.setdefault(quantize(start), []).append(edge_id)
        by_node.setdefault(quantize(end), []).append(edge_id)
    first = min(edge_ids)
    start, end, points = chains[first]
    ordered = list(points)
    used = {first}
    current = quantize(end)
    while len(used) < len(edge_ids):
        choices = [edge for edge in by_node.get(current, []) if edge not in used]
        if len(choices) != 1:
            return None
        edge = choices[0]
        estart, eend, epoints = chains[edge]
        if quantize(estart) == current:
            oriented = list(epoints)
            current = quantize(eend)
        elif quantize(eend) == current:
            oriented = list(reversed(epoints))
            current = quantize(estart)
        else:
            return None
        ordered.extend(oriented[1:])
        used.add(edge)
    if current != quantize(start):
        return None
    return ordered


def derive_board_regions(
    board: str | PathLike,
    *,
    min_footprints: int = MIN_REGION_FOOTPRINTS,
    min_pads: int = MIN_REGION_PADS,
    loop_containment_min: float = LOOP_CONTAINMENT_MIN,
    loop_area_max_ratio: float = LOOP_AREA_MAX_RATIO,
    synthetic_margin_mm: float = SYNTHETIC_MARGIN_MM,
    support_margin_mm: float = SUPPORT_MARGIN_MM,
    alternate_loop_approval: AlternateLoopApproval | None = None,
) -> RegionDerivation:
    """Derive populated board regions from a KiCad s-expression board path."""

    config = RegionDerivationConfig(
        min_footprints=min_footprints,
        min_pads=min_pads,
        loop_containment_min=loop_containment_min,
        loop_area_max_ratio=loop_area_max_ratio,
        synthetic_margin_mm=synthetic_margin_mm,
        support_margin_mm=support_margin_mm,
    ).validated()
    approval = alternate_loop_approval.validated() if alternate_loop_approval else None
    path = Path(board)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return _invalid(config, "board_read_failed", str(exc), input_sha256=None)
    return derive_board_regions_from_text(
        raw.decode("utf-8", errors="replace"),
        config=config,
        raw=raw,
        alternate_loop_approval=approval,
    )


def derive_board_regions_from_text(
    text: str,
    *,
    config: RegionDerivationConfig | None = None,
    raw: bytes | None = None,
    alternate_loop_approval: AlternateLoopApproval | None = None,
) -> RegionDerivation:
    """Derive populated board regions from KiCad board text."""

    config = (config or RegionDerivationConfig()).validated()
    approval = alternate_loop_approval.validated() if alternate_loop_approval else None
    input_sha = hashlib.sha256(raw if raw is not None else text.encode("utf-8")).hexdigest()
    if approval is not None and approval.input_sha256 != input_sha:
        raise ValueError("alternate-loop approval input SHA-256 does not match board input")
    if "(kicad_pcb" not in text[:4096]:
        return _invalid(config, "not_kicad_s_expression", "missing (kicad_pcb header", input_sha)
    if not _balanced_kicad_board(text):
        return _invalid(
            config, "malformed_kicad_s_expression", "unbalanced kicad_pcb block", input_sha
        )

    footprints = _footprint_evidence(text)
    population = _population_points(footprints)
    support = _support_points(text)
    loops, rejected_loops = _closed_loops(text)
    if approval is not None:
        available_alternate_ids = {loop.loop_id for loop in loops if loop.layer != "Edge.Cuts"}
        missing_approved_ids = sorted(set(approval.loop_ids) - available_alternate_ids)
        if missing_approved_ids:
            raise ValueError(
                "alternate-loop approval references absent or non-alternate loop IDs: "
                + ", ".join(missing_approved_ids)
            )
    loops_by_layer: dict[str, int] = {}
    for loop in loops:
        loops_by_layer[loop.layer] = loops_by_layer.get(loop.layer, 0) + 1

    candidate_evidence: list[dict[str, object]] = []
    for loop in loops:
        enclosed_footprints = [fp for fp in footprints if loop.polygon.contains((fp.x, fp.y))]
        enclosed_pads = [pad for fp in enclosed_footprints for pad in fp.pad_points]
        pads_inside = sum(loop.polygon.contains(pad) for pad in enclosed_pads)
        pad_fraction = pads_inside / len(enclosed_pads) if enclosed_pads else None
        loop_evidence = loop.to_evidence(
            policy_status=_policy_status(loop, approval),
            containment=_footprint_containment(loop, footprints),
        )
        loop_evidence.update(
            {
                "enclosed_footprint_count": len(enclosed_footprints),
                "enclosed_pad_center_count": pads_inside,
                "pad_center_containment_fraction": pad_fraction,
            }
        )
        candidate_evidence.append(loop_evidence)
    candidate_evidence.extend(sorted(rejected_loops, key=lambda row: repr(row)))

    trusted = [
        loop
        for loop in loops
        if _policy_status(loop, approval) in {"auto_edge_cuts", "approved_alternate"}
    ]
    regions = _regions_from_trusted_loops(
        trusted, footprints, population, support, config, approval
    )
    if not regions:
        regions = _synthetic_regions(footprints, population, support, config)

    ordered = tuple(
        replace(region, region_id=index)
        for index, region in enumerate(
            sorted(
                regions,
                key=lambda r: (
                    r.outline_source == "synthetic_bbox",
                    -r.pad_count,
                    -r.footprint_count,
                    r.bbox.min_x,
                    r.bbox.min_y,
                    r.matched_loop_id or "",
                ),
            )
        )
    )
    dominant = ordered[0].region_id if ordered else None
    status = "derived" if ordered else "no_populated_region"
    reason = "derived_populated_regions" if ordered else "no_region_meets_population_threshold"
    panel, panel_reason = _panel_evidence(trusted, ordered)
    return RegionDerivation(
        implementation_version=REGION_DERIVATION_VERSION,
        status=status,
        reason_code=reason,
        input_sha256=input_sha,
        regions=ordered,
        dominant_region_id=dominant,
        panel_evidence=panel,
        total_footprints=len(footprints),
        total_pads=sum(len(fp.pad_points) for fp in footprints),
        closed_loops_by_layer=loops_by_layer,
        config=config,
        candidate_loops=tuple(candidate_evidence),
        alternate_loop_approval=approval.to_dict() if approval else None,
        evidence={
            "support_point_count": len(support),
            "closed_loop_count": len(loops),
            "rejected_loop_count": len(rejected_loops),
            "population_point_source": "footprint_anchors_and_transformed_pad_centers/v1",
            "panel_evidence_reason": panel_reason,
        },
    )


def _invalid(
    config: RegionDerivationConfig, reason: str, message: str, input_sha256: str | None
) -> RegionDerivation:
    return RegionDerivation(
        implementation_version=REGION_DERIVATION_VERSION,
        status="invalid_input",
        reason_code=reason,
        input_sha256=input_sha256,
        regions=(),
        dominant_region_id=None,
        panel_evidence=False,
        total_footprints=0,
        total_pads=0,
        closed_loops_by_layer={},
        config=config,
        candidate_loops=(),
        alternate_loop_approval=None,
        evidence={"message": message},
    )


def _policy_status(loop: ClosedLoop, approval: AlternateLoopApproval | None) -> str:
    if loop.layer == "Edge.Cuts":
        return "auto_edge_cuts"
    if approval is not None and loop.loop_id in approval.loop_ids:
        return "approved_alternate"
    return "unapproved_alternate_candidate"


def _regions_from_trusted_loops(
    loops: list[ClosedLoop],
    footprints: list[_FootprintEvidence],
    population: list[_PointEvidence],
    support: list[_PointEvidence],
    config: RegionDerivationConfig,
    approval: AlternateLoopApproval | None,
) -> list[DerivedRegion]:
    """Select a non-overlapping trusted partition and materialize its populated regions.

    Each footprint initially chooses the smallest eligible enclosing loop. Nested panel
    perimeter loops therefore do not duplicate their populated child loops. If that
    selection overlaps or leaves populated footprints uncovered, only a single eligible
    loop enclosing all population is accepted; otherwise the caller falls back to one
    synthetic region.
    """

    eligible: list[tuple[ClosedLoop, tuple[int, ...], float]] = []
    for loop in loops:
        fp_ids = tuple(
            index for index, fp in enumerate(footprints) if loop.polygon.contains((fp.x, fp.y))
        )
        pads = [pad for index in fp_ids for pad in footprints[index].pad_points]
        pads_inside = sum(loop.polygon.contains(pad) for pad in pads)
        pad_fraction = pads_inside / len(pads) if pads else 0.0
        if (
            len(fp_ids) < config.min_footprints
            or pads_inside < config.min_pads
            or pad_fraction < config.loop_containment_min
        ):
            continue
        contained_population = [p for p in population if loop.polygon.contains((p.x, p.y))]
        contained_support = [p for p in support if loop.polygon.contains((p.x, p.y))]
        populated_bbox = _bbox(contained_population + contained_support)
        reference_area = max(populated_bbox.expanded(config.synthetic_margin_mm).area, 1e-6)
        if loop.polygon.area / reference_area > config.loop_area_max_ratio:
            continue
        eligible.append((loop, fp_ids, pad_fraction))

    if not eligible:
        return []
    chosen_by_fp: dict[int, int] = {}
    for fp_id in range(len(footprints)):
        containing = [index for index, (_, fp_ids, _) in enumerate(eligible) if fp_id in fp_ids]
        if containing:
            chosen_by_fp[fp_id] = min(
                containing,
                key=lambda index: (eligible[index][0].polygon.area, eligible[index][0].loop_id),
            )
    if set(chosen_by_fp) != set(range(len(footprints))):
        return []
    selected_ids = sorted(set(chosen_by_fp.values()))
    selected = [eligible[index] for index in selected_ids]
    if any(
        _polygons_overlap(left[0].polygon, right[0].polygon)
        for index, left in enumerate(selected)
        for right in selected[index + 1 :]
    ):
        all_fp_ids = set(range(len(footprints)))
        covering_all = [item for item in eligible if set(item[1]) == all_fp_ids]
        if not covering_all:
            return []
        selected = [min(covering_all, key=lambda item: (item[0].polygon.area, item[0].loop_id))]

    regions: list[DerivedRegion] = []
    for loop, fp_ids, pad_fraction in selected:
        fps = [footprints[index] for index in fp_ids]
        contained_population = [p for p in population if loop.polygon.contains((p.x, p.y))]
        contained_support = [p for p in support if loop.polygon.contains((p.x, p.y))]
        populated_bbox = _bbox(contained_population + contained_support)
        status = _policy_status(loop, approval)
        regions.append(
            DerivedRegion(
                region_id=0,
                footprint_count=len(fps),
                pad_count=sum(loop.polygon.contains(pad) for fp in fps for pad in fp.pad_points),
                point_count=len(contained_population) + len(contained_support),
                populated_bbox=populated_bbox,
                bbox=loop.bbox,
                outline_source="auto_edge_cuts"
                if status == "auto_edge_cuts"
                else "approved_alternate_loop",
                reason_code="matched_auto_edge_cuts"
                if status == "auto_edge_cuts"
                else "matched_human_approved_alternate_loop",
                matched_layer=loop.layer,
                matched_loop_id=loop.loop_id,
                matched_loop_bbox=loop.bbox,
                matched_loop_kind=loop.kind,
                loop_containment=pad_fraction,
                evidence={
                    "trusted_loop_policy_status": status,
                    "pad_center_containment_fraction": pad_fraction,
                },
            )
        )
    return regions


def _synthetic_regions(
    footprints: list[_FootprintEvidence],
    population: list[_PointEvidence],
    support: list[_PointEvidence],
    config: RegionDerivationConfig,
) -> list[DerivedRegion]:
    pad_count = sum(len(fp.pad_points) for fp in footprints)
    if len(footprints) < config.min_footprints or pad_count < config.min_pads:
        return []
    population_bbox = _bbox(population)
    nearby_support = [
        point
        for point in support
        if population_bbox.contains_point(
            point.x,
            point.y,
            margin=config.support_margin_mm,
        )
    ]
    all_points = population + nearby_support
    populated_bbox = _bbox(all_points)
    return [
        DerivedRegion(
            region_id=0,
            footprint_count=len(footprints),
            pad_count=pad_count,
            point_count=len(all_points),
            populated_bbox=populated_bbox,
            bbox=populated_bbox.expanded(config.synthetic_margin_mm),
            outline_source="synthetic_bbox",
            reason_code="no_trusted_closed_loop_synthetic_bbox",
            matched_layer=None,
            matched_loop_id=None,
            matched_loop_bbox=None,
            matched_loop_kind=None,
            loop_containment=None,
            evidence={
                "synthetic_region_policy": "single_region_without_trusted_partition_geometry",
                "nearby_support_point_count": len(nearby_support),
                "discarded_distant_support_point_count": len(support) - len(nearby_support),
            },
        )
    ]


def _panel_evidence(
    loops: list[ClosedLoop], regions: tuple[DerivedRegion, ...]
) -> tuple[bool, str]:
    if len(regions) > 1:
        return True, "multiple_populated_trusted_regions"
    matched_ids = {region.matched_loop_id for region in regions if region.matched_loop_id}
    matched_loops = [loop for loop in loops if loop.loop_id in matched_ids]
    unused_loops = [loop for loop in loops if loop.loop_id not in matched_ids]
    for matched in matched_loops:
        for unused in unused_loops:
            area_ratio = unused.polygon.area / max(matched.polygon.area, 1e-9)
            if 0.5 <= area_ratio <= 2.0 and not _polygons_overlap(matched.polygon, unused.polygon):
                return True, "disjoint_comparable_unpopulated_trusted_loop"
    return False, "no_distinct_panel_geometry"


def _footprint_containment(loop: ClosedLoop, footprints: list[_FootprintEvidence]) -> float | None:
    if not footprints:
        return None
    return sum(1 for fp in footprints if loop.polygon.contains((fp.x, fp.y))) / len(footprints)


def _bbox(points: list[_PointEvidence]) -> BoundingBox:
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    return BoundingBox(min(xs), min(ys), max(xs), max(ys))


def _signed_area(points: tuple[tuple[float, float], ...] | list[tuple[float, float]]) -> float:
    total = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return total / 2.0


def _point_in_polygon(point: tuple[float, float], polygon: tuple[tuple[float, float], ...]) -> bool:
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if _point_on_segment(point, (xi, yi), (xj, yj)):
            return True
        if (yi > y) != (yj > y):
            x_intersect = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x <= x_intersect:
                inside = not inside
        j = i
    return inside


def _point_on_segment(
    point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> bool:
    px, py = point
    ax, ay = a
    bx, by = b
    cross = (px - ax) * (by - ay) - (py - ay) * (bx - ax)
    if abs(cross) > 1e-7:
        return False
    return (
        min(ax, bx) - 1e-7 <= px <= max(ax, bx) + 1e-7
        and min(ay, by) - 1e-7 <= py <= max(ay, by) + 1e-7
    )


def _polygons_overlap(left: Polygon, right: Polygon) -> bool:
    if not _bboxes_overlap(left.bbox, right.bbox):
        return False
    if any(right.contains(point) for point in left.points) or any(
        left.contains(point) for point in right.points
    ):
        return True
    for index, a1 in enumerate(left.points):
        a2 = left.points[(index + 1) % len(left.points)]
        for other_index, b1 in enumerate(right.points):
            b2 = right.points[(other_index + 1) % len(right.points)]
            if _segments_intersect(a1, a2, b1, b2):
                return True
    return False


def _bboxes_overlap(left: BoundingBox, right: BoundingBox) -> bool:
    return not (
        left.max_x < right.min_x
        or right.max_x < left.min_x
        or left.max_y < right.min_y
        or right.max_y < left.min_y
    )


def _self_intersects(points: list[tuple[float, float]]) -> bool:
    n = len(points)
    for i in range(n):
        a1, a2 = points[i], points[(i + 1) % n]
        for j in range(i + 1, n):
            if abs(i - j) <= 1 or {i, j} == {0, n - 1}:
                continue
            b1, b2 = points[j], points[(j + 1) % n]
            if _segments_intersect(a1, a2, b1, b2):
                return True
    return False


def _segments_intersect(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]
) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    if abs(o1) < 1e-9 and _point_on_segment(c, a, b):
        return True
    if abs(o2) < 1e-9 and _point_on_segment(d, a, b):
        return True
    if abs(o3) < 1e-9 and _point_on_segment(a, c, d):
        return True
    if abs(o4) < 1e-9 and _point_on_segment(b, c, d):
        return True
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


__all__ = [
    "LOOP_AREA_MAX_RATIO",
    "LOOP_CONTAINMENT_MIN",
    "MIN_REGION_FOOTPRINTS",
    "MIN_REGION_PADS",
    "REGION_DERIVATION_VERSION",
    "SUPPORT_MARGIN_MM",
    "SYNTHETIC_MARGIN_MM",
    "AlternateLoopApproval",
    "BoundingBox",
    "ClosedLoop",
    "DerivedRegion",
    "Polygon",
    "RegionDerivation",
    "RegionDerivationConfig",
    "derive_board_regions",
    "derive_board_regions_from_text",
]
