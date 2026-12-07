"""Post-import structural validation and non-destructive panelization evidence."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_POINT_RE = re.compile(rf"\((?:start|end|mid|center)\s+({_NUMBER})\s+({_NUMBER})")
_EDGE_TOKEN_RE = re.compile(r'\(layer\s+"?Edge\.Cuts"?\)')


@dataclass(frozen=True, slots=True)
class BoardValidation:
    valid: bool
    reason_code: str
    size_bytes: int
    footprint_count: int
    pad_count: int
    edge_primitive_count: int
    outline_component_count: int
    panelization_label: str
    edge_svg_size_bytes: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _sexpr_blocks(text: str, token: str) -> list[str]:
    """Extract balanced S-expression blocks beginning with ``token``."""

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


def _outline_components(edge_blocks: list[str]) -> int:
    """Count endpoint-connected Edge.Cuts groups; holes remain evidence, not rejection."""

    parents: dict[tuple[int, int], tuple[int, int]] = {}

    def quantized(x: str, y: str) -> tuple[int, int]:
        return (round(float(x) * 100), round(float(y) * 100))

    def find(value: tuple[int, int]) -> tuple[int, int]:
        parents.setdefault(value, value)
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def union(left: tuple[int, int], right: tuple[int, int]) -> None:
        a, b = find(left), find(right)
        if a != b:
            parents[max(a, b)] = min(a, b)

    isolated = 0
    for block in edge_blocks:
        points = [quantized(x, y) for x, y in _POINT_RE.findall(block)]
        if not points:
            isolated += 1
            continue
        for point in points:
            find(point)
        for point in points[1:]:
            union(points[0], point)
    return len({find(value) for value in parents}) + isolated


def inspect_kicad_board(path: Path, *, edge_svg: Path | None = None) -> BoardValidation:
    """Require a parse-shaped, populated board with explicit Edge.Cuts geometry."""

    size = path.stat().st_size if path.is_file() else 0
    svg_size = edge_svg.stat().st_size if edge_svg is not None and edge_svg.is_file() else 0
    if size == 0:
        return BoardValidation(
            False, "normalized_output_missing", 0, 0, 0, 0, 0, "unknown", svg_size
        )
    text = path.read_text(encoding="utf-8", errors="replace")
    if "(kicad_pcb" not in text[:4096]:
        return BoardValidation(
            False, "normalized_output_not_kicad", size, 0, 0, 0, 0, "unknown", svg_size
        )

    footprints = len(re.findall(r"\((?:footprint|module)\s", text))
    pads = len(re.findall(r"\(pad\s", text))
    edge_blocks: list[str] = []
    for token in ("gr_line", "gr_arc", "gr_rect", "gr_poly", "gr_curve", "gr_circle"):
        edge_blocks.extend(
            block for block in _sexpr_blocks(text, token) if _EDGE_TOKEN_RE.search(block)
        )
    components = _outline_components(edge_blocks)
    if footprints == 0 or pads == 0:
        reason = "empty_or_placeholder_import"
        valid = False
    elif not edge_blocks:
        reason = "missing_board_outline"
        valid = False
    elif edge_svg is not None and svg_size < 100:
        reason = "edge_export_empty"
        valid = False
    else:
        reason = "validated"
        valid = True
    panel = "multiple_outline_islands_suspected" if components > 1 else "single_outline_or_unknown"
    return BoardValidation(
        valid, reason, size, footprints, pads, len(edge_blocks), components, panel, svg_size
    )


def inspect_legacy_kicad_board(path: Path, *, edge_svg: Path | None = None) -> BoardValidation:
    """Validate a legacy ``PCBNEW-BOARD`` by structure plus successful modern export."""

    size = path.stat().st_size if path.is_file() else 0
    svg_size = edge_svg.stat().st_size if edge_svg is not None and edge_svg.is_file() else 0
    if not size:
        return BoardValidation(
            False, "normalized_output_missing", 0, 0, 0, 0, 0, "unknown", svg_size
        )
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.lstrip("\ufeff\r\n\t ").startswith("PCBNEW-BOARD Version"):
        return BoardValidation(
            False, "legacy_kicad_header_missing", size, 0, 0, 0, 0, "unknown", svg_size
        )
    footprints = len(re.findall(r"(?m)^\$MODULE\b", text))
    pads = len(re.findall(r"(?m)^\$PAD\b", text))
    # Legacy KiCad layer 28 is Edge.Cuts. Count draw segments whose layer record is 28.
    edges = len(re.findall(r"(?ms)^\$DRAWSEGMENT\s.*?^De\s+28\b.*?^\$EndDRAWSEGMENT", text))
    valid = footprints > 0 and pads > 0 and svg_size >= 100
    reason = "validated" if valid else "empty_or_unexportable_legacy_kicad"
    return BoardValidation(
        valid,
        reason,
        size,
        footprints,
        pads,
        edges,
        0,
        "legacy_outline_export_validated" if valid else "unknown",
        svg_size,
    )


def finite_positive_svg_viewbox(path: Path) -> bool:
    """Cheap independent check that an exported SVG has a finite positive viewBox."""

    if not path.is_file() or path.stat().st_size < 100:
        return False
    head = path.read_text(encoding="utf-8", errors="replace")[:16_384]
    if "<svg" not in head or "viewBox" not in head:
        return False
    values_match = re.search(
        rf'viewBox="\s*({_NUMBER})\s+({_NUMBER})\s+({_NUMBER})\s+({_NUMBER})\s*"',
        head,
    )
    if values_match is None:
        return False
    values = [float(value) for value in values_match.groups()]
    return all(math.isfinite(value) for value in values) and values[2] > 0 and values[3] > 0
