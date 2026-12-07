"""Parse explicit PCB-level DNP/DNI intent and projection geometry.

Only native, component-bound population intent is authoritative here.  Placement-file
exclusions and arbitrary text tokens are retained separately by future importers; they
are not silently promoted to DNP.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass

_DNP_ATTR = re.compile(r"\(attr\b[^)]*\bdnp\b[^)]*\)", re.IGNORECASE)
_DNP_PROPERTY = re.compile(
    r'\(property\s+"DNP"\s+"(1|yes|true|dnp|dni)"', re.IGNORECASE
)
_AT = re.compile(
    r"\(at\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))(?:\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)))?"
)
_LAYER = re.compile(r'\(layer\s+"?([^"\s)]+)"?')
_PROPERTY = re.compile(r'\(property\s+"([^"]+)"\s+"((?:\\.|[^"])*)"')
_FP_TEXT = re.compile(r'\(fp_text\s+(reference|value)\s+"?([^"\s)]+)', re.IGNORECASE)
_PAD_HEAD = re.compile(r'\(pad\s+"?([^"\s)]*)"?\s+([^\s)]+)\s+([^\s)]+)')
_SIZE = re.compile(
    r"\(size\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))"
)


@dataclass(frozen=True, slots=True)
class DNPComponent:
    reference: str
    value: str
    footprint: str
    side: str
    x_mm: float
    y_mm: float
    rotation_deg: float
    pad_count: int
    geometry_valid: bool
    bbox_min_x_mm: float | None
    bbox_min_y_mm: float | None
    bbox_max_x_mm: float | None
    bbox_max_y_mm: float | None
    evidence_type: str
    evidence_value: str
    source_component_key: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _blocks(text: str, token: str) -> list[str]:
    result: list[str] = []
    needle = f"({token}"
    start = 0
    while (index := text.find(needle, start)) >= 0:
        depth = 0
        quoted = escaped = False
        for cursor in range(index, len(text)):
            char = text[cursor]
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    result.append(text[index : cursor + 1])
                    start = cursor + 1
                    break
        else:
            break
    return result


def _at(block: str) -> tuple[float, float, float]:
    match = _AT.search(block)
    if not match:
        return (0.0, 0.0, 0.0)
    return (float(match[1]), float(match[2]), float(match[3] or 0.0))


def _rotate(x: float, y: float, degrees: float) -> tuple[float, float]:
    angle = math.radians(degrees)
    return (x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle))


def _bbox(points: list[tuple[float, float]]) -> tuple[float, float, float, float] | None:
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return (min(xs), min(ys), max(xs), max(ys))


def parse_kicad_dnp(text: str) -> list[DNPComponent]:
    """Return explicitly DNP footprints from a KiCad PCB document."""
    if not _DNP_ATTR.search(text) and not _DNP_PROPERTY.search(text):
        return []

    components: list[DNPComponent] = []
    for token in ("footprint", "module"):
        for index, block in enumerate(_blocks(text, token)):
            attr = _DNP_ATTR.search(block)
            prop = _DNP_PROPERTY.search(block)
            if not attr and not prop:
                continue
            fields = {match[1].lower(): match[2] for match in _PROPERTY.finditer(block)}
            for match in _FP_TEXT.finditer(block):
                fields.setdefault(match[1].lower(), match[2])
            first_line = block.splitlines()[0]
            quoted = re.search(rf'\({token}\s+"([^"]+)"', first_line)
            bare = re.search(rf"\({token}\s+([^\s)]+)", first_line)
            footprint = quoted[1] if quoted else (bare[1] if bare else "")
            fx, fy, rotation = _at(block)
            layer_match = _LAYER.search(block)
            layer = layer_match[1] if layer_match else ""
            side = "B" if layer.startswith("B.") else "F" if layer.startswith("F.") else "UNKNOWN"
            pad_points: list[tuple[float, float]] = []
            pads = _blocks(block, "pad")
            for pad in pads:
                px, py, pad_rotation = _at(pad)
                size = _SIZE.search(pad)
                if not size:
                    continue
                width, height = float(size[1]), float(size[2])
                center_dx, center_dy = _rotate(px, py, rotation)
                center = (fx + center_dx, fy + center_dy)
                combined = rotation + pad_rotation
                for dx, dy in ((-width / 2, -height / 2), (-width / 2, height / 2), (width / 2, -height / 2), (width / 2, height / 2)):
                    rx, ry = _rotate(dx, dy, combined)
                    pad_points.append((center[0] + rx, center[1] + ry))
            bounds = _bbox(pad_points)
            evidence_type = "kicad_attr_dnp" if attr else "kicad_property_dnp"
            evidence_value = attr[0] if attr else prop[0]
            components.append(
                DNPComponent(
                    reference=fields.get("reference", ""),
                    value=fields.get("value", ""),
                    footprint=footprint,
                    side=side,
                    x_mm=fx,
                    y_mm=fy,
                    rotation_deg=rotation,
                    pad_count=len(pads),
                    geometry_valid=bounds is not None,
                    bbox_min_x_mm=bounds[0] if bounds else None,
                    bbox_min_y_mm=bounds[1] if bounds else None,
                    bbox_max_x_mm=bounds[2] if bounds else None,
                    bbox_max_y_mm=bounds[3] if bounds else None,
                    evidence_type=evidence_type,
                    evidence_value=evidence_value,
                    source_component_key=fields.get("reference") or f"{token}:{index}",
                )
            )
    return components


def _eagle_rotation(value: str | None) -> tuple[float, bool]:
    raw = (value or "R0").upper()
    mirrored = "M" in raw
    match = re.search(r"R([-+]?\d+(?:\.\d+)?)", raw)
    return (float(match[1]) if match else 0.0, mirrored)


def parse_eagle_dnp(data: bytes) -> list[DNPComponent]:
    """Return Eagle elements explicitly marked ``populate=no`` with package pad geometry."""
    if not re.search(rb'\bpopulate\s*=\s*["\'](?:no|false|0|dnp|dni)["\']', data, re.I):
        return []

    root = ET.fromstring(data)
    packages: dict[tuple[str, str], list[tuple[float, float, float, float]]] = {}
    for library in root.findall(".//board/libraries/library"):
        library_name = library.get("name", "")
        for package in library.findall("./packages/package"):
            pads: list[tuple[float, float, float, float]] = []
            for element in list(package.findall("pad")) + list(package.findall("smd")):
                x, y = float(element.get("x", "0")), float(element.get("y", "0"))
                width = float(element.get("dx", element.get("diameter", "0")))
                height = float(element.get("dy", element.get("diameter", "0")))
                pads.append((x, y, width, height))
            packages[(library_name, package.get("name", ""))] = pads
    result: list[DNPComponent] = []
    for index, element in enumerate(root.findall(".//board/elements/element")):
        raw = (element.get("populate") or "").strip().lower()
        if raw not in {"no", "false", "0", "dnp", "dni"}:
            continue
        x, y = float(element.get("x", "0")), float(element.get("y", "0"))
        rotation, mirrored = _eagle_rotation(element.get("rot"))
        pad_defs = packages.get((element.get("library", ""), element.get("package", "")), [])
        points: list[tuple[float, float]] = []
        for px, py, width, height in pad_defs:
            cx, cy = _rotate(px, py, rotation)
            for dx, dy in ((-width / 2, -height / 2), (-width / 2, height / 2), (width / 2, -height / 2), (width / 2, height / 2)):
                rx, ry = _rotate(dx, dy, rotation)
                points.append((x + cx + rx, y + cy + ry))
        bounds = _bbox(points)
        reference = element.get("name", "")
        result.append(
            DNPComponent(
                reference=reference,
                value=element.get("value", ""),
                footprint=element.get("package", ""),
                side="B" if mirrored else "F",
                x_mm=x,
                y_mm=y,
                rotation_deg=rotation,
                pad_count=len(pad_defs),
                geometry_valid=bounds is not None,
                bbox_min_x_mm=bounds[0] if bounds else None,
                bbox_min_y_mm=bounds[1] if bounds else None,
                bbox_max_x_mm=bounds[2] if bounds else None,
                bbox_max_y_mm=bounds[3] if bounds else None,
                evidence_type="eagle_element_populate_no",
                evidence_value=f'populate="{raw}"',
                source_component_key=reference or f"element:{index}",
            )
        )
    return result
