"""Reference-designator and other board text as located objects, not just strings.

The component parser in :mod:`ecad_corpus.stage8.geometry` keeps the *string* a
footprint's reference property carries and discards where that string was printed.  The
offset between a footprint's origin and its printed label is the whole signal this module
exists to preserve: designers move labels so they read well, and recovering which label
names which part is the capability CAD can teach for free.

Text is deliberately kept out of ``component_geometries``.  Body extent selection treats
that table as candidate body geometry, and label text placed beside a part must never join
its hull -- that exact fault was already fixed once for Fab drawings
(``fab_primitives_disconnected_from_component_discarded``).  Emitting text into a separate
table makes the separation structural instead of remembered.

Three kinds of text are recognised, and they are not interchangeable:

``reference``/``value``
    Footprint properties.  They own a ``component_id``, so CAD supplies the gold
    text-to-component assignment natively.
``user``
    ``fp_text user`` inside a footprint.  Frequently a ``${REFERENCE}`` substitution that
    *is* the printed label on boards whose reference property sits on a Fab layer.
``graphic``
    Board-level ``gr_text``.  Owns no component.  Larger and rarely occluded, which makes
    it the honest first target for validating that projected boxes land on ink.

Whether a text object is printed at all is a property of its layer, not of its existence:
only silkscreen text becomes ink.  A reference on ``F.Fab`` is documentation.  ``hidden``
is carried, never silently dropped, because hidden text exists in CAD and not on the board.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from ecad_corpus.schema.ids import derive_id
from ecad_corpus.stage8.geometry import (
    _AT,
    _NUMBER,
    _direct_layer,
    _rotate,
    _world,
    blocks,
)

TEXT_IMPLEMENTATION_VERSION = "stage8-kicad-board-text/v1"

# The stroke font's advance per character relative to the glyph cell width.  KiCad's
# newstroke glyphs are drawn in a cell of ``size_x`` and advance by very close to that
# width; the box this produces is therefore a close over-estimate rather than a tight
# hull.  It is a declared approximation, not a measurement, and phase 2's on-ink check is
# what calibrates it -- so it is named, not buried as a literal.
ADVANCE_PER_CHARACTER = 1.0

# KiCad renders text with the glyph cell inset slightly inside the nominal size.  Applied
# to height only, where it matters for an OCR crop.
CAP_HEIGHT_FRACTION = 1.0

_PROPERTY_HEAD = re.compile(r'\(property\s+"((?:\\.|[^"])*)"\s+"((?:\\.|[^"])*)"')
_FP_TEXT_HEAD = re.compile(
    r'\(fp_text\s+(reference|value|user)\s+"((?:\\.|[^"])*)"', re.I
)
_GR_TEXT_HEAD = re.compile(r'\(gr_text\s+"((?:\\.|[^"])*)"')
_FONT_SIZE = re.compile(rf"\(size\s+({_NUMBER})\s+({_NUMBER})")
_THICKNESS = re.compile(rf"\(thickness\s+({_NUMBER})")
_JUSTIFY = re.compile(r"\(justify\s+([^)]*)\)")
# KiCad 8+ writes ``(hide yes)``; older files carry a bare ``hide`` token.
_HIDE_YES = re.compile(r"\(hide\s+yes\s*\)")
_BARE_HIDE = re.compile(r"(?<![\w$])hide(?![\w$])")

_PRINTABLE_KINDS = ("reference", "value", "user")
# Properties that are metadata in every board seen; they are never printed and carrying
# them would trip the hidden-text accounting for no gain.
_METADATA_PROPERTIES = {"footprint", "datasheet", "description"}


@dataclass(frozen=True, slots=True)
class TextRecord:
    text_id: str
    component_id: str | None
    normalized_sha256: str
    source_format: str
    text_kind: str
    text_string: str
    source_layer: str
    side: str
    is_silkscreen: bool
    hidden: bool
    printed: bool
    anchor_x_mm: float
    anchor_y_mm: float
    rotation_deg: float
    size_height_mm: float
    size_width_mm: float
    thickness_mm: float | None
    justify: str | None
    character_count: int
    offset_from_component_mm: float | None
    polygon_mm_json: str
    box_valid: bool
    box_reason: str
    text_implementation_version: str = TEXT_IMPLEMENTATION_VERSION


def _hidden(block: str) -> bool:
    return bool(_HIDE_YES.search(block)) or bool(_BARE_HIDE.search(block))


def _font(block: str) -> tuple[float | None, float | None, float | None]:
    size = _FONT_SIZE.search(block)
    thickness = _THICKNESS.search(block)
    if size is None:
        return None, None, (float(thickness[1]) if thickness else None)
    # KiCad writes ``(size width height)``.
    return (
        float(size[2]),
        float(size[1]),
        float(thickness[1]) if thickness else None,
    )


def _justify(block: str) -> str | None:
    match = _JUSTIFY.search(block)
    return " ".join(match[1].split()) if match else None


def _text_box_local(
    text: str, width: float, height: float, justify: str | None
) -> list[tuple[float, float]]:
    """Return the unrotated box around ``text`` in the text object's own frame.

    KiCad centres text on its anchor unless justification says otherwise.  ``mirror`` is a
    rendering instruction for back-side text and does not move the box.
    """
    span = max(len(text), 1) * width * ADVANCE_PER_CHARACTER
    tall = height * CAP_HEIGHT_FRACTION
    tokens = set((justify or "").split())
    if "left" in tokens:
        x0, x1 = 0.0, span
    elif "right" in tokens:
        x0, x1 = -span, 0.0
    else:
        x0, x1 = -span / 2.0, span / 2.0
    if "top" in tokens:
        y0, y1 = 0.0, tall
    elif "bottom" in tokens:
        y0, y1 = -tall, 0.0
    else:
        y0, y1 = -tall / 2.0, tall / 2.0
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _text_polygon(
    string: str,
    *,
    local_x: float,
    local_y: float,
    text_rotation: float,
    footprint_origin: tuple[float, float] | None,
    footprint_rotation: float,
    side: str,
    width: float,
    height: float,
    justify: str | None,
) -> list[tuple[float, float]]:
    """Place a text box in the same board frame the component parser produces.

    Footprint-local text follows ``geometry._world``: local points are rotated by the
    negative footprint rotation and offset by the footprint origin.  A text object also
    carries its own rotation, which KiCad stores in the board frame, so the glyph box is
    rotated by the negative text rotation about the anchor before that placement.
    """
    box = _text_box_local(string, width, height, justify)
    spun = [_rotate(x, y, -text_rotation) for x, y in box]
    if footprint_origin is None:
        return [(local_x + x, local_y + y) for x, y in spun]
    anchor = _world((local_x, local_y), footprint_origin, footprint_rotation, side=side)
    # The anchor is placed through the footprint frame; the glyph box is already in the
    # board frame, so it is offset from the placed anchor rather than rotated again.
    return [(anchor[0] + x, anchor[1] + y) for x, y in spun]


def _record(
    *,
    component_id: str | None,
    normalized_sha256: str,
    source_format: str,
    kind: str,
    string: str,
    block: str,
    local_x: float,
    local_y: float,
    text_rotation: float,
    footprint_origin: tuple[float, float] | None,
    footprint_rotation: float,
    side: str,
    index: int,
) -> TextRecord:
    layer = _direct_layer(block)
    height, width, thickness = _font(block)
    justify = _justify(block)
    hidden = _hidden(block)
    is_silk = layer.split(".", 1)[-1].lower() in {"silks", "silkscreen"}
    text_id = derive_id(
        "board_text",
        bytes.fromhex(normalized_sha256),
        source_format.encode("utf-8"),
        kind.encode("ascii"),
        (component_id or "").encode("utf-8"),
        str(index).encode("ascii"),
    )
    if height is None or width is None or height <= 0 or width <= 0:
        polygon: list[tuple[float, float]] = []
        valid, reason = False, "text_font_size_missing_or_nonpositive"
    else:
        polygon = _text_polygon(
            string,
            local_x=local_x,
            local_y=local_y,
            text_rotation=text_rotation,
            footprint_origin=footprint_origin,
            footprint_rotation=footprint_rotation,
            side=side,
            width=width,
            height=height,
            justify=justify,
        )
        valid, reason = True, "ok"
    anchor = (
        _world((local_x, local_y), footprint_origin, footprint_rotation, side=side)
        if footprint_origin is not None
        else (local_x, local_y)
    )
    return TextRecord(
        text_id=text_id,
        component_id=component_id,
        normalized_sha256=normalized_sha256,
        source_format=source_format,
        text_kind=kind,
        text_string=string,
        source_layer=layer,
        side=side,
        is_silkscreen=is_silk,
        hidden=hidden,
        printed=is_silk and not hidden,
        anchor_x_mm=anchor[0],
        anchor_y_mm=anchor[1],
        rotation_deg=text_rotation,
        size_height_mm=height if height is not None else 0.0,
        size_width_mm=width if width is not None else 0.0,
        thickness_mm=thickness,
        justify=justify,
        character_count=len(string),
        offset_from_component_mm=(
            math.hypot(local_x, local_y) if footprint_origin is not None else None
        ),
        polygon_mm_json=json.dumps([[round(x, 6), round(y, 6)] for x, y in polygon]),
        box_valid=valid,
        box_reason=reason,
    )


def parse_board_text(
    text: str,
    *,
    normalized_sha256: str,
    source_format: str,
    component_ids: dict[str, str] | None = None,
) -> list[TextRecord]:
    """Return every located text object on a normalized KiCad board.

    ``component_ids`` maps ``geometry.parse_component_geometry``'s ``source_component_key``
    to its ``component_id`` so text joins the components table without re-deriving
    identity here.  Text whose owning footprint is absent from that map keeps a null
    component and is still emitted: a dropped row is a lost observation.
    """
    if "(kicad_pcb" not in text and "(PCBNEW-BOARD" not in text:
        raise ValueError("not_kicad_board")
    records: list[TextRecord] = []
    seen: dict[str, int] = {}
    for token in ("footprint", "module"):
        for block_index, footprint in enumerate(blocks(text, token)):
            at = _AT.search(footprint)
            if at is None:
                continue
            origin = (float(at[1]), float(at[2]))
            rotation = float(at[3]) if at[3] is not None else 0.0
            layer = _direct_layer(footprint)
            side = "B" if layer.startswith("B.") else "F" if layer.startswith("F.") else "UNKNOWN"
            if side == "UNKNOWN":
                continue
            reference = ""
            head = _PROPERTY_HEAD.search(footprint)
            if head and head[1].lower() == "reference":
                reference = head[2]
            source_key = reference or f"{token}:{block_index}"
            seen[source_key] = seen.get(source_key, 0) + 1
            component_id = (component_ids or {}).get(source_key)
            index = 0
            for prop in blocks(footprint, "property"):
                match = _PROPERTY_HEAD.match(prop)
                if match is None:
                    continue
                name = match[1].lower()
                if name in _METADATA_PROPERTIES or name not in ("reference", "value"):
                    continue
                position = _AT.search(prop)
                if position is None:
                    continue
                index += 1
                records.append(
                    _record(
                        component_id=component_id,
                        normalized_sha256=normalized_sha256,
                        source_format=source_format,
                        kind=name,
                        string=match[2],
                        block=prop,
                        local_x=float(position[1]),
                        local_y=float(position[2]),
                        text_rotation=float(position[3]) if position[3] is not None else 0.0,
                        footprint_origin=origin,
                        footprint_rotation=rotation,
                        side=side,
                        index=index,
                    )
                )
            for item in blocks(footprint, "fp_text"):
                match = _FP_TEXT_HEAD.match(item)
                if match is None:
                    continue
                position = _AT.search(item)
                if position is None:
                    continue
                index += 1
                records.append(
                    _record(
                        component_id=component_id,
                        normalized_sha256=normalized_sha256,
                        source_format=source_format,
                        kind=match[1].lower(),
                        string=match[2],
                        block=item,
                        local_x=float(position[1]),
                        local_y=float(position[2]),
                        text_rotation=float(position[3]) if position[3] is not None else 0.0,
                        footprint_origin=origin,
                        footprint_rotation=rotation,
                        side=side,
                        index=index,
                    )
                )
    for graphic_index, item in enumerate(blocks(text, "gr_text"), start=1):
        match = _GR_TEXT_HEAD.match(item)
        if match is None:
            continue
        position = _AT.search(item)
        if position is None:
            continue
        layer = _direct_layer(item)
        side = "B" if layer.startswith("B.") else "F"
        records.append(
            _record(
                component_id=None,
                normalized_sha256=normalized_sha256,
                source_format=source_format,
                kind="graphic",
                string=match[1],
                block=item,
                local_x=float(position[1]),
                local_y=float(position[2]),
                text_rotation=float(position[3]) if position[3] is not None else 0.0,
                footprint_origin=None,
                footprint_rotation=0.0,
                side=side,
                index=graphic_index,
            )
        )
    return records


__all__ = [
    "ADVANCE_PER_CHARACTER",
    "TEXT_IMPLEMENTATION_VERSION",
    "TextRecord",
    "parse_board_text",
]
