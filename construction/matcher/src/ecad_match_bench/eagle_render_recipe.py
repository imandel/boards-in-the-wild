"""Build coordinate-preserving Eagle render-recipe candidates from frozen manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape, unescape

import cairosvg
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

IMPLEMENTATION_VERSION = "eagle-render-recipe/hypothesis-bank-v2"

LITTLE_CHARACTER_FONT = Path(__file__).parent / "assets" / "LittleCharacterRegular.ttf"
LITTLE_CHARACTER_SHA256 = "1081a0f2351053b413870950f4a451fe1a9b5710733976914f4a09cb37be64d9"
LITTLE_CHARACTER_UPSTREAM_COMMIT = "04dfd3e00bd565054af735eb66bd016eaf9789c5"
LITT_CHR_STROKES = Path(__file__).parent / "assets" / "litt_chr_strokes.json"
LITT_CHR_STROKES_SHA256 = "cbb0aeb97776ad4031e2584f23fd1174abf3251152c4cb9a7f7d82604aed746c"
LITT_CHR_UPSTREAM_COMMIT = "0668f51692295785b6bc0ab4fce2423af86517ca"

OSIFONT_FONT = Path(__file__).parent / "assets" / "osifont-lgpl3fe.ttf"
OSIFONT_SHA256 = "81880ba0a1ba2e15752f5ec536f227a69bec98b73ae8200780804b66750320b6"
OSIFONT_UPSTREAM_COMMIT = "2e9aa86a8a09b044e08c00f5a4a2505dc3ca9f6e"

# Two competing visual hypotheses for Eagle's internal vector face. Eagle XML
# embeds no glyph data, so neither is source-authoritative; both share the
# same source-derived layout (anchor, cap height, ratio, advances, S/M/R).
FONT_HYPOTHESES = {
    "little_character": {
        "family": "Little Character",
        "cap_height_em": 0.793,
        "native_stroke_em": 0.07,
    },
    "osifont_monoline": {
        "family": "osifont",
        "cap_height_em": 0.737,
        "native_stroke_em": 0.074,
    },
}

# The corpus bank remains one working variant until review promotes another face.
# Mutable diagnostic callers may request ``eagle_monoline_mask`` explicitly.
EAGLE_VARIANTS = ("eagle_working_mask",)
LEGACY_VECTOR_ADVANCE_TO_SIZE = 0.90
_EAGLE_ROTATION = re.compile(r"^(?P<spin>S)?(?P<mirror>M)?R(?P<angle>-?[0-9.]+)$")


def _classify_custom_layer(number: str, name: str) -> str:
    lowered = name.casefold()
    if "backup" in lowered:
        return "hidden"
    if "bmp" in lowered:
        return "front_silk" if int(number) % 2 == 0 else "back_silk"
    if any(token in lowered for token in ("bplace", "bottom", "back")):
        return "back_silk"
    if any(token in lowered for token in ("tplace", "top", "front")):
        return "front_silk"
    return "hidden"


def _remap_eagle_xml(
    source: Path,
    destination: Path,
    *,
    hide_names: bool,
    repair_plain_spin_mirror: bool = False,
    legacy_vector_text_mode: str | None = None,
    generic_bitmap_policy: str = "numeric-parity/v1",
) -> dict[str, Any]:
    tree = ET.parse(source)
    root = tree.getroot()
    if root.tag != "eagle":
        raise ValueError("expected Eagle XML root")
    font_settings = _eagle_font_settings(root)
    if legacy_vector_text_mode not in {None, "original", "tagged"}:
        raise ValueError(f"unsupported Eagle text mode: {legacy_vector_text_mode}")
    if generic_bitmap_policy not in {
        "numeric-parity/v1",
        "package-local-front/v2",
    }:
        raise ValueError(f"unsupported generic bitmap policy: {generic_bitmap_policy}")
    layer_names = {layer.get("number", ""): layer.get("name", "") for layer in root.iter("layer")}
    remap = {"46": "20"}  # Milling is physical board routing and belongs with Dimension.
    if hide_names:
        # Component references and values are source metadata, not board artwork.
        remap.update({"25": "47", "26": "47", "27": "47", "28": "47"})
    custom_classes: Counter[str] = Counter()
    generic_bitmap_layers = {
        number
        for number, name in layer_names.items()
        if number.isdigit()
        and int(number) >= 100
        and "bmp" in name.casefold()
        and not any(
            token in name.casefold()
            for token in ("bplace", "bottom", "back", "tplace", "top", "front")
        )
    }
    for number, name in layer_names.items():
        if not number.isdigit() or int(number) < 100:
            continue
        classification = _classify_custom_layer(number, name)
        custom_classes[classification] += 1
        remap[number] = {
            "front_silk": "21",
            "back_silk": "22",
            "hidden": "47",
        }[classification]
    element_remaps: Counter[str] = Counter()
    package_descendants = {
        id(element)
        for package in root.iter("package")
        for element in package.iter()
    }
    for element in root.iter():
        layer = element.get("layer")
        if layer in remap:
            target = remap[layer]
            policy_suffix = ""
            if (
                generic_bitmap_policy == "package-local-front/v2"
                and layer in generic_bitmap_layers
            ):
                if id(element) in package_descendants:
                    # Imported bitmap numbers carry no physical-side semantics.
                    # Map package artwork once and let EAGLE mirror the element.
                    target = "21"
                    policy_suffix = ":package-local-front"
                else:
                    # Plain bitmap layers have no source-declared physical side.
                    target = "47"
                    policy_suffix = ":plain-side-unresolved"
            element.set("layer", target)
            element_remaps[f"{layer}->{target}{policy_suffix}"] += 1
    text_font_counts: Counter[str] = Counter()
    legacy_vector_tag_map: dict[str, dict[str, Any]] = {}
    hidden_attribute_text = 0
    if legacy_vector_text_mode is not None:
        for index, text_element in enumerate(root.iter("text")):
            source_font = text_element.get("font", "proportional").casefold()
            effective_font = (
                "vector" if font_settings["alwaysvectorfont"] == "yes" else source_font
            )
            final_layer = text_element.get("layer", "")
            literal = text_element.text or ""
            is_legacy_vector = (
                font_settings["legacy_vector_face"]
                and final_layer in {"21", "22"}
                and literal
                and not literal.startswith(">")
            )
            text_font_counts[f"source:{source_font}"] += 1
            text_font_counts[f"effective:{effective_font}"] += 1
            if is_legacy_vector:
                text_font_counts["action:legacy_face_reconstruction"] += 1
                if legacy_vector_text_mode == "tagged":
                    marker = f"ECADTXT{index:06d}"
                    legacy_vector_tag_map[marker] = {
                        "text": literal,
                        "size": float(text_element.get("size", "1.27")),
                        "ratio": float(text_element.get("ratio", "8")),
                        "font": source_font,
                        "effective_font": effective_font,
                        "layer": final_layer,
                        "align": text_element.get("align", "bottom-left"),
                        "rot": text_element.get("rot", "R0"),
                        "source_text_index": index,
                    }
                    text_element.text = marker
            else:
                if final_layer in {"21", "22"}:
                    text_font_counts[f"action:preserve_baseline_{effective_font}"] += 1
                text_element.set("layer", "47")
        # Smashed attributes are text objects too, but their font may inherit
        # package/template state. Keep them in the source-faithful baseline
        # until that inheritance is represented explicitly; never rewrite
        # them merely because another text object on the board is legacy vector.
        for attribute in root.iter("attribute"):
            if attribute.get("layer") in {"21", "22"}:
                attribute.set("layer", "47")
                hidden_attribute_text += 1
    repaired_text = []
    if repair_plain_spin_mirror:
        plain = root.find("./drawing/board/plain")
        if plain is not None:
            for text_element in plain.findall("text"):
                rotation = text_element.get("rot", "")
                if not rotation.startswith("SMR"):
                    continue
                corrected_rotation = rotation[1:]
                text_element.set("rot", corrected_rotation)
                repaired_text.append(
                    {
                        "text": text_element.text or "",
                        "layer": text_element.get("layer", ""),
                        "x": text_element.get("x", ""),
                        "y": text_element.get("y", ""),
                        "source_rotation": rotation,
                        "import_rotation": corrected_rotation,
                    }
                )
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return {
        "hide_names": hide_names,
        **(
            {
                "generic_bitmap_policy": generic_bitmap_policy,
                "generic_bitmap_layers": sorted(generic_bitmap_layers, key=int),
            }
            if generic_bitmap_policy != "numeric-parity/v1"
            else {}
        ),
        "custom_layer_classes": dict(sorted(custom_classes.items())),
        "element_remaps": dict(sorted(element_remaps.items())),
        "plain_spin_mirror_text_repairs": repaired_text,
        "font_settings": font_settings,
        "text_font_counts": dict(sorted(text_font_counts.items())),
        "hidden_attribute_text": hidden_attribute_text,
        "legacy_vector_tag_map": legacy_vector_tag_map,
    }


def _source_text_styles(
    board_path: Path, side: str
) -> dict[str, tuple[float, float]]:
    """Return unambiguous source size/ratio styles for literal text on one side."""

    root = ET.parse(board_path).getroot()
    layer_names = {
        layer.get("number", ""): layer.get("name", "") for layer in root.iter("layer")
    }
    values: defaultdict[str, list[tuple[float, float]]] = defaultdict(list)
    for text_element in root.iter("text"):
        text = text_element.text or ""
        layer = text_element.get("layer", "")
        if layer in {"25", "26", "27", "28"} or text.startswith(">"):
            continue
        if layer == "21":
            text_side = "F"
        elif layer == "22":
            text_side = "B"
        elif layer.isdigit() and int(layer) >= 100:
            classification = _classify_custom_layer(layer, layer_names.get(layer, ""))
            text_side = {"front_silk": "F", "back_silk": "B"}.get(classification, "")
        else:
            continue
        if text_side != side or not text:
            continue
        size = float(text_element.get("size", "1.27"))
        ratio = float(text_element.get("ratio", "15"))
        values[text].append((size, ratio))
    return {
        text: styles[0]
        for text, styles in values.items()
        if len({(round(size, 9), round(ratio, 9)) for size, ratio in styles}) == 1
    }


def _source_text_line_styles(
    board_path: Path, side: str
) -> dict[str, tuple[float, float]]:
    """Extend unambiguous source styles to individual lines of multiline text."""

    styles = dict(_source_text_styles(board_path, side))
    line_candidates: defaultdict[str, set[tuple[float, float]]] = defaultdict(set)
    for literal, style in styles.items():
        if "\n" not in literal:
            continue
        for line in literal.split("\n"):
            for key in {line, line.rstrip()}:
                if key:
                    line_candidates[key].add((round(style[0], 9), round(style[1], 9)))
    for key, candidates in line_candidates.items():
        if key not in styles and len(candidates) == 1:
            styles[key] = next(iter(candidates))
    return styles


def _source_spin_corrections(board_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Return exact plain-text instances carrying Eagle's mirrored S flag.

    Eagle's S flag opts out of automatic readability and deliberately permits
    upside-down text. KiCad drops that semantic distinction during Eagle
    import. In the physical B-side view used here, restoring each affected
    source instance requires a 180-degree correction; match by source anchor,
    not literal alone, so duplicate strings cannot rotate one another.
    """

    root = ET.parse(board_path).getroot()
    layer_names = {
        layer.get("number", ""): layer.get("name", "") for layer in root.iter("layer")
    }
    text_indices = {id(element): index for index, element in enumerate(root.iter("text"))}
    corrections: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    plain = root.find("./drawing/board/plain")
    if plain is None:
        return {}
    for text_element in plain.findall("text"):
        literal = text_element.text or ""
        layer = text_element.get("layer", "")
        if not literal or literal.startswith(">"):
            continue
        if layer == "21":
            side = "F"
        elif layer == "22":
            side = "B"
        elif layer.isdigit() and int(layer) >= 100:
            classification = _classify_custom_layer(layer, layer_names.get(layer, ""))
            side = {"front_silk": "F", "back_silk": "B"}.get(classification, "")
        else:
            continue
        if not side:
            continue
        rotation = _EAGLE_ROTATION.fullmatch(text_element.get("rot", "R0"))
        if (
            rotation is None
            or rotation.group("spin") is None
            or rotation.group("mirror") is None
        ):
            continue
        corrections[side].append(
            {
                "source_text_index": text_indices[id(text_element)],
                "literal": literal,
                "x_mm": float(text_element.get("x", "0")),
                "y_mm": float(text_element.get("y", "0")),
                "source_angle_degrees": float(rotation.group("angle")) % 360.0,
                "source_rotation": text_element.get("rot", "R0"),
            }
        )
    return dict(corrections)


def _kicad_quoted_literal(literal: str) -> str:
    escaped = literal.replace("~", "~~")
    return (
        escaped.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    )


def _rotate_spin_text(
    pcb_text: str,
    *,
    literal: str,
    layer: str,
    x_mm: float,
    y_mm: float,
) -> tuple[str, int]:
    """Rotate one imported gr_text selected by literal, layer, and source anchor."""

    quoted = re.escape(_kicad_quoted_literal(literal))
    pattern = re.compile(
        r'(\(gr_text "' + quoted + r'"\s*\(at\s+(-?[0-9.]+)\s+(-?[0-9.]+))'
        r"(?:\s+(-?[0-9.]+))?"
        r'(\s*\)\s*\(layer "' + re.escape(layer) + r'"\))'
    )
    matches = [
        match
        for match in pattern.finditer(pcb_text)
        if math.isclose(float(match.group(2)), x_mm, abs_tol=1e-6)
        and math.isclose(float(match.group(3)), -y_mm, abs_tol=1e-6)
    ]
    if len(matches) != 1:
        return pcb_text, 0
    match = matches[0]
    angle = float(match.group(4)) if match.group(4) is not None else 0.0
    corrected = (angle + 180.0) % 360.0
    replacement = f"{match.group(1)} {corrected:g}{match.group(5)}"
    return pcb_text[: match.start()] + replacement + pcb_text[match.end() :], 1


def _eagle_font_settings(root: ET.Element) -> dict[str, Any]:
    version = root.get("version", "")
    try:
        version_parts = tuple(int(part) for part in version.split("."))
    except ValueError:
        version_parts = (9,)
    settings: dict[str, str] = {}
    for setting in root.iter("setting"):
        settings.update(setting.attrib)
    keep_old = settings.get("keepoldvectorfont", "").casefold() == "yes"
    legacy_vector_face = version_parts < (8, 3) or keep_old
    legacy_metric_divisor = 6.0 if version_parts < (8, 3) else 8.0
    return {
        "eagle_version": version,
        "keepoldvectorfont": settings.get("keepoldvectorfont", "no").casefold(),
        "alwaysvectorfont": settings.get("alwaysvectorfont", "no").casefold(),
        "legacy_vector_face": legacy_vector_face,
        "legacy_metric_divisor": legacy_metric_divisor,
        "selection_rule": (
            "resolve each text's font attribute (DTD default proportional), apply "
            "alwaysvectorfont override for display evidence; for physical silk output, "
            "convert every literal through the board-selected internal vector face; "
            "classify the legacy internal-face regime when Eagle version < 8.3 or "
            "keepoldvectorfont=yes, without claiming an XML-embedded glyph payload"
        ),
    }


def _classic_eagle_font_evidence(board_path: Path) -> dict[str, Any]:
    """Return board settings used by the per-text font resolver."""

    return _eagle_font_settings(ET.parse(board_path).getroot())


def _strip_stroked_svg_text(svg_text: str) -> str:
    return re.sub(
        r'<g class="stroked-text"><desc>.*?</desc>.*?</g>',
        "",
        svg_text,
        flags=re.DOTALL,
    )


def _inject_svg_style(svg_text: str, css: str) -> str:
    svg_start = svg_text.find("<svg")
    svg_tag_end = svg_text.find(">", svg_start) + 1
    if svg_start < 0 or svg_tag_end <= 0:
        raise ValueError("expected SVG root")
    return svg_text[:svg_tag_end] + f"\n<style>{css}</style>" + svg_text[svg_tag_end:]


def _stroked_text_mask_svg(svg_text: str) -> str:
    return _inject_svg_style(
        svg_text,
        "path,circle,rect,polygon,polyline,line{opacity:0!important;}"
        "g.stroked-text path{opacity:1!important;}",
    )


def _little_character_svg(
    svg_text: str,
    source_styles: dict[str, tuple[float, float]] | None = None,
    text_replacements: dict[str, str] | None = None,
    *,
    font: dict[str, Any] | None = None,
) -> str:
    """Replace KiCad stroke glyphs with one semantic font-face hypothesis."""

    if font is None:
        font = FONT_HYPOTHESES["little_character"]
    font_family = str(font["family"])
    cap_height_em = float(font["cap_height_em"])
    native_stroke_em = float(font["native_stroke_em"])
    svg_text = _strip_stroked_svg_text(svg_text)

    def replace_text_element(match: re.Match[str]) -> str:
        tag = match.group(1)
        content = match.group(2)
        literal = unescape(content)
        if text_replacements is not None and literal not in text_replacements:
            raise ValueError(f"unresolved tagged Eagle text in SVG: {literal!r}")
        output_literal = (
            text_replacements[literal] if text_replacements is not None else literal
        )
        source_style = source_styles.get(literal) if source_styles is not None else None
        if source_style is None and source_styles is not None and "~~" in literal:
            source_literal = literal.replace("~~", "~")
            source_style = source_styles.get(source_literal)
            if source_style is not None:
                output_literal = source_literal
        font_size = re.search(r'font-size="([0-9.]+)"', tag)
        if source_style is not None and font_size:
            # The imported semantic SVG size carries Eagle's text-height mapping
            # through KiCad's coordinate conversion. Map that visible height to
            # the hypothesis face's measured cap height, retain the imported
            # original-literal anchor, and use natural advances instead of
            # KiCad NewStroke textLength metrics.
            size = float(font_size.group(1)) / cap_height_em
            tag = tag.replace(font_size.group(0), f'font-size="{size:.6f}"')
            tag = re.sub(r'\s+textLength="[^"]*"', "", tag)
            tag = re.sub(r'\s+lengthAdjust="[^"]*"', "", tag)
        elif font_size:
            size = float(font_size.group(1)) * 0.95
            tag = tag.replace(font_size.group(0), f'font-size="{size:.6f}"')
            tag = tag.replace(
                'lengthAdjust="spacingAndGlyphs"', 'lengthAdjust="spacing"'
            )
        tag = re.sub(
            r'\s+(?:opacity|stroke-opacity|font-family|fill|stroke|stroke-width)="[^"]*"',
            "",
            tag,
        )
        if source_style is None:
            stroke_width = native_stroke_em
        else:
            _, ratio = source_style
            # Add, over the face's native monoline stroke, a
            # symmetric outline so line width approaches ratio * source cap
            # height without folding print gain into canonical geometry.
            stroke_width = max(
                0.0, (ratio / 100.0 * cap_height_em - native_stroke_em) / 2.0
            )
        replacement_tag = (
            tag[:-1]
            + f' font-family="{escape(font_family)}" fill="#000000" stroke="#000000"'
            + f' stroke-width="{stroke_width:.6f}em"'
            + ' paint-order="stroke fill" opacity="1">'
        )
        if source_style is None:
            return (
                replacement_tag[:-1]
                + ' letter-spacing="0.07em">'
                + escape(output_literal)
                + "</text>"
            )

        x_text = _svg_attribute(tag, "x")
        anchor = (_svg_attribute(tag, "text-anchor") or "start").casefold()
        if x_text is None or "\n" in output_literal:
            return replacement_tag + escape(output_literal) + "</text>"
        source_size, _ = source_style
        glyph_advance = source_size * LEGACY_VECTOR_ADVANCE_TO_SIZE
        total_advance = len(output_literal) * glyph_advance
        x = float(x_text)
        if anchor == "middle":
            start = x - total_advance / 2.0
        elif anchor == "end":
            start = x - total_advance
        else:
            start = x
        # Eagle's legacy vector face advances on an effectively monospaced
        # source-size grid. Hypothesis TTF faces have proportional advances;
        # laying the complete string through Pango therefore compresses some
        # lines even when cap height and anchor are correct. Keep the imported
        # anchor/transform but center each glyph in the calibrated legacy cell.
        glyphs = []
        for index, character in enumerate(output_literal):
            if character.isspace():
                continue
            glyph_x = start + (index + 0.5) * glyph_advance
            glyph_tag = re.sub(
                r'\bx="[^"]*"', f'x="{glyph_x:.6f}"', replacement_tag
            )
            if re.search(r'\btext-anchor="[^"]*"', glyph_tag):
                glyph_tag = re.sub(
                    r'\btext-anchor="[^"]*"', 'text-anchor="middle"', glyph_tag
                )
            else:
                glyph_tag = glyph_tag[:-1] + ' text-anchor="middle">'
            glyphs.append(glyph_tag + escape(character) + "</text>")
        return "".join(glyphs)

    converted = re.sub(
        r"(<text\b[^>]*>)(.*?)(?:</text>)",
        replace_text_element,
        svg_text,
        flags=re.DOTALL,
    )
    return _inject_svg_style(
        converted,
        "path,circle,rect,polygon,polyline,line{opacity:0!important;}",
    )


@lru_cache(maxsize=1)
def _litt_chr_font() -> dict[str, Any]:
    """Load exact CP437 centerline strokes decoded from Borland LITT.CHR."""

    if sha256_file(LITT_CHR_STROKES) != LITT_CHR_STROKES_SHA256:
        raise ValueError("LITT.CHR stroke-table checksum mismatch")
    font = json.loads(LITT_CHR_STROKES.read_text(encoding="utf-8"))
    if font.get("schema_version") != "bgi-litt-cp437-strokes/v1":
        raise ValueError("unsupported LITT.CHR stroke-table schema")
    return font


def _svg_attribute(tag: str, name: str) -> str | None:
    match = re.search(rf'\b{re.escape(name)}="([^"]*)"', tag)
    return unescape(match.group(1)) if match else None


def _litt_chr_svg(
    svg_text: str,
    source_styles: dict[str, tuple[float, float]] | None = None,
    *,
    size_divisor: float = 8.0,
) -> str:
    """Replace KiCad text with the exact legacy LITT.CHR centerline strokes."""

    font = _litt_chr_font()
    glyphs = font["glyphs"]
    svg_text = _strip_stroked_svg_text(svg_text)

    def replace_text_element(match: re.Match[str]) -> str:
        tag = match.group(1)
        literal = unescape(match.group(2))
        x_text = _svg_attribute(tag, "x")
        y_text = _svg_attribute(tag, "y")
        font_size_text = _svg_attribute(tag, "font-size")
        if x_text is None or y_text is None or font_size_text is None:
            raise ValueError(f"LITT.CHR text lacks SVG placement metrics: {literal!r}")
        unsupported = sorted({character for character in literal if str(ord(character)) not in glyphs})
        if unsupported:
            raise ValueError(f"LITT.CHR CP437 table lacks characters: {unsupported!r}")

        x = float(x_text)
        y = float(y_text)
        font_size = float(font_size_text)
        # LITT.CHR capitals span y=3..9. Native pre-8.3 drawings map Eagle's
        # requested size to those six visible units. Post-8.3 drawings that
        # request keepoldvectorfont retain the old face inside the newer
        # eight-unit metric frame. Collapsing these two cases caused either
        # 25%-condensed native text or 33%-oversized compatibility text.
        scale = font_size / size_divisor
        total_width = sum(float(glyphs[str(ord(character))]["width"]) for character in literal) * scale
        anchor = (_svg_attribute(tag, "text-anchor") or "start").casefold()
        if anchor == "middle":
            cursor = x - total_width / 2.0
        elif anchor == "end":
            cursor = x - total_width
        else:
            cursor = x

        source_style = source_styles.get(literal) if source_styles is not None else None
        ratio = source_style[1] if source_style is not None else 15.0
        stroke_width = font_size * ratio / 100.0
        baseline = y - stroke_width / 4.0
        commands: list[str] = []
        for character in literal:
            glyph = glyphs[str(ord(character))]
            for x0, y0, x1, y1 in glyph["segments"]:
                commands.append(
                    f"M{cursor + x0 * scale:.6f} {baseline + (y0 - 9) * scale:.6f} "
                    f"L{cursor + x1 * scale:.6f} {baseline + (y1 - 9) * scale:.6f}"
                )
            cursor += float(glyph["width"]) * scale
        transform = _svg_attribute(tag, "transform")
        transform_attribute = f' transform="{escape(transform)}"' if transform else ""
        return (
            f'<path class="litt-chr-stroke" d="{" ".join(commands)}"'
            f'{transform_attribute} fill="none" stroke="#000000"'
            f' stroke-width="{stroke_width:.6f}" stroke-linecap="round"'
            ' stroke-linejoin="round" opacity="1" />'
        )

    converted = re.sub(
        r"(<text\b[^>]*>)(.*?)(?:</text>)",
        replace_text_element,
        svg_text,
        flags=re.DOTALL,
    )
    return _inject_svg_style(
        converted,
        "path,circle,rect,polygon,polyline,line{opacity:0!important;}"
        "path.litt-chr-stroke{opacity:1!important;}",
    )


def _write_little_character_fontconfig(destination: Path) -> None:
    if sha256_file(LITTLE_CHARACTER_FONT) != LITTLE_CHARACTER_SHA256:
        raise ValueError("Little Character font checksum mismatch")
    if sha256_file(OSIFONT_FONT) != OSIFONT_SHA256:
        raise ValueError("osifont checksum mismatch")
    cache = destination.parent / "fontconfig-cache"
    destination.write_text(
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n'
        "<fontconfig>\n"
        f"  <dir>{escape(str(LITTLE_CHARACTER_FONT.parent))}</dir>\n"
        f"  <cachedir>{escape(str(cache))}</cachedir>\n"
        "  <config></config>\n"
        "</fontconfig>\n",
        encoding="utf-8",
    )


def _import_eagle(
    *, source: Path, destination: Path, kicad_cli: Path, report_path: Path
) -> dict[str, Any]:
    command = [
        str(kicad_cli),
        "pcb",
        "import",
        "--format",
        "eagle",
        "--report-format",
        "json",
        "--report-file",
        str(report_path),
        "-o",
        str(destination),
        str(source),
    ]
    subprocess.run(command, check=True, capture_output=True, timeout=300)
    text = destination.read_text(encoding="utf-8")
    undefined_count = text.count('"UNDEFINED"')
    if undefined_count:
        destination.write_text(text.replace('"UNDEFINED"', '"Dwgs.User"'), encoding="utf-8")
    return {
        "undefined_layer_repairs": undefined_count,
        "import_report_sha256": sha256_file(report_path),
    }


def _export_svg(*, board_path: Path, layers: str, kicad_cli: Path, output_path: Path) -> None:
    command = [
        str(kicad_cli),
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
        str(output_path),
        str(board_path),
    ]
    subprocess.run(command, check=True, capture_output=True, timeout=300)


def _final_canvas_mask(
    svg_path: Path,
    render_meta: dict[str, Any],
    *,
    fontconfig_path: Path | None = None,
    supersample: int = 1,
) -> np.ndarray:
    raster = render_meta["raster"]
    size = int(raster["size"])
    _, _, crop_width, crop_height = map(float, raster["crop_xywh"])
    scale = float(raster["resize_scale"])
    output_width = max(1, int(crop_width * scale))
    output_height = max(1, int(crop_height * scale))
    if fontconfig_path is not None:
        supersample = max(4, supersample)
    if fontconfig_path is None:
        png = cairosvg.svg2png(
            bytestring=svg_path.read_bytes(),
            output_width=output_width * supersample,
            output_height=output_height * supersample,
            background_color="white",
        )
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    else:
        # Fontconfig/Pango caches its font map on the first CairoSVG call. A
        # later FONTCONFIG_FILE change silently falls back to a system sans
        # font. Isolate font rendering so the vendored face is loaded before
        # CairoSVG initializes. Render at 4x and downsample once so thin and
        # diagonal glyph strokes do not acquire final-resolution stair steps.
        script = (
            "import cairosvg,sys;"
            "sys.stdout.buffer.write(cairosvg.svg2png("
            "bytestring=open(sys.argv[1],'rb').read(),"
            "output_width=int(sys.argv[2]),output_height=int(sys.argv[3]),"
            "background_color='white'))"
        )
        environment = os.environ.copy()
        environment["FONTCONFIG_FILE"] = str(fontconfig_path)
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(svg_path),
                str(output_width * supersample),
                str(output_height * supersample),
            ],
            check=True,
            capture_output=True,
            timeout=60,
            env=environment,
        )
        image = cv2.imdecode(
            np.frombuffer(completed.stdout, np.uint8), cv2.IMREAD_GRAYSCALE
        )
    if image is None or image.shape != (
        output_height * supersample,
        output_width * supersample,
    ):
        raise ValueError("supersampled Eagle rasterization shape mismatch")
    if supersample > 1:
        image = cv2.resize(
            image,
            (output_width, output_height),
            interpolation=cv2.INTER_AREA,
        )
    if image is None or image.shape != (output_height, output_width):
        raise ValueError("Eagle layer SVG rasterization shape mismatch")
    image = 255 - image
    offset_x, offset_y = map(int, raster["pad_xy"])
    canvas = np.zeros((size, size), dtype=np.uint8)
    end_x = min(size, offset_x + output_width)
    end_y = min(size, offset_y + output_height)
    if offset_x < 0 or offset_y < 0 or end_x <= offset_x or end_y <= offset_y:
        raise ValueError("invalid Eagle render placement")
    canvas[offset_y:end_y, offset_x:end_x] = image[: end_y - offset_y, : end_x - offset_x]
    if raster["flip_x"]:
        canvas = cv2.flip(canvas, 1)
    return canvas


def _orient_eagle_mask_for_photo_view(image: np.ndarray, side: str) -> np.ndarray:
    # KiCad plots B-side Eagle graphics as seen through the board. The legacy
    # photo-coordinate contract expects the physical bottom view, so mirror it
    # exactly once. The legacy render metadata has flip_x=False because its
    # custom renderer performed this operation before raster metadata existed.
    return cv2.flip(image, 1) if side == "B" else image


def _align_eagle_masks_to_board_crop(
    edge: np.ndarray,
    masks: list[np.ndarray],
    render_meta: dict[str, Any],
) -> tuple[np.ndarray, list[np.ndarray]]:
    points = cv2.findNonZero((edge > 8).astype(np.uint8))
    if points is None:
        raise ValueError("Eagle Edge.Cuts mask is empty")
    x, y, width, height = cv2.boundingRect(points)
    raster = render_meta["raster"]
    _, _, crop_width, crop_height = map(float, raster["crop_xywh"])
    scale = float(raster["resize_scale"])
    target_width = max(1, int(crop_width * scale))
    target_height = max(1, int(crop_height * scale))
    offset_x, offset_y = map(int, raster["pad_xy"])
    size = int(raster["size"])

    def align(image: np.ndarray) -> np.ndarray:
        crop = image[y : y + height, x : x + width]
        resized = cv2.resize(crop, (target_width, target_height), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((size, size), dtype=np.uint8)
        end_x = min(size, offset_x + target_width)
        end_y = min(size, offset_y + target_height)
        canvas[offset_y:end_y, offset_x:end_x] = resized[: end_y - offset_y, : end_x - offset_x]
        return canvas

    return align(edge), [align(mask) for mask in masks]


def _mask_outline(mask: np.ndarray, width: int = 7) -> np.ndarray:
    binary = ((mask > 8).astype(np.uint8)) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    return cv2.morphologyEx(filled, cv2.MORPH_GRADIENT, kernel)


def _compose_silk_mask_outline_edge(
    silk: np.ndarray, mask: np.ndarray, edge: np.ndarray, width: int = 7
) -> np.ndarray:
    binary = ((mask > 8).astype(np.uint8)) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    interior_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    interior = cv2.erode(filled, interior_kernel)
    output = np.maximum(silk, edge)
    output[interior > 0] = 0
    return np.maximum(output, _mask_outline(mask, width))


def _outline_filled_edge_features(edge: np.ndarray, width: int = 7) -> np.ndarray:
    binary = ((edge > 8).astype(np.uint8)) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    output = binary.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    for label in range(1, count):
        _, _, component_width, component_height, pixels = stats[label]
        fill_fraction = pixels / max(1, component_width * component_height)
        if fill_fraction < 0.35:
            continue
        component = ((labels == label).astype(np.uint8)) * 255
        output[labels == label] = 0
        output = np.maximum(output, cv2.morphologyEx(component, cv2.MORPH_GRADIENT, kernel))
    return output


def _compose_silk_with_outlined_edge(silk: np.ndarray, edge: np.ndarray) -> np.ndarray:
    binary = ((edge > 8).astype(np.uint8)) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    filled_features = np.zeros_like(binary)
    for label in range(1, count):
        _, _, component_width, component_height, pixels = stats[label]
        fill_fraction = pixels / max(1, component_width * component_height)
        if fill_fraction >= 0.35:
            filled_features[labels == label] = 255
    interior = cv2.erode(filled_features, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    output = silk.copy()
    output[interior > 0] = 0
    return np.maximum(output, _outline_filled_edge_features(edge))


def _compose_visual_with_outlined_edge(
    visual: np.ndarray, edge: np.ndarray
) -> np.ndarray:
    """Retain a visual representation while replacing filled Edge.Cuts flashes."""

    binary = ((edge > 8).astype(np.uint8)) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    filled_features = np.zeros_like(binary)
    for label in range(1, count):
        _, _, component_width, component_height, pixels = stats[label]
        fill_fraction = pixels / max(1, component_width * component_height)
        if fill_fraction >= 0.35:
            filled_features[labels == label] = 255
    interior = cv2.erode(
        filled_features, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    output = visual.copy()
    output[interior > 0] = 0
    return np.maximum(output, _outline_filled_edge_features(edge))


def _compose_visual_with_size_aware_edge(
    visual: np.ndarray,
    edge: np.ndarray,
    *,
    final_pixels_per_mm: float,
    filled_min_diameter_mm: float = 2.5,
    outline_width: int = 7,
) -> np.ndarray:
    """Keep large mounting openings filled and outline smaller drill flashes.

    This is a bounded display policy, not a semantic drill classifier. It keeps
    antialiasing from the original Edge.Cuts raster and uses only physical size.
    """

    binary = ((edge > 8).astype(np.uint8)) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    corrected_edge = edge.copy()
    small_filled = np.zeros_like(binary)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (outline_width, outline_width)
    )
    diameter_threshold = filled_min_diameter_mm * final_pixels_per_mm
    for label in range(1, count):
        _, _, component_width, component_height, pixels = stats[label]
        fill_fraction = pixels / max(1, component_width * component_height)
        if fill_fraction < 0.35:
            continue
        if max(component_width, component_height) >= diameter_threshold:
            continue
        component_gray = np.zeros_like(edge)
        component_gray[labels == label] = edge[labels == label]
        small_filled[labels == label] = 255
        corrected_edge[labels == label] = 0
        antialiased_outline = cv2.subtract(
            component_gray, cv2.erode(component_gray, kernel)
        )
        corrected_edge = np.maximum(corrected_edge, antialiased_outline)
    interior = cv2.erode(
        small_filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    output = visual.copy()
    output[interior > 0] = 0
    return np.maximum(output, corrected_edge)


def _compose_mask_silk_with_outlined_edge(
    mask_silk: np.ndarray, edge: np.ndarray
) -> np.ndarray:
    """Keep mask openings while clearing only filled drill flashes from Edge.Cuts.

    KiCad's Eagle plot can emit through-hole drills as filled components in the
    Edge.Cuts raster. The prior outlined recipe avoided those flashes by omitting
    the mask layer, but that also removed legitimate SMD mask openings. Detect
    drill-like filled components from Edge.Cuts alone, clear only their interiors
    from the full mask+silk render, then restore their outlines.
    """
    return _compose_visual_with_outlined_edge(mask_silk, edge)


def _replace_visual_text(
    visual: np.ndarray, old_text: np.ndarray, replacement_text: np.ndarray
) -> np.ndarray:
    """Remove imported glyph pixels and restore source-faithful replacement glyphs."""

    old_binary = ((old_text > 8).astype(np.uint8)) * 255
    removal = cv2.dilate(
        old_binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    output = visual.copy()
    output[removal > 0] = 0
    return np.maximum(output, replacement_text)


def _derive_board(
    *,
    board_path: Path,
    side_inputs: dict[str, tuple[Path, Path, dict[str, Path]]],
    kicad_cli: Path,
) -> dict[str, Any]:
    """Build one mask with the board-selected Eagle manufacturing font."""

    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary = Path(temporary_directory)
        original_text_board = temporary / "legacy-vector-original.brd"
        original_remap = _remap_eagle_xml(
            board_path,
            original_text_board,
            hide_names=True,
            legacy_vector_text_mode="original",
        )
        original_remap.pop("legacy_vector_tag_map")
        selected_text_definitions = original_remap["text_font_counts"].get(
            "action:legacy_face_reconstruction", 0
        )

        fontconfig_path: Path | None = None
        if selected_text_definitions:
            fontconfig_path = temporary / "fonts.conf"
            _write_little_character_fontconfig(fontconfig_path)

        original_text_import = temporary / "legacy-vector-original.kicad_pcb"
        original_import = _import_eagle(
            source=original_text_board,
            destination=original_text_import,
            kicad_cli=kicad_cli,
            report_path=temporary / "legacy-vector-original-import.json",
        )
        edge_svg = temporary / "edge.svg"
        _export_svg(
            board_path=original_text_import,
            layers="Edge.Cuts",
            kicad_cli=kicad_cli,
            output_path=edge_svg,
        )

        # Restore source S-spin physical orientation after KiCad drops that
        # distinction; erasure still uses the uncorrected import that produced
        # the baseline text pixels.
        spin_by_side = (
            _source_spin_corrections(board_path) if selected_text_definitions else {}
        )
        spin_evidence: dict[str, dict[str, int]] = {}
        working_import = original_text_import
        relevant_spin = {
            side: spin_by_side.get(side, ())
            for side in side_inputs
            if spin_by_side.get(side)
        }
        if relevant_spin:
            corrected_text = original_text_import.read_text(encoding="utf-8")
            for side, corrections in relevant_spin.items():
                layer = ("B" if side == "B" else "F") + ".SilkS"
                side_counts: dict[str, int] = {}
                for correction in corrections:
                    corrected_text, replaced = _rotate_spin_text(
                        corrected_text,
                        literal=correction["literal"],
                        layer=layer,
                        x_mm=correction["x_mm"],
                        y_mm=correction["y_mm"],
                    )
                    if not replaced:
                        raise ValueError(
                            "spin source instance not found in imported board: "
                            f"{correction!r}"
                        )
                    key = (
                        f"{correction['source_text_index']}:"
                        f"{correction['literal']}"
                    )
                    side_counts[key] = replaced
                spin_evidence[side] = side_counts
            working_import = temporary / "legacy-vector-spin.kicad_pcb"
            working_import.write_text(corrected_text, encoding="utf-8")

        applied_text_counts: dict[str, int] = {}
        monoline_text_counts: dict[str, int] = {}
        for side, (baseline_path, baseline_meta_path, destinations) in side_inputs.items():
            baseline = cv2.imread(str(baseline_path), cv2.IMREAD_GRAYSCALE)
            if baseline is None:
                raise ValueError(f"baseline render decode failed: {baseline_path}")
            render_meta = json.loads(baseline_meta_path.read_text(encoding="utf-8"))
            if render_meta.get("projection", {}).get("board_type") != "eagle":
                raise ValueError("Eagle recipe received non-Eagle render metadata")

            layer_prefix = "B" if side == "B" else "F"
            original_text_svg = temporary / f"{side}_legacy_vector_original.svg"
            _export_svg(
                board_path=original_text_import,
                layers=f"{layer_prefix}.SilkS",
                kicad_cli=kicad_cli,
                output_path=original_text_svg,
            )
            old_text_mask_svg = temporary / f"{side}_old_text_mask.svg"
            old_text_mask_svg.write_text(
                _stroked_text_mask_svg(original_text_svg.read_text(encoding="utf-8")),
                encoding="utf-8",
            )
            original_svg_text = original_text_svg.read_text(encoding="utf-8")
            if working_import is original_text_import:
                working_svg_text = original_svg_text
            else:
                working_source_svg = temporary / f"{side}_working_source.svg"
                _export_svg(
                    board_path=working_import,
                    layers=f"{layer_prefix}.SilkS",
                    kicad_cli=kicad_cli,
                    output_path=working_source_svg,
                )
                working_svg_text = working_source_svg.read_text(encoding="utf-8")
            applied_text_counts[side] = len(
                re.findall(
                    r"<text\b[^>]*>.*?</text>", original_svg_text, flags=re.DOTALL
                )
            )
            source_styles = _source_text_line_styles(board_path, side)
            working_text_svg = temporary / f"{side}_working_text.svg"
            working_text_svg.write_text(
                _little_character_svg(
                    working_svg_text,
                    source_styles,
                    font=FONT_HYPOTHESES["little_character"],
                ),
                encoding="utf-8",
            )
            monoline_text_svg: Path | None = None
            if "eagle_monoline_mask" in destinations:
                monoline_text_counts[side] = applied_text_counts[side]
                monoline_text_svg = temporary / f"{side}_monoline_text.svg"
                monoline_text_svg.write_text(
                    _little_character_svg(
                        working_svg_text,
                        source_styles,
                        font=FONT_HYPOTHESES["osifont_monoline"],
                    ),
                    encoding="utf-8",
                )

            edge = _final_canvas_mask(edge_svg, render_meta)
            old_text = _final_canvas_mask(old_text_mask_svg, render_meta)
            working_text = (
                _final_canvas_mask(
                    working_text_svg,
                    render_meta,
                    fontconfig_path=fontconfig_path,
                    supersample=4,
                )
                if applied_text_counts[side]
                else old_text
            )
            monoline_text: np.ndarray | None = None
            if monoline_text_svg is not None:
                monoline_text = (
                    _final_canvas_mask(
                        monoline_text_svg,
                        render_meta,
                        fontconfig_path=fontconfig_path,
                        supersample=4,
                    )
                    if applied_text_counts[side]
                    else old_text
                )
            replacement_masks = [old_text, working_text]
            if monoline_text is not None:
                replacement_masks.append(monoline_text)
            edge, aligned_masks = _align_eagle_masks_to_board_crop(
                edge,
                replacement_masks,
                render_meta,
            )
            old_text, working_text = aligned_masks[:2]
            monoline_text = aligned_masks[2] if len(aligned_masks) == 3 else None
            edge = _orient_eagle_mask_for_photo_view(edge, side)
            old_text = _orient_eagle_mask_for_photo_view(old_text, side)
            working_text = _orient_eagle_mask_for_photo_view(working_text, side)
            if monoline_text is not None:
                monoline_text = _orient_eagle_mask_for_photo_view(monoline_text, side)
            if edge.shape != baseline.shape:
                raise ValueError("Eagle layer masks do not match baseline render")

            visual = (
                _replace_visual_text(baseline, old_text, working_text)
                if applied_text_counts[side]
                else baseline
            )
            # Keep the baseline's source-specific drill and hole appearance.
            # Reconstructing outlines from a thresholded Edge.Cuts raster caused
            # jagged circles and changed whether large openings were filled.
            outputs = {"eagle_working_mask": visual}
            if monoline_text is not None:
                outputs["eagle_monoline_mask"] = (
                    _replace_visual_text(baseline, old_text, monoline_text)
                    if applied_text_counts[side]
                    else baseline
                )
            for variant, image in outputs.items():
                destination = destinations.get(variant)
                if destination is None:
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(destination), image):
                    raise ValueError(f"failed to write Eagle {variant}")

    font_evidence = _classic_eagle_font_evidence(board_path)
    return {
        "board_sha256": sha256_file(board_path),
        "conversion_evidence": {
            "working": {
                "original_text_import": {**original_remap, **original_import},
                "placement_model": (
                    "original-literal source anchor; imported semantic cap height; "
                    "hypothesis-face glyphs on a 0.90-times-source-size legacy grid; "
                    "source S spin flags restored by rotating affected literals 180"
                ),
                "spin_corrections_by_side": {
                    side: dict(sorted(counts.items()))
                    for side, counts in sorted(spin_evidence.items())
                },
            },
            "little_character_reconstruction": {
                **font_evidence,
                "font_sha256": (
                    LITTLE_CHARACTER_SHA256 if selected_text_definitions else None
                ),
                "upstream_commit": (
                    LITTLE_CHARACTER_UPSTREAM_COMMIT
                    if selected_text_definitions
                    else None
                ),
                "font_family": (
                    "Little Character" if selected_text_definitions else None
                ),
                "font_rasterizer": (
                    "isolated 4x CairoSVG subprocess with pinned fontconfig"
                    if selected_text_definitions
                    else None
                ),
                "source_text_definitions_selected": selected_text_definitions,
                "text_instances_replaced_by_side": dict(sorted(applied_text_counts.items())),
                "source_style_model": (
                    "legacy-face reconstruction from original-literal anchors; imported "
                    "semantic size maps through measured 0.793em cap height; source ratio "
                    "controls outline; glyph centers use a 0.90-times-source-size grid"
                ),
            },
            "osifont_monoline_hypothesis": {
                "font_sha256": OSIFONT_SHA256 if monoline_text_counts else None,
                "upstream_commit": (
                    OSIFONT_UPSTREAM_COMMIT if monoline_text_counts else None
                ),
                "font_family": "osifont" if monoline_text_counts else None,
                "cap_height_em": 0.737,
                "text_instances_replaced_by_side": dict(
                    sorted(monoline_text_counts.items())
                ),
                "role": (
                    "independent ISO 3098-style monoline visual hypothesis with "
                    "identical source-derived layout; not Eagle glyph data"
                ),
            },
        },
        "working_variant": "eagle_working_mask",
        "monoline_variant": "eagle_monoline_mask" if monoline_text_counts else None,
        "hole_policy": "preserve the source-faithful baseline hole raster unchanged",
        "back_view_horizontal_flip": True,
    }


def _existing_evidence(
    *, board_path: Path, side_inputs: dict[str, tuple[Path, Path, dict[str, Path]]]
) -> dict[str, Any]:
    for _, _, destinations in side_inputs.values():
        for path in destinations.values():
            if cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) is None:
                raise ValueError(f"existing Eagle checkpoint decode failed: {path}")
    return {
        "board_sha256": sha256_file(board_path),
        "conversion_evidence": {},
        "back_view_horizontal_flip": True,
    }


def build(
    *,
    pairs_path: Path,
    renders_path: Path,
    kicad_cli: Path,
    output_dir: Path,
    resume_staging: Path | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    source_rows = pq.read_table(pairs_path).to_pylist()
    baseline_subjects = [
        row
        for row in source_rows
        if row["recipe_variant"] == "v3_base"
        and Path(row["normalized_board_path"]).suffix.casefold() == ".brd"
    ]
    render_rows = {
        (row["normalized_board_id"], row["side"]): row
        for row in pq.read_table(renders_path).to_pylist()
        if row["success"] and row["render_variant"] == "v3_base"
    }
    by_board: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in baseline_subjects:
        by_board[row["normalized_board_id"]].append(row)
    stage = resume_staging or output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True, exist_ok=resume_staging is not None)
    final_render_root = output_dir / "renders"
    stage_render_root = stage / "renders"
    pair_rows: list[dict[str, Any]] = []
    derived_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    completed_sides: set[tuple[str, str]] = set()
    for board_id, subjects in sorted(by_board.items()):
        side_inputs = {}
        for side in sorted({row["side"] for row in subjects}):
            baseline = render_rows[(board_id, side)]
            destinations = {
                variant: stage_render_root / board_id / f"{board_id}_{side}_{variant}.png"
                for variant in EAGLE_VARIANTS
            }
            side_inputs[side] = (
                Path(baseline["render_path"]),
                Path(baseline["render_meta_path"]),
                destinations,
            )
        board_path = Path(subjects[0]["normalized_board_path"])
        try:
            if all(
                path.is_file()
                for _, _, destinations in side_inputs.values()
                for path in destinations.values()
            ):
                evidence = _existing_evidence(board_path=board_path, side_inputs=side_inputs)
            else:
                evidence = _derive_board(
                    board_path=board_path, side_inputs=side_inputs, kicad_cli=kicad_cli
                )
            for side, (baseline_path, baseline_meta_path, destinations) in side_inputs.items():
                completed_sides.add((board_id, side))
                for variant, staged_path in destinations.items():
                    final_path = final_render_root / board_id / f"{board_id}_{side}_{variant}.png"
                    image = cv2.imread(str(staged_path), cv2.IMREAD_GRAYSCALE)
                    derived_rows.append(
                        {
                            "normalized_board_id": board_id,
                            "side": side,
                            "recipe_variant": variant,
                            "render_path": str(final_path),
                            "render_sha256": sha256_file(staged_path),
                            "nonzero_pixels": int(np.count_nonzero(image)),
                            "nonzero_fraction": float(np.count_nonzero(image) / image.size),
                            "board_sha256": evidence["board_sha256"],
                            "baseline_sha256": sha256_file(baseline_path),
                            "baseline_meta_sha256": sha256_file(baseline_meta_path),
                            "conversion_evidence_json": json.dumps(
                                evidence["conversion_evidence"], sort_keys=True
                            ),
                        }
                    )
        except Exception as exc:
            for side in side_inputs:
                failures.append(
                    {
                        "normalized_board_id": board_id,
                        "side": side,
                        "normalized_board_path": str(board_path),
                        "error_type": exc.__class__.__name__,
                        "error_message": str(exc)[:2000],
                    }
                )
    derived_index = {
        (row["normalized_board_id"], row["side"], row["recipe_variant"]): row
        for row in derived_rows
    }
    for subject in baseline_subjects:
        board_id = subject["normalized_board_id"]
        side = subject["side"]
        if (board_id, side) not in completed_sides:
            continue
        for variant in EAGLE_VARIANTS:
            derived = derived_index[(board_id, side, variant)]
            pair_rows.append(
                {
                    **subject,
                    "source_pair_id": subject["pair_id"],
                    "pair_id": "eagle_recipe_pair_"
                    + hashlib.sha256(
                        f"{IMPLEMENTATION_VERSION}\0{subject['reference_subject_id']}\0{variant}".encode()
                    ).hexdigest()[:24],
                    "recipe_variant": variant,
                    "render_variant": variant,
                    "render_path": derived["render_path"],
                    "render_sha256": derived["render_sha256"],
                }
            )
    pair_rows.sort(key=lambda row: row["pair_id"])
    derived_rows.sort(
        key=lambda row: (row["normalized_board_id"], row["side"], row["recipe_variant"])
    )
    failures.sort(key=lambda row: (row["normalized_board_id"], row["side"]))
    pairs_output = stage / "pairs.parquet"
    renders_output = stage / "derived_renders.parquet"
    failures_output = stage / "derivation_failures.parquet"
    pq.write_table(pa.Table.from_pylist(pair_rows), pairs_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(derived_rows), renders_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(failures), failures_output, compression="zstd")
    summary = {
        "schema_version": "eagle-render-recipe-benchmark/v2",
        "implementation_version": IMPLEMENTATION_VERSION,
        "source_subjects": len(baseline_subjects),
        "source_boards": len(by_board),
        "derived_board_sides": len(completed_sides),
        "failed_board_sides": len(failures),
        "pairs": len(pair_rows),
        "pairs_by_variant": dict(
            sorted(Counter(row["recipe_variant"] for row in pair_rows).items())
        ),
        "pairs_by_cohort": dict(sorted(Counter(row["cohort"] for row in pair_rows).items())),
        "kicad_version": subprocess.check_output([str(kicad_cli), "--version"], text=True).strip(),
        "inputs": {
            "pairs_sha256": sha256_file(pairs_path),
            "renders_sha256": sha256_file(renders_path),
        },
        "source_writes": False,
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_output = stage / "summary.json"
    summary_output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    success = {
        "schema_version": "eagle-render-recipe-benchmark-success/v2",
        "pairs_sha256": sha256_file(pairs_output),
        "derived_renders_sha256": sha256_file(renders_output),
        "derivation_failures_sha256": sha256_file(failures_output),
        "summary_sha256": sha256_file(summary_output),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--kicad-cli", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-staging", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                pairs_path=args.pairs,
                renders_path=args.renders,
                kicad_cli=args.kicad_cli,
                output_dir=args.output_dir,
                resume_staging=args.resume_staging,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
