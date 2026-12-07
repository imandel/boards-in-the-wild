"""Manifest-bound audit of source-native Eagle text semantics.

This module records what the ECAD file actually says before a renderer chooses a
font substitute. Eagle files store a font enum and text geometry, not embedded
glyph data. Physical CAM text is vectorized by Eagle regardless of the display
font enum, while S/M/R rotation flags retain independent semantics.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "eagle-source-text-semantics/v1"
NATIVE_FACE_POLICY_VERSION = "eagle-native-face-routing/v1"
_ROTATION_PATTERN = re.compile(r"^(?P<spin>S)?(?P<mirror>M)?R(?P<angle>-?[0-9.]+)$")


def _version_tuple(version: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return (999,)


def plan_native_face_variants(
    *, eagle_version: str, keepoldvectorfont: bool
) -> dict[str, Any]:
    """Plan source-only native CAM variants for one Eagle drawing.

    Eagle files older than 8.3 predate the modern vector face. Newer drawings
    retain their declared face as primary but also get the opposite native face
    as a fabrication-sensitivity candidate. Both variants are generated before
    any photo is inspected; the alternate changes only keepoldvectorfont.
    """

    version = _version_tuple(eagle_version)
    if version == (999,):
        raise ValueError(f"invalid Eagle version: {eagle_version!r}")
    if version < (8, 3):
        return {
            "policy_version": NATIVE_FACE_POLICY_VERSION,
            "declared_face": "legacy",
            "candidate_faces": ("legacy",),
            "alternate_face": None,
            "reason_code": "pre_8_3_legacy_only",
            "render_pixels_photo_conditioned": False,
        }
    declared = "legacy" if keepoldvectorfont else "modern"
    alternate = "modern" if declared == "legacy" else "legacy"
    return {
        "policy_version": NATIVE_FACE_POLICY_VERSION,
        "declared_face": declared,
        "candidate_faces": (declared, alternate),
        "alternate_face": alternate,
        "reason_code": "post_8_3_native_face_sensitivity",
        "render_pixels_photo_conditioned": False,
    }


def resolve_native_face_route(
    *,
    declared_matches: bool | None,
    alternate_matches: bool | None,
    non_text_geometry_matches: bool | None,
    text_layout_matches: bool | None = None,
) -> dict[str, Any]:
    """Resolve a relation after precomputed native variants are assessed.

    Match booleans may come from human review or a separately calibrated checker.
    The canonical render always remains the face declared by the CAD. Alternate
    and text-suppressed results are registration-only: they prevent known-wrong
    text from damaging matching but do not claim to reconstruct missing
    fabrication or source-revision evidence.
    """

    common = {
        "policy_version": NATIVE_FACE_POLICY_VERSION,
        "render_pixels_photo_conditioned": False,
        "canonical_render": "native_declared",
    }
    if declared_matches is True:
        if text_layout_matches is False and non_text_geometry_matches is True:
            return {
                **common,
                "route": "text_suppressed_registration_only",
                "registration_variant": "text_suppressed",
                "reason_code": "declared_face_but_text_layout_mismatch",
                "relation_status": "requires_revision_validation",
            }
        return {
            **common,
            "route": "native_declared",
            "registration_variant": "native_declared",
            "reason_code": "declared_native_face_matches",
            "relation_status": "eligible",
        }
    if declared_matches is False and alternate_matches is True:
        if text_layout_matches is False and non_text_geometry_matches is True:
            return {
                **common,
                "route": "text_suppressed_registration_only",
                "registration_variant": "text_suppressed",
                "reason_code": "fabrication_face_and_text_layout_mismatch",
                "relation_status": "requires_revision_validation",
            }
        return {
            **common,
            "route": "alternate_face_registration_hypothesis",
            "registration_variant": "native_alternate",
            "reason_code": "fabrication_face_differs_from_file_setting",
            "relation_status": "requires_fabrication_validation",
        }
    if declared_matches is False and alternate_matches is False:
        if non_text_geometry_matches is True:
            return {
                **common,
                "route": "text_suppressed_registration_only",
                "registration_variant": "text_suppressed",
                "reason_code": "text_revision_or_layout_mismatch",
                "relation_status": "requires_revision_validation",
            }
        if non_text_geometry_matches is False:
            return {
                **common,
                "route": "defer_relation",
                "registration_variant": None,
                "reason_code": "native_faces_and_non_text_geometry_mismatch",
                "relation_status": "deferred",
            }
    return {
        **common,
        "route": "review",
        "registration_variant": None,
        "reason_code": "insufficient_native_face_evidence",
        "relation_status": "unresolved",
    }


def _custom_layer_side(number: str, name: str) -> str | None:
    lowered = name.casefold()
    if "backup" in lowered:
        return None
    if "bmp" in lowered:
        return "F" if int(number) % 2 == 0 else "B"
    if any(token in lowered for token in ("bplace", "bottom", "back")):
        return "B"
    if any(token in lowered for token in ("tplace", "top", "front")):
        return "F"
    return None


def _physical_side(layer: str, layer_name: str) -> str | None:
    if layer == "21":
        return "F"
    if layer == "22":
        return "B"
    if layer.isdigit() and int(layer) >= 100:
        return _custom_layer_side(layer, layer_name)
    return None


def _walk_text(
    element: ET.Element, ancestors: tuple[str, ...] = ()
) -> Iterator[tuple[ET.Element, tuple[str, ...]]]:
    current = (*ancestors, element.tag)
    if element.tag == "text":
        yield element, ancestors
    for child in element:
        yield from _walk_text(child, current)


def _text_context(ancestors: tuple[str, ...]) -> str:
    if "package" in ancestors:
        return "package_template"
    if "plain" in ancestors and "board" in ancestors:
        return "board_plain"
    if "symbol" in ancestors:
        return "symbol_template"
    return "other"


def parse_rotation(rotation: str) -> dict[str, Any]:
    """Decode Eagle's [S][M]R<angle> rotation notation."""

    match = _ROTATION_PATTERN.fullmatch(rotation)
    if match is None:
        raise ValueError(f"unsupported Eagle rotation: {rotation!r}")
    return {
        "rotation": rotation,
        "rotation_degrees": float(match.group("angle")) % 360.0,
        "spin": match.group("spin") is not None,
        "mirror": match.group("mirror") is not None,
        # Eagle keeps ordinary text readable from the front/right. S opts out
        # and deliberately allows upside-down text.
        "automatic_readability": match.group("spin") is None,
    }


def inspect_board_text(board_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read one exact Eagle XML file and return board and text evidence."""

    root = ET.parse(board_path).getroot()
    if root.tag != "eagle":
        raise ValueError("expected Eagle XML root")
    version = root.get("version", "")
    settings: dict[str, str] = {}
    for setting in root.iter("setting"):
        settings.update({key: value.casefold() for key, value in setting.attrib.items()})
    always_vector = settings.get("alwaysvectorfont", "no") == "yes"
    keep_old = settings.get("keepoldvectorfont", "no") == "yes"
    vector_face = "legacy" if _version_tuple(version) < (8, 3) or keep_old else "modern"
    native_face_plan = plan_native_face_variants(
        eagle_version=version, keepoldvectorfont=keep_old
    )
    layers = {
        layer.get("number", ""): layer.get("name", "") for layer in root.iter("layer")
    }

    records: list[dict[str, Any]] = []
    for source_index, (text, ancestors) in enumerate(_walk_text(root)):
        literal = text.text or ""
        layer = text.get("layer", "")
        layer_name = layers.get(layer, "")
        side = _physical_side(layer, layer_name)
        source_font = text.get("font", "proportional").casefold()
        rotation = parse_rotation(text.get("rot", "R0"))
        records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "source_text_index": source_index,
                "context": _text_context(ancestors),
                "literal": literal,
                "layer": layer,
                "layer_name": layer_name,
                "physical_side": side,
                "x_mm": float(text.get("x", "0")),
                "y_mm": float(text.get("y", "0")),
                "size_mm": float(text.get("size", "1.27")),
                "ratio_percent": float(text.get("ratio", "8")),
                "align": text.get("align", "bottom-left"),
                "source_font": source_font,
                "source_font_explicit": text.get("font") is not None,
                "effective_display_font": "vector" if always_vector else source_font,
                # Eagle documentation: CAM output always uses Vector.
                "physical_cam_font": "vector" if side is not None else None,
                "vector_face_regime": vector_face if side is not None else None,
                "embedded_glyph_payload": False,
                **rotation,
            }
        )
    board = {
        "schema_version": SCHEMA_VERSION,
        "eagle_version": version,
        "alwaysvectorfont": always_vector,
        "keepoldvectorfont": keep_old,
        "vector_face_regime": vector_face,
        "native_face_policy_version": native_face_plan["policy_version"],
        "native_face_candidates_json": json.dumps(
            native_face_plan["candidate_faces"], separators=(",", ":")
        ),
        "native_face_alternate": native_face_plan["alternate_face"],
        "text_records": len(records),
        "physical_text_records": sum(record["physical_side"] is not None for record in records),
    }
    return board, records


def build_audit(*, review_manifest: Path, pairs_path: Path, output: Path) -> dict[str, Any]:
    """Build an immutable audit from exact board paths in frozen manifests."""

    if output.exists():
        raise FileExistsError(f"refusing to patch existing audit: {output}")
    manifest = json.loads(review_manifest.read_text(encoding="utf-8"))
    items = manifest.get("items", [])
    subjects = {item["id"]: item for item in items}
    board_sides = {
        subject_id: (subject_id.rsplit(":", 1)[0], subject_id.rsplit(":", 1)[1])
        for subject_id in subjects
    }
    wanted_boards = {board_id for board_id, _ in board_sides.values()}
    pair_rows = pq.read_table(pairs_path).to_pylist()
    paths: dict[str, Path] = {}
    for row in pair_rows:
        board_id = row.get("normalized_board_id")
        if board_id not in wanted_boards:
            continue
        candidate = Path(row["normalized_board_path"])
        previous = paths.setdefault(board_id, candidate)
        if previous != candidate:
            raise ValueError(f"multiple exact board paths for {board_id}")
    missing = sorted(wanted_boards - paths.keys())
    if missing:
        raise ValueError(f"review subjects missing exact pair-manifest paths: {missing}")

    stage = output.with_name(f"{output.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    board_rows: list[dict[str, Any]] = []
    text_rows: list[dict[str, Any]] = []
    hypothesis_rows: list[dict[str, Any]] = []
    try:
        for subject_id, (board_id, selected_side) in sorted(board_sides.items()):
            path = paths[board_id]
            if not path.is_file():
                raise ValueError(f"manifested Eagle board is not a regular file: {path}")
            board, records = inspect_board_text(path)
            board_rows.append(
                {
                    **board,
                    "subject_id": subject_id,
                    "normalized_board_id": board_id,
                    "selected_side": selected_side,
                    "normalized_board_path": str(path),
                }
            )
            for record in records:
                text_rows.append(
                    {
                        **record,
                        "subject_id": subject_id,
                        "normalized_board_id": board_id,
                        "selected_side": selected_side,
                        "selected_for_subject": record["physical_side"] == selected_side,
                    }
                )
            media = subjects[subject_id].get("media", {})
            hypothesis_rows.extend(
                [
                    {
                        "schema_version": SCHEMA_VERSION,
                        "subject_id": subject_id,
                        "hypothesis": "kicad10_default_stroke",
                        "mask_path": media.get("02_old_mask"),
                        "overlay_path": media.get("04_old_overlay"),
                        "source_authority": False,
                        "status": "unresolved_substitute",
                        "interpretation": (
                            "KiCad import/export default stroke font; no face is embedded "
                            "in the imported board"
                        ),
                    },
                    {
                        "schema_version": SCHEMA_VERSION,
                        "subject_id": subject_id,
                        "hypothesis": "little_character_legacy_reconstruction",
                        "mask_path": media.get("03_new_mask"),
                        "overlay_path": media.get("05_new_overlay"),
                        "source_authority": False,
                        "status": "unresolved_substitute",
                        "interpretation": (
                            "Pinned Little Character reconstruction with source semantics; "
                            "not embedded Eagle glyph data"
                        ),
                    },
                ]
            )
        pq.write_table(pa.Table.from_pylist(board_rows), stage / "boards.parquet")
        pq.write_table(pa.Table.from_pylist(text_rows), stage / "text_records.parquet")
        pq.write_table(
            pa.Table.from_pylist(hypothesis_rows), stage / "render_hypotheses.parquet"
        )
        selected = [row for row in text_rows if row["selected_for_subject"]]
        summary = {
            "schema_version": SCHEMA_VERSION,
            "review_task_id": manifest.get("task_id"),
            "subjects": len(board_rows),
            "render_hypotheses": len(hypothesis_rows),
            "authoritative_render_hypotheses": sum(
                row["source_authority"] for row in hypothesis_rows
            ),
            "text_records": len(text_rows),
            "selected_side_text_records": len(selected),
            "selected_by_source_font": dict(sorted(Counter(row["source_font"] for row in selected).items())),
            "selected_by_cam_font": dict(sorted(Counter(row["physical_cam_font"] for row in selected).items())),
            "selected_by_vector_face_regime": dict(sorted(Counter(row["vector_face_regime"] for row in selected).items())),
            "selected_by_rotation": dict(sorted(Counter(row["rotation"] for row in selected).items())),
            "selected_spin_records": sum(row["spin"] for row in selected),
            "interpretation": (
                "Eagle XML stores font enums and text geometry, not embedded glyphs. "
                "Physical CAM text is vector; old/new internal face selection and S/M/R "
                "orientation remain separate evidence."
            ),
        }
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(stage, output)
        return summary
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-manifest", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    summary = build_audit(
        review_manifest=arguments.review_manifest,
        pairs_path=arguments.pairs,
        output=arguments.output,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
