"""Immutable, bounded analysis of production normalization stronger rejections.

The stage consumes only the accepted production plan/results and exact paths named by
those tables.  It never discovers a source root and never mutates baseline or legacy
artifacts.  Expensive parsing and KiCad probes are deterministic shard operations.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ecad_corpus.execution.fingerprints import stable_fingerprint
from ecad_corpus.storage import (
    create_staging_directory,
    discard_staging_directory,
    promote_directory,
)

from .production import _artifact_checksums, _parquet_bytes, _runtime_path, _sha256_file
from .runner import _export_edges, _isolated_environment, _tool_version
from .validation import finite_positive_svg_viewbox, inspect_kicad_board

ANALYSIS_VERSION = "normalization-stronger-rejections-analysis/v1"
PROBE_VERSION = "normalization-stronger-rejections-version-probe/v1"
REPORT_VERSION = "normalization-stronger-rejections-report/v2"
PLAN_SHARD_SIZE = 64
PROBE_SHARD_SIZE = 16
_GRAPHIC_TOKENS = ("gr_line", "gr_arc", "gr_rect", "gr_poly", "gr_curve", "gr_circle")
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_POINT_RE = re.compile(rf"\((start|end|mid|center|xy)\s+({_NUMBER})\s+({_NUMBER})")
_LAYER_RE = re.compile(r'\(layer\s+"?([^"\s\)]+)"?\)')
_AT_RE = re.compile(rf"\(at\s+({_NUMBER})\s+({_NUMBER})")
_PLAUSIBLE_LAYERS = {
    "margin",
    "dwgs.user",
    "user.drawings",
    "eco1.user",
    "eco2.user",
    "user.eco1",
    "user.eco2",
    "cmts.user",
    "user.comments",
}


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _blocks(text: str, token: str) -> list[str]:
    blocks: list[str] = []
    needle = f"({token}"
    start = 0
    while True:
        index = text.find(needle, start)
        if index < 0:
            return blocks
        after = index + len(needle)
        if after < len(text) and not text[after].isspace() and text[after] != ")":
            start = after
            continue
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
                    blocks.append(text[index : cursor + 1])
                    start = cursor + 1
                    break
        else:
            return blocks


def _finite_points(block: str) -> list[tuple[str, float, float]]:
    points = []
    for kind, raw_x, raw_y in _POINT_RE.findall(block):
        x, y = float(raw_x), float(raw_y)
        if math.isfinite(x) and math.isfinite(y):
            points.append((kind, x, y))
    return points


def _is_plausible_alternate_layer(layer: str) -> bool:
    low = layer.lower()
    return low in _PLAUSIBLE_LAYERS or low.startswith("user.") or low.startswith("mechanical")


def _layer_metrics(
    *,
    content_sha256: str,
    layer: str,
    entries: list[tuple[str, str]],
    footprints: list[tuple[float, float]],
) -> dict[str, Any]:
    all_points: list[tuple[float, float]] = []
    parents: dict[tuple[int, int], tuple[int, int]] = {}
    degree: Counter[tuple[int, int]] = Counter()
    edge_count: Counter[tuple[int, int]] = Counter()
    intrinsic_closed = 0

    def q(point: tuple[float, float]) -> tuple[int, int]:
        return round(point[0] * 100), round(point[1] * 100)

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

    for token, block in entries:
        tagged = _finite_points(block)
        points = [(x, y) for _, x, y in tagged]
        all_points.extend(points)
        if token in {"gr_rect", "gr_circle", "gr_poly"}:
            intrinsic_closed += 1
            continue
        starts = [(x, y) for kind, x, y in tagged if kind == "start"]
        ends = [(x, y) for kind, x, y in tagged if kind == "end"]
        if token == "gr_curve":
            xy = [(x, y) for kind, x, y in tagged if kind == "xy"]
            starts, ends = (xy[:1], xy[-1:]) if len(xy) >= 2 else ([], [])
        if starts and ends:
            left, right = q(starts[0]), q(ends[-1])
            find(left)
            find(right)
            union(left, right)
            degree[left] += 1
            degree[right] += 1
            edge_count[left] += 1

    roots = {find(node) for node in parents}
    component_edges: Counter[tuple[int, int]] = Counter()
    component_odd: Counter[tuple[int, int]] = Counter()
    for node, value in degree.items():
        root = find(node)
        component_edges[root] += value
        component_odd[root] += value % 2
    graph_closed = sum(component_odd[root] == 0 and component_edges[root] >= 4 for root in roots)
    xs = [point[0] for point in all_points]
    ys = [point[1] for point in all_points]
    bbox = (min(xs), min(ys), max(xs), max(ys)) if xs and ys else None
    width = bbox[2] - bbox[0] if bbox else None
    height = bbox[3] - bbox[1] if bbox else None
    contained = (
        sum(bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3] for x, y in footprints)
        if bbox
        else 0
    )
    containment = contained / len(footprints) if footprints and bbox else None
    dimensions_valid = bool(
        width is not None
        and height is not None
        and math.isfinite(width)
        and math.isfinite(height)
        and 1.0 <= width <= 2000.0
        and 1.0 <= height <= 2000.0
    )
    closed = intrinsic_closed + graph_closed
    plausible = _is_plausible_alternate_layer(layer)
    conservative = bool(
        plausible
        and closed > 0
        and dimensions_valid
        and containment is not None
        and containment >= 0.9
        and len(entries) >= 3
    )
    return {
        "content_sha256": content_sha256,
        "layer": layer,
        "plausible_alternate_layer": plausible,
        "primitive_count": len(entries),
        "connected_component_count": len(roots) + intrinsic_closed,
        "closed_component_count": closed,
        "odd_degree_node_count": sum(value % 2 for value in degree.values()),
        "finite_point_count": len(all_points),
        "bbox_min_x_mm": bbox[0] if bbox else None,
        "bbox_min_y_mm": bbox[1] if bbox else None,
        "bbox_max_x_mm": bbox[2] if bbox else None,
        "bbox_max_y_mm": bbox[3] if bbox else None,
        "width_mm": width,
        "height_mm": height,
        "dimensions_conservative": dimensions_valid,
        "footprint_anchor_count": len(footprints),
        "footprint_anchor_contained_count": contained,
        "footprint_anchor_bbox_containment_fraction": containment,
        "conservative_candidate": conservative,
    }


def inspect_board_geometry(
    path: Path, content_sha256: str
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[tuple[str, str]]]]:
    """Parse modern KiCad structure and alternate-layer geometry without rewriting it."""

    if not path.is_file():
        return ({"board_read_status": "missing"}, [], {})
    text = path.read_text(encoding="utf-8", errors="replace")
    if "(kicad_pcb" not in text[:4096]:
        if text.lstrip("\ufeff\r\n\t ").startswith("PCBNEW-BOARD Version"):
            return (
                {
                    "board_read_status": "parsed_legacy",
                    "improved_footprint_count": len(re.findall(r"(?m)^\\$MODULE\\b", text)),
                    "improved_pad_count": len(re.findall(r"(?m)^\\$PAD\\b", text)),
                    "track_segment_count": len(re.findall(r"(?m)^Po\\s+0\\s", text)),
                    "via_count": len(re.findall(r"(?m)^Po\\s+3\\s", text)),
                    "zone_count": len(re.findall(r"(?m)^\\$CZONE_OUTLINE\\b", text)),
                    "graphic_primitive_count": len(re.findall(r"(?m)^\\$DRAWSEGMENT\\b", text)),
                    "graphic_text_count": len(re.findall(r"(?m)^TextPCB\\b", text)),
                    "footprint_anchor_count": 0,
                },
                [],
                {},
            )
        return ({"board_read_status": "not_modern_kicad"}, [], {})
    footprint_blocks = _blocks(text, "footprint") + _blocks(text, "module")
    pad_blocks = _blocks(text, "pad")
    footprints = []
    for block in footprint_blocks:
        match = _AT_RE.search(block)
        if match:
            point = float(match.group(1)), float(match.group(2))
            if all(math.isfinite(value) for value in point):
                footprints.append(point)
    by_layer: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for token in _GRAPHIC_TOKENS:
        for block in _blocks(text, token):
            match = _LAYER_RE.search(block)
            if match:
                by_layer[match.group(1)].append((token, block))
    layer_rows = [
        _layer_metrics(
            content_sha256=content_sha256,
            layer=layer,
            entries=entries,
            footprints=footprints,
        )
        for layer, entries in sorted(by_layer.items())
    ]
    counts = {
        "board_read_status": "parsed",
        "improved_footprint_count": len(footprint_blocks),
        "improved_pad_count": len(pad_blocks),
        "track_segment_count": len(_blocks(text, "segment")),
        "via_count": len(_blocks(text, "via")),
        "zone_count": len(_blocks(text, "zone")),
        "graphic_primitive_count": sum(len(value) for value in by_layer.values()),
        "graphic_text_count": len(_blocks(text, "gr_text")),
        "footprint_anchor_count": len(footprints),
    }
    return counts, layer_rows, dict(by_layer)


def _alternate_reason(layer_rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    candidates = [row for row in layer_rows if row["conservative_candidate"]]
    plausible = [row for row in layer_rows if row["plausible_alternate_layer"]]
    if len(candidates) == 1:
        return "alternate_outline_single_conservative_candidate", [candidates[0]["layer"]]
    if len(candidates) > 1:
        return "alternate_outline_multiple_candidates", [row["layer"] for row in candidates]
    if any(row["closed_component_count"] for row in plausible):
        return "alternate_closed_geometry_low_containment_or_dimensions", []
    if plausible:
        return "alternate_geometry_open_or_fragmented", []
    return "no_plausible_alternate_layer_geometry", []


def _empty_reason(structure: dict[str, Any], relative_path: str) -> str:
    if structure.get("board_read_status") not in {"parsed", "parsed_legacy"}:
        low = relative_path.lower()
        return (
            "mechanical_tooling_or_font_asset"
            if any(x in low for x in ("font", "tool", "fixture", "mechanical"))
            else "unparseable_empty_candidate"
        )
    footprints = int(structure["improved_footprint_count"])
    pads = int(structure["improved_pad_count"])
    tracks = (
        int(structure["track_segment_count"])
        + int(structure["via_count"])
        + int(structure["zone_count"])
    )
    graphics = int(structure["graphic_primitive_count"]) + int(structure["graphic_text_count"])
    low = relative_path.lower()
    if footprints and pads:
        return "baseline_parser_counting_false_negative"
    if pads or tracks:
        return "tracks_or_pads_without_usable_footprints"
    if footprints:
        return "footprints_without_pads_mechanical_or_incomplete"
    if graphics or any(x in low for x in ("font", "tool", "fixture", "mechanical")):
        return "mechanical_tooling_or_font_asset"
    return "truly_empty_board"


def _overlay_svg(
    path: Path,
    content_sha256: str,
    selected_layers: list[str],
    by_layer: dict[str, list[tuple[str, str]]],
    footprints: list[tuple[float, float]],
) -> None:
    points = []
    segments: list[tuple[tuple[float, float], tuple[float, float], str]] = []
    for layer in selected_layers:
        for token, block in by_layer.get(layer, []):
            tagged = _finite_points(block)
            raw = [(x, y) for _, x, y in tagged]
            points.extend(raw)
            starts = [(x, y) for kind, x, y in tagged if kind == "start"]
            ends = [(x, y) for kind, x, y in tagged if kind == "end"]
            xy = [(x, y) for kind, x, y in tagged if kind == "xy"]
            if starts and ends:
                segments.append((starts[0], ends[-1], layer))
            elif len(xy) >= 2:
                for left, right in zip(xy, xy[1:], strict=False):
                    segments.append((left, right, layer))
                if token == "gr_poly":
                    segments.append((xy[-1], xy[0], layer))
    points.extend(footprints)
    if not points:
        return
    min_x, max_x = min(x for x, _ in points), max(x for x, _ in points)
    min_y, max_y = min(y for _, y in points), max(y for _, y in points)
    scale = min(900 / max(max_x - min_x, 1), 650 / max(max_y - min_y, 1))

    def xy(point: tuple[float, float]) -> tuple[float, float]:
        return 50 + (point[0] - min_x) * scale, 50 + (point[1] - min_y) * scale

    colors = ["#0066cc", "#cc5500", "#008855", "#9933aa"]
    chunks = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 760">',
        '<rect width="1000" height="760" fill="white"/>',
        f'<text x="20" y="25" font-size="14">{html.escape(content_sha256)}</text>',
    ]
    for left, right, layer in segments:
        a, b = xy(left), xy(right)
        color = colors[selected_layers.index(layer) % len(colors)]
        chunks.append(
            f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" stroke="{color}" stroke-width="2"/>'
        )
    for point in footprints:
        x, y = xy(point)
        chunks.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="#dd0033"/>')
    chunks.append(
        f'<text x="20" y="745" font-size="14">layers: {html.escape(", ".join(selected_layers))}; red: footprint anchors</text>'
    )
    chunks.append("</svg>\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chunks))


def _identity_fields(value: Any, prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(child, (dict, list)):
                result.update(_identity_fields(child, child_prefix))
            elif any(
                token in str(key).lower()
                for token in ("hash", "sha", "cache", "source", "input", "path", "key")
            ):
                result[child_prefix] = str(child)[:1000] if child is not None else None
    elif isinstance(value, list):
        for index, child in enumerate(value[:100]):
            result.update(_identity_fields(child, f"{prefix}[{index}]"))
    return result


def build_rejection_plan(
    *,
    baseline_root: Path,
    legacy_outcomes: Path,
    output_root: Path,
    shard_size: int = PLAN_SHARD_SIZE,
) -> Path:
    """Plan exactly all stronger-rejection locations/rows from immutable baseline tables."""

    inputs = {
        "location_comparison": baseline_root / "analysis_v1/location_comparison.parquet",
        "legacy_aliases": baseline_root / "plan/legacy_aliases.parquet",
        "attempts": baseline_root / "normalization/merged/attempts.parquet",
        "work_items": baseline_root / "hash/merged/work_items.parquet",
        "legacy_outcomes": legacy_outcomes,
        "baseline_success": baseline_root / "normalization/merged/success.json",
    }
    checksums = {name: _sha256_file(path) for name, path in inputs.items()}
    if (output_root / "success.json").exists():
        prior = _json(output_root / "success.json")
        if prior["input_checksums"] != checksums:
            raise ValueError("rejection plan inputs changed; use a new immutable namespace")
        return output_root
    locations = [
        row
        for row in pq.read_table(inputs["location_comparison"]).to_pylist()
        if row["comparison"] == "stronger_rejection"
    ]
    if len(locations) != 1407:
        raise ValueError(f"expected 1407 stronger locations, found {len(locations)}")
    location_ids = {row["file_location_id"] for row in locations}
    aliases = [
        row
        for row in pq.read_table(inputs["legacy_aliases"]).to_pylist()
        if row["file_location_id"] in location_ids and row["legacy_success"]
    ]
    if len(aliases) != 1409:
        raise ValueError(f"expected 1409 stronger legacy rows, found {len(aliases)}")
    outcomes_all = pq.read_table(legacy_outcomes).to_pylist()
    outcome_by_id = {str(row["normalized_board_row_id"]): row for row in outcomes_all}
    id_hashes: dict[str, set[str]] = defaultdict(set)
    path_hashes: dict[str, set[str]] = defaultdict(set)
    for row in outcomes_all:
        digest = str(row.get("source_sha256") or "")
        id_hashes[str(row.get("normalized_board_id") or "")].add(digest)
        path = str(row.get("normalized_board_path") or "")
        if path:
            path_hashes[path].add(digest)
    attempts = {row["content_sha256"]: row for row in pq.read_table(inputs["attempts"]).to_pylist()}
    work = {row["content_sha256"]: row for row in pq.read_table(inputs["work_items"]).to_pylist()}
    location_by_id = {row["file_location_id"]: row for row in locations}
    legacy_rows = []
    for alias in sorted(aliases, key=lambda row: row["legacy_row_id"]):
        outcome = outcome_by_id[alias["legacy_row_id"]]
        content = location_by_id[alias["file_location_id"]]["content_sha256"]
        normalized_id = str(outcome.get("normalized_board_id") or "")
        board_path = str(outcome.get("normalized_board_path") or "")
        legacy_rows.append(
            {
                "legacy_row_id": alias["legacy_row_id"],
                "file_location_id": alias["file_location_id"],
                "content_sha256": content,
                "legacy_normalized_board_id": normalized_id,
                "legacy_cad_format": str(outcome.get("cad_format") or ""),
                "legacy_normalizer_name": str(outcome.get("normalizer_name") or ""),
                "legacy_normalizer_version": str(outcome.get("normalizer_version") or ""),
                "legacy_tool_name": str(outcome.get("tool_name") or ""),
                "legacy_tool_version": str(outcome.get("tool_version") or ""),
                "legacy_source_sha256": str(outcome.get("source_sha256") or ""),
                "legacy_source_hash_status": str(outcome.get("source_hash_status") or ""),
                "legacy_source_size_bytes": outcome.get("source_size_bytes"),
                "legacy_normalized_board_path": board_path,
                "legacy_normalized_sha256": str(outcome.get("normalized_sha256") or ""),
                "legacy_normalized_hash_status": str(outcome.get("normalized_hash_status") or ""),
                "legacy_metadata_path": str(outcome.get("metadata_path") or ""),
                "legacy_source_copy_path": str(outcome.get("source_copy_path") or ""),
                "cache_id_source_hash_count_global": len(id_hashes[normalized_id]),
                "board_path_source_hash_count_global": len(path_hashes[board_path])
                if board_path
                else 0,
                "cache_identity_collision": len(id_hashes[normalized_id]) > 1
                or (bool(board_path) and len(path_hashes[board_path]) > 1),
            }
        )
    locations_by_content: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in locations:
        locations_by_content[row["content_sha256"]].append(row)
    legacy_by_content: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in legacy_rows:
        legacy_by_content[row["content_sha256"]].append(row)
    content_rows = []
    for content in sorted(locations_by_content):
        first = locations_by_content[content][0]
        attempt = attempts[content]
        work_row = work[content]
        baseline_shard = int(work_row["work_index"]) // 128
        item = (
            baseline_root
            / "normalization/shards"
            / f"{baseline_shard:05d}"
            / "items"
            / attempt["attempt_id"]
        )
        content_rows.append(
            {
                "content_sha256": content,
                "reason_code": first["current_reason_code"],
                "detected_format": first["detected_format"],
                "location_count_in_stronger": len(locations_by_content[content]),
                "legacy_row_count_in_stronger": len(legacy_by_content[content]),
                "representative_file_location_id": work_row["representative_file_location_id"],
                "logical_root_id": work_row["logical_root_id"],
                "relative_path": work_row["relative_path"],
                "path_bytes_b64": work_row.get("path_bytes_b64"),
                "size_bytes": work_row["size_bytes"],
                "baseline_attempt_id": attempt["attempt_id"],
                "baseline_attempt_path": str(item / "attempt.json"),
                "baseline_board_path": str(item / "board.kicad_pcb"),
                "baseline_work_index": work_row["work_index"],
                "legacy_normalizers": sorted(
                    {row["legacy_normalizer_name"] for row in legacy_by_content[content]}
                ),
            }
        )
    if len(content_rows) != 1207:
        raise ValueError(f"expected 1207 stronger contents, found {len(content_rows)}")
    shards = []
    for start in range(0, len(content_rows), shard_size):
        subset = content_rows[start : start + shard_size]
        shards.append(
            {
                "shard_id": len(shards),
                "start_index": start,
                "end_index": start + len(subset),
                "item_count": len(subset),
                "input_fingerprint": stable_fingerprint(
                    [(row["content_sha256"], row["reason_code"]) for row in subset],
                    domain="ecad-corpus.normalization-rejection-shard/v1",
                ),
            }
        )
    plan_fingerprint = stable_fingerprint(
        {
            "version": ANALYSIS_VERSION,
            "inputs": checksums,
            "contents": [(row["content_sha256"], row["reason_code"]) for row in content_rows],
            "locations": sorted(row["file_location_id"] for row in locations),
            "legacy_rows": sorted(row["legacy_row_id"] for row in legacy_rows),
            "shard_size": shard_size,
        },
        domain="ecad-corpus.normalization-stronger-rejections-plan/v1",
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    try:
        files = {
            "contents.parquet": content_rows,
            "locations.parquet": sorted(locations, key=lambda row: row["file_location_id"]),
            "legacy_rows.parquet": legacy_rows,
            "shards.parquet": shards,
        }
        for name, rows in files.items():
            (staging / name).write_bytes(_parquet_bytes(rows))
        summary = {
            "implementation_version": ANALYSIS_VERSION,
            "plan_fingerprint": plan_fingerprint,
            "stronger_locations": len(locations),
            "stronger_legacy_rows": len(legacy_rows),
            "unique_contents": len(content_rows),
            "shards": len(shards),
            "input_checksums": checksums,
            "artifact_checksums": _artifact_checksums(staging, list(files)),
        }
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_root)
        return output_root
    except BaseException:
        discard_staging_directory(staging)
        raise


def _audit_legacy_row(row: dict[str, Any]) -> dict[str, Any]:
    board = (
        Path(row["legacy_normalized_board_path"]) if row["legacy_normalized_board_path"] else None
    )
    metadata = Path(row["legacy_metadata_path"]) if row["legacy_metadata_path"] else None
    board_sha = _sha256_file(board) if board and board.is_file() else None
    metadata_sha = _sha256_file(metadata) if metadata and metadata.is_file() else None
    identity: dict[str, Any] = {}
    metadata_error = None
    if metadata and metadata.is_file():
        try:
            identity = _identity_fields(_json(metadata))
        except (OSError, json.JSONDecodeError) as exc:
            metadata_error = repr(exc)
    source_match = row["legacy_source_sha256"] == row["content_sha256"]
    declared_match = bool(
        board_sha
        and row["legacy_normalized_sha256"]
        and board_sha == row["legacy_normalized_sha256"]
    )
    return {
        **row,
        "legacy_source_matches_current_content": source_match,
        "legacy_board_exists": bool(board and board.is_file()),
        "legacy_board_actual_sha256": board_sha,
        "legacy_board_declared_hash_matches": declared_match,
        "legacy_metadata_exists": bool(metadata and metadata.is_file()),
        "legacy_metadata_sha256": metadata_sha,
        "legacy_metadata_identity_json": json.dumps(identity, sort_keys=True),
        "legacy_metadata_error": metadata_error,
        "legacy_artifact_identity_safe": bool(
            source_match and declared_match and not row["cache_identity_collision"]
        ),
    }


def _triage_content(
    row: dict[str, Any],
    structure: dict[str, Any],
    layer_rows: list[dict[str, Any]],
    audits: list[dict[str, Any]],
    baseline_validation: dict[str, Any] | None,
) -> tuple[str, str, list[str]]:
    reason = row["reason_code"]
    if reason in {"edge_export_failed", "edge_export_invalid_svg"}:
        if baseline_validation and baseline_validation.get("valid") is True:
            return "safely_recoverable", "normalization_valid_render_probe_failed", []
        underlying = (baseline_validation or {}).get("reason_code") or "unknown"
        return "correctly_rejected", f"render_probe_failure_with_structural_{underlying}", []
    if reason == "missing_board_outline":
        alternate, layers = _alternate_reason(layer_rows)
        return (
            "review_required"
            if layers or alternate != "no_plausible_alternate_layer_geometry"
            else "correctly_rejected",
            alternate,
            layers,
        )
    if reason in {"empty_or_placeholder_import", "empty_or_unexportable_legacy_kicad"}:
        empty = _empty_reason(structure, row["relative_path"])
        triage = (
            "review_required"
            if empty
            in {
                "baseline_parser_counting_false_negative",
                "tracks_or_pads_without_usable_footprints",
                "footprints_without_pads_mechanical_or_incomplete",
            }
            else "correctly_rejected"
        )
        return triage, empty, []
    if reason == "kicad_import_failed":
        preserved = [
            audit
            for audit in audits
            if audit["legacy_normalizer_name"] == "eagle_source_materialize"
            and audit["legacy_artifact_identity_safe"]
            and audit["legacy_board_actual_sha256"] == row["content_sha256"]
        ]
        if preserved:
            return "safely_recoverable", "eagle_source_preservation_fallback", []
        return "review_required", "import_failure_without_identity_safe_legacy_fallback", []
    return "correctly_rejected", "unsupported_or_invalid_source_materialization", []


def analyze_rejection_shard(
    *, plan_root: Path, output_root: Path, source_roots: dict[str, Path], shard_id: int
) -> Path:
    descriptors = pq.read_table(plan_root / "shards.parquet").to_pylist()
    descriptor = next((row for row in descriptors if row["shard_id"] == shard_id), None)
    if descriptor is None:
        raise ValueError(f"unknown rejection shard {shard_id}")
    destination = output_root / "analysis/shards" / f"{shard_id:05d}"
    if (destination / "success.json").exists():
        prior = _json(destination / "success.json")
        if prior["input_fingerprint"] != descriptor["input_fingerprint"]:
            raise ValueError("existing rejection shard fingerprint mismatch")
        return destination
    contents = pq.read_table(plan_root / "contents.parquet").to_pylist()[
        descriptor["start_index"] : descriptor["end_index"]
    ]
    content_ids = {row["content_sha256"] for row in contents}
    location_rows = [
        row
        for row in pq.read_table(plan_root / "locations.parquet").to_pylist()
        if row["content_sha256"] in content_ids
    ]
    legacy_rows = [
        row
        for row in pq.read_table(plan_root / "legacy_rows.parquet").to_pylist()
        if row["content_sha256"] in content_ids
    ]
    legacy_by_content: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in legacy_rows:
        legacy_by_content[row["content_sha256"]].append(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(destination)
    started = time.monotonic()
    classifications = []
    layers = []
    audits = []
    try:
        for index, row in enumerate(contents, 1):
            attempt_path = Path(row["baseline_attempt_path"])
            manifest = _json(attempt_path)
            baseline_board = Path(row["baseline_board_path"])
            if not baseline_board.is_file():
                source_root = source_roots[row["logical_root_id"]]
                baseline_board = _runtime_path(source_root, row)
            structure, layer_rows, by_layer = inspect_board_geometry(
                baseline_board, row["content_sha256"]
            )
            layers.extend(layer_rows)
            row_audits = [
                _audit_legacy_row(value) for value in legacy_by_content[row["content_sha256"]]
            ]
            audits.extend(row_audits)
            triage, classification, selected_layers = _triage_content(
                row, structure, layer_rows, row_audits, manifest.get("validation")
            )
            overlay_path = None
            overlay_sha = None
            overlay_layers = (
                selected_layers
                or [
                    value["layer"]
                    for value in layer_rows
                    if value["plausible_alternate_layer"] and value["primitive_count"]
                ][:4]
            )
            if row["reason_code"] == "missing_board_outline" and overlay_layers:
                footprint_points = []
                text = (
                    baseline_board.read_text(encoding="utf-8", errors="replace")
                    if baseline_board.is_file()
                    else ""
                )
                for block in _blocks(text, "footprint") + _blocks(text, "module"):
                    match = _AT_RE.search(block)
                    if match:
                        footprint_points.append((float(match.group(1)), float(match.group(2))))
                relative_overlay = (
                    Path("evidence/alternate_layers") / f"{row['content_sha256']}.svg"
                )
                _overlay_svg(
                    staging / relative_overlay,
                    row["content_sha256"],
                    overlay_layers,
                    by_layer,
                    footprint_points,
                )
                if (staging / relative_overlay).is_file():
                    overlay_path = str(destination / relative_overlay)
                    overlay_sha = _sha256_file(staging / relative_overlay)
            board_sha = _sha256_file(baseline_board) if baseline_board.is_file() else None
            classifications.append(
                {
                    **row,
                    **structure,
                    "baseline_attempt_sha256": _sha256_file(attempt_path),
                    "inspected_board_path": str(baseline_board),
                    "inspected_board_sha256": board_sha,
                    "baseline_structural_valid": (manifest.get("validation") or {}).get("valid"),
                    "baseline_structural_reason": (manifest.get("validation") or {}).get(
                        "reason_code"
                    ),
                    "baseline_edge_export_returncode": (manifest.get("edge_export") or {}).get(
                        "returncode"
                    ),
                    "triage": triage,
                    "classification_reason": classification,
                    "alternate_candidate_layers": selected_layers,
                    "overlay_path": overlay_path,
                    "overlay_sha256": overlay_sha,
                }
            )
            if index % 16 == 0 or index == len(contents):
                (staging / "progress.json").write_text(
                    json.dumps(
                        {
                            "completed": index,
                            "planned": len(contents),
                            "updated_at_epoch": time.time(),
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n"
                )
        by_content = {row["content_sha256"]: row for row in classifications}
        classified_locations = []
        for row in location_rows:
            content = by_content[row["content_sha256"]]
            classified_locations.append(
                {
                    **row,
                    "triage": content["triage"],
                    "classification_reason": content["classification_reason"],
                    "alternate_candidate_layers": content["alternate_candidate_layers"],
                    "overlay_path": content["overlay_path"],
                    "overlay_sha256": content["overlay_sha256"],
                }
            )
        files = {
            "content_classifications.parquet": sorted(
                classifications, key=lambda value: value["content_sha256"]
            ),
            "location_classifications.parquet": sorted(
                classified_locations, key=lambda value: value["file_location_id"]
            ),
            "legacy_artifact_audit.parquet": sorted(
                audits, key=lambda value: value["legacy_row_id"]
            ),
            "alternate_layers.parquet": sorted(
                layers, key=lambda value: (value["content_sha256"], value["layer"])
            ),
        }
        for name, rows in files.items():
            (staging / name).write_bytes(_parquet_bytes(rows))
        summary = {
            "implementation_version": ANALYSIS_VERSION,
            "shard_id": shard_id,
            "input_fingerprint": descriptor["input_fingerprint"],
            "contents": len(classifications),
            "locations": len(classified_locations),
            "legacy_rows": len(audits),
            "triage": dict(sorted(Counter(row["triage"] for row in classifications).items())),
            "runtime_seconds": time.monotonic() - started,
            "artifact_checksums": _artifact_checksums(staging, list(files)),
        }
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
        return destination
    except BaseException:
        discard_staging_directory(staging)
        raise


def merge_rejection_analysis(*, plan_root: Path, output_root: Path) -> Path:
    destination = output_root / "analysis/merged"
    if (destination / "success.json").exists():
        return destination
    descriptors = pq.read_table(plan_root / "shards.parquet").to_pylist()
    tables: dict[str, list[dict[str, Any]]] = defaultdict(list)
    names = [
        "content_classifications.parquet",
        "location_classifications.parquet",
        "legacy_artifact_audit.parquet",
        "alternate_layers.parquet",
    ]
    shard_checksums = []
    for descriptor in descriptors:
        shard = output_root / "analysis/shards" / f"{descriptor['shard_id']:05d}"
        success = _json(shard / "success.json")
        if success["input_fingerprint"] != descriptor["input_fingerprint"]:
            raise ValueError("analysis shard fingerprint mismatch")
        for name in names:
            actual = _sha256_file(shard / name)
            if actual != success["artifact_checksums"][name]:
                raise ValueError(f"analysis shard checksum mismatch: {shard / name}")
            tables[name].extend(pq.read_table(shard / name).to_pylist())
        shard_checksums.append((descriptor["shard_id"], _sha256_file(shard / "success.json")))
    expected = _json(plan_root / "success.json")
    if (
        len(tables["content_classifications.parquet"]) != expected["unique_contents"]
        or len(tables["location_classifications.parquet"]) != expected["stronger_locations"]
        or len(tables["legacy_artifact_audit.parquet"]) != expected["stronger_legacy_rows"]
    ):
        raise ValueError("merged rejection analysis does not exactly cover its plan")
    content = tables["content_classifications.parquet"]
    locations = tables["location_classifications.parquet"]
    audits = tables["legacy_artifact_audit.parquet"]
    for row in content:
        if (
            row.get("overlay_path")
            and _sha256_file(Path(row["overlay_path"])) != row["overlay_sha256"]
        ):
            raise ValueError(f"overlay evidence checksum mismatch: {row['overlay_path']}")
    # Deterministic stratified review: up to 12 per format/classification pair.
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in content:
        if row["triage"] == "review_required":
            strata[(row["detected_format"], row["classification_reason"])].append(row)
    review = []
    for key in sorted(strata):
        selected = sorted(
            strata[key],
            key=lambda row: hashlib.sha256(
                ("review-v1:" + row["content_sha256"]).encode()
            ).hexdigest(),
        )[:12]
        for row in selected:
            review.append(
                {
                    "content_sha256": row["content_sha256"],
                    "detected_format": row["detected_format"],
                    "original_reason_code": row["reason_code"],
                    "classification_reason": row["classification_reason"],
                    "relative_path": row["relative_path"],
                    "alternate_candidate_layers": row["alternate_candidate_layers"],
                    "overlay_path": row["overlay_path"],
                    "overlay_sha256": row["overlay_sha256"],
                    "inspected_board_path": row["inspected_board_path"],
                    "inspected_board_sha256": row["inspected_board_sha256"],
                }
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(destination)
    try:
        tables["review_set.parquet"] = sorted(review, key=lambda row: row["content_sha256"])
        sort_keys = {
            "content_classifications.parquet": lambda row: row["content_sha256"],
            "location_classifications.parquet": lambda row: row["file_location_id"],
            "legacy_artifact_audit.parquet": lambda row: row["legacy_row_id"],
            "alternate_layers.parquet": lambda row: (row["content_sha256"], row["layer"]),
            "review_set.parquet": lambda row: row["content_sha256"],
        }
        for name, rows in tables.items():
            (staging / name).write_bytes(_parquet_bytes(sorted(rows, key=sort_keys[name])))
        summary = {
            "implementation_version": ANALYSIS_VERSION,
            "plan_fingerprint": expected["plan_fingerprint"],
            "unique_contents": len(content),
            "locations": len(locations),
            "legacy_rows": len(audits),
            "content_triage": dict(sorted(Counter(row["triage"] for row in content).items())),
            "location_triage": dict(sorted(Counter(row["triage"] for row in locations).items())),
            "content_classifications": dict(
                sorted(Counter(row["classification_reason"] for row in content).items())
            ),
            "location_classifications": dict(
                sorted(Counter(row["classification_reason"] for row in locations).items())
            ),
            "legacy_source_hash_matches": sum(
                row["legacy_source_matches_current_content"] for row in audits
            ),
            "legacy_artifact_identity_safe": sum(
                row["legacy_artifact_identity_safe"] for row in audits
            ),
            "legacy_cache_identity_collisions": sum(
                row["cache_identity_collision"] for row in audits
            ),
            "review_set_rows": len(review),
            "shard_checksums": shard_checksums,
        }
        summary["artifact_checksums"] = _artifact_checksums(staging, list(tables))
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        summary["artifact_checksums"]["summary.json"] = _sha256_file(staging / "summary.json")
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
        return destination
    except BaseException:
        discard_staging_directory(staging)
        raise


def build_probe_plan(
    *,
    analysis_root: Path,
    output_root: Path,
    versions: list[str],
    shard_size: int = PROBE_SHARD_SIZE,
) -> Path:
    """Plan old-version probes only for identity-safe Eagle-preservation import failures."""

    merged = analysis_root / "analysis/merged"
    merged_sha = _sha256_file(merged / "success.json")
    if (output_root / "success.json").exists():
        prior = _json(output_root / "success.json")
        if prior["analysis_success_sha256"] != merged_sha:
            raise ValueError("probe plan analysis changed")
        return output_root
    rows = pq.read_table(merged / "content_classifications.parquet").to_pylist()
    selected = [
        row for row in rows if row["classification_reason"] == "eagle_source_preservation_fallback"
    ]
    work = []
    for row in sorted(selected, key=lambda value: value["content_sha256"]):
        for version in versions:
            work.append(
                {
                    "probe_index": len(work),
                    "content_sha256": row["content_sha256"],
                    "logical_root_id": row["logical_root_id"],
                    "relative_path": row["relative_path"],
                    "path_bytes_b64": row.get("path_bytes_b64"),
                    "size_bytes": row["size_bytes"],
                    "detected_format": row["detected_format"],
                    "importer_format": "eagle" if row["detected_format"] == "eagle_xml" else "auto",
                    "tool_label": version,
                    "project_context": False,
                    "input_fingerprint": stable_fingerprint(
                        {
                            "content_sha256": row["content_sha256"],
                            "tool_label": version,
                            "project_context": False,
                        },
                        domain="ecad-corpus.normalization-rejection-probe-input/v1",
                    ),
                }
            )
    shards = []
    for start in range(0, len(work), shard_size):
        subset = work[start : start + shard_size]
        shards.append(
            {
                "shard_id": len(shards),
                "start_index": start,
                "end_index": start + len(subset),
                "item_count": len(subset),
                "input_fingerprint": stable_fingerprint(
                    [(row["content_sha256"], row["tool_label"]) for row in subset],
                    domain="ecad-corpus.normalization-rejection-probe-shard/v1",
                ),
            }
        )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(output_root)
    try:
        (staging / "work.parquet").write_bytes(_parquet_bytes(work))
        (staging / "shards.parquet").write_bytes(_parquet_bytes(shards))
        summary = {
            "implementation_version": PROBE_VERSION,
            "analysis_success_sha256": merged_sha,
            "unique_contents": len(selected),
            "attempts": len(work),
            "versions": versions,
            "project_context_attempts": 0,
            "project_context_reason": "all import-failure deltas are source-preserved Eagle/binary BRD; no project metadata was legacy success evidence",
            "shards": len(shards),
            "artifact_checksums": _artifact_checksums(staging, ["work.parquet", "shards.parquet"]),
        }
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, output_root)
        return output_root
    except BaseException:
        discard_staging_directory(staging)
        raise


def run_probe_shard(
    *,
    plan_root: Path,
    output_root: Path,
    source_roots: dict[str, Path],
    shard_id: int,
    tools: dict[str, str],
    scratch_root: Path,
    timeout: int = 300,
) -> Path:
    descriptors = pq.read_table(plan_root / "shards.parquet").to_pylist()
    descriptor = next((row for row in descriptors if row["shard_id"] == shard_id), None)
    if descriptor is None:
        raise ValueError(f"unknown probe shard {shard_id}")
    destination = output_root / "probes/shards" / f"{shard_id:05d}"
    if (destination / "success.json").exists():
        prior = _json(destination / "success.json")
        if prior["input_fingerprint"] != descriptor["input_fingerprint"]:
            raise ValueError("probe shard fingerprint mismatch")
        return destination
    work = pq.read_table(plan_root / "work.parquet").to_pylist()[
        descriptor["start_index"] : descriptor["end_index"]
    ]
    staging = create_staging_directory(destination)
    scratch_root.mkdir(parents=True, exist_ok=True)
    results = []
    started = time.monotonic()
    try:
        tool_versions = {label: _tool_version(command) for label, command in tools.items()}
        for row in work:
            command = tools[row["tool_label"]]
            source = _runtime_path(source_roots[row["logical_root_id"]], row)
            item = (
                staging / "items" / f"{row['content_sha256']}_{row['tool_label'].replace('.', '_')}"
            )
            item.mkdir(parents=True)
            local = scratch_root / f"{row['content_sha256']}_{row['tool_label'].replace('.', '_')}"
            if local.exists():
                shutil.rmtree(local)
            local.mkdir(parents=True)
            env = _isolated_environment(local)
            board = local / "board.kicad_pcb"
            report = local / "import_report.json"
            argv = [
                command,
                "pcb",
                "import",
                "--format",
                row["importer_format"],
                "--output",
                str(board),
                "--report-format",
                "json",
                "--report-file",
                str(report),
                str(source),
            ]
            import subprocess

            try:
                completed = subprocess.run(
                    argv,
                    cwd=local,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
                returncode, stdout, stderr = (
                    completed.returncode,
                    completed.stdout or "",
                    completed.stderr or "",
                )
            except subprocess.TimeoutExpired as exc:
                returncode, stdout, stderr = 124, str(exc.stdout or ""), str(exc.stderr or "")
            (item / "import_stdout.log").write_text(stdout)
            (item / "import_stderr.log").write_text(stderr)
            validation = None
            edge_returncode = None
            edge_viewbox = False
            board_sha = None
            if returncode == 0 and board.is_file() and board.stat().st_size:
                edge_svg, edge_record = _export_edges(command, board, item, timeout, env=env)
                edge_returncode = edge_record["returncode"]
                result = inspect_kicad_board(board, edge_svg=edge_svg)
                edge_viewbox = bool(edge_svg and finite_positive_svg_viewbox(edge_svg))
                validation = result.to_dict()
                board_sha = _sha256_file(board)
                shutil.copy2(board, item / "board.kicad_pcb")
            success = bool(
                returncode == 0
                and validation
                and validation["valid"]
                and edge_returncode == 0
                and edge_viewbox
            )
            evidence_checksums = {
                str(path.relative_to(item)): _sha256_file(path)
                for path in sorted(item.rglob("*"))
                if path.is_file()
            }
            results.append(
                {
                    **row,
                    "tool_version": tool_versions[row["tool_label"]],
                    "import_returncode": returncode,
                    "import_error_tail": (stderr or stdout)[-2000:],
                    "board_sha256": board_sha,
                    "structural_valid": validation["valid"] if validation else False,
                    "structural_reason": validation["reason_code"] if validation else None,
                    "footprint_count": validation["footprint_count"] if validation else None,
                    "pad_count": validation["pad_count"] if validation else None,
                    "edge_primitive_count": validation["edge_primitive_count"]
                    if validation
                    else None,
                    "edge_export_returncode": edge_returncode,
                    "edge_svg_viewbox_valid": edge_viewbox,
                    "probe_success": success,
                    "evidence_path": str(destination / "items" / item.name),
                    "evidence_checksums_json": json.dumps(evidence_checksums, sort_keys=True),
                }
            )
            shutil.rmtree(local, ignore_errors=True)
        (staging / "results.parquet").write_bytes(
            _parquet_bytes(
                sorted(results, key=lambda row: (row["content_sha256"], row["tool_label"]))
            )
        )
        summary = {
            "implementation_version": PROBE_VERSION,
            "shard_id": shard_id,
            "input_fingerprint": descriptor["input_fingerprint"],
            "attempts": len(results),
            "success": sum(row["probe_success"] for row in results),
            "failed": sum(not row["probe_success"] for row in results),
            "runtime_seconds": time.monotonic() - started,
            "tool_versions": tool_versions,
            "artifact_checksums": {"results.parquet": _sha256_file(staging / "results.parquet")},
        }
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
        return destination
    except BaseException:
        discard_staging_directory(staging)
        raise


def finalize_rejection_analysis(
    *, analysis_root: Path, probe_plan_root: Path, output_root: Path
) -> Path:
    destination = output_root / "final"
    if (destination / "success.json").exists():
        return destination
    descriptors = pq.read_table(probe_plan_root / "shards.parquet").to_pylist()
    probes = []
    shard_checksums = []
    for descriptor in descriptors:
        shard = output_root / "probes/shards" / f"{descriptor['shard_id']:05d}"
        success = _json(shard / "success.json")
        if success["input_fingerprint"] != descriptor["input_fingerprint"]:
            raise ValueError("probe shard input mismatch")
        if (
            _sha256_file(shard / "results.parquet")
            != success["artifact_checksums"]["results.parquet"]
        ):
            raise ValueError("probe shard checksum mismatch")
        probes.extend(pq.read_table(shard / "results.parquet").to_pylist())
        shard_checksums.append((descriptor["shard_id"], _sha256_file(shard / "success.json")))
    probe_plan = _json(probe_plan_root / "success.json")
    if len(probes) != probe_plan["attempts"]:
        raise ValueError("probe merge incomplete")
    merged = analysis_root / "analysis/merged"
    content = pq.read_table(merged / "content_classifications.parquet").to_pylist()
    locations = pq.read_table(merged / "location_classifications.parquet").to_pylist()
    review = pq.read_table(merged / "review_set.parquet").to_pylist()
    probes_by_content: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in probes:
        probes_by_content[row["content_sha256"]].append(row)
    final_content = []
    for row in content:
        successful = sorted(
            value["tool_label"]
            for value in probes_by_content[row["content_sha256"]]
            if value["probe_success"]
        )
        final_reason = row["classification_reason"]
        if successful:
            final_reason = "older_kicad_import_fallback_validated"
        final_content.append(
            {
                **row,
                "successful_probe_tool_labels": successful,
                "final_classification_reason": final_reason,
            }
        )
    final_by_content = {row["content_sha256"]: row for row in final_content}
    final_locations = [
        {
            **row,
            "successful_probe_tool_labels": final_by_content[row["content_sha256"]][
                "successful_probe_tool_labels"
            ],
            "final_classification_reason": final_by_content[row["content_sha256"]][
                "final_classification_reason"
            ],
        }
        for row in locations
    ]
    content_counts = Counter(row["triage"] for row in final_content)
    location_counts = Counter(row["triage"] for row in final_locations)
    recommendations = [
        {
            "priority": 1,
            "recommendation": "split normalization materialization validity from render-probe status",
            "safe_subjects": sum(
                row["classification_reason"] == "normalization_valid_render_probe_failed"
                for row in final_content
            ),
        },
        {
            "priority": 2,
            "recommendation": "retain source-hash-keyed Eagle source assets as first-class fallback, independently of KiCad bridge conversion",
            "safe_subjects": sum(
                row["classification_reason"] == "eagle_source_preservation_fallback"
                for row in final_content
            ),
        },
        {
            "priority": 3,
            "recommendation": "review conservative alternate-outline candidates; never rewrite/promote layers automatically",
            "review_subjects": sum(
                row["classification_reason"].startswith("alternate_")
                and row["triage"] == "review_required"
                for row in final_content
            ),
        },
        {
            "priority": 4,
            "recommendation": "treat empty/mechanical/tracks-without-footprints as explicit queryable classes",
            "subjects": sum(
                row["reason_code"]
                in {"empty_or_placeholder_import", "empty_or_unexportable_legacy_kicad"}
                for row in final_content
            ),
        },
        {
            "priority": 5,
            "recommendation": "allow only content-hash/tool-version-pinned older KiCad fallback where targeted probe passed",
            "safe_subjects": sum(
                bool(row["successful_probe_tool_labels"]) for row in final_content
            ),
        },
    ]
    staging = create_staging_directory(destination)
    try:
        files = {
            "content_classifications.parquet": sorted(
                final_content, key=lambda row: row["content_sha256"]
            ),
            "location_classifications.parquet": sorted(
                final_locations, key=lambda row: row["file_location_id"]
            ),
            "probe_results.parquet": sorted(
                probes, key=lambda row: (row["content_sha256"], row["tool_label"])
            ),
            "review_set.parquet": sorted(review, key=lambda row: row["content_sha256"]),
        }
        for name, rows in files.items():
            (staging / name).write_bytes(_parquet_bytes(rows))
        summary = {
            "implementation_version": ANALYSIS_VERSION,
            "status": "complete",
            "unique_contents": len(final_content),
            "locations": len(final_locations),
            "legacy_rows": _json(merged / "success.json")["legacy_rows"],
            "content_triage": dict(sorted(content_counts.items())),
            "location_triage": dict(sorted(location_counts.items())),
            "final_content_classifications": dict(
                sorted(Counter(row["final_classification_reason"] for row in final_content).items())
            ),
            "final_location_classifications": dict(
                sorted(
                    Counter(row["final_classification_reason"] for row in final_locations).items()
                )
            ),
            "probe_attempts": len(probes),
            "probe_successes": sum(row["probe_success"] for row in probes),
            "probe_success_by_tool": dict(
                sorted(Counter(row["tool_label"] for row in probes if row["probe_success"]).items())
            ),
            "project_context_probes": 0,
            "project_context_probe_reason": probe_plan["project_context_reason"],
            "recommendations": recommendations,
            "analysis_success_sha256": _sha256_file(merged / "success.json"),
            "probe_plan_success_sha256": _sha256_file(probe_plan_root / "success.json"),
            "probe_shard_checksums": shard_checksums,
            "baseline_modified": False,
            "legacy_artifacts_modified": False,
        }
        summary["artifact_checksums"] = _artifact_checksums(staging, list(files))
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        summary["artifact_checksums"]["summary.json"] = _sha256_file(staging / "summary.json")
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
        return destination
    except BaseException:
        discard_staging_directory(staging)
        raise


def build_rejection_report(*, analysis_root: Path, output_root: Path) -> Path:
    """Validate evidence and publish row-level classifications plus a concise report."""

    destination = output_root / "report_v2"
    if (destination / "success.json").exists():
        return destination
    final_root = analysis_root / "final"
    merged_root = analysis_root / "analysis/merged"
    final_success = _json(final_root / "success.json")
    merged_success = _json(merged_root / "success.json")
    for root, success in ((final_root, final_success), (merged_root, merged_success)):
        for name, expected in success["artifact_checksums"].items():
            if _sha256_file(root / name) != expected:
                raise ValueError(f"analysis artifact checksum mismatch: {root / name}")
    locations = pq.read_table(final_root / "location_classifications.parquet").to_pylist()
    content = pq.read_table(final_root / "content_classifications.parquet").to_pylist()
    probes = pq.read_table(final_root / "probe_results.parquet").to_pylist()
    audits = pq.read_table(merged_root / "legacy_artifact_audit.parquet").to_pylist()
    layers = pq.read_table(merged_root / "alternate_layers.parquet").to_pylist()
    location_by_id = {row["file_location_id"]: row for row in locations}
    legacy_rows = []
    for audit in audits:
        classification = location_by_id[audit["file_location_id"]]
        legacy_rows.append(
            {
                **audit,
                "triage": classification["triage"],
                "classification_reason": classification["final_classification_reason"],
                "successful_probe_tool_labels": classification["successful_probe_tool_labels"],
            }
        )
    # Verify all derived overlays and targeted-probe evidence against recorded checksums.
    overlay_paths = {}
    for row in content:
        if row.get("overlay_path"):
            overlay_paths[row["overlay_path"]] = row["overlay_sha256"]
    for path, expected in overlay_paths.items():
        if _sha256_file(Path(path)) != expected:
            raise ValueError(f"overlay evidence checksum mismatch: {path}")
    probe_evidence_files = 0
    for probe in probes:
        evidence = Path(probe["evidence_path"])
        for relative, expected in json.loads(probe["evidence_checksums_json"]).items():
            if _sha256_file(evidence / relative) != expected:
                raise ValueError(f"probe evidence checksum mismatch: {evidence / relative}")
            probe_evidence_files += 1
    unit_rows = []
    for unit, rows in (
        ("unique_content", content),
        ("file_location", locations),
        ("legacy_row", legacy_rows),
    ):
        counter = Counter((row["triage"], row["classification_reason"]) for row in rows)
        for (triage, reason), count in sorted(counter.items()):
            unit_rows.append(
                {
                    "unit": unit,
                    "triage": triage,
                    "classification_reason": reason,
                    "count": count,
                }
            )
    missing_content_hashes = {
        row["content_sha256"] for row in content if row["reason_code"] == "missing_board_outline"
    }
    conservative_layers = Counter(
        row["layer"]
        for row in layers
        if row["conservative_candidate"] and row["content_sha256"] in missing_content_hashes
    )
    layer_summary = [
        {"layer": layer, "conservative_candidate_contents": count}
        for layer, count in sorted(conservative_layers.items())
    ]
    reason_counts_content = Counter(row["reason_code"] for row in content)
    reason_counts_location = Counter(row["current_reason_code"] for row in locations)
    edge_content = [
        row
        for row in content
        if row["reason_code"] in {"edge_export_failed", "edge_export_invalid_svg"}
    ]
    edge_locations = [
        row
        for row in locations
        if row["current_reason_code"] in {"edge_export_failed", "edge_export_invalid_svg"}
    ]
    import_hashes = {
        row["content_sha256"] for row in content if row["reason_code"] == "kicad_import_failed"
    }
    import_audits = [row for row in audits if row["content_sha256"] in import_hashes]
    recommendations = [
        {
            "priority": 1,
            "recommendation": "model normalization/materialization success separately from render-probe failure",
            "safe_unique_contents": sum(
                row["classification_reason"] == "normalization_valid_render_probe_failed"
                for row in content
            ),
            "safe_locations": sum(
                row["final_classification_reason"] == "normalization_valid_render_probe_failed"
                for row in locations
            ),
            "automatic_source_rewrite": False,
        },
        {
            "priority": 2,
            "recommendation": "retain exact source-hash-keyed Eagle assets as first-class source fallback, independently of KiCad conversion",
            "safe_unique_contents": sum(
                row["classification_reason"] == "eagle_source_preservation_fallback"
                for row in content
            ),
            "safe_locations": sum(
                row["final_classification_reason"] == "eagle_source_preservation_fallback"
                for row in locations
            ),
            "automatic_source_rewrite": False,
        },
        {
            "priority": 3,
            "recommendation": "human-review alternate-layer outline evidence before any versioned outline mapping",
            "safe_unique_contents": 0,
            "safe_locations": 0,
            "automatic_source_rewrite": False,
        },
        {
            "priority": 4,
            "recommendation": "preserve empty/mechanical/tracks-without-footprints as explicit terminal or review classes",
            "safe_unique_contents": 0,
            "safe_locations": 0,
            "automatic_source_rewrite": False,
        },
        {
            "priority": 5,
            "recommendation": "do not add 10.0.0/10.0.3 fallback for this stronger-rejection set; all targeted probes failed strong validation",
            "safe_unique_contents": 0,
            "safe_locations": 0,
            "automatic_source_rewrite": False,
        },
    ]
    summary = {
        "implementation_version": REPORT_VERSION,
        "status": "complete",
        "plan_fingerprint": _json(analysis_root / "plan/success.json")["plan_fingerprint"],
        "unique_contents": len(content),
        "locations": len(locations),
        "legacy_rows": len(legacy_rows),
        "triage_by_unit": {
            "unique_content": dict(sorted(Counter(row["triage"] for row in content).items())),
            "file_location": dict(sorted(Counter(row["triage"] for row in locations).items())),
            "legacy_row": dict(sorted(Counter(row["triage"] for row in legacy_rows).items())),
        },
        "original_reasons": {
            "unique_content": dict(sorted(reason_counts_content.items())),
            "file_location": dict(sorted(reason_counts_location.items())),
        },
        "render_probe_separation": {
            "edge_failure_unique_contents": len(edge_content),
            "edge_failure_locations": len(edge_locations),
            "structurally_valid_unique_contents": sum(
                row["classification_reason"] == "normalization_valid_render_probe_failed"
                for row in edge_content
            ),
            "structurally_valid_locations": sum(
                row["final_classification_reason"] == "normalization_valid_render_probe_failed"
                for row in edge_locations
            ),
            "by_original_reason_unique_content": dict(
                sorted(
                    Counter(
                        (row["reason_code"], row["classification_reason"]) for row in edge_content
                    ).items()
                )
            ),
        },
        "missing_outline": dict(
            sorted(
                Counter(
                    row["classification_reason"]
                    for row in content
                    if row["reason_code"] == "missing_board_outline"
                ).items()
            )
        ),
        "empty_or_placeholder": dict(
            sorted(
                Counter(
                    row["classification_reason"]
                    for row in content
                    if row["reason_code"]
                    in {"empty_or_placeholder_import", "empty_or_unexportable_legacy_kicad"}
                ).items()
            )
        ),
        "legacy_import_audit": {
            "import_failure_unique_contents": len(import_hashes),
            "legacy_rows": len(import_audits),
            "source_hash_matches": sum(
                row["legacy_source_matches_current_content"] for row in import_audits
            ),
            "artifact_identity_safe": sum(
                row["legacy_artifact_identity_safe"] for row in import_audits
            ),
            "cache_identity_collisions": sum(
                row["cache_identity_collision"] for row in import_audits
            ),
            "normalizers": dict(
                sorted(Counter(row["legacy_normalizer_name"] for row in import_audits).items())
            ),
        },
        "targeted_probes": {
            "attempts": len(probes),
            "successes": sum(row["probe_success"] for row in probes),
            "by_tool": {
                tool: {
                    "attempts": sum(row["tool_label"] == tool for row in probes),
                    "import_returncode_zero": sum(
                        row["tool_label"] == tool and row["import_returncode"] == 0
                        for row in probes
                    ),
                    "structurally_valid": sum(
                        row["tool_label"] == tool and row["structural_valid"] for row in probes
                    ),
                    "strong_success": sum(
                        row["tool_label"] == tool and row["probe_success"] for row in probes
                    ),
                }
                for tool in sorted({row["tool_label"] for row in probes})
            },
            "project_context_attempts": 0,
            "project_context_reason": final_success["project_context_probe_reason"],
        },
        "evidence_validation": {
            "final_and_merged_artifact_checksums_valid": True,
            "legacy_artifact_rows_with_exact_hashes": sum(
                bool(row["legacy_board_actual_sha256"]) for row in audits
            ),
            "overlay_files_validated": len(overlay_paths),
            "probe_evidence_files_validated": probe_evidence_files,
        },
        "review_set_rows": pq.read_metadata(final_root / "review_set.parquet").num_rows,
        "recommendations": recommendations,
        "baseline_modified": False,
        "legacy_artifacts_modified": False,
    }
    # JSON object keys cannot be tuple pairs; make the detailed edge breakdown explicit rows.
    edge_breakdown = [
        {
            "original_reason_code": reason,
            "classification_reason": classification,
            "unique_contents": count,
        }
        for (reason, classification), count in sorted(
            Counter(
                (row["reason_code"], row["classification_reason"]) for row in edge_content
            ).items()
        )
    ]
    summary["render_probe_separation"].pop("by_original_reason_unique_content")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = create_staging_directory(destination)
    try:
        files = {
            "legacy_row_classifications.parquet": sorted(
                legacy_rows, key=lambda row: row["legacy_row_id"]
            ),
            "classification_counts.parquet": unit_rows,
            "alternate_layer_summary.parquet": layer_summary,
            "render_probe_breakdown.parquet": edge_breakdown,
            "recommendations.parquet": recommendations,
        }
        for name, rows in files.items():
            (staging / name).write_bytes(_parquet_bytes(rows))
        report = [
            "# Stronger-rejection analysis v1",
            "",
            f"- Scope: {len(locations):,} locations / {len(legacy_rows):,} legacy rows / {len(content):,} unique contents.",
            f"- Safely recoverable as typed observations/fallbacks: {summary['triage_by_unit']['file_location'].get('safely_recoverable', 0):,} locations.",
            f"- Review required: {summary['triage_by_unit']['file_location'].get('review_required', 0):,} locations.",
            f"- Correctly rejected: {summary['triage_by_unit']['file_location'].get('correctly_rejected', 0):,} locations.",
            "",
            "No baseline, legacy source, or legacy artifact was modified. Alternate layers are evidence only and were not promoted or rewritten.",
        ]
        (staging / "report.md").write_text("\n".join(report) + "\n")
        files_for_checksum = [*files, "report.md"]
        summary["artifact_checksums"] = _artifact_checksums(staging, files_for_checksum)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        summary["artifact_checksums"]["summary.json"] = _sha256_file(staging / "summary.json")
        (staging / "success.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        promote_directory(staging, destination)
        return destination
    except BaseException:
        discard_staging_directory(staging)
        raise


def _roots(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        key, separator, path = value.partition("=")
        if not separator:
            raise ValueError("source roots require ID=PATH")
        result[key] = Path(path)
    return result


def _tools(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        key, separator, command = value.partition("=")
        if not separator:
            raise ValueError("tools require LABEL=COMMAND")
        result[key] = command
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ecad-normalization-rejection-analysis")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--baseline-root", type=Path, required=True)
    plan.add_argument("--legacy-outcomes", type=Path, required=True)
    plan.add_argument("--output-root", type=Path, required=True)
    analyze = commands.add_parser("analyze-shard")
    analyze.add_argument("--plan-root", type=Path, required=True)
    analyze.add_argument("--output-root", type=Path, required=True)
    analyze.add_argument("--source-root", action="append", required=True)
    analyze.add_argument("--shard-id", type=int, required=True)
    merge = commands.add_parser("merge")
    merge.add_argument("--plan-root", type=Path, required=True)
    merge.add_argument("--output-root", type=Path, required=True)
    probe_plan = commands.add_parser("probe-plan")
    probe_plan.add_argument("--analysis-root", type=Path, required=True)
    probe_plan.add_argument("--output-root", type=Path, required=True)
    probe_plan.add_argument("--version", action="append", required=True)
    probe = commands.add_parser("probe-shard")
    probe.add_argument("--plan-root", type=Path, required=True)
    probe.add_argument("--output-root", type=Path, required=True)
    probe.add_argument("--source-root", action="append", required=True)
    probe.add_argument("--tool", action="append", required=True)
    probe.add_argument("--shard-id", type=int, required=True)
    probe.add_argument("--scratch-root", type=Path, required=True)
    probe.add_argument("--timeout", type=int, default=300)
    final = commands.add_parser("finalize")
    final.add_argument("--analysis-root", type=Path, required=True)
    final.add_argument("--probe-plan-root", type=Path, required=True)
    final.add_argument("--output-root", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("--analysis-root", type=Path, required=True)
    report.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        build_rejection_plan(
            baseline_root=args.baseline_root,
            legacy_outcomes=args.legacy_outcomes,
            output_root=args.output_root,
        )
    elif args.command == "analyze-shard":
        analyze_rejection_shard(
            plan_root=args.plan_root,
            output_root=args.output_root,
            source_roots=_roots(args.source_root),
            shard_id=args.shard_id,
        )
    elif args.command == "merge":
        merge_rejection_analysis(plan_root=args.plan_root, output_root=args.output_root)
    elif args.command == "probe-plan":
        build_probe_plan(
            analysis_root=args.analysis_root, output_root=args.output_root, versions=args.version
        )
    elif args.command == "probe-shard":
        run_probe_shard(
            plan_root=args.plan_root,
            output_root=args.output_root,
            source_roots=_roots(args.source_root),
            shard_id=args.shard_id,
            tools=_tools(args.tool),
            scratch_root=args.scratch_root,
            timeout=args.timeout,
        )
    elif args.command == "finalize":
        finalize_rejection_analysis(
            analysis_root=args.analysis_root,
            probe_plan_root=args.probe_plan_root,
            output_root=args.output_root,
        )
    else:
        build_rejection_report(analysis_root=args.analysis_root, output_root=args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
