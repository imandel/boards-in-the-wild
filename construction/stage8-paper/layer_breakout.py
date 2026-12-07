#!/usr/bin/env python3
"""Layer-breakout figure for accepted mappings, from the canonical Stage 8 product only.

Validates the per-mapping transform bundle: every panel is board-millimetre geometry parsed
from the exact normalized board, carried into the photo by the bundle's ``board_to_photo``
matrix (matcher frame, EXIF applied). Panels: photograph, board outline (Edge.Cuts), copper
(tracks, arcs, filled zones on the mapped side), pads, vias, projected component regions
(nominal COCO instance polygons, which went through the same matrix).

Inputs are read by exact path with SHA-256 checks: the normalized board and render metadata
from the plan work item, the photo from the accepted-mapping row (catalog-bound path).

Usage: layer_breakout.py --coco DIR --merge DIR --accepted PARQUET --relation ID [...]
        --output DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from ecad_corpus.stage8.geometry import blocks, copper_layer_aliases

_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_PT = re.compile(rf"\((start|end|mid|center|at)\s+({_NUM})\s+({_NUM})")
_XY = re.compile(rf"\(xy\s+({_NUM})\s+({_NUM})")
_WIDTH = re.compile(rf"\((?:width|thickness)\s+({_NUM})")
_LAYER = re.compile(r'\(layer\s+"?([^"\s)]+)"?')
_SIZE = re.compile(rf"\(size\s+({_NUM})")
_DRILL = re.compile(rf"\(drill\s+({_NUM})")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def arc_points(start, mid, end, steps=24):
    ax, ay = start
    bx, by = mid
    cx, cy = end
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return [start, end]
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    r = math.dist((ux, uy), start)
    a0, a1, a2 = (math.atan2(p[1] - uy, p[0] - ux) for p in (start, mid, end))
    ccw = (a1 - a0) % (2 * math.pi) < (a2 - a0) % (2 * math.pi)
    sweep = (a2 - a0) % (2 * math.pi) if ccw else -((a0 - a2) % (2 * math.pi))
    return [(ux + r * math.cos(a0 + sweep * i / steps), uy + r * math.sin(a0 + sweep * i / steps)) for i in range(steps + 1)]


def outline(text):
    polylines = []
    for kind in ("gr_line", "gr_arc", "gr_rect", "gr_circle", "gr_poly"):
        for block in blocks(text, kind):
            layer = _LAYER.search(block)
            if not layer or layer[1] != "Edge.Cuts":
                continue
            named = {m[1]: (float(m[2]), float(m[3])) for m in _PT.finditer(block)}
            if kind == "gr_line":
                polylines.append([named["start"], named["end"]])
            elif kind == "gr_arc" and "mid" in named:
                polylines.append(arc_points(named["start"], named["mid"], named["end"]))
            elif kind == "gr_rect":
                (x0, y0), (x1, y1) = named["start"], named["end"]
                polylines.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
            elif kind == "gr_circle":
                c, e = named["center"], named["end"]
                r = math.dist(c, e)
                polylines.append([(c[0] + r * math.cos(t / 32 * 2 * math.pi), c[1] + r * math.sin(t / 32 * 2 * math.pi)) for t in range(33)])
            elif kind == "gr_poly":
                pts = [(float(m[1]), float(m[2])) for m in _XY.finditer(block)]
                polylines.append(pts + pts[:1])
    return polylines


def copper(text, layer_name, aliases):
    lines, polygons = [], []
    for kind in ("segment", "arc"):
        for block in blocks(text, kind):
            layer = _LAYER.search(block)
            if not layer or aliases.get(layer[1], layer[1]) != layer_name:
                continue
            named = {m[1]: (float(m[2]), float(m[3])) for m in _PT.finditer(block)}
            width = float(_WIDTH.search(block)[1]) if _WIDTH.search(block) else 0.2
            pts = [named["start"], named["end"]] if kind == "segment" else arc_points(named["start"], named["mid"], named["end"])
            lines.append((pts, width))
    for zone in blocks(text, "zone"):
        for filled in blocks(zone, "filled_polygon"):
            layer = _LAYER.search(filled)
            if layer and aliases.get(layer[1], layer[1]) == layer_name:
                polygons.append([(float(m[1]), float(m[2])) for m in _XY.finditer(filled)])
    return lines, polygons


def vias(text):
    result = []
    for block in blocks(text, "via"):
        at = _PT.search(block)
        size = _SIZE.search(block)
        if at and size:
            result.append(((float(at[2]), float(at[3])), float(size[1]) / 2, float(_DRILL.search(block)[1]) / 2 if _DRILL.search(block) else 0))
    return result


def project(matrix, points):
    array = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(array, np.asarray(matrix, dtype=np.float64)).reshape(-1, 2)


def mm_scale(matrix, point):
    a = project(matrix, [point, (point[0] + 1, point[1])])
    return float(np.linalg.norm(a[1] - a[0]))


def render(args, relation_id, bundle_row, work, accepted_row, annotations, geometries):
    board_path = Path(work["normalized_board_path"])
    board = board_path.read_bytes()
    if sha(board) != work["normalized_sha256"]:
        raise ValueError("board sha mismatch")
    photo_path = Path(accepted_row["photo_path"])
    photo_bytes = photo_path.read_bytes()
    if sha(photo_bytes) != bundle_row["photo_sha256"]:
        raise ValueError("photo sha mismatch")
    photo = cv2.imdecode(np.frombuffer(photo_bytes, np.uint8), cv2.IMREAD_COLOR)
    if (photo.shape[1], photo.shape[0]) != (bundle_row["photo_width"], bundle_row["photo_height"]):
        raise ValueError("photo frame mismatch")
    text = board.decode("utf-8", errors="surrogateescape")
    matrix = json.loads(bundle_row["board_to_photo_matrix_json"])
    side = bundle_row["side"]
    aliases = copper_layer_aliases(text)
    base = (photo.astype(np.float32) * 0.45).astype(np.uint8)
    thick = max(1, int(round(min(photo.shape[:2]) / 500)))
    panels = {"photo": photo.copy()}

    panel = base.copy()
    for line in outline(text):
        cv2.polylines(panel, [project(matrix, line).round().astype(np.int32)], False, (0, 255, 255), thick * 2, cv2.LINE_AA)
    panels["outline"] = panel

    panel = base.copy()
    lines, polygons = copper(text, f"{side}.Cu", aliases)
    overlay = panel.copy()
    for polygon in polygons:
        cv2.fillPoly(overlay, [project(matrix, polygon).round().astype(np.int32)], (40, 120, 255))
    panel = cv2.addWeighted(overlay, 0.45, panel, 0.55, 0)
    for pts, width in lines:
        w = max(1, int(round(width * mm_scale(matrix, pts[0]))))
        cv2.polylines(panel, [project(matrix, pts).round().astype(np.int32)], False, (60, 160, 255), w, cv2.LINE_AA)
    panels["copper"] = panel

    panel = base.copy()
    for row in geometries:
        cv2.fillPoly(panel, [project(matrix, json.loads(row["polygon_mm_json"])).round().astype(np.int32)], (80, 220, 80))
    panels["pads"] = panel

    panel = base.copy()
    for center, radius, drill in vias(text):
        c = project(matrix, [center])[0]
        s = mm_scale(matrix, center)
        cv2.circle(panel, (int(round(c[0])), int(round(c[1]))), max(1, int(round(radius * s))), (255, 120, 255), -1, cv2.LINE_AA)
        if drill:
            cv2.circle(panel, (int(round(c[0])), int(round(c[1]))), max(1, int(round(drill * s))), (40, 0, 40), -1, cv2.LINE_AA)
    panels["vias"] = panel

    panel = base.copy()
    palette = {}
    for row in annotations:
        category = row["category"]
        color = palette.setdefault(category, tuple(int(v) for v in np.random.default_rng(abs(hash(category)) % 2**32).integers(80, 255, 3)))
        cv2.polylines(panel, [np.asarray(json.loads(row["segmentation_json"])).round().astype(np.int32)], True, color, thick, cv2.LINE_AA)
    panels["components"] = panel

    out = args.output / relation_id
    out.mkdir(parents=True, exist_ok=True)
    for name, image in panels.items():
        cv2.imwrite(str(out / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    height = 360
    tiles = [cv2.resize(image, (int(image.shape[1] * height / image.shape[0]), height)) for image in panels.values()]
    for tile, name in zip(tiles, panels):
        cv2.putText(tile, name, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / "breakout.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {
        "relation_id": relation_id,
        "annotations": len(annotations),
        "pads": len(geometries),
        "tracks": len(lines),
        "zones": len(polygons),
        "vias": len(vias(text)),
        "outline_primitives": len(outline(text)),
        "transform_route": bundle_row["transform_route"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--merge", type=Path, required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--relation", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = {r["relation_id"]: r for r in pq.read_table(args.coco / "transform_bundle.parquet").to_pylist()}
    work = {r["relation_id"]: r for r in pq.read_table(args.merge / "work_items.parquet").to_pylist()}
    accepted = {r["relation_id"]: r for r in pq.read_table(args.accepted, columns=["relation_id", "photo_path"]).to_pylist()}
    annotations = [r for r in pq.read_table(args.coco / "annotations.parquet").to_pylist() if r["relation_id"] in args.relation]
    occupancy = {
        (r["relation_id"], r["component_id"])
        for r in pq.read_table(args.merge / "occupancy_states.parquet", columns=["relation_id", "component_id"]).to_pylist()
        if r["relation_id"] in args.relation
    }
    components = {c for _, c in occupancy}
    pads = [
        r
        for r in pq.read_table(
            args.merge / "component_geometries.parquet",
            columns=["component_id", "geometry_source", "geometry_valid", "polygon_mm_json"],
        ).to_pylist()
        if r["component_id"] in components and r["geometry_source"] == "pad" and r["geometry_valid"]
    ]
    results = []
    for relation_id in args.relation:
        side_components = {c for rel, c in occupancy if rel == relation_id}
        results.append(
            render(
                args,
                relation_id,
                bundle[relation_id],
                work[relation_id],
                accepted[relation_id],
                [a for a in annotations if a["relation_id"] == relation_id],
                [p for p in pads if p["component_id"] in side_components],
            )
        )
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
