"""Count accepted mappings whose boards carry solder jumpers (camera-ready §6).

Geometry decides; names only add evidence. A footprint qualifies when it has
two or three pads, every pad is an SMD copper pad without solder paste (Stage 8
pad_attributes), every pad is small (longest side <= --max-pad-mm), and the pads form a
tight row or triangle: each pad's nearest neighbour is separated (gap > 0, which excludes
net ties) by at most --max-gap-mm, edge to edge. The absence of paste is what separates
jumpers from two-pad passives. Fab-layer graphics are reported but not used: Eagle tDocu
graphics import as Fab, including on library solder jumpers. Stage 8 records no 3D models.

Reports (1) geometry-qualified footprints, (2) the subset with name evidence
(footprint/library name containing "jump" or "solder bridge" or an SJ/JP token, or
reference SJ*/JP*), and
(3) name-only matches that fail geometry, each as accepted mappings and distinct
normalized objects, both for the whole board and for the photographed side (a qualifying
footprint whose side equals the mapping's side; the Stage 8 occupancy_states count, which
exists only for transformed mappings, is reported beside it), plus a spot-check sample with pad listings and coverage (mappings whose
board has component rows).

    python -m ecad_paper_figures.solder_jumpers --config configs/camera_ready_jumpers_v2.json \
        --output /data/ecad-corpus-runs/paper-cr-solder-jumpers-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .cr_common import code_revision, promote, verify_inputs, write_json, write_macros

VERSION = "paper-cr-solder-jumpers/v3"
NAME_FOOTPRINT = re.compile(r"jump|solder[_\- ]?bridge|(^|[^a-z])(sj|jp)([^a-z]|$)", re.I)
NAME_REFERENCE = re.compile(r"^(SJ|JP)\d*", re.I)


def _poly(value: str) -> list[tuple[float, float]]:
    return [(float(p[0]), float(p[1])) for p in json.loads(value)]


def _rect_metrics(points: list[tuple[float, float]]) -> tuple[tuple[float, float], float]:
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    sides = [math.dist(points[i], points[(i + 1) % len(points)]) for i in range(len(points))]
    return (cx, cy), max(sides)


def _edge_gap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Minimum distance between two convex polygons (0 if they touch)."""

    def seg_point(p, q, r):
        px, py = p
        qx, qy = q
        rx, ry = r
        dx, dy = qx - px, qy - py
        t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((rx - px) * dx + (ry - py) * dy) / (dx * dx + dy * dy)))
        return math.dist((px + t * dx, py + t * dy), r)

    best = math.inf
    for poly, other in ((a, b), (b, a)):
        for i in range(len(poly)):
            p, q = poly[i], poly[(i + 1) % len(poly)]
            for r in other:
                best = min(best, seg_point(p, q, r))
    return best


def classify(pads: list[list[tuple[float, float]]], has_fab: bool, max_pad: float, max_gap: float) -> tuple[bool, dict[str, Any]]:
    info: dict[str, Any] = {"pads": len(pads), "has_fab_graphics": has_fab}
    if not 2 <= len(pads) <= 3:
        return False, info
    sizes = [_rect_metrics(p)[1] for p in pads]
    info["max_pad_mm"] = max(sizes)
    nearest = []
    for i, p in enumerate(pads):
        nearest.append(min(_edge_gap(p, q) for j, q in enumerate(pads) if j != i))
    info["max_nearest_gap_mm"] = max(nearest)
    return max(sizes) <= max_pad and 0 < min(nearest) and max(nearest) <= max_gap, info


def build(inputs: dict[str, dict[str, str]], max_pad: float, max_gap: float) -> dict[str, Any]:
    components = pq.read_table(inputs["components"]["path"], columns=["component_id", "normalized_sha256", "reference", "footprint", "side"]).to_pylist()
    mappings = pq.read_table(inputs["accepted_mappings"]["path"], columns=["relation_id", "normalized_object_id", "normalized_sha256", "side"]).to_pylist()
    component_side = {c["component_id"]: (c["normalized_sha256"], c["side"]) for c in components}
    # Pad attributes: one row per pad geometry. Candidates have 2-3 pads, all SMD copper, no paste.
    attrs = pq.read_table(inputs["pad_attributes"]["path"], columns=["component_id", "pad_type", "has_copper", "layers_json"]).to_pydict()
    pad_count: dict[str, int] = defaultdict(int)
    non_smd: set[str] = set()
    for cid, pad_type, copper, layers in zip(attrs["component_id"], attrs["pad_type"], attrs["has_copper"], attrs["layers_json"]):
        pad_count[cid] += 1
        if pad_type != "smd" or not copper or "Paste" in (layers or ""):
            non_smd.add(cid)
    del attrs
    candidates = {cid for cid, n in pad_count.items() if 2 <= n <= 3 and cid not in non_smd}
    geometry_path = inputs["component_geometries"]["path"]
    pad_table = pq.read_table(geometry_path, columns=["component_id", "geometry_source", "polygon_mm_json", "geometry_valid"], filters=[("geometry_source", "=", "pad")])
    pad_table = pad_table.filter(pc.is_in(pad_table["component_id"], value_set=pa.array(sorted(candidates))))
    pads: dict[str, list] = defaultdict(list)
    invalid: set[str] = set()
    for row in pad_table.to_pylist():
        if row["geometry_valid"]:
            pads[row["component_id"]].append(_poly(row["polygon_mm_json"]))
        else:
            invalid.add(row["component_id"])
    fab_table = pq.read_table(geometry_path, columns=["component_id"], filters=[("geometry_source", "=", "fab")])
    fab = set(pc.unique(fab_table["component_id"]).to_pylist()) & candidates
    geometry_hit, name_hit, footprint_name_hit, details = set(), set(), set(), {}
    candidate_rows: list[dict[str, Any]] = []
    for c in components:
        cid = c["component_id"]
        ok = False
        info: dict[str, Any] = {"pads": pad_count.get(cid, 0), "all_pads_smd_copper_no_paste": cid in pad_count and cid not in non_smd}
        if cid in candidates and cid not in invalid:
            ok, extra = classify(pads[cid], cid in fab, max_pad, max_gap)
            info.update(extra)
        named_footprint = bool(NAME_FOOTPRINT.search(c["footprint"] or ""))
        named = named_footprint or bool(NAME_REFERENCE.match(c["reference"] or ""))
        if ok:
            geometry_hit.add(cid)
        if named:
            name_hit.add(cid)
        if named_footprint:
            footprint_name_hit.add(cid)
        if ok or named:
            details[cid] = {**info, "reference": c["reference"], "footprint": c["footprint"], "normalized_sha256": c["normalized_sha256"], "geometry": ok, "name": named}
        if cid in candidates:
            candidate_rows.append({"component_id": cid, "normalized_sha256": c["normalized_sha256"], "reference": c["reference"], "footprint": c["footprint"], "geometry": ok, "name": named, "name_footprint": named_footprint, **info})
    boards_with_components = {c["normalized_sha256"] for c in components}
    occupancy = pq.read_table(inputs["occupancy_states"]["path"], columns=["relation_id", "component_id"])
    occupancy = occupancy.filter(pc.is_in(occupancy["component_id"], value_set=pa.array(sorted(details)))).to_pylist()
    side_hits: dict[str, set[str]] = defaultdict(set)
    for row in occupancy:
        side_hits[row["relation_id"]].add(row["component_id"])

    groups = {
        "geometry": geometry_hit,
        "geometry_and_name": geometry_hit & name_hit,
        "geometry_and_footprint_name": geometry_hit & footprint_name_hit,
        "name_only_failing_geometry": name_hit - geometry_hit,
    }
    result: dict[str, Any] = {
        "rule": {"pads": [2, 3], "pad_type": "smd copper, no paste", "max_pad_mm": max_pad, "nearest_gap_mm": [0, max_gap], "fab_graphics": "not used"},
        "coverage": {
            "accepted_mappings": len(mappings),
            "accepted_mappings_board_has_components": sum(m["normalized_sha256"] in boards_with_components for m in mappings),
            "accepted_objects": len({m["normalized_object_id"] for m in mappings}),
            "accepted_objects_board_has_components": len({m["normalized_object_id"] for m in mappings if m["normalized_sha256"] in boards_with_components}),
        },
    }
    for key, ids in groups.items():
        shas = {details[i]["normalized_sha256"] for i in ids}
        maps = [m for m in mappings if m["normalized_sha256"] in shas]
        side_occupancy = [m for m in mappings if side_hits.get(m["relation_id"], set()) & ids]
        # Transform-independent: a qualifying footprint on the mapping's board and side.
        board_sides = {component_side[i] for i in ids}
        side = [m for m in mappings if (m["normalized_sha256"], m["side"]) in board_sides]
        result[key] = {
            "footprints": len(ids),
            "normalized_boards": len(shas),
            "accepted_mappings": len(maps),
            "accepted_objects": len({m["normalized_object_id"] for m in maps}),
            "accepted_mappings_photographed_side": len(side),
            "accepted_mappings_photographed_side_occupancy": len(side_occupancy),
            "accepted_objects_photographed_side": len({m["normalized_object_id"] for m in side}),
        }
    mapped_shas = {m["normalized_sha256"] for m in mappings}
    geometry_mapped = sorted(
        (i for i in geometry_hit if details[i]["normalized_sha256"] in mapped_shas),
        key=lambda i: hashlib.sha256(i.encode()).hexdigest(),
    )
    result["spot_check"] = [details[i] | {"component_id": i, "pad_polygons_mm": pads[i]} for i in geometry_mapped[:20]]
    result["geometry_without_name_mapped"] = [details[i] | {"component_id": i} for i in geometry_mapped if not details[i]["name"]][:50]
    footprints = defaultdict(int)
    for i in geometry_mapped:
        footprints[details[i]["footprint"]] += 1
    result["geometry_mapped_footprint_counts"] = dict(sorted(footprints.items(), key=lambda kv: -kv[1]))
    name_only = sorted(i for i in groups["name_only_failing_geometry"] if details[i]["normalized_sha256"] in mapped_shas)
    result["name_only_examples"] = [details[i] | {"component_id": i} for i in name_only[:30]]
    for row in candidate_rows:
        row["mapped"] = row["normalized_sha256"] in mapped_shas
    result["_candidate_rows"] = candidate_rows
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-pad-mm", type=float, default=2.5)
    parser.add_argument("--max-gap-mm", type=float, default=1.3)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    verified = verify_inputs(config["inputs"])
    request = {"schema_version": VERSION, "config_name": config["name"], "inputs": verified,
               "params": {"max_pad_mm": args.max_pad_mm, "max_gap_mm": args.max_gap_mm}}

    def run(tmp: Path) -> dict[str, Any]:
        result = build(config["inputs"], args.max_pad_mm, args.max_gap_mm)
        rows = result.pop("_candidate_rows")
        pq.write_table(pa.Table.from_pylist(rows), tmp / "candidate_footprints.parquet")
        write_json(tmp / "solder_jumpers.json", result)
        named = result["geometry_and_name"]
        write_macros(tmp / "numbers_solder_jumpers.tex", {
            "nMappingsWithSolderJumpers": f"{named['accepted_mappings']:,}",
            "nMappingsWithPhotographedSideSolderJumpers": f"{named['accepted_mappings_photographed_side']:,}",
        }, f"Generated by {VERSION}; geometry rule {result['rule']} plus name evidence\n"
           "(footprint/library name or reference designator); (b) counts mappings whose\n"
           "photographed side (occupancy_states) holds such a jumper.")
        return {"code_revision": code_revision(Path(__file__).parent), "schema_version": VERSION,
                **{k: result[k] for k in ("coverage", "geometry", "geometry_and_name", "geometry_and_footprint_name", "name_only_failing_geometry")}}

    print(json.dumps(promote(args.output, request, run), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
