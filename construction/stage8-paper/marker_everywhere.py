#!/usr/bin/env python3
"""Evaluate the marker-derived board-mm -> render transform as the single transform path.

For every work item of one plan shard, run the production marker path
(``derive_marker_board_to_render_transform``, imported, not re-implemented) regardless of
whether the ordinary edge-extrema path succeeds, and compare it with the ordinary matrix
where both exist. Agreement is the maximum displacement, in Stage-7 render pixels and in
photo pixels, of the board-bbox corners and centre mapped by the two matrices.

Reads exactly what a Stage 8 shard reads (normalized board, render metadata, receipt PNG),
through the same checksum/containment reader. Writes one Parquet per shard.

Usage: marker_everywhere.py --plan DIR --merge DIR --marker-manifest JSON --manifest-sha256 SHA
        --appimage PATH --shard-id N --shard-count K --project-root ROOT --output DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.stage8.geometry import edge_bbox_with_source, graphic_edge_bbox
from ecad_corpus.stage8.marker_transform import (
    KICAD_APPIMAGE_ARTIFACT_CONTRACT,
    KICAD_APPIMAGE_INVOCATION_CONTRACT,
    KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
    PINNED_KICAD_APPIMAGE_SHA256,
    PINNED_KICAD_CLI_VERSION,
    derive_marker_board_to_render_transform,
    prepare_marker_runtime,
)
from ecad_corpus.stage8.pipeline import _read_exact, _read_marker_fallback_manifest, sha256_file
from ecad_corpus.stage8.transforms import (
    board_to_render_matrix,
    homography_from_json,
    multiply,
    transform_point,
)

VERSION = "stage8-paper-marker-everywhere-evaluation/v1"


def displacement(first, second, points) -> float:
    return max(math.dist(transform_point(first, p), transform_point(second, p)) for p in points)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--merge", type=Path, help="optional; the ordinary path is recomputed")
    parser.add_argument("--marker-manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--appimage", type=Path, required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relation-list", type=Path, help="JSON list restricting the work items")
    args = parser.parse_args()
    destination = args.output / f"shard-{args.shard_id:04d}.parquet"
    if destination.exists():
        print("exists", destination)
        return
    work = pq.read_table(args.plan / "work_items.parquet").to_pylist()
    rows, _ = _read_marker_fallback_manifest(
        args.marker_manifest, expected_sha256=args.manifest_sha256, work_items=work
    )
    ordinary = {}
    if args.merge is not None:
        ordinary = {
            row["relation_id"]: row
            for row in pq.read_table(args.merge / "transforms.parquet").to_pylist()
        }
    runtime = prepare_marker_runtime(
        args.appimage,
        expected_sha256=PINNED_KICAD_APPIMAGE_SHA256,
        expected_version=PINNED_KICAD_CLI_VERSION,
        artifact_contract=KICAD_APPIMAGE_ARTIFACT_CONTRACT,
        invocation_contract=KICAD_APPIMAGE_INVOCATION_CONTRACT,
        invocation_environment=KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
    )
    roots = (args.project_root,)
    wanted = set(json.loads(args.relation_list.read_text())) if args.relation_list else None
    selected = sorted(
        (
            row
            for row in work
            if (wanted is None or row["relation_id"] in wanted)
            and int(hashlib.sha256(row["relation_id"].encode()).hexdigest()[:16], 16) % args.shard_count
            == args.shard_id
        ),
        key=lambda row: row["relation_id"],
    )
    output = []
    for item in selected:
        relation_id = item["relation_id"]
        started = time.monotonic()
        record = {
            "relation_id": relation_id,
            "render_policy": item["render_policy"],
            "source_format": item["source_format"],
            "side": item["side"],
            "ordinary_status": None,
            "ordinary_reason": None,
            "merge_reason": (ordinary.get(relation_id) or {}).get("reason_code"),
            "marker_status": None,
            "marker_reason": None,
            "marker_matrix_json": None,
            "render_px_max_displacement": None,
            "photo_px_max_displacement": None,
            "seconds": None,
        }
        try:
            board = _read_exact(
                Path(item["normalized_board_path"]),
                size=int(item["normalized_size_bytes"]),
                expected_sha=item["normalized_sha256"],
                roots=roots,
            )
            text = board.decode("utf-8")
            try:
                bounds, _ = edge_bbox_with_source(text)
            except ValueError as error:
                if not str(error).startswith("edge_cuts_"):
                    raise
                bounds = graphic_edge_bbox(text)
            metadata = json.loads(
                _read_exact(
                    Path(item["render_metadata_path"]),
                    size=int(item["render_metadata_size_bytes"]),
                    expected_sha=item["render_metadata_sha256"],
                    roots=roots,
                )
            )
            # The ordinary (assuming) path, recomputed with the production function.
            ordinary_matrix = None
            try:
                ordinary_matrix, _ = board_to_render_matrix(bounds, metadata, side=item["side"])
                record["ordinary_status"] = "succeeded"
            except ValueError as error:
                record["ordinary_status"] = "failure"
                record["ordinary_reason"] = str(error)
            png_row = rows[relation_id]
            png = _read_exact(
                Path(png_row["render_png_path"]),
                size=int(png_row["render_png_size_bytes"]),
                expected_sha=png_row["render_png_sha256"],
                roots=roots,
            )
            matrix, _ = derive_marker_board_to_render_transform(
                board_bytes=board,
                normalized_sha256=item["normalized_sha256"],
                board_bbox=bounds,
                metadata=metadata,
                render_metadata_sha256=item["render_metadata_sha256"],
                receipt_render_png=png,
                receipt_render_png_sha256=png_row["render_png_sha256"],
                side=item["side"],
                runtime=runtime,
            )
            record["marker_status"] = "succeeded"
            record["marker_matrix_json"] = json.dumps(matrix)
            if ordinary_matrix is not None:
                x0, y0, x1, y1 = bounds
                points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), ((x0 + x1) / 2, (y0 + y1) / 2)]
                record["render_px_max_displacement"] = displacement(matrix, ordinary_matrix, points)
                render_to_photo = homography_from_json(item["q75_homography_json"])
                record["photo_px_max_displacement"] = displacement(
                    multiply(render_to_photo, matrix),
                    multiply(render_to_photo, ordinary_matrix),
                    points,
                )
        except Exception as error:  # every refusal is a measured outcome
            record["marker_status"] = "failure"
            record["marker_reason"] = str(error)[:500] if isinstance(error, ValueError) else type(error).__name__
        record["seconds"] = time.monotonic() - started
        output.append(record)
        print(relation_id, record["marker_status"], record["marker_reason"], f"{record['seconds']:.1f}s", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(output), temporary)
    temporary.rename(destination)
    (args.output / f"shard-{args.shard_id:04d}.json").write_text(
        json.dumps(
            {
                "schema_version": VERSION,
                "plan_success_sha256": sha256_file(args.plan / "success.json"),
                "merge_success_sha256": None
                if args.merge is None
                else sha256_file(args.merge / "success.json"),
                "manifest_sha256": args.manifest_sha256,
                "rows": len(output),
                "parquet_sha256": sha256_file(destination),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
