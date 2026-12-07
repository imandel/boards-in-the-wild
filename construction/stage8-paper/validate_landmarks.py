#!/usr/bin/env python3
"""Carry the blinded Stage-7 registration landmarks through the Stage 8 transforms.

For every landmark subject whose relation has a validated Stage 8 transform:

* composition check -- the Stage 8 board->photo map applied to the CAD landmark (render px
  mapped back to board mm) must reproduce the landmark analysis' own q75 prediction; any
  difference is an offset introduced by Stage 8;
* physical error -- the human photo landmark mapped back to board millimetres, compared with
  the CAD landmark in board millimetres (the landmark error expressed in mm on the board).

Also reports landmark subjects whose photo has a transposing EXIF orientation, because the
landmark tool decoded photos without EXIF while the matcher applied it.

Usage: validate_landmarks.py --merge DIR --landmarks DIR [--exif-census PARQUET] --output DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from ecad_corpus.stage8.transforms import homography_from_json, transform_point

VERSION = "stage8-paper-landmark-validation/v1"


def inverse(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return (
        ((e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det),
        ((f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det),
        ((d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--merge", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path, required=True)
    parser.add_argument("--exif-census", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    transforms = {
        row["relation_id"]: row
        for row in pq.read_table(args.merge / "transforms.parquet").to_pylist()
        if row["status"] == "succeeded"
    }
    census = {}
    if args.exif_census:
        census = {r["relation_id"]: r for r in pq.read_table(args.exif_census).to_pylist()}
    landmarks = pq.read_table(args.landmarks / "primary_landmark_errors.parquet").to_pylist()
    per_relation = defaultdict(list)
    composition = []
    exif_subjects = set()
    missing = set()
    for row in landmarks:
        transform = transforms.get(row["relation_id"])
        if census.get(row["relation_id"], {}).get("frames_differ"):
            exif_subjects.add(row["relation_id"])
        if transform is None:
            missing.add(row["relation_id"])
            continue
        board_to_render = homography_from_json(transform["board_to_render_matrix_json"])
        board_to_photo = homography_from_json(transform["board_to_photo_matrix_json"])
        board_point = transform_point(inverse(board_to_render), (row["cad_x"], row["cad_y"]))
        stage8_prediction = transform_point(board_to_photo, board_point)
        composition.append(
            math.dist(stage8_prediction, (row["predicted_photo_x"], row["predicted_photo_y"]))
        )
        human_board = transform_point(inverse(board_to_photo), (row["photo_x"], row["photo_y"]))
        per_relation[row["relation_id"]].append(math.dist(board_point, human_board))
    relation_medians = sorted(statistics.median(values) for values in per_relation.values())
    pooled = sorted(value for values in per_relation.values() for value in values)
    summary = {
        "schema_version": VERSION,
        "landmark_success_sha256": hashlib.sha256(
            (args.landmarks / "success.json").read_bytes()
        ).hexdigest(),
        "merge_success_sha256": hashlib.sha256((args.merge / "success.json").read_bytes()).hexdigest(),
        "landmark_relations": len({row["relation_id"] for row in landmarks}),
        "landmark_relations_with_stage8_transform": len(per_relation),
        "landmark_relations_without_stage8_transform": sorted(missing),
        "landmark_relations_with_transposing_exif": sorted(exif_subjects),
        "landmarks_evaluated": len(composition),
        "composition_max_abs_px": max(composition) if composition else None,
        "relation_median_error_mm": {
            "median_of_relation_medians": statistics.median(relation_medians) if relation_medians else None,
            "p90_of_relation_medians": relation_medians[int(0.9 * (len(relation_medians) - 1))] if relation_medians else None,
        },
        "pooled_error_mm": {
            "median": statistics.median(pooled) if pooled else None,
            "p95": pooled[int(0.95 * (len(pooled) - 1))] if pooled else None,
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
