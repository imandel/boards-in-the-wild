#!/usr/bin/env python3
"""Reproduction-arm comparison of two merged Stage 8 namespaces on the same subjects.

Per relation: outcome transition (planning abstention / transform success by route /
transform failure by reason). For relations transformed in both arms: the maximum
displacement of the board-bbox corners and centre between the two board->photo maps
(photo px), and the change in requested-side component count and reference strings.
A fix is expected to move only the relations it targets; any other movement is a defect.

Usage: compare_arms.py --prior MERGE --prior-plan PLAN --candidate MERGE --candidate-plan PLAN --output DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_corpus.stage8.transforms import homography_from_json, transform_point

VERSION = "stage8-paper-arm-comparison/v1"


def outcomes(merge: Path, plan: Path) -> dict[str, tuple[str, dict | None]]:
    result = {
        row["relation_id"]: (f"abstain:{row['reason_code']}", None)
        for row in pq.read_table(plan / "planning_abstentions.parquet").to_pylist()
    }
    for row in pq.read_table(merge / "transforms.parquet").to_pylist():
        if row["status"] == "succeeded":
            details = json.loads(row["transform_details_json"] or "{}")
            route = (
                "marker:" + str(details.get("marker_fallback_trigger"))
                if row["reason_code"] == "validated_marker_derived_boardfit_transform"
                else "ordinary:" + row["reason_code"]
            )
            result[row["relation_id"]] = (route, row)
        else:
            result[row["relation_id"]] = (f"failed:{row['reason_code']}", None)
    return result


def side_components(merge: Path) -> dict[str, Counter]:
    components = {
        row["component_id"]: row["reference"]
        for row in pq.read_table(merge / "components.parquet", columns=["component_id", "reference"]).to_pylist()
    }
    result: dict[str, Counter] = {}
    for row in pq.read_table(merge / "occupancy_states.parquet", columns=["relation_id", "component_id"]).to_pylist():
        result.setdefault(row["relation_id"], Counter())[components[row["component_id"]]] += 1
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--prior-plan", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = outcomes(args.prior, args.prior_plan)
    candidate = outcomes(args.candidate, args.candidate_plan)
    prior_components = side_components(args.prior)
    candidate_components = side_components(args.candidate)
    rows = []
    for relation_id in sorted(set(prior) | set(candidate)):
        a_route, a_row = prior.get(relation_id, ("absent", None))
        b_route, b_row = candidate.get(relation_id, ("absent", None))
        displacement = None
        if a_row is not None and b_row is not None:
            x0, y0, x1, y1 = json.loads(b_row["board_bbox_json"])
            points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), ((x0 + x1) / 2, (y0 + y1) / 2)]
            ma = homography_from_json(a_row["board_to_photo_matrix_json"])
            mb = homography_from_json(b_row["board_to_photo_matrix_json"])
            displacement = max(math.dist(transform_point(ma, p), transform_point(mb, p)) for p in points)
        pa_ = prior_components.get(relation_id, Counter())
        pb_ = candidate_components.get(relation_id, Counter())
        rows.append(
            {
                "relation_id": relation_id,
                "prior": a_route,
                "candidate": b_route,
                "photo_px_max_displacement": displacement,
                "prior_side_components": sum(pa_.values()),
                "candidate_side_components": sum(pb_.values()),
                "references_changed": pa_ != pb_ if pa_ and pb_ else None,
            }
        )
    both = [row for row in rows if row["photo_px_max_displacement"] is not None]
    displacements = sorted(row["photo_px_max_displacement"] for row in both)
    summary = {
        "schema_version": VERSION,
        "prior_merge_success_sha256": hashlib.sha256((args.prior / "success.json").read_bytes()).hexdigest(),
        "candidate_merge_success_sha256": hashlib.sha256((args.candidate / "success.json").read_bytes()).hexdigest(),
        "relations": len(rows),
        "transitions": dict(
            Counter(f"{r['prior']} -> {r['candidate']}" for r in rows if r["prior"] != r["candidate"]).most_common()
        ),
        "unchanged_route": sum(r["prior"] == r["candidate"] for r in rows),
        "transformed_in_both": len(both),
        "board_to_photo_displacement_px": {
            "max": displacements[-1] if displacements else None,
            "gt_1e-6": sum(value > 1e-6 for value in displacements),
            "gt_0_5": sum(value > 0.5 for value in displacements),
        },
        "side_component_count_changed": sum(
            r["prior_side_components"] != r["candidate_side_components"] for r in both
        ),
        "references_changed": sum(bool(r["references_changed"]) for r in both),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows), args.output / "relations.parquet")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
