#!/usr/bin/env python3
"""Score the nominal COCO export against the frozen F7 human component reviews.

The human reviews (relation-expansion + human-eval cohorts, 760 subjects) judged a CAD
overlay produced by the non-canonical F7 projector. A verdict transfers to a canonical
nominal annotation only when (a) it is the same relation and component, (b) the human saw
the same photograph (same SHA-256; recovered upstream photos are different pictures), and
(c) the canonical polygon is the geometry the human saw (vertex-set Hausdorff distance
<= --same-geometry-px in photo pixels). Everything else is reported, not dropped.

These cohorts are gated (>= 4 mm legibility), stratified and rare-classes-first; they are
not a random sample of the corpus, and every rate here is a rate for those cohorts.

Usage: validate_human_f7.py --coco DIR --runs-root DIR --output DIR [--same-geometry-px 1.0]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

VERSION = "stage8-paper-human-f7-validation/v1"
FREEZE_PREFIXES = (
    "expansion-human-eval-freeze-",
    "human-eval-v2-freeze-relation-expansion-",
    "human-eval-v3-freeze-relation-expansion-",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hausdorff(first: list[list[float]], second: list[list[float]]) -> float:
    def directed(a, b):
        return max(min(math.dist(p, q) for q in b) for p in a)

    return max(directed(first, second), directed(second, first))


def latest_adjudications(path: Path) -> list[dict]:
    rows: dict[tuple[str, str], dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[(row.get("crop_id") or row["component_id"], row["relation_id"])] = row
    return list(rows.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--same-geometry-px", type=float, default=1.0)
    args = parser.parse_args()
    coco = json.loads((args.coco / "nominal_design_intent_coco.json").read_text())
    images = {image["id"]: image for image in coco["images"]}
    image_by_relation = {image["relation_id"]: image for image in coco["images"]}
    annotations = {}
    for row in pq.read_table(args.coco / "annotations.parquet").to_pylist():
        annotations[(row["relation_id"], row["component_id"])] = row
    exclusions = {
        (row["relation_id"], row["component_id"]): row["reason_code"]
        for row in pq.read_table(args.coco / "exclusions.parquet").to_pylist()
    }
    freezes = sorted(
        path
        for path in args.runs_root.iterdir()
        if path.name.startswith(FREEZE_PREFIXES) and (path / "adjudications.jsonl").is_file()
    )
    rows = []
    for freeze in freezes:
        for adjudication in latest_adjudications(freeze / "adjudications.jsonl"):
            key = (adjudication["relation_id"], adjudication["component_id"])
            image = image_by_relation.get(key[0])
            annotation = annotations.get(key)
            polygon = adjudication.get("instance_hires_polygon_xy")
            outcome = "joined"
            distance = None
            if image is None:
                outcome = "relation_not_in_coco"
            elif image["photo_sha256"] != adjudication.get("photo_sha256"):
                outcome = "different_photograph"
            elif annotation is None:
                outcome = "component_excluded:" + str(exclusions.get(key, "absent"))
            elif not polygon:
                outcome = "no_reviewed_instance_polygon"
            else:
                distance = hausdorff(json.loads(annotation["segmentation_json"]), polygon)
                outcome = "same_geometry" if distance <= args.same_geometry_px else "different_geometry"
            rows.append(
                {
                    "freeze": freeze.name,
                    "relation_id": key[0],
                    "component_id": key[1],
                    "outcome": outcome,
                    "hausdorff_px": distance,
                    "mapping": adjudication.get("mapping"),
                    "complete_instance_extent": adjudication.get("complete_instance_extent"),
                    "cad_pad_land_alignment": adjudication.get("cad_pad_land_alignment"),
                    "occupancy": adjudication.get("occupancy"),
                    "category": (annotation or {}).get("category"),
                }
            )
    same = [row for row in rows if row["outcome"] == "same_geometry"]
    distances = sorted(row["hausdorff_px"] for row in rows if row["hausdorff_px"] is not None)

    def quantiles(values):
        if not values:
            return None
        return {q: values[min(len(values) - 1, int(q * (len(values) - 1)))] for q in (0.5, 0.9, 0.99, 1.0)}

    summary = {
        "schema_version": VERSION,
        "cohort_caveat": "gated (>=4 mm), stratified, rare-classes-first review cohorts; "
        "not a random sample; rates are for these cohorts only",
        "freezes": {freeze.name: sha(freeze / "success.json") for freeze in freezes},
        "coco_success_sha256": sha(args.coco / "success.json"),
        "subjects": len(rows),
        "outcomes": dict(Counter(row["outcome"] for row in rows).most_common()),
        "hausdorff_px_quantiles_where_joined": quantiles(distances),
        "same_geometry_subjects": len(same),
        "same_geometry_mapping": dict(Counter(str(row["mapping"]) for row in same)),
        "same_geometry_complete_instance_extent": dict(
            Counter(str(row["complete_instance_extent"]) for row in same)
        ),
        "same_geometry_pad_land_alignment": dict(
            Counter(str(row["cad_pad_land_alignment"]) for row in same)
        ),
        "same_geometry_occupancy": dict(Counter(str(row["occupancy"]) for row in same)),
        "all_subjects_mapping": dict(Counter(str(row["mapping"]) for row in rows)),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    import pyarrow as pa

    pq.write_table(pa.Table.from_pylist(rows), args.output / "subjects.parquet")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    del images


if __name__ == "__main__":
    main()
