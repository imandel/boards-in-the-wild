#!/usr/bin/env python3
"""Score nominal COCO annotations against the frozen exhaustive head-on training truth.

Truth: ``bombolini_stage8_train_exhaustive_headon40_v1`` freeze
``development-train-headon36-6398f20056c3`` (36 exhaustive photos, 1,360 visible boxes,
1,424 CAD-hint decisions). The human reviewed every Stage-8 CAD hint on each photo
(visible_present_correct / _adjusted / wrong_projection / visible_absent / occluded_ignore)
and then swept the full photo for omissions. The hints were earlier Stage-8 projections,
so box agreement is not independent of CAD; the placement and presence verdicts are human.

Cohort caveat: 36 prediction-blind, family-disjoint, head-on development-train photos of
human-confirmed relations -- not a random sample of the corpus.

Usage: validate_exhaustive_truth.py --coco DIR --truth DIR --photos DIR --output DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

VERSION = "stage8-paper-exhaustive-truth-validation/v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def xyxy(box):
    x, y, w, h = box
    return (x, y, x + w, y + h)


def iou(a, b) -> float:
    a, b = xyxy(a), xyxy(b)
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    decisions = json.loads((args.truth / "decisions.json").read_text())["photos"]
    photos = {row["photo_id"]: row for row in pq.read_table(args.photos / "photos.parquet").to_pylist()}
    hints = {row["hint_id"]: row for row in pq.read_table(args.photos / "cad_hints.parquet").to_pylist()}
    coco = json.loads((args.coco / "nominal_design_intent_coco.json").read_text())
    image_by_relation = {image["relation_id"]: image for image in coco["images"]}
    nominal: dict[tuple[str, str], dict] = {}
    by_relation: dict[str, list[dict]] = defaultdict(list)
    for row in pq.read_table(args.coco / "annotations.parquet").to_pylist():
        nominal[(row["relation_id"], row["component_id"])] = row
        by_relation[row["relation_id"]].append(row)
    excluded = {
        (row["relation_id"], row["component_id"]): row["reason_code"]
        for row in pq.read_table(args.coco / "exclusions.parquet").to_pylist()
    }

    photo_rows = []
    hint_rows = []
    truth_rows = []
    for photo_id, state in sorted(decisions.items()):
        if state.get("status") != "exhaustive":
            continue
        photo = photos[photo_id]
        relation_id = photo["relation_id"]
        image = image_by_relation.get(relation_id)
        same_frame = (
            image is not None
            and image["photo_sha256"] == photo["photo_sha256"]
            and (image["width"], image["height"]) == (photo["photo_width"], photo["photo_height"])
        )
        photo_rows.append(
            {
                "photo_id": photo_id,
                "relation_id": relation_id,
                "in_coco": image is not None,
                "same_photo_and_frame": same_frame,
                "exif_orientation": None if image is None else image["photo_exif_orientation"],
                "nominal_annotations": len(by_relation.get(relation_id, [])),
            }
        )
        for hint_id, decision in state["candidate_decisions"].items():
            hint = hints[hint_id]
            key = (hint["relation_id"], hint["component_id"])
            row = nominal.get(key)
            hint_rows.append(
                {
                    "photo_id": photo_id,
                    "relation_id": key[0],
                    "component_id": key[1],
                    "outcome": decision["outcome"],
                    "cad_expected_population": hint["cad_expected_population"],
                    "in_nominal": row is not None,
                    "nominal_exclusion": excluded.get(key),
                    "category": None if row is None else row["category"],
                }
            )
        matched_nominal: set[tuple[str, str]] = set()
        for annotation in state["annotations"]:
            hint = hints.get(annotation.get("source_hint_id") or "")
            key = (hint["relation_id"], hint["component_id"]) if hint else None
            row = nominal.get(key) if key else None
            best = None
            if row is None and same_frame:
                # human-added omission or an unjoined hint: best nominal IoU on the photo
                candidates = [
                    (iou(annotation["bbox_xywh"], [r["bbox_x"], r["bbox_y"], r["bbox_w"], r["bbox_h"]]), r)
                    for r in by_relation.get(relation_id, [])
                    if (r["relation_id"], r["component_id"]) not in matched_nominal
                ]
                best = max(candidates, key=lambda value: value[0], default=None)
            box_iou = None
            dx = dy = None
            if row is not None and same_frame:
                nominal_box = [row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"]]
                box_iou = iou(annotation["bbox_xywh"], nominal_box)
                hx, hy, hw, hh = annotation["bbox_xywh"]
                dx = (row["bbox_x"] + row["bbox_w"] / 2) - (hx + hw / 2)
                dy = (row["bbox_y"] + row["bbox_h"] / 2) - (hy + hh / 2)
                matched_nominal.add(key)
            truth_rows.append(
                {
                    "photo_id": photo_id,
                    "relation_id": relation_id,
                    "source": "human_added_omission" if hint is None else annotation["geometry_status"],
                    "joined_component": row is not None,
                    "iou_joined": box_iou,
                    "center_dx_px": dx,
                    "center_dy_px": dy,
                    "best_unjoined_iou": None if best is None else best[0],
                }
            )

    def quant(values):
        values = sorted(v for v in values if v is not None)
        if not values:
            return None
        return {
            "n": len(values),
            "p10": values[int(0.1 * (len(values) - 1))],
            "median": statistics.median(values),
            "p90": values[int(0.9 * (len(values) - 1))],
        }

    joined = [row for row in truth_rows if row["joined_component"]]
    hint_joined = [row for row in hint_rows if row["in_nominal"]]
    per_photo_offsets = defaultdict(list)
    for row in joined:
        per_photo_offsets[row["photo_id"]].append((row["center_dx_px"], row["center_dy_px"]))
    summary = {
        "schema_version": VERSION,
        "cohort_caveat": "36 prediction-blind head-on development-train photos of "
        "human-confirmed relations; not a random corpus sample",
        "truth_success_sha256": sha(args.truth / "success.json"),
        "coco_success_sha256": sha(args.coco / "success.json"),
        "exhaustive_photos": len(photo_rows),
        "photos_in_coco_same_frame": sum(r["same_photo_and_frame"] for r in photo_rows),
        "hint_decisions": len(hint_rows),
        "hint_outcomes_all": dict(Counter(r["outcome"] for r in hint_rows)),
        "hint_decisions_with_nominal_annotation": len(hint_joined),
        "hint_outcomes_where_nominal": dict(Counter(r["outcome"] for r in hint_joined)),
        "hint_decisions_without_nominal_by_reason": dict(
            Counter(str(r["nominal_exclusion"]) for r in hint_rows if not r["in_nominal"])
        ),
        "human_visible_boxes": len(truth_rows),
        "human_visible_by_source": dict(Counter(r["source"] for r in truth_rows)),
        "human_visible_with_nominal_component": len(joined),
        "iou_nominal_vs_human_box": quant([r["iou_joined"] for r in joined]),
        "iou_ge_0_5": sum((r["iou_joined"] or 0) >= 0.5 for r in joined),
        "iou_ge_0_3": sum((r["iou_joined"] or 0) >= 0.3 for r in joined),
        "per_photo_median_center_offset_px": {
            photo_id: [
                statistics.median(dx for dx, _ in offsets),
                statistics.median(dy for _, dy in offsets),
            ]
            for photo_id, offsets in sorted(per_photo_offsets.items())
        },
        "unjoined_human_boxes_best_nominal_iou": quant(
            [r["best_unjoined_iou"] for r in truth_rows if not r["joined_component"]]
        ),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    import pyarrow as pa

    for name, rows in (("photos", photo_rows), ("hints", hint_rows), ("truth_boxes", truth_rows)):
        pq.write_table(pa.Table.from_pylist(rows), args.output / f"{name}.parquet")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_photo_median_center_offset_px"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
