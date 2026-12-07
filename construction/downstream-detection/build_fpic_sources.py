#!/usr/bin/env python3
"""FPIC (public, external) -> one-class box sources for arm A/B/C tiling.

Reads the extracted FPIC release under bombolini-data/datasets/fpic-component/extracted:
`smd_annotation/*.csv` (instance polygons + designator) and `pcb_image/*.png`.
Labeling and split rules:
- one class `component`; bbox = min/max of the instance polygon vertices;
- drop rows with Validated == False; drop test points (designator prefix TP or
  Notes "Class:Test Point"): a single exposed pad is board hardware under the corpus rule;
- split by FPIC board id (pcb_<id>{f,b}_...), bucket = sha256("paper-downstream-fpic-split/v1:"+id)
  % 100: < 80 -> train; 80..94 -> test (FPIC-domain control, never trained on or monitored);
  >= 95 -> val (LightlyTrain's regression monitor only).
- excluded instances (not validated, test points) are kept as `ignore_boxes` so that the FPIC
  test scorer can neutralize detections on them; they are never training positives.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

csv.field_size_limit(sys.maxsize)
ROOT = Path("/data/bombolini-data/datasets/fpic-component/extracted")
NAME = re.compile(r"^pcb_(\d+)([fb])_cc_(\d+)\.png$")


def fpic_split(board: str) -> str:
    bucket = int(hashlib.sha256(f"paper-downstream-fpic-split/v1:{board}".encode()).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    return "test" if bucket < 95 else "val"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reasons: Counter[str] = Counter()
    boxes_by_image: dict[str, list[list[float]]] = {}
    ignores_by_image: dict[str, list[list[float]]] = {}
    for path in sorted((ROOT / "smd_annotation").glob("*_smd.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                image = row["Image File"]
                boxes_by_image.setdefault(image, [])
                designator = (row.get("Designator") or "").strip()
                notes = (row.get("Notes") or "").strip()
                excluded = None
                if str(row.get("Validated")).strip().lower() != "true":
                    excluded = "not_validated"
                elif re.match(r"^TP", designator.upper()) or notes == "Class:Test Point":
                    excluded = "test_point_board_hardware"
                vertices = json.loads(row["Vertices"])
                flat: list[tuple[float, float]] = []

                def walk(value):
                    if (
                        isinstance(value, list)
                        and len(value) == 2
                        and all(isinstance(v, (int, float)) for v in value)
                    ):
                        flat.append((float(value[0]), float(value[1])))
                    elif isinstance(value, list):
                        for item in value:
                            walk(item)

                walk(vertices)
                if len(flat) < 3:
                    reasons["degenerate_polygon"] += 1
                    continue
                xs = [p[0] for p in flat]
                ys = [p[1] for p in flat]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    reasons["degenerate_box"] += 1
                    continue
                if excluded is not None:
                    reasons[excluded] += 1
                    ignores_by_image.setdefault(image, []).append([x1, y1, x2 - x1, y2 - y1])
                    continue
                boxes_by_image[image].append([x1, y1, x2 - x1, y2 - y1])
                reasons["kept"] += 1
    rows = []
    for image, boxes in sorted(boxes_by_image.items()):
        match = NAME.match(image)
        if not match:
            raise SystemExit(f"unexpected FPIC image name {image}")
        path = ROOT / "pcb_image" / image
        data = path.read_bytes()
        with Image.open(path) as opened:
            width, height = opened.size
        clipped = []
        for x, y, w, h in boxes:
            cx1, cy1 = max(0.0, x), max(0.0, y)
            cx2, cy2 = min(float(width), x + w), min(float(height), y + h)
            if cx2 - cx1 >= 1 and cy2 - cy1 >= 1:
                clipped.append([cx1, cy1, cx2 - cx1, cy2 - cy1])
            else:
                reasons["outside_image"] += 1
        board = match.group(1)
        rows.append(
            {
                "image_id": f"fpic/{image}",
                "source": "fpic",
                "path": str(path),
                "sha256": hashlib.sha256(data).hexdigest(),
                "width": width,
                "height": height,
                "family_id": f"fpic_board_{board}",
                "split": fpic_split(board),
                "boxes": clipped,
                "ignore_boxes": ignores_by_image.get(image, []),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "images": len(rows),
        "boards": len({r["family_id"] for r in rows}),
        "boxes": sum(len(r["boxes"]) for r in rows),
        "by_split_images": dict(Counter(r["split"] for r in rows)),
        "by_split_boxes": {
            s: sum(len(r["boxes"]) for r in rows if r["split"] == s) for s in ("train", "val", "test")
        },
        "by_split_boards": {
            s: len({r["family_id"] for r in rows if r["split"] == s}) for s in ("train", "val", "test")
        },
        "ignore_boxes": sum(len(r["ignore_boxes"]) for r in rows),
        "row_reasons": dict(reasons),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
