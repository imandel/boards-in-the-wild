"""Deterministically merge full photo-assessment shards and build review galleries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFile, ImageOps

from photo_ranking.runtime_paths import parse_root_bindings, validate_catalog_source

ImageFile.LOAD_TRUNCATED_IMAGES = True


def validate(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    return validate_catalog_source(row, roots)


def counts(rows: list[dict[str, Any]], column: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for row in rows:
        key = str(row.get(column) or "")
        result[key] = result.get(key, 0) + 1
    return dict(sorted(result.items()))


def review_buckets(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    ok = [row for row in rows if row["status"] == "ok"]
    return {
        "high_component_evidence": sorted(ok, key=lambda row: (-row["component_evidence"], row["example_id"]))[:32],
        "high_board_zero_components": sorted((row for row in ok if row["component_count"] == 0), key=lambda row: (-row["board_score"], row["example_id"]))[:32],
        "small_board_crop_needed": sorted((row for row in ok if row["board_area_fraction"] > 0), key=lambda row: (row["board_area_fraction"], row["example_id"]))[:32],
        "no_board_proposal": [row for row in rows if row["status"] == "no_board_proposal"][:32],
        "technical_failures": [row for row in rows if row["status"] == "error"][:32],
    }


def render_card(row: dict[str, Any], out: Path, roots: dict[str, Path]) -> str:
    source_path = validate(row, roots)
    with Image.open(source_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((800, 600), Image.Resampling.LANCZOS)
    box = row.get("board_bbox_xyxy_normalized")
    if box:
        x1, y1, x2, y2 = box
        pixel_box = [int(x1 * image.width), int(y1 * image.height), int(x2 * image.width), int(y2 * image.height)]
        draw = ImageDraw.Draw(image)
        draw.rectangle(pixel_box, outline="#dc2626", width=4)
    filename = f"{row['example_id']}.jpg"
    image.save(out / filename, quality=84)
    return filename


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roots = parse_root_bindings(args.root)
    manifest = {row["example_id"]: row for row in pq.read_table(args.manifest).to_pylist()}
    paths = sorted(args.shards.glob("*.parquet"))
    if len(paths) != 40:
        raise RuntimeError(f"expected 40 completed shards, got {len(paths)}")
    observations = [row for path in paths for row in pq.read_table(path).to_pylist()]
    observed_ids = [row["example_id"] for row in observations]
    if len(observed_ids) != len(manifest) or len(set(observed_ids)) != len(manifest) or set(observed_ids) != set(manifest):
        raise RuntimeError("shards do not form an exact one-row-per-manifest-photo partition")
    rows = []
    for observation in observations:
        source = manifest[observation["example_id"]]
        rows.append({**source, **observation})
    rows.sort(key=lambda row: row["example_id"])
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    args.out.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), args.out / "photo_assessment_observations.parquet", compression="zstd")
    area = [float(row["board_area_fraction"]) for row in rows if row["status"] == "ok"]
    evidence = [float(row["component_evidence"]) for row in rows if row["status"] == "ok"]
    summary = {
        "status": "experimental_unpromoted",
        "rows": len(rows),
        "status_counts": counts(rows, "status"),
        "source_dataset_counts": counts(rows, "source_dataset"),
        "source_format_counts": counts(rows, "source_format"),
        "component_evidence_quantiles": {str(q): float(pc.quantile(pa.array(evidence), q=q)[0].as_py()) for q in (0, 0.5, 0.9, 0.99)},
        "board_area_fraction_quantiles": {str(q): float(pc.quantile(pa.array(area), q=q)[0].as_py()) for q in (0, 0.1, 0.5, 0.9)},
        "source_roots_enumerated": False,
        "source_images_copied": False,
        "source_images_modified": False,
        "source_content_hashed": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    media = args.out / "contact_sheets"
    media.mkdir()
    index = ["<!doctype html><meta charset='utf-8'><title>Full photo assessment contact sheets</title><style>body{font-family:system-ui;background:#eee;margin:18px}.grid{display:flex;flex-wrap:wrap;gap:10px}.card{background:white;width:260px;padding:5px}.card img{width:260px;height:190px;object-fit:contain}.meta{font:11px monospace;white-space:pre-wrap}</style><h1>Full photo assessment review</h1>"]
    for name, bucket in review_buckets(rows).items():
        index.append(f"<h2>{name} ({len(bucket)})</h2><div class='grid'>")
        for row in bucket:
            image = render_card(row, media, roots)
            meta = f"status={row['status']}\nboard={row['board_score']:.3f} area={row['board_area_fraction']:.3f}\ncomponents={row['component_count']} evidence={row['component_evidence']:.3f}\n{row['source_dataset']} / {row['source_format']}"
            index.append(f"<article class='card'><img src='{image}' loading='lazy'><div class='meta'>{meta}</div></article>")
        index.append("</div>")
    (media / "index.html").write_text("\n".join(index) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
