"""Build a fresh source/format/score-diverse whole-image routing holdout review."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFile, ImageOps

from photo_ranking.build_whole_image_semantic_review import (
    COLORS,
    bucket,
    parse_roots,
    sha256,
    validate_source,
)

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
VERSION = "ecad-whole-image-route-holdout-build/v1"
FORMATS = ("eagle", "kicad", "hw_altium", "hw_allegro")
PER_FORMAT = {
    "sam_positive_match_candidate": 10,
    "sam_positive_bare": 7,
    "sam_positive_render": 7,
    "sam_positive_nonboard": 3,
    "sam_zero_match_candidate": 5,
    "sam_zero_bare": 2,
    "sam_zero_render": 3,
    "sam_zero_nonboard": 3,
}


def stable(value: str) -> str:
    return hashlib.sha256(f"whole-route-holdout/v1\0{value}".encode()).hexdigest()


def subject_id(location_id: str) -> str:
    return "whole_route_holdout_" + stable(location_id)[:24]


def diverse_order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_score = sorted(rows, key=lambda row: (row["max_score"], stable(row["file_location_id"])))
    thirds = [by_score[index::3] for index in range(3)]
    for part in thirds:
        part.sort(key=lambda row: stable(row["file_location_id"]))
    output = []
    while any(thirds):
        for part in thirds:
            if part:
                output.append(part.pop(0))
    return output


def choose(
    rows: list[dict[str, Any]], quota: int, used_designs: set[str]
) -> list[dict[str, Any]]:
    ordered = diverse_order(rows)
    chosen = []
    for row in ordered:
        design = (row["legacy_design_ids"] or [row["file_location_id"]])[0]
        if design in used_designs:
            continue
        chosen.append(row)
        used_designs.add(design)
        if len(chosen) == quota:
            return chosen
    for row in ordered:
        if row in chosen:
            continue
        chosen.append(row)
        if len(chosen) == quota:
            return chosen
    raise RuntimeError(f"insufficient candidates: need {quota}, got {len(chosen)}")


def render(row: dict[str, Any], roots: dict[str, Path], media: Path) -> tuple[Path, Path]:
    source = validate_source(row, roots)
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail((1100, 800), Image.Resampling.LANCZOS)
    original = media / f"{row['subject_id']}__original.jpg"
    image.save(original, quality=88, optimize=True)
    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)
    for index, (box, score) in enumerate(
        zip(row["boxes_xyxy_normalized"][:3], row["scores"][:3], strict=False)
    ):
        x1, y1, x2, y2 = box
        pixel = (x1 * image.width, y1 * image.height, x2 * image.width, y2 * image.height)
        draw.rectangle(pixel, outline=COLORS[index], width=max(3, image.width // 250))
        draw.text((pixel[0] + 4, pixel[1] + 4), f"P{index} {score:.3f}", fill=COLORS[index])
    annotated = media / f"{row['subject_id']}__sam.jpg"
    annotated_image.save(annotated, quality=88, optimize=True)
    return original, annotated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam-observations", type=Path, required=True)
    parser.add_argument("--legacy-vlm", type=Path, required=True)
    parser.add_argument("--label-observations", type=Path, required=True)
    parser.add_argument("--development-labels", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    legacy = {
        row["photo_prefilter_id"]: row
        for row in pq.read_table(
            args.legacy_vlm,
            columns=["photo_prefilter_id", "status", "decision", "reject_type"],
        ).to_pylist()
    }
    excluded = {
        row["file_location_id"]
        for row in pq.read_table(args.label_observations).to_pylist()
        if row["file_location_id"] and row["label_strength"] != "weak_geometric_positive"
    }
    excluded.update(
        row["file_location_id"]
        for row in pq.read_table(args.development_labels, columns=["file_location_id"]).to_pylist()
    )
    pools: dict[tuple[str, str], list[dict[str, Any]]] = {
        (format_name, bucket_name): []
        for format_name in FORMATS
        for bucket_name in PER_FORMAT
    }
    for raw in pq.read_table(args.sam_observations).to_pylist():
        if raw["file_location_id"] in excluded or raw["source_format"] not in FORMATS:
            continue
        bucket_name, weak_decision, weak_reject = bucket(raw, legacy)
        key = (raw["source_format"], bucket_name)
        if key not in pools:
            continue
        row = dict(raw)
        row["selection_bucket"] = bucket_name
        row["legacy_weak_decision"] = weak_decision
        row["legacy_weak_reject_type"] = weak_reject
        pools[key].append(row)
    selected = []
    used_designs: set[str] = set()
    for format_name in FORMATS:
        for bucket_name, quota in PER_FORMAT.items():
            chosen = choose(pools[(format_name, bucket_name)], quota, used_designs)
            selected.extend(chosen)
    selected.sort(key=lambda row: stable(row["file_location_id"]))
    for row in selected:
        row["subject_id"] = subject_id(row["file_location_id"])
        row["purpose"] = "fresh_whole_image_route_holdout_review"
        row["output_namespace"] = str(args.out)

    temporary = args.out.with_name(args.out.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    media = temporary / "media"
    media.mkdir(parents=True)
    input_path = temporary / "input_manifest.parquet"
    pq.write_table(pa.Table.from_pylist(selected), input_path, compression="zstd")
    roots = parse_roots(args.root)
    items = []
    review_rows = []
    for row in selected:
        original, annotated = render(row, roots, media)
        final_original = args.out / "media" / original.name
        final_annotated = args.out / "media" / annotated.name
        items.append(
            {
                "id": row["subject_id"],
                "media": {"original": str(final_original), "sam_proposals": str(final_annotated)},
                "metadata": {
                    "QUESTION": "Choose the route-aligned label using visible physical population and matcher usability.",
                    "guidance": "Use w for real populated boards that are too tiny, blurry, cropped, or occluded to match. SAM boxes are hints only.",
                },
            }
        )
        review_rows.append(
            {
                "subject_id": row["subject_id"],
                "example_id": row["example_id"],
                "file_location_id": row["file_location_id"],
                "source_dataset": row["source_dataset"],
                "source_format": row["source_format"],
                "legacy_design_ids": row["legacy_design_ids"],
                "selection_bucket": row["selection_bucket"],
                "sam_max_score": row["max_score"],
                "sam_instance_count": row["instance_count"],
                "legacy_weak_decision": row["legacy_weak_decision"],
                "legacy_weak_reject_type": row["legacy_weak_reject_type"],
                "original_media_path": str(final_original),
                "sam_media_path": str(final_annotated),
            }
        )
    quick = {
        "schema_version": "review-quick/v1",
        "task_id": "whole_image_route_holdout_v1",
        "title": "Fresh diverse whole-image PCB route holdout",
        "layout_mode": "side_by_side",
        "labels": [
            {"value": "single_populated_matchable", "title": "One matchable populated physical PCB", "hotkey": "p"},
            {"value": "multiple_populated_matchable", "title": "Multiple matchable populated physical PCBs", "hotkey": "m"},
            {"value": "mixed_populated_and_nonprimary", "title": "Matchable populated plus bare/render board(s)", "hotkey": "i"},
            {"value": "populated_physical_unmatchable", "title": "Populated physical PCB visible but unusably weak", "hotkey": "w"},
            {"value": "bare_sparse_physical_only", "title": "Only bare/sparse physical PCB surface", "hotkey": "b"},
            {"value": "render_ecad_only", "title": "Only render, ECAD, pinout, or diagram", "hotkey": "r"},
            {"value": "no_useful_visible_board", "title": "No useful visible PCB/board geometry", "hotkey": "n"},
            {"value": "unclear", "title": "Unclear", "hotkey": "x"},
        ],
        "items": items,
    }
    quick_path = temporary / "review_manifest.json"
    quick_path.write_text(json.dumps(quick, indent=2, sort_keys=True) + "\n")
    rows_path = temporary / "review_rows.parquet"
    pq.write_table(pa.Table.from_pylist(review_rows), rows_path, compression="zstd")
    bucket_counts = Counter((row["source_format"], row["selection_bucket"]) for row in selected)
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_review_ready",
        "review_images": len(selected),
        "format_counts": dict(sorted(Counter(row["source_format"] for row in selected).items())),
        "format_bucket_counts": {
            f"{format_name}/{bucket_name}": count
            for (format_name, bucket_name), count in sorted(bucket_counts.items())
        },
        "excluded_human_observed_locations": len(excluded),
        "source_images_read": True,
        "source_roots_enumerated": False,
        "source_images_copied": False,
        "source_images_modified": False,
        "source_content_hashed": False,
    }
    summary_path = temporary / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-whole-image-route-holdout-artifacts/v1",
        "inputs": {
            "sam_observations_sha256": sha256(args.sam_observations),
            "legacy_vlm_sha256": sha256(args.legacy_vlm),
            "label_observations_sha256": sha256(args.label_observations),
            "development_labels_sha256": sha256(args.development_labels),
        },
        "outputs": {
            "input_manifest.parquet": {"sha256": sha256(input_path), "rows": len(selected)},
            "review_rows.parquet": {"sha256": sha256(rows_path), "rows": len(selected)},
            "review_manifest.json": {"sha256": sha256(quick_path)},
            "summary.json": {"sha256": sha256(summary_path)},
        },
    }
    artifact_path = temporary / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (temporary / "success.json").write_text(
        json.dumps(
            {"status": "experimental_review_ready", "artifact_manifest_sha256": sha256(artifact_path)},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    os.replace(temporary, args.out)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
