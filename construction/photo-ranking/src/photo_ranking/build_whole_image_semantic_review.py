"""Build a targeted whole-image semantic review from accepted manifested photos."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFile, ImageOps

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
VERSION = "ecad-whole-image-semantic-review-build/v2"
COLORS = ("#7c3aed", "#db2777", "#0891b2")
QUOTAS = {
    "sam_positive_match_candidate": 25,
    "sam_positive_bare": 25,
    "sam_positive_render": 25,
    "sam_positive_nonboard": 15,
    "sam_zero_match_candidate": 15,
    "sam_zero_bare": 5,
    "sam_zero_render": 5,
    "sam_zero_nonboard": 5,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_roots(values: list[str]) -> dict[str, Path]:
    roots = {}
    for value in values:
        logical, separator, path = value.partition("=")
        if not separator:
            raise ValueError(f"invalid --root: {value}")
        roots[logical] = Path(path)
    return roots


def validate_source(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    root = roots.get(row["logical_root_id"])
    if root is None:
        raise RuntimeError(f"unconfigured logical root: {row['logical_root_id']}")
    source = Path(row["source_photo_path"])
    if str(source) != str(root / row["relative_path"]):
        raise RuntimeError(f"lexical containment mismatch: {source}")
    metadata = os.stat(source, follow_symlinks=False)
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f"not a regular file: {source}")
    if metadata.st_size != row["catalog_size_bytes"] or metadata.st_mtime_ns != row["catalog_mtime_ns"]:
        raise RuntimeError(f"catalog fingerprint drift: {source}")
    return source


def stable_hash(value: str) -> str:
    return hashlib.sha256(f"whole-image-semantic-review/v1\0{value}".encode()).hexdigest()


def subject_id(file_location_id: str) -> str:
    return "whole_photo_semantic_" + stable_hash(file_location_id)[:24]


def bucket(row: dict[str, Any], legacy: dict[str, dict[str, Any]]) -> tuple[str, str, str]:
    observations = [legacy[item] for item in row["legacy_photo_prefilter_ids"] if item in legacy]
    ok = [item for item in observations if item["status"] == "ok"]
    if any(item["decision"] == "MATCH_CANDIDATE" for item in ok):
        semantic = "match_candidate"
        decision = "MATCH_CANDIDATE"
        reject_type = ""
    else:
        reject_counts = Counter(item["reject_type"] for item in ok)
        reject_type = reject_counts.most_common(1)[0][0] if reject_counts else ""
        decision = "REJECT" if reject_counts else "UNKNOWN"
        semantic = {
            "BARE_UNPOPULATED_PCB": "bare",
            "ECAD_RENDER_LAYOUT": "render",
            "NON_BOARD_PRODUCT_DOC": "nonboard",
        }.get(reject_type, "other")
    sam = "sam_positive" if row["instance_count"] > 0 else "sam_zero"
    return f"{sam}_{semantic}", decision, reject_type


def choose(rows: list[dict[str, Any]], quota: int) -> list[dict[str, Any]]:
    chosen = []
    designs = set()
    ordered = sorted(rows, key=lambda row: stable_hash(row["file_location_id"]))
    for row in ordered:
        design = (row["legacy_design_ids"] or [row["file_location_id"]])[0]
        if design in designs:
            continue
        chosen.append(row)
        designs.add(design)
        if len(chosen) == quota:
            return chosen
    for row in ordered:
        if row in chosen:
            continue
        chosen.append(row)
        if len(chosen) == quota:
            return chosen
    raise RuntimeError(f"insufficient rows for quota {quota}: got {len(chosen)}")


def render_media(row: dict[str, Any], roots: dict[str, Path], media: Path) -> tuple[Path, Path]:
    source = validate_source(row, roots)
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail((1100, 800), Image.Resampling.LANCZOS)
    original_path = media / f"{row['subject_id']}__original.jpg"
    image.save(original_path, quality=88, optimize=True)
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for index, (box, score) in enumerate(
        zip(row["boxes_xyxy_normalized"][:3], row["scores"][:3], strict=False)
    ):
        x1, y1, x2, y2 = box
        pixel = (x1 * image.width, y1 * image.height, x2 * image.width, y2 * image.height)
        width = max(3, image.width // 250)
        draw.rectangle(pixel, outline=COLORS[index], width=width)
        draw.text((pixel[0] + 4, pixel[1] + 4), f"P{index} {score:.3f}", fill=COLORS[index])
    annotated_path = media / f"{row['subject_id']}__sam.jpg"
    annotated.save(annotated_path, quality=88, optimize=True)
    return original_path, annotated_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam-observations", type=Path, required=True)
    parser.add_argument("--legacy-vlm", type=Path, required=True)
    parser.add_argument("--label-observations", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    sam_rows = pq.read_table(args.sam_observations).to_pylist()
    legacy = {
        row["photo_prefilter_id"]: row
        for row in pq.read_table(
            args.legacy_vlm,
            columns=["photo_prefilter_id", "status", "decision", "reject_type"],
        ).to_pylist()
    }
    excluded_locations = {
        row["file_location_id"]
        for row in pq.read_table(args.label_observations).to_pylist()
        if row["file_location_id"] and row["label_strength"] != "weak_geometric_positive"
    }
    available: dict[str, list[dict[str, Any]]] = {name: [] for name in QUOTAS}
    for raw in sam_rows:
        if raw["file_location_id"] in excluded_locations:
            continue
        name, decision, reject_type = bucket(raw, legacy)
        if name not in available:
            continue
        row = dict(raw)
        row["selection_bucket"] = name
        row["legacy_weak_decision"] = decision
        row["legacy_weak_reject_type"] = reject_type
        available[name].append(row)
    selected = []
    for name, quota in QUOTAS.items():
        selected.extend(choose(available[name], quota))
    selected.sort(key=lambda row: stable_hash(row["file_location_id"]))
    for row in selected:
        row["subject_id"] = subject_id(row["file_location_id"])
        row["purpose"] = "whole_image_semantic_prompt_optimization_review"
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
        original, annotated = render_media(row, roots, media)
        final_original = args.out / "media" / original.name
        final_annotated = args.out / "media" / annotated.name
        items.append(
            {
                "id": row["subject_id"],
                "media": {"original": str(final_original), "sam_proposals": str(final_annotated)},
                "metadata": {
                    "QUESTION": "Classify the whole image. Is any real populated PCB surface directly visible?",
                    "instruction": "Use the original as authority. SAM boxes are hints only and may be wrong or absent.",
                },
            }
        )
        review_rows.append(
            {
                "subject_id": row["subject_id"],
                "example_id": row["example_id"],
                "file_location_id": row["file_location_id"],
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
        "task_id": "whole_image_semantic_review_v2",
        "title": "Whole-image PCB semantic routing",
        "layout_mode": "side_by_side",
        "labels": [
            {"value": "single_populated_physical_visible", "title": "One physical populated/partial PCB visible", "hotkey": "p"},
            {"value": "multiple_populated_physical_visible", "title": "Multiple populated physical PCBs visible", "hotkey": "m"},
            {"value": "bare_sparse_physical_only", "title": "Only physical bare/sparse PCB", "hotkey": "b"},
            {"value": "render_ecad_only", "title": "Only render, ECAD, pinout, or board diagram", "hotkey": "r"},
            {"value": "mixed_populated_and_nonprimary", "title": "Populated physical plus bare/render board(s)", "hotkey": "i"},
            {"value": "no_useful_visible_board", "title": "No useful visible PCB surface", "hotkey": "n"},
            {"value": "unclear", "title": "Unclear", "hotkey": "x"},
        ],
        "items": items,
    }
    quick_path = temporary / "review_manifest.json"
    quick_path.write_text(json.dumps(quick, indent=2, sort_keys=True) + "\n")
    rows_path = temporary / "review_rows.parquet"
    pq.write_table(pa.Table.from_pylist(review_rows), rows_path, compression="zstd")
    summary = {
        "implementation_version": VERSION,
        "status": "experimental_review_ready",
        "review_images": len(selected),
        "selection_bucket_counts": dict(sorted(Counter(row["selection_bucket"] for row in selected).items())),
        "excluded_previously_observed_locations": len(excluded_locations),
        "source_roots_enumerated": False,
        "source_images_read": True,
        "source_images_copied": False,
        "source_images_modified": False,
        "source_content_hashed": False,
    }
    summary_path = temporary / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-whole-image-semantic-review-artifacts/v2",
        "inputs": {
            "sam_observations_sha256": sha256(args.sam_observations),
            "legacy_vlm_sha256": sha256(args.legacy_vlm),
            "label_observations_sha256": sha256(args.label_observations),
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
