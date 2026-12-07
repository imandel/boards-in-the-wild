"""Build a canonical per-SAM-proposal mixed-board review manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont, ImageOps

from photo_ranking.runtime_paths import parse_root_bindings, validate_catalog_source

COLORS = ("#7c3aed", "#db2777", "#0891b2")


def read(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def stable_id(example_id: str, proposal_index: int) -> str:
    digest = hashlib.sha256(f"sam3_mixed_instance_review/v1\0{example_id}\0{proposal_index}".encode()).hexdigest()
    return f"sam3_instance_{digest[:24]}"


def validate(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    return validate_catalog_source(row, roots)


def draw_context(image: Image.Image, boxes: list[list[float]], scores: list[float]) -> Image.Image:
    rendered = image.copy()
    rendered.thumbnail((1100, 750), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(rendered)
    font = ImageFont.load_default(size=20)
    for index, (box, score, color) in enumerate(zip(boxes, scores, COLORS, strict=False)):
        x1, y1, x2, y2 = box
        pixel_box = (x1 * rendered.width, y1 * rendered.height, x2 * rendered.width, y2 * rendered.height)
        draw.rectangle(pixel_box, outline=color, width=5)
        label = f"P{index} {score:.3f}"
        anchor = (max(0, int(pixel_box[0])), max(0, int(pixel_box[1]) - 22))
        draw.rectangle((anchor[0], anchor[1], anchor[0] + 115, anchor[1] + 22), fill=color)
        draw.text(anchor, label, fill="white", font=font)
    return rendered


def crop_proposal(image: Image.Image, box: list[float]) -> Image.Image:
    x1, y1, x2, y2 = box
    px = [x1 * image.width, y1 * image.height, x2 * image.width, y2 * image.height]
    padding = 0.08 * max(px[2] - px[0], px[3] - px[1])
    bounds = (
        max(0, int(px[0] - padding)),
        max(0, int(px[1] - padding)),
        min(image.width, int(px[2] + padding)),
        min(image.height, int(px[3] + padding)),
    )
    crop = image.crop(bounds)
    crop.thumbnail((750, 750), Image.Resampling.LANCZOS)
    return crop


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--seed-evidence", type=Path, required=True)
    parser.add_argument("--sam", type=Path, required=True)
    parser.add_argument("--sam-overlays", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roots = parse_root_bindings(args.root)
    media = args.out / "proposal_media"
    quick_path = args.out / "review_manifest.json"
    rows_path = args.out / "proposal_review_rows.parquet"
    if media.exists() or quick_path.exists() or rows_path.exists():
        raise RuntimeError("review outputs exist; use a fresh namespace")
    media.mkdir(parents=True)
    manifest = {row["example_id"]: row for row in read(args.manifest)}
    evidence = {row["example_id"]: row for row in read(args.seed_evidence)}
    sam = {row["example_id"]: row for row in read(args.sam)}
    if set(manifest) != set(evidence) or set(manifest) != set(sam):
        raise RuntimeError("manifest/evidence/SAM IDs do not match")
    items = []
    proposal_rows = []
    no_proposal = 0
    for example_id in sorted(manifest):
        source = manifest[example_id]
        seed = evidence[example_id]
        prediction = sam[example_id]
        path = validate(source, roots)
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        scores = [float(value) for value in prediction.get("scores", [])]
        boxes = prediction.get("boxes_xyxy_normalized", [])
        proposal_limit = 3 if seed["seed_reason"] == "vlm_multiple_board_union" else 1
        scores = scores[:proposal_limit]
        boxes = boxes[:proposal_limit]
        context = draw_context(image, boxes, scores)
        context_path = media / f"{example_id}__context.jpg"
        context.save(context_path, quality=86)
        overlay_path = args.sam_overlays / f"{example_id}.jpg"
        cheap = json.loads(seed["cheap_vlm_json"] or "{}")
        premium = json.loads(seed["premium_vlm_json"] or "{}")
        candidates: list[tuple[int, list[float] | None, float]] = [
            (index, box, scores[index]) for index, box in enumerate(boxes)
        ]
        if not candidates:
            no_proposal += 1
            candidates = [(-1, None, 0.0)]
        for proposal_index, box, score in candidates:
            crop = image.copy() if box is None else crop_proposal(image, box)
            crop.thumbnail((750, 750), Image.Resampling.LANCZOS)
            item_id = stable_id(example_id, proposal_index)
            crop_path = media / f"{item_id}__crop.jpg"
            crop.save(crop_path, quality=88)
            metadata = {
                "QUESTION": "Classify this SAM proposal. Is it a populated physical board, bare/sparse physical board, render/diagram, not a board/bad crop, or unclear?",
                "proposal": f"P{proposal_index}" if proposal_index >= 0 else "NO_SAM_PROPOSAL (full image)",
                "sam_score": f"{score:.4f}",
                "seed_reason": seed["seed_reason"],
                "existing_human_decision": seed["human_decision"],
                "existing_human_comment": seed["human_comment"],
                "gemini_3_1": f"route={cheap.get('routing_tier')} kind={cheap.get('image_kind')} multiple={cheap.get('multiple_boards')}",
                "gemini_3_5": f"route={premium.get('routing_tier')} kind={premium.get('image_kind')} multiple={premium.get('multiple_boards')}",
                "relative_path": source["relative_path"],
            }
            media_map = {"context": str(context_path), "proposal_crop": str(crop_path)}
            if overlay_path.is_file():
                media_map["sam_mask_overlay"] = str(overlay_path)
            items.append({"id": item_id, "media": media_map, "metadata": metadata})
            proposal_rows.append(
                {
                    "subject_id": item_id,
                    "example_id": example_id,
                    "file_location_id": source["file_location_id"],
                    "proposal_index": proposal_index,
                    "sam_score": score,
                    "bbox_xyxy_normalized": box,
                    "seed_reason": seed["seed_reason"],
                    "source_challenge_id": seed["source_challenge_id"],
                    "source_photo_path": source["source_photo_path"],
                    "context_media_path": str(context_path),
                    "crop_media_path": str(crop_path),
                    "sam_overlay_path": str(overlay_path) if overlay_path.is_file() else "",
                }
            )
    quick = {
        "schema_version": "review-quick/v1",
        "task_id": "sam3_mixed_instance_review_v1",
        "title": "SAM 3.1 mixed/multi-board proposal semantics",
        "layout_mode": "side_by_side",
        "labels": [
            {"value": "populated_physical", "title": "Populated physical board", "hotkey": "p"},
            {"value": "bare_or_sparse_physical", "title": "Bare or sparse physical board", "hotkey": "b"},
            {"value": "render_or_diagram", "title": "Render, diagram, or screenshot board", "hotkey": "r"},
            {"value": "not_a_board_or_bad_crop", "title": "Not a board or unusable proposal", "hotkey": "n"},
            {"value": "unclear", "title": "Unclear", "hotkey": "x"},
        ],
        "items": items,
    }
    quick_path.write_text(json.dumps(quick, indent=2, sort_keys=True) + "\n")
    pq.write_table(pa.Table.from_pylist(proposal_rows), rows_path, compression="zstd")
    summary = {
        "schema_version": "sam3-mixed-instance-review-build/v1",
        "seed_images": len(manifest),
        "review_subjects": len(items),
        "no_sam_proposal_images": no_proposal,
        "seed_reason_counts": dict(sorted(Counter(row["seed_reason"] for row in proposal_rows).items())),
        "source_roots_enumerated": False,
        "source_images_read": True,
        "source_images_copied": False,
        "source_images_modified": False,
        "source_content_hashed": False,
    }
    (args.out / "review_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
