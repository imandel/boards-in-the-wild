"""Manifest-bound sharded board/component evidence extraction without media artifacts."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from photo_ranking.runtime_paths import parse_root_bindings, validate_catalog_source

Image.MAX_IMAGE_PIXELS = None
MODEL = "IDEA-Research/grounding-dino-tiny"
VERSION = "photo-board-component-observation/v1"
BOARD_PROMPT = "printed circuit board. populated circuit board. electronics board. pcb module."
COMPONENT_PROMPT = "integrated circuit. resistor. capacitor. connector. electronic component."


def validate(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    return validate_catalog_source(row, roots)


def in_shard(identifier: str, index: int, count: int) -> bool:
    return int.from_bytes(hashlib.sha256(identifier.encode()).digest()[:8], "big") % count == index


def infer(model: Any, processor: Any, image: Image.Image, prompt: str, threshold: float) -> tuple[list[list[float]], list[float]]:
    import torch
    from torchvision.ops import nms

    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = {key: value.cuda() for key, value in inputs.items()}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        outputs = model(**inputs)
    result = processor.post_process_grounded_object_detection(
        outputs, inputs["input_ids"], threshold=threshold, text_threshold=threshold, target_sizes=[image.size[::-1]]
    )[0]
    keep = nms(result["boxes"], result["scores"], 0.5).cpu().tolist()
    return result["boxes"][keep].cpu().tolist(), result["scores"][keep].cpu().tolist()


def record_base(row: dict[str, Any], **values: Any) -> dict[str, Any]:
    return {
        "example_id": row["example_id"],
        "file_location_id": row["file_location_id"],
        "snapshot_id": row["snapshot_id"],
        "logical_root_id": row["logical_root_id"],
        "relative_path": row["relative_path"],
        "implementation_version": VERSION,
        "model": MODEL,
        "board_prompt": BOARD_PROMPT,
        "component_prompt": COMPONENT_PROMPT,
        "board_threshold": values.pop("board_threshold"),
        "component_threshold": values.pop("component_threshold"),
        **values,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--board-threshold", type=float, default=0.16)
    parser.add_argument("--component-threshold", type=float, default=0.18)
    args = parser.parse_args()
    roots = parse_root_bindings(args.root)
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard index/count")
    if args.out.exists():
        print(f"no-op: {args.out} already exists", flush=True)
        return
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    rows = [row for row in pq.read_table(args.manifest).to_pylist() if in_shard(row["example_id"], args.shard_index, args.shard_count)]
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
    output = []
    for index, row in enumerate(rows, start=1):
        try:
            source_path = validate(row, roots)
            with Image.open(source_path) as source:
                original_size = source.size
                image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            boxes, board_scores = infer(model, processor, image, BOARD_PROMPT, args.board_threshold)
            if boxes:
                x1, y1, x2, y2 = boxes[0]
                padding = 0.05 * max(x2 - x1, y2 - y1)
                crop = image.crop((max(0, int(x1 - padding)), max(0, int(y1 - padding)), min(image.width, int(x2 + padding)), min(image.height, int(y2 + padding))))
                _, component_scores = infer(model, processor, crop, COMPONENT_PROMPT, args.component_threshold)
                output.append(record_base(row, board_threshold=args.board_threshold, component_threshold=args.component_threshold, status="ok", image_width=original_size[0], image_height=original_size[1], detector_width=image.width, detector_height=image.height, board_score=board_scores[0], component_count=len(component_scores), component_evidence=float(sum(component_scores)), board_bbox_xyxy_normalized=[x1 / image.width, y1 / image.height, x2 / image.width, y2 / image.height], board_area_fraction=float((x2 - x1) * (y2 - y1) / (image.width * image.height)), error=""))
            else:
                output.append(record_base(row, board_threshold=args.board_threshold, component_threshold=args.component_threshold, status="no_board_proposal", image_width=original_size[0], image_height=original_size[1], detector_width=image.width, detector_height=image.height, board_score=0.0, component_count=0, component_evidence=0.0, board_bbox_xyxy_normalized=None, board_area_fraction=0.0, error=""))
        except Exception as error:
            output.append(record_base(row, board_threshold=args.board_threshold, component_threshold=args.component_threshold, status="error", image_width=None, image_height=None, detector_width=None, detector_height=None, board_score=0.0, component_count=0, component_evidence=0.0, board_bbox_xyxy_normalized=None, board_area_fraction=0.0, error=repr(error)[:500]))
        if index % 50 == 0 or index == len(rows):
            print(f"shard {args.shard_index}: {index}/{len(rows)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(output), temporary, compression="zstd")
    os.replace(temporary, args.out)


if __name__ == "__main__":
    main()
