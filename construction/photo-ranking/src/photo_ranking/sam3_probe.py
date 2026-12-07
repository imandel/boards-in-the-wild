"""Manifest-bound SAM 3.1 open-vocabulary image probe."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFile, ImageOps

from photo_ranking.runtime_paths import parse_root_bindings, validate_catalog_source

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
VERSION = "ecad-sam3.1-open-vocabulary-probe/v2"
UPSTREAM_COMMIT = "5dd401d1c5c1d5c3eedff06d41b77af824517619"
CHECKPOINT_REPOSITORY = "facebook/sam3.1"
CHECKPOINT_REVISION = "daa63191845a41281374e725f4c9e51c7a824460"
DEFAULT_PROMPTS = (
    "printed circuit board",
    "circuit board",
    "electronics board",
    "PCB",
    "populated printed circuit board",
    "populated circuit board",
    "assembled circuit board",
    "bare printed circuit board",
    "electronic component",
    "integrated circuit",
    "connector",
    "capacitor",
    "resistor",
)
def validate_source(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    return validate_catalog_source(row, roots)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def in_shard(identifier: str, shard_index: int, shard_count: int) -> bool:
    value = int.from_bytes(hashlib.sha256(identifier.encode()).digest()[:8], "big")
    return value % shard_count == shard_index


def summarize_prediction(output: dict[str, Any], width: int, height: int, top_n: int) -> dict[str, Any]:
    import torch

    scores = output["scores"].detach().float()
    boxes = output["boxes"].detach().float()
    masks = output["masks"].detach()
    if scores.numel() == 0:
        return {
            "instance_count": 0,
            "max_score": 0.0,
            "score_sum": 0.0,
            "scores": [],
            "boxes_xyxy_normalized": [],
            "mask_area_fractions": [],
            "mask_union_area_fraction": 0.0,
        }
    order = torch.argsort(scores, descending=True)[:top_n]
    scores = scores[order]
    boxes = boxes[order]
    masks = masks[order]
    scale = torch.tensor([width, height, width, height], device=boxes.device)
    normalized_boxes = (boxes / scale).clamp(0, 1)
    area_fractions = masks.float().flatten(1).mean(1)
    union_fraction = masks.any(dim=0).float().mean()
    return {
        "instance_count": int(output["scores"].numel()),
        "max_score": float(scores[0].item()),
        "score_sum": float(output["scores"].float().sum().item()),
        "scores": scores.cpu().tolist(),
        "boxes_xyxy_normalized": normalized_boxes.cpu().tolist(),
        "mask_area_fractions": area_fractions.cpu().tolist(),
        "mask_union_area_fraction": float(union_fraction.item()),
    }


def save_overlay(prediction: dict[str, Any], image: Image.Image, destination: Path) -> None:
    import numpy as np
    import torch

    scores = prediction["scores"].detach().float()
    boxes = prediction["boxes"].detach().float()
    masks = prediction["masks"].detach()
    order = torch.argsort(scores, descending=True)[:3]
    canvas = np.asarray(image).copy()
    colors = np.asarray(((124, 58, 237), (219, 39, 119), (8, 145, 178)), dtype=np.float32)
    for color, mask in zip(colors, masks[order], strict=False):
        selected = mask.squeeze().cpu().numpy().astype(bool)
        canvas[selected] = (0.58 * canvas[selected] + 0.42 * color).astype(np.uint8)
    rendered = Image.fromarray(canvas)
    draw = ImageDraw.Draw(rendered)
    for index, box in enumerate(boxes[order].cpu().tolist()):
        draw.rectangle(box, outline=tuple(colors[index].astype(int)), width=4)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    rendered.save(temporary, format="JPEG", quality=86)
    os.replace(temporary, destination)


def build_sam31_image_detector(checkpoint: Path) -> Any:
    from importlib.resources import files

    import torch
    from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
    from sam3.model.vl_combiner import SAM3VLBackboneTri
    from sam3.model_builder import (
        _create_dot_product_scoring,
        _create_geometry_encoder,
        _create_multiplex_tri_backbone,
        _create_sam3_transformer,
        _create_segmentation_head,
        _create_text_encoder,
    )

    visual = _create_multiplex_tri_backbone(use_fa3=False, use_rope_real=False)
    text = _create_text_encoder(str(files("sam3").joinpath("assets/bpe_simple_vocab_16e6.txt.gz")))
    model = Sam3MultiplexDetector(
        num_feature_levels=1,
        backbone=SAM3VLBackboneTri(scalp=0, visual=visual, text=text),
        transformer=_create_sam3_transformer(use_fa3=False),
        segmentation_head=_create_segmentation_head(use_fa3=False),
        semantic_segmentation_head=None,
        input_geometry_encoder=_create_geometry_encoder(),
        use_early_fusion=True,
        use_dot_prod_scoring=True,
        dot_prod_scoring=_create_dot_product_scoring(),
        supervise_joint_box_scores=True,
        is_multiplex=True,
    )
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    raw = raw.get("model", raw)
    detector = {key.removeprefix("detector."): value for key, value in raw.items() if key.startswith("detector.")}
    missing, unexpected = model.load_state_dict(detector, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"SAM 3.1 detector checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return model.cuda().eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", action="append", dest="prompts")
    parser.add_argument("--confidence-threshold", type=float, default=0.05)
    parser.add_argument("--max-image-edge", type=int, default=1600)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--skip-checkpoint-hash", action="store_true")
    parser.add_argument("--overlay-dir", type=Path)
    parser.add_argument("--overlay-prompt", default="electronics board")
    args = parser.parse_args()
    roots = parse_root_bindings(args.root)
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard index/count")
    if args.out.exists():
        print(f"no-op: {args.out} already exists", flush=True)
        return
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.skip_checkpoint_hash and sha256(args.checkpoint) != args.checkpoint_sha256:
        raise RuntimeError("checkpoint SHA-256 mismatch")

    import torch
    from sam3.model.sam3_image_processor import Sam3Processor

    rows = [
        row
        for row in pq.read_table(args.manifest).to_pylist()
        if in_shard(row["example_id"], args.shard_index, args.shard_count)
    ]
    prompts = tuple(args.prompts or DEFAULT_PROMPTS)
    if args.overlay_dir is not None:
        args.overlay_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model = build_sam31_image_detector(args.checkpoint)
    processor = Sam3Processor(model, confidence_threshold=args.confidence_threshold)
    model_load_seconds = time.monotonic() - started
    output_rows: list[dict[str, Any]] = []
    image_failures = 0
    for index, row in enumerate(rows, start=1):
        image_started = time.monotonic()
        try:
            source_path = validate_source(row, roots)
            with Image.open(source_path) as source:
                original_width, original_height = source.size
                image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((args.max_image_edge, args.max_image_edge), Image.Resampling.LANCZOS)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                state = processor.set_image(image)
                backbone_seconds = time.monotonic() - image_started
                for prompt in prompts:
                    prompt_started = time.monotonic()
                    prediction = processor.set_text_prompt(prompt, state)
                    summary = summarize_prediction(prediction, image.width, image.height, args.top_n)
                    if args.overlay_dir is not None and prompt == args.overlay_prompt:
                        save_overlay(prediction, image, args.overlay_dir / f"{row['example_id']}.jpg")
                    output_rows.append(
                        {
                            "example_id": row["example_id"],
                            "file_location_id": row["file_location_id"],
                            "benchmark_class": row.get("benchmark_class", ""),
                            "target_label": row.get("target_label", ""),
                            "prompt": prompt,
                            "status": "ok",
                            "error": "",
                            "original_width": original_width,
                            "original_height": original_height,
                            "inference_width": image.width,
                            "inference_height": image.height,
                            "backbone_seconds": backbone_seconds,
                            "prompt_seconds": time.monotonic() - prompt_started,
                            **summary,
                        }
                    )
        except Exception as error:
            image_failures += 1
            output_rows.append(
                {
                    "example_id": row["example_id"],
                    "file_location_id": row["file_location_id"],
                    "benchmark_class": row.get("benchmark_class", ""),
                    "target_label": row.get("target_label", ""),
                    "prompt": "",
                    "status": "error",
                    "error": repr(error)[:1000],
                }
            )
        if index % 5 == 0 or index == len(rows):
            print(f"shard {args.shard_index}: {index}/{len(rows)} failures={image_failures}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".partial")
    pq.write_table(pa.Table.from_pylist(output_rows), temporary, compression="zstd")
    os.replace(temporary, args.out)
    metadata = {
        "implementation_version": VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "checkpoint_repository": CHECKPOINT_REPOSITORY,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_sha256": args.checkpoint_sha256,
        "detector_architecture": "sam3.1-multiplex-tri-neck",
        "confidence_threshold": args.confidence_threshold,
        "prompts": prompts,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "planned_images": len(rows),
        "image_failures": image_failures,
        "output_rows": len(output_rows),
        "model_load_seconds": model_load_seconds,
        "elapsed_seconds": time.monotonic() - started,
        "overlay_prompt": args.overlay_prompt if args.overlay_dir is not None else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(),
    }
    metadata_path = args.out.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
