"""Evaluate structured Gemini photo-router prompts on the completed 50-image review."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFile, ImageOps

from photo_ranking.gemini_batch_smoke import (
    SCHEMA,
    SYSTEM_PROMPT,
    USER_PROMPT,
    derive_route,
    parse_roots,
    sha256,
    validate_source,
)

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
VERSION = "ecad-gemini31-photo-router-prompt-bakeoff/v1"
MODEL = "gemini-3.1-flash-lite"
STRICT_PROMPT = """Inspect the entire image for visible PCB regions. Follow this checklist in order:

1. Identify the medium: physical optical photograph, render/pinout, ECAD/layout/diagram, document/screenshot, inspection imagery, unrelated, mixed, or uncertain.
2. Require visible board substrate pixels before creating a board region. Do not infer a hidden PCB because an object is electronic. Robots, enclosures, instruments, cables, components, or products are not boards unless a contiguous PCB surface is directly visible.
3. For each visible board substrate, determine physicality. Uniform vector colors, perfect orthographic geometry, drawn rectangles, component symbols, labels, and absent photographic texture indicate rendered_or_drawn. A photograph of a screen, page, or diagram does not make the depicted board physical.
4. For each physical board, determine population only from parts visibly attached or soldered to that substrate. Nearby loose components do not count. Bare means copper, mask, silkscreen, pads, holes, vias, or empty footprints without attached component bodies. Sparse_backside requires a physical board surface with visible solder joints or distinctive attached backside features.
5. Return up to five spatially distinct board regions. If no board substrate is visibly identifiable, return an empty board_regions array.

One populated or partly populated physical board in a mixed image is important even when other regions are bare or rendered. Be conservative about claiming PRIMARY evidence, but preserve uncertain board-like geometry as uncertain rather than inventing physical population."""
SAM_CONTEXT_PROMPT = STRICT_PROMPT + """

The supplied image has numbered colored boxes from a separate open-vocabulary SAM detector. Treat boxes only as localization hints: they may be false positives, may merge multiple boards, and may miss real boards. Inspect visible pixels yourself. Do not classify a boxed robot, enclosure, background, or rendered diagram as a physical populated board unless a PCB substrate is directly visible."""
CROP_CONTEXT_PROMPT = STRICT_PROMPT + """

The first image is the whole-image context. Any following images are crops from the two highest-ranked SAM board proposals, in score order. Use crops for detail but use the whole image to determine whether the medium is physical, rendered, or documentary. Crops may be false positives or may merge boards. Return coordinates relative to the first whole image; approximate coordinates are acceptable because routing facts, not localization precision, are the objective."""
VARIANTS = ("facts_v5", "strict_v6", "strict_sam_boxes_v6", "strict_context_crops_v6")
COLORS = ("#7c3aed", "#db2777", "#0891b2")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90, optimize=True)
    return buffer.getvalue()


def expected_route(row: dict[str, Any]) -> str:
    if row["has_populated_proposal"]:
        return "PRIMARY"
    if row["has_valid_board_proposal"]:
        return "FALLBACK"
    return "DEFERRED"


def make_media(
    row: dict[str, Any], roots: dict[str, Path], sam: dict[str, Any], max_side: int
) -> dict[str, list[types.Part]]:
    source = validate_source(row, roots)
    with Image.open(source) as opened:
        whole = ImageOps.exif_transpose(opened).convert("RGB")
    whole.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    original = jpeg(whole)
    boxes = (sam.get("boxes_xyxy_normalized") or [])[:3]
    annotated = whole.copy()
    draw = ImageDraw.Draw(annotated)
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        pixel = [x1 * whole.width, y1 * whole.height, x2 * whole.width, y2 * whole.height]
        draw.rectangle(pixel, outline=COLORS[index], width=max(2, whole.width // 250))
        draw.text((pixel[0] + 4, pixel[1] + 4), f"P{index}", fill=COLORS[index])
    annotated_bytes = jpeg(annotated)
    crop_parts = [types.Part.from_bytes(data=original, mime_type="image/jpeg")]
    for box in boxes[:2]:
        x1, y1, x2, y2 = box
        padding_x = (x2 - x1) * 0.08
        padding_y = (y2 - y1) * 0.08
        crop_box = (
            max(0, int((x1 - padding_x) * whole.width)),
            max(0, int((y1 - padding_y) * whole.height)),
            min(whole.width, int((x2 + padding_x) * whole.width)),
            min(whole.height, int((y2 + padding_y) * whole.height)),
        )
        if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
            crop_parts.append(
                types.Part.from_bytes(data=jpeg(whole.crop(crop_box)), mime_type="image/jpeg")
            )
    return {
        "facts_v5": [types.Part.from_bytes(data=original, mime_type="image/jpeg")],
        "strict_v6": [types.Part.from_bytes(data=original, mime_type="image/jpeg")],
        "strict_sam_boxes_v6": [
            types.Part.from_bytes(data=annotated_bytes, mime_type="image/jpeg")
        ],
        "strict_context_crops_v6": crop_parts,
    }


def prompt(variant: str) -> str:
    return {
        "facts_v5": USER_PROMPT,
        "strict_v6": STRICT_PROMPT,
        "strict_sam_boxes_v6": SAM_CONTEXT_PROMPT,
        "strict_context_crops_v6": CROP_CONTEXT_PROMPT,
    }[variant]


def normalize_baseline_route(value: str) -> str:
    return "DEFERRED" if value == "OBVIOUS_REJECT" else value


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [row for row in rows if row["status"] == "ok"]
    confusion: dict[str, Counter[str]] = {}
    for expected in ("PRIMARY", "FALLBACK", "DEFERRED"):
        confusion[expected] = Counter(
            row["predicted_route"] for row in completed if row["expected_route"] == expected
        )
    true_primary = [row for row in completed if row["expected_route"] == "PRIMARY"]
    predicted_primary = [row for row in completed if row["predicted_route"] == "PRIMARY"]
    tp = sum(row["expected_route"] == "PRIMARY" for row in predicted_primary)
    deferred_populated = sum(
        row["expected_route"] == "PRIMARY" and row["predicted_route"] == "DEFERRED"
        for row in completed
    )
    exact = sum(row["expected_route"] == row["predicted_route"] for row in completed)
    return {
        "rows": len(rows),
        "completed": len(completed),
        "errors": len(rows) - len(completed),
        "exact_route_accuracy": exact / len(completed) if completed else None,
        "route_confusion": {
            key: dict(sorted(value.items())) for key, value in confusion.items()
        },
        "primary_precision": tp / len(predicted_primary) if predicted_primary else None,
        "primary_recall": tp / len(true_primary) if true_primary else None,
        "populated_deferred": deferred_populated,
        "estimated_cost_usd": sum(row.get("estimated_cost_usd", 0) for row in completed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--sam", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set")
    labels = {row["example_id"]: row for row in pq.read_table(args.labels).to_pylist()}
    sources = {
        row["example_id"]: row for row in pq.read_table(args.manifest).to_pylist()
    }
    if set(labels) != set(sources):
        raise RuntimeError("label/manifest IDs differ")
    sam = {row["example_id"]: row for row in pq.read_table(args.sam).to_pylist()}
    if set(sam) != set(sources):
        raise RuntimeError("SAM/manifest IDs differ")
    selected = []
    for example_id in sorted(sources):
        row = dict(sources[example_id])
        row["purpose"] = "gemini31_photo_router_prompt_bakeoff"
        row["output_namespace"] = str(args.out)
        row["expected_route"] = expected_route(labels[example_id])
        selected.append(row)

    temporary = args.out.with_name(args.out.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    input_path = temporary / "input_manifest.parquet"
    pq.write_table(pa.Table.from_pylist(selected), input_path, compression="zstd")
    roots = parse_roots(args.root)
    media = {
        row["example_id"]: make_media(row, roots, sam[row["example_id"]], args.max_side)
        for row in selected
    }
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def call(row: dict[str, Any], variant: str) -> dict[str, Any]:
        started = time.monotonic()
        parts = media[row["example_id"]][variant]
        media_hash = hashlib.sha256(
            b"".join(part.inline_data.data for part in parts if part.inline_data)
        ).hexdigest()
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=[prompt(variant), *parts],
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0,
                        max_output_tokens=600,
                        response_mime_type="application/json",
                        response_json_schema=SCHEMA,
                        media_resolution=types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
                    ),
                )
                parsed = json.loads(response.text)
                predicted = derive_route(parsed)
                usage = response.usage_metadata
                usage_json = (
                    usage.model_dump(mode="json", by_alias=True, exclude_none=True)
                    if usage
                    else {}
                )
                input_tokens = int(usage_json.get("promptTokenCount", 0))
                output_tokens = int(usage_json.get("candidatesTokenCount", 0)) + int(
                    usage_json.get("thoughtsTokenCount", 0)
                )
                cost = input_tokens * 0.25 / 1_000_000 + output_tokens * 1.5 / 1_000_000
                return {
                    "example_id": row["example_id"],
                    "file_location_id": row["file_location_id"],
                    "variant": variant,
                    "expected_route": row["expected_route"],
                    "predicted_route": predicted,
                    "status": "ok",
                    "error": "",
                    "response_json": json.dumps(parsed, sort_keys=True),
                    "usage_json": json.dumps(usage_json, sort_keys=True),
                    "estimated_cost_usd": cost,
                    "request_media_sha256": media_hash,
                    "request_image_parts": len(parts),
                    "attempts": attempt,
                    "elapsed_seconds": time.monotonic() - started,
                }
            except Exception as error:
                if attempt < 3:
                    time.sleep(2**attempt)
                    continue
                return {
                    "example_id": row["example_id"],
                    "file_location_id": row["file_location_id"],
                    "variant": variant,
                    "expected_route": row["expected_route"],
                    "predicted_route": "",
                    "status": "error",
                    "error": repr(error)[:1000],
                    "response_json": "",
                    "usage_json": "{}",
                    "estimated_cost_usd": 0.0,
                    "request_media_sha256": media_hash,
                    "request_image_parts": len(parts),
                    "attempts": attempt,
                    "elapsed_seconds": time.monotonic() - started,
                }

    futures = []
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in selected:
            for variant in VARIANTS:
                futures.append(pool.submit(call, row, variant))
        for index, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if index % 25 == 0 or index == len(futures):
                print(f"completed {index}/{len(futures)}", flush=True)

    baseline_rows = []
    for row in selected:
        prediction = json.loads(labels[row["example_id"]]["cheap_vlm_json"] or "{}")
        if prediction.get("status") == "ok":
            baseline_rows.append(
                {
                    "expected_route": row["expected_route"],
                    "predicted_route": normalize_baseline_route(prediction["routing_tier"]),
                    "status": "ok",
                    "estimated_cost_usd": 0.0,
                }
            )
        else:
            baseline_rows.append(
                {
                    "expected_route": row["expected_route"],
                    "predicted_route": "",
                    "status": "error",
                    "estimated_cost_usd": 0.0,
                }
            )
    evaluation = {
        "implementation_version": VERSION,
        "status": "experimental_complete",
        "model": MODEL,
        "review_images": len(selected),
        "expected_route_counts": dict(sorted(Counter(row["expected_route"] for row in selected).items())),
        "variants": {
            "legacy_instance_router_v3": metrics(baseline_rows),
            **{
                variant: metrics([row for row in rows if row["variant"] == variant])
                for variant in VARIANTS
            },
        },
        "limitations": [
            "The 50-image set is enriched for prior VLM multiple-board predictions.",
            "Image route is aggregated from reviewed SAM proposals and does not assign cross-proposal identity.",
            "Prompt selection on this set requires a fresh disagreement holdout before production promotion.",
        ],
    }
    output_path = temporary / "predictions.parquet"
    pq.write_table(
        pa.Table.from_pylist(sorted(rows, key=lambda row: (row["variant"], row["example_id"]))),
        output_path,
        compression="zstd",
    )
    evaluation_path = temporary / "evaluation.json"
    evaluation_path.write_text(json.dumps(evaluation, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-gemini31-prompt-bakeoff-artifacts/v1",
        "inputs": {
            "manifest_sha256": sha256(args.manifest),
            "labels_sha256": sha256(args.labels),
            "sam_sha256": sha256(args.sam),
            "frozen_input_manifest_sha256": sha256(input_path),
        },
        "outputs": {
            "predictions.parquet": {"sha256": sha256(output_path), "rows": len(rows)},
            "evaluation.json": {"sha256": sha256(evaluation_path)},
        },
    }
    artifact_path = temporary / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (temporary / "success.json").write_text(
        json.dumps(
            {
                "status": "experimental_complete",
                "implementation_version": VERSION,
                "artifact_manifest_sha256": sha256(artifact_path),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    os.replace(temporary, args.out)
    print(json.dumps(evaluation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
