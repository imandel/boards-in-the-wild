"""Evaluate compact Gemini whole-image semantic prompts on exact human labels."""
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
from PIL import Image, ImageFile, ImageOps

from photo_ranking.gemini_batch_smoke import parse_roots, sha256, validate_source

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
VERSION = "ecad-gemini31-whole-image-semantic-prompts/v2"
MODEL = "gemini-3.1-flash-lite"
VARIANTS = ("compact_facts_v1", "visible_substrate_v2", "cost_sensitive_v3")
SYSTEM = """You classify whole images before expensive PCB CAD-to-photo matching. Report only directly visible evidence. Do not infer hidden electronics. Distinguish physical optical photographs from renders, ECAD layouts, diagrams, documents, and unrelated products. Return only the requested JSON."""
COMMON = """Classify the entire image using these definitions:
- A populated physical board is an optical photograph where a PCB substrate is directly visible and component bodies or connectors are visibly attached or soldered to that substrate.
- Partial includes a visible physical PCB with some attached parts despite crop or occlusion.
- A sparse backside is a visible physical reverse side with solder joints or distinctive attached backside features. A visible side containing only mask, copper, silkscreen, pads, holes, vias, or empty footprints is bare even if the hidden front may be populated.
- Render/ECAD includes realistic renders, pinout graphics, board diagrams, screenshots, and flat layouts. A photograph of a screen or printed diagram does not make the depicted PCB physical.
- Robots, enclosures, instruments, cables, components, and electronic products do not contain a visible PCB unless contiguous board-substrate pixels can actually be seen.
- Blurriness and crop affect registration_usability but do not change physical population when attached parts remain visible.
- Count spatially distinct populated physical PCB instances as zero, one, or multiple. Front and back boards shown together are multiple instances.
- A mixed image has populated physical PCB evidence plus a bare physical or rendered/ECAD board elsewhere.
"""
PROMPTS = {
    "compact_facts_v1": COMMON
    + "\nReturn the visible facts. Use uncertain rather than guessing when evidence is ambiguous.",
    "visible_substrate_v2": COMMON
    + """
Apply this checklist before answering:
1. Identify the image medium.
2. Locate directly visible contiguous PCB substrate, ignoring probable hidden electronics.
3. Decide physical versus rendered/drawn from texture, lighting, perspective, vector colors, symbols, and labels.
4. Decide population only from parts visibly attached to the board surface.
5. Count distinct populated physical instances and separately report bare and rendered evidence.
If no PCB substrate or useful board depiction is visible, all three board-presence fields must be no.""",
    "cost_sensitive_v3": COMMON
    + """
The primary matcher queue must contain real visible populated physical boards. Bare boards and renders are useful only as fallback geometry. Documents and unrelated products should be deferred. False claims of populated physical boards waste matching, but missing a real populated board loses data. Check especially for tiny boards, inset photos, multiple boards, bare reverse sides, annotation overlays, and realistic renders. Report uncertain when pixels cannot support a definite fact.""",
}
SCHEMA = {
    "type": "object",
    "properties": {
        "image_kind": {
            "type": "string",
            "enum": [
                "physical_photo",
                "render_or_pinout",
                "ecad_layout_or_diagram",
                "document_or_screenshot",
                "inspection_image",
                "unrelated",
                "mixed",
                "uncertain",
            ],
        },
        "visible_populated_physical_board": {
            "type": "string",
            "enum": ["yes", "no", "uncertain"],
        },
        "visible_populated_board_count": {
            "type": "string",
            "enum": ["zero", "one", "multiple", "uncertain"],
        },
        "visible_bare_sparse_physical_board": {
            "type": "string",
            "enum": ["yes", "no", "uncertain"],
        },
        "visible_render_ecad_board": {
            "type": "string",
            "enum": ["yes", "no", "uncertain"],
        },
        "registration_usability": {
            "type": "string",
            "enum": ["likely", "possible", "unlikely", "uncertain"],
        },
        "reason": {"type": "string"},
    },
    "required": [
        "image_kind",
        "visible_populated_physical_board",
        "visible_populated_board_count",
        "visible_bare_sparse_physical_board",
        "visible_render_ecad_board",
        "registration_usability",
        "reason",
    ],
}


def encode(row: dict[str, Any], roots: dict[str, Path], max_side: int) -> bytes:
    source = validate_source(row, roots)
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90, optimize=True)
    return buffer.getvalue()


def predicted_route(value: dict[str, Any]) -> str:
    label = predicted_label(value)
    if label in {
        "single_populated_matchable",
        "multiple_populated_matchable",
        "mixed_populated_and_nonprimary",
    }:
        return "PRIMARY"
    if label in {"bare_sparse_physical_only", "render_ecad_only", "unclear"}:
        return "FALLBACK"
    return "DEFERRED"


def predicted_label(value: dict[str, Any]) -> str:
    populated = value["visible_populated_physical_board"]
    count = value["visible_populated_board_count"]
    bare = value["visible_bare_sparse_physical_board"]
    render = value["visible_render_ecad_board"]
    usability = value["registration_usability"]
    if populated == "yes" and usability == "unlikely":
        return "populated_physical_unmatchable"
    if populated == "yes" and (bare == "yes" or render == "yes"):
        return "mixed_populated_and_nonprimary"
    if populated == "yes" and count == "multiple":
        return "multiple_populated_matchable"
    if populated == "yes":
        return "single_populated_matchable"
    if bare == "yes":
        return "bare_sparse_physical_only"
    if render == "yes":
        return "render_ecad_only"
    if "uncertain" in {populated, bare, render}:
        return "unclear"
    return "no_useful_visible_board"


def division(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [row for row in rows if row["status"] == "ok"]
    expected_primary = [row for row in ok if row["expected_route"] == "PRIMARY"]
    predicted_primary_rows = [row for row in ok if row["predicted_route"] == "PRIMARY"]
    primary_tp = sum(row["expected_route"] == "PRIMARY" for row in predicted_primary_rows)
    expected_deferred = [row for row in ok if row["expected_route"] == "DEFERRED"]
    predicted_deferred_rows = [row for row in ok if row["predicted_route"] == "DEFERRED"]
    deferred_tp = sum(row["expected_route"] == "DEFERRED" for row in predicted_deferred_rows)
    route_confusion = {}
    for expected in ("PRIMARY", "FALLBACK", "DEFERRED"):
        route_confusion[expected] = dict(
            sorted(
                Counter(
                    row["predicted_route"]
                    for row in ok
                    if row["expected_route"] == expected
                ).items()
            )
        )
    label_counts = Counter(row["expected_label"] for row in ok)
    recalls = {
        label: division(
            sum(
                row["expected_label"] == label and row["predicted_label"] == label
                for row in ok
            ),
            count,
        )
        for label, count in sorted(label_counts.items())
    }
    return {
        "rows": len(rows),
        "completed": len(ok),
        "errors": len(rows) - len(ok),
        "route_accuracy": division(
            sum(row["expected_route"] == row["predicted_route"] for row in ok), len(ok)
        ),
        "route_confusion": route_confusion,
        "primary_precision": division(primary_tp, len(predicted_primary_rows)),
        "primary_recall": division(primary_tp, len(expected_primary)),
        "populated_deferred": sum(
            row["expected_route"] == "PRIMARY" and row["predicted_route"] == "DEFERRED"
            for row in ok
        ),
        "deferred_precision": division(deferred_tp, len(predicted_deferred_rows)),
        "deferred_recall": division(deferred_tp, len(expected_deferred)),
        "semantic_label_accuracy": division(
            sum(row["expected_label"] == row["predicted_label"] for row in ok), len(ok)
        ),
        "semantic_label_recall": recalls,
        "predicted_primary_rows": len(predicted_primary_rows),
        "estimated_standard_cost_usd": sum(row["estimated_cost_usd"] for row in ok),
        "projected_batch_cost_79144_usd": division(
            sum(row["estimated_cost_usd"] for row in ok), 2 * len(ok)
        )
        * 79_144
        if ok
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-side", type=int, default=768)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set")
    labels = {
        row["file_location_id"]: row for row in pq.read_table(args.labels).to_pylist()
    }
    sources = {
        row["file_location_id"]: row
        for row in pq.read_table(args.input_manifest).to_pylist()
    }
    if set(labels) != set(sources):
        raise RuntimeError("label/input manifest locations differ")
    selected = []
    for location_id in sorted(labels):
        row = dict(sources[location_id])
        row["purpose"] = "gemini31_whole_image_semantic_prompt_evaluation"
        row["output_namespace"] = str(args.out)
        row["expected_label"] = labels[location_id]["interpreted_human_label"]
        row["expected_route"] = labels[location_id]["semantic_route"]
        selected.append(row)
    temporary = args.out.with_name(args.out.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    frozen_path = temporary / "input_manifest.parquet"
    pq.write_table(pa.Table.from_pylist(selected), frozen_path, compression="zstd")
    roots = parse_roots(args.root)
    media = {row["file_location_id"]: encode(row, roots, args.max_side) for row in selected}
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def call(row: dict[str, Any], variant: str) -> dict[str, Any]:
        started = time.monotonic()
        encoded = media[row["file_location_id"]]
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=[
                        PROMPTS[variant],
                        types.Part.from_bytes(data=encoded, mime_type="image/jpeg"),
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM,
                        temperature=0,
                        max_output_tokens=400,
                        response_mime_type="application/json",
                        response_json_schema=SCHEMA,
                        media_resolution=types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
                    ),
                )
                parsed = json.loads(response.text)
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
                    "expected_label": row["expected_label"],
                    "expected_route": row["expected_route"],
                    "predicted_label": predicted_label(parsed),
                    "predicted_route": predicted_route(parsed),
                    "status": "ok",
                    "error": "",
                    "response_json": json.dumps(parsed, sort_keys=True),
                    "usage_json": json.dumps(usage_json, sort_keys=True),
                    "estimated_cost_usd": cost,
                    "request_media_sha256": hashlib.sha256(encoded).hexdigest(),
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
                    "expected_label": row["expected_label"],
                    "expected_route": row["expected_route"],
                    "predicted_label": "",
                    "predicted_route": "",
                    "status": "error",
                    "error": repr(error)[:1000],
                    "response_json": "",
                    "usage_json": "{}",
                    "estimated_cost_usd": 0.0,
                    "request_media_sha256": hashlib.sha256(encoded).hexdigest(),
                    "attempts": attempt,
                    "elapsed_seconds": time.monotonic() - started,
                }

    predictions = []
    futures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in selected:
            for variant in VARIANTS:
                futures.append(pool.submit(call, row, variant))
        for index, future in enumerate(as_completed(futures), 1):
            predictions.append(future.result())
            if index % 30 == 0 or index == len(futures):
                print(f"completed {index}/{len(futures)}", flush=True)
    predictions.sort(key=lambda row: (row["variant"], row["file_location_id"]))
    evaluation = {
        "implementation_version": VERSION,
        "status": "experimental_complete",
        "model": MODEL,
        "human_rows": len(labels),
        "expected_route_counts": dict(
            sorted(Counter(row["expected_route"] for row in selected).items())
        ),
        "expected_label_counts": dict(
            sorted(Counter(row["expected_label"] for row in selected).items())
        ),
        "variants": {
            variant: evaluate([row for row in predictions if row["variant"] == variant])
            for variant in VARIANTS
        },
        "selection_warning": "Targeted challenge strata; metrics compare prompts but do not estimate corpus prevalence.",
    }
    output_path = temporary / "predictions.parquet"
    pq.write_table(pa.Table.from_pylist(predictions), output_path, compression="zstd")
    evaluation_path = temporary / "evaluation.json"
    evaluation_path.write_text(json.dumps(evaluation, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-gemini31-semantic-prompt-evaluation-artifacts/v1",
        "inputs": {
            "labels_sha256": sha256(args.labels),
            "input_manifest_sha256": sha256(args.input_manifest),
            "frozen_manifest_sha256": sha256(frozen_path),
        },
        "outputs": {
            "predictions.parquet": {"sha256": sha256(output_path), "rows": len(predictions)},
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
