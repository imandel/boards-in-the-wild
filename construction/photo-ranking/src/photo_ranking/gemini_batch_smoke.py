"""Run a manifest-bound two-image Gemini Batch API structured-output smoke test."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from google import genai
from google.genai import types
from PIL import Image, ImageFile, ImageOps

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
VERSION = "ecad-gemini-batch-smoke/v3"
MODEL = "gemini-3.1-flash-lite"
SYSTEM_PROMPT = """You inspect images before PCB CAD-to-photo registration. Report visible facts, not inferred hidden electronics. Distinguish physical optical photographs from renders, ECAD layouts, documents, and unrelated objects. A false claim that a render or bare board is a populated physical board wastes geometric matching. A false claim that a populated physical board is absent risks losing data. Return only the requested structured JSON."""
USER_PROMPT = """Inspect the entire image and list every spatially distinct visible board region, up to five.

Definitions:
- physical: an optical photograph with physical texture, solder, shadows, reflections, or perspective.
- rendered_or_drawn: a render, ECAD/layout view, pinout graphic, diagram, or annotated board representation.
- populated: a physical PCB with component bodies or connectors attached to that PCB.
- partial: a physical PCB with some attached parts, even if sparse or occluded.
- sparse_backside: a physical reverse side with solder joints or few distinctive attached parts.
- bare: copper, mask, silkscreen, holes, pads, or empty footprints without attached component bodies.
- no visible board surface: an enclosure, robot, cable, component, or product where the PCB itself is not visible.

Do not mark a render as physical. Components lying beside a board do not make that board populated. One populated physical board in a mixed image must be reported even when other regions are bare or rendered."""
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
        "board_regions": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "bbox_xyxy_normalized": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "physicality": {
                        "type": "string",
                        "enum": ["physical", "rendered_or_drawn", "uncertain"],
                    },
                    "population": {
                        "type": "string",
                        "enum": [
                            "populated",
                            "partial",
                            "sparse_backside",
                            "bare",
                            "uncertain",
                        ],
                    },
                    "visible_board_surface": {
                        "type": "string",
                        "enum": ["yes", "no", "uncertain"],
                    },
                    "registration_usability": {
                        "type": "string",
                        "enum": ["likely", "possible", "unlikely"],
                    },
                },
                "required": [
                    "bbox_xyxy_normalized",
                    "physicality",
                    "population",
                    "visible_board_surface",
                    "registration_usability",
                ],
            },
        },
        "reason": {"type": "string"},
    },
    "required": ["image_kind", "board_regions", "reason"],
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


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
        if not separator or not logical or not path:
            raise ValueError(f"invalid --root value: {value}")
        roots[logical] = Path(path)
    return roots


def validate_source(row: dict[str, Any], roots: dict[str, Path]) -> Path:
    root = roots.get(row["logical_root_id"])
    if root is None:
        raise RuntimeError(f"unconfigured logical root: {row['logical_root_id']}")
    source = Path(row["source_photo_path"])
    expected = root / row["relative_path"]
    if str(source) != str(expected):
        raise RuntimeError(f"lexical containment mismatch: {source}")
    metadata = os.stat(source, follow_symlinks=False)
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f"not a regular file: {source}")
    if metadata.st_size != row["catalog_size_bytes"] or metadata.st_mtime_ns != row["catalog_mtime_ns"]:
        raise RuntimeError(f"catalog fingerprint drift: {source}")
    return source


def encode_image(row: dict[str, Any], roots: dict[str, Path], max_side: int) -> tuple[bytes, int, int]:
    source = validate_source(row, roots)
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90, optimize=True)
    return buffer.getvalue(), image.width, image.height


def derive_route(response: dict[str, Any]) -> str:
    if not isinstance(response, dict):
        raise TypeError(f"structured response must be an object, got {type(response).__name__}")
    regions = response.get("board_regions") or []
    visible_regions = [
        region for region in regions if region.get("visible_board_surface") != "no"
    ]
    if any(
        region["physicality"] == "physical"
        and region["visible_board_surface"] == "yes"
        and region["population"] in {"populated", "partial", "sparse_backside"}
        for region in regions
    ):
        return "PRIMARY"
    if visible_regions or response.get("image_kind") in {"render_or_pinout", "ecad_layout_or_diagram", "uncertain", "mixed"}:
        return "FALLBACK"
    return "DEFERRED"


def safe_job(job: types.BatchJob) -> dict[str, Any]:
    return {
        "name": job.name,
        "display_name": job.display_name,
        "state": job.state.value if job.state else None,
        "model": job.model,
        "create_time": job.create_time.isoformat() if job.create_time else None,
        "start_time": job.start_time.isoformat() if job.start_time else None,
        "update_time": job.update_time.isoformat() if job.update_time else None,
        "error": job.error.model_dump(mode="json", by_alias=True, exclude_none=True)
        if job.error
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--poll-seconds", type=int, default=10)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError("output exists; use a new immutable namespace")
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set")
    labels = pq.read_table(args.labels).to_pylist()
    populated = sorted(
        (row for row in labels if row["has_populated_proposal"]),
        key=lambda row: row["example_id"],
    )[0]
    negative = sorted(
        (row for row in labels if row["all_proposals_bad"]),
        key=lambda row: row["example_id"],
    )[0]
    selected_labels = {row["example_id"]: row for row in (populated, negative)}
    source_rows = {
        row["example_id"]: row for row in pq.read_table(args.manifest).to_pylist()
    }
    selected = []
    for example_id in sorted(selected_labels):
        row = dict(source_rows[example_id])
        row["purpose"] = "gemini_direct_batch_multimodal_structured_output_smoke"
        row["output_namespace"] = str(args.out)
        row["human_image_route"] = (
            "PRIMARY" if selected_labels[example_id]["has_populated_proposal"] else "DEFERRED"
        )
        selected.append(row)

    temporary = args.out.with_name(args.out.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    input_path = temporary / "input_manifest.parquet"
    pq.write_table(pa.Table.from_pylist(selected), input_path, compression="zstd")
    roots = parse_roots(args.root)
    requests = []
    media_metadata = []
    for row in selected:
        encoded, width, height = encode_image(row, roots, args.max_side)
        requests.append(
            types.InlinedRequest(
                contents=[
                    USER_PROMPT,
                    types.Part.from_bytes(data=encoded, mime_type="image/jpeg"),
                ],
                metadata={"key": row["example_id"]},
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0,
                    max_output_tokens=600,
                    response_mime_type="application/json",
                    response_schema=SCHEMA,
                    media_resolution=types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
                ),
            )
        )
        media_metadata.append(
            {
                "example_id": row["example_id"],
                "request_media_sha256": sha256_bytes(encoded),
                "request_width": width,
                "request_height": height,
                "request_bytes": len(encoded),
            }
        )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    job = client.batches.create(
        model=MODEL,
        src=requests,
        config={"display_name": "ecad-gemini31-batch-smoke-v3"},
    )
    (temporary / "job_created.json").write_text(json.dumps(safe_job(job), indent=2, sort_keys=True) + "\n")
    deadline = time.monotonic() + args.timeout_seconds
    terminal = {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }
    while job.state.value not in terminal:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"batch job did not finish within {args.timeout_seconds}s: {job.name}")
        time.sleep(args.poll_seconds)
        job = client.batches.get(name=job.name)
        print(f"{job.name}: {job.state.value}", flush=True)
    (temporary / "job_final.json").write_text(json.dumps(safe_job(job), indent=2, sort_keys=True) + "\n")
    if job.state.value != "JOB_STATE_SUCCEEDED":
        raise RuntimeError(f"batch job failed: {safe_job(job)}")
    if not job.dest or not job.dest.inlined_responses:
        raise RuntimeError("successful inline batch has no inline responses")
    if len(job.dest.inlined_responses) != len(selected):
        raise RuntimeError("batch response count mismatch")

    output_rows = []
    estimated_cost = 0.0
    for source, media, inline in zip(selected, media_metadata, job.dest.inlined_responses, strict=True):
        if inline.error or not inline.response:
            raise RuntimeError(f"inline response failed for {source['example_id']}: {inline.error}")
        text = inline.response.text
        parsed = json.loads(text)
        route = derive_route(parsed)
        usage = inline.response.usage_metadata
        usage_json = usage.model_dump(mode="json", by_alias=True, exclude_none=True) if usage else {}
        input_tokens = int(usage_json.get("promptTokenCount", 0))
        output_tokens = int(usage_json.get("candidatesTokenCount", 0)) + int(
            usage_json.get("thoughtsTokenCount", 0)
        )
        cost = input_tokens * 0.125 / 1_000_000 + output_tokens * 0.75 / 1_000_000
        estimated_cost += cost
        output_rows.append(
            {
                "example_id": source["example_id"],
                "file_location_id": source["file_location_id"],
                "human_image_route": source["human_image_route"],
                "derived_model_route": route,
                "route_matches_human": route == source["human_image_route"],
                "response_json": json.dumps(parsed, sort_keys=True),
                "usage_json": json.dumps(usage_json, sort_keys=True),
                "estimated_batch_cost_usd": cost,
                **media,
            }
        )
    output_path = temporary / "responses.parquet"
    pq.write_table(pa.Table.from_pylist(output_rows), output_path, compression="zstd")
    summary = {
        "implementation_version": VERSION,
        "status": "passed",
        "model": MODEL,
        "batch_job_name": job.name,
        "rows": len(output_rows),
        "structured_json_rows": len(output_rows),
        "route_matches": sum(row["route_matches_human"] for row in output_rows),
        "estimated_batch_cost_usd": estimated_cost,
        "input_manifest_sha256": sha256(input_path),
        "source_roots_enumerated": False,
        "source_images_copied": False,
        "source_images_modified": False,
        "source_content_hashed": False,
    }
    summary_path = temporary / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-gemini-batch-smoke-artifacts/v1",
        "outputs": {
            "responses.parquet": {"sha256": sha256(output_path), "rows": len(output_rows)},
            "summary.json": {"sha256": sha256(summary_path)},
            "input_manifest.parquet": {"sha256": sha256(input_path), "rows": len(selected)},
        },
    }
    artifact_path = temporary / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    (temporary / "success.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "implementation_version": VERSION,
                "artifact_manifest_sha256": sha256(artifact_path),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    os.replace(temporary, args.out)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
