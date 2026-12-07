"""Prepare and submit the frozen full-corpus Gemini semantic Batch run."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from google import genai
from google.genai import types

from photo_ranking.evaluate_gemini_semantic_prompts import MODEL, PROMPTS, SCHEMA, SYSTEM
from photo_ranking.gemini_batch_smoke import encode_image, parse_roots, safe_job, sha256

VERSION = "ecad-gemini31-visible-substrate-batch/v1"
VARIANT = "visible_substrate_v2"


def request(row: dict[str, Any], roots: dict[str, Path], max_side: int) -> tuple[dict, dict]:
    encoded, width, height = encode_image(row, roots, max_side)
    value = {
        "key": row["example_id"],
        "request": {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": PROMPTS[VARIANT]},
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": base64.b64encode(encoded).decode("ascii"),
                            }
                        },
                    ],
                }
            ],
            "systemInstruction": {"parts": [{"text": SYSTEM}]},
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 400,
                "responseMimeType": "application/json",
                "responseSchema": SCHEMA,
                "mediaResolution": "MEDIA_RESOLUTION_MEDIUM",
            },
        },
    }
    metadata = {
        "example_id": row["example_id"],
        "file_location_id": row["file_location_id"],
        "request_media_sha256": hashlib.sha256(encoded).hexdigest(),
        "request_width": width,
        "request_height": height,
        "request_bytes": len(encoded),
    }
    return value, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tmp", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--rows-per-shard", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--smoke-rows", type=int, default=0)
    args = parser.parse_args()
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set")
    rows = sorted(pq.read_table(args.manifest).to_pylist(), key=lambda row: row["example_id"])
    if args.smoke_rows:
        rows = rows[: args.smoke_rows]
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = args.out / "jobs"
    metadata_dir = args.out / "request_metadata"
    jobs.mkdir(exist_ok=True)
    metadata_dir.mkdir(exist_ok=True)
    args.tmp.mkdir(parents=True, exist_ok=True)
    frozen = args.out / "input_manifest.parquet"
    if not frozen.exists():
        selected = []
        for row in rows:
            value = dict(row)
            value["purpose"] = "gemini31_visible_substrate_full_batch"
            value["output_namespace"] = str(args.out)
            selected.append(value)
        pq.write_table(pa.Table.from_pylist(selected), frozen, compression="zstd")
    elif sha256(frozen) != sha256(args.manifest) and not args.smoke_rows:
        # The frozen table has two added contract columns, so compare IDs below instead.
        frozen_ids = [row["example_id"] for row in pq.read_table(frozen, columns=["example_id"]).to_pylist()]
        if frozen_ids != [row["example_id"] for row in rows]:
            raise RuntimeError("existing frozen manifest differs")
    roots = parse_roots(args.root)
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    shard_count = (len(rows) + args.rows_per_shard - 1) // args.rows_per_shard
    for shard in range(shard_count):
        final_job = jobs / f"{shard:03d}.json"
        if final_job.exists():
            print(f"shard {shard:03d}: already submitted", flush=True)
            continue
        subset = rows[shard * args.rows_per_shard : (shard + 1) * args.rows_per_shard]
        jsonl = args.tmp / f"requests-{shard:03d}.jsonl"
        metadata_path = metadata_dir / f"{shard:03d}.parquet"
        if not jsonl.exists() or not metadata_path.exists():
            partial = jsonl.with_suffix(".jsonl.partial")
            metadata = []
            with partial.open("w") as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
                for value, media in pool.map(lambda row: request(row, roots, args.max_side), subset):
                    stream.write(json.dumps(value, separators=(",", ":")) + "\n")
                    metadata.append(media)
            os.replace(partial, jsonl)
            pq.write_table(pa.Table.from_pylist(metadata), metadata_path, compression="zstd")
        if jsonl.stat().st_size >= 2_000_000_000:
            raise RuntimeError(f"shard {shard} exceeds 2GB")
        uploaded_record = jobs / f"{shard:03d}.uploaded.json"
        if uploaded_record.exists():
            uploaded_name = json.loads(uploaded_record.read_text())["name"]
        else:
            uploaded = client.files.upload(
                file=jsonl,
                config=types.UploadFileConfig(
                    display_name=f"ecad-semantic-v1-{shard:03d}", mime_type="jsonl"
                ),
            )
            uploaded_name = uploaded.name
            uploaded_record.write_text(
                json.dumps(
                    {
                        "name": uploaded_name,
                        "jsonl_sha256": sha256(jsonl),
                        "jsonl_bytes": jsonl.stat().st_size,
                        "rows": len(subset),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
        creating = jobs / f"{shard:03d}.creating.json"
        creating.write_text(
            json.dumps({"uploaded_file": uploaded_name, "warning": "job creation is not idempotent"}, indent=2) + "\n"
        )
        job = client.batches.create(
            model=MODEL,
            src=uploaded_name,
            config={"display_name": f"ecad-gemini31-semantic-v1-{shard:03d}"},
        )
        final_job.write_text(json.dumps(safe_job(job), indent=2, sort_keys=True) + "\n")
        creating.unlink()
        jsonl.unlink()
        print(f"shard {shard:03d}: {job.name} {job.state.value}", flush=True)
    summary = {
        "implementation_version": VERSION,
        "model": MODEL,
        "variant": VARIANT,
        "rows": len(rows),
        "shards": shard_count,
        "submitted_shards": len(list(jobs.glob("[0-9][0-9][0-9].json"))),
        "input_manifest_sha256": sha256(frozen),
        "status": "submitted",
    }
    (args.out / "submission_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
