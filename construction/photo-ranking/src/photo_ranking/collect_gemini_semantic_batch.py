"""Download, parse, merge, and validate the full Gemini semantic Batch run."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from google import genai

from photo_ranking.evaluate_gemini_semantic_prompts import predicted_label, predicted_route
from photo_ranking.gemini_batch_smoke import safe_job, sha256

VERSION = "ecad-gemini31-visible-substrate-batch-collect/v1"


def text_from_response(response: dict[str, Any]) -> str:
    candidates = response.get("candidates") or []
    if not candidates:
        raise ValueError("response has no candidates")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    texts = [part["text"] for part in parts if part.get("text")]
    if not texts:
        raise ValueError("response has no text")
    return "".join(texts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set")
    success = args.run / "collection_success.json"
    if success.exists():
        print(success.read_text(), end="")
        return
    jobs_dir = args.run / "jobs"
    job_paths = sorted(jobs_dir.glob("[0-9][0-9][0-9].json"))
    if not job_paths:
        raise RuntimeError("no submitted jobs")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    temporary = args.run / "collection.partial"
    if temporary.exists():
        shutil.rmtree(temporary)
    raw_dir = temporary / "raw"
    shard_dir = temporary / "shards"
    raw_dir.mkdir(parents=True)
    shard_dir.mkdir()
    all_rows = []
    final_jobs = []
    for job_path in job_paths:
        shard = job_path.stem
        job = client.batches.get(name=json.loads(job_path.read_text())["name"])
        final_jobs.append({"shard": shard, **safe_job(job)})
        if job.state.value != "JOB_STATE_SUCCEEDED" or not job.dest or not job.dest.file_name:
            raise RuntimeError(f"shard {shard} not successful: {safe_job(job)}")
        content = client.files.download(file=job.dest.file_name)
        raw_path = raw_dir / f"{shard}.jsonl"
        raw_path.write_bytes(content)
        metadata = {
            row["example_id"]: row
            for row in pq.read_table(args.run / "request_metadata" / f"{shard}.parquet").to_pylist()
        }
        seen = set()
        rows = []
        for line_number, line in enumerate(content.splitlines(), 1):
            item = json.loads(line)
            key = item.get("key")
            if key not in metadata or key in seen:
                raise RuntimeError(f"bad key in shard {shard} line {line_number}: {key}")
            seen.add(key)
            media = metadata[key]
            error = item.get("error")
            try:
                if error or not item.get("response"):
                    raise ValueError(json.dumps(error or "missing response", sort_keys=True))
                response = item["response"]
                parsed = json.loads(text_from_response(response))
                label = predicted_label(parsed)
                route = predicted_route(parsed)
                usage = response.get("usageMetadata") or {}
                input_tokens = int(usage.get("promptTokenCount", 0))
                output_tokens = int(usage.get("candidatesTokenCount", 0)) + int(
                    usage.get("thoughtsTokenCount", 0)
                )
                rows.append(
                    {
                        **media,
                        "shard": int(shard),
                        "status": "ok",
                        "error": "",
                        "response_json": json.dumps(parsed, sort_keys=True),
                        "usage_json": json.dumps(usage, sort_keys=True),
                        "predicted_label": label,
                        "predicted_route": route,
                        "estimated_batch_cost_usd": input_tokens * 0.125 / 1_000_000
                        + output_tokens * 0.75 / 1_000_000,
                    }
                )
            except Exception as exception:
                rows.append(
                    {
                        **media,
                        "shard": int(shard),
                        "status": "error",
                        "error": repr(exception)[:2000],
                        "response_json": "",
                        "usage_json": "",
                        "predicted_label": "",
                        "predicted_route": "",
                        "estimated_batch_cost_usd": 0.0,
                    }
                )
        if seen != set(metadata):
            raise RuntimeError(f"shard {shard} response keys incomplete")
        rows.sort(key=lambda row: row["example_id"])
        pq.write_table(pa.Table.from_pylist(rows), shard_dir / f"{shard}.parquet", compression="zstd")
        all_rows.extend(rows)
        print(f"shard {shard}: {len(rows)} rows", flush=True)
    manifest_ids = {
        row["example_id"]
        for row in pq.read_table(args.run / "input_manifest.parquet", columns=["example_id"]).to_pylist()
    }
    output_ids = [row["example_id"] for row in all_rows]
    if len(output_ids) != len(set(output_ids)) or set(output_ids) != manifest_ids:
        raise RuntimeError("merged response IDs do not match frozen manifest")
    all_rows.sort(key=lambda row: row["example_id"])
    merged_path = temporary / "gemini_semantic_observations.parquet"
    pq.write_table(pa.Table.from_pylist(all_rows), merged_path, compression="zstd")
    ok = [row for row in all_rows if row["status"] == "ok"]
    summary = {
        "implementation_version": VERSION,
        "status": "complete" if len(ok) == len(all_rows) else "complete_with_errors",
        "rows": len(all_rows),
        "completed": len(ok),
        "errors": len(all_rows) - len(ok),
        "route_counts": dict(sorted(Counter(row["predicted_route"] for row in ok).items())),
        "label_counts": dict(sorted(Counter(row["predicted_label"] for row in ok).items())),
        "estimated_batch_cost_usd": sum(row["estimated_batch_cost_usd"] for row in ok),
        "raw_result_bytes": sum((raw_dir / f"{path.stem}.jsonl").stat().st_size for path in job_paths),
        "jobs": final_jobs,
    }
    summary_path = temporary / "collection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact = {
        "schema_version": "ecad-gemini31-semantic-batch-artifacts/v1",
        "inputs": {"input_manifest_sha256": sha256(args.run / "input_manifest.parquet")},
        "outputs": {
            "gemini_semantic_observations.parquet": {"sha256": sha256(merged_path), "rows": len(all_rows)},
            "collection_summary.json": {"sha256": sha256(summary_path)},
        },
    }
    artifact_path = temporary / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    collection = args.run / "collection"
    os.replace(temporary, collection)
    success.write_text(
        json.dumps(
            {"status": summary["status"], "artifact_manifest_sha256": sha256(collection / "artifact_manifest.json")},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
