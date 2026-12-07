"""Validate and deterministically merge a complete sharded SAM 3.1 photo run."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

VERSION = "ecad-sam3.1-full-merge/v1"
SCHEMA_VERSION = "ecad-corpus.photo-assessment.sam3.1/v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def assigned_shard(identifier: str, shard_count: int) -> int:
    value = int.from_bytes(hashlib.sha256(identifier.encode()).digest()[:8], "big")
    return value % shard_count


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def quantiles(values: list[float], points: tuple[float, ...]) -> dict[str, float]:
    array = pa.array(values, type=pa.float64())
    return {str(point): float(pc.quantile(array, q=point)[0].as_py()) for point in points}


def validate_prediction(row: dict[str, Any], *, top_n: int) -> None:
    if row["status"] != "ok":
        return
    scores = row["scores"]
    boxes = row["boxes_xyxy_normalized"]
    areas = row["mask_area_fractions"]
    instance_count = row["instance_count"]
    if instance_count < 0 or len(scores) > top_n or len(scores) > instance_count:
        raise RuntimeError(f"invalid instance/score counts for {row['example_id']}")
    if len(scores) != len(boxes) or len(scores) != len(areas):
        raise RuntimeError(f"proposal list length mismatch for {row['example_id']}")
    if not all(finite(score) and 0 <= score <= 1 for score in scores):
        raise RuntimeError(f"invalid scores for {row['example_id']}")
    if any(scores[index] < scores[index + 1] for index in range(len(scores) - 1)):
        raise RuntimeError(f"scores are not descending for {row['example_id']}")
    expected_max = scores[0] if scores else 0.0
    if not finite(row["max_score"]) or abs(row["max_score"] - expected_max) > 1e-6:
        raise RuntimeError(f"max score mismatch for {row['example_id']}")
    if not finite(row["score_sum"]) or row["score_sum"] < 0:
        raise RuntimeError(f"invalid score sum for {row['example_id']}")
    if not all(finite(area) and 0 <= area <= 1 for area in areas):
        raise RuntimeError(f"invalid mask area for {row['example_id']}")
    if not finite(row["mask_union_area_fraction"]) or not 0 <= row["mask_union_area_fraction"] <= 1:
        raise RuntimeError(f"invalid mask union area for {row['example_id']}")
    for box in boxes:
        if len(box) != 4 or not all(finite(value) and 0 <= value <= 1 for value in box):
            raise RuntimeError(f"invalid normalized box for {row['example_id']}")
        if box[0] > box[2] or box[1] > box[3]:
            raise RuntimeError(f"inverted normalized box for {row['example_id']}")
    for field in ("original_width", "original_height", "inference_width", "inference_height"):
        if row[field] <= 0:
            raise RuntimeError(f"invalid {field} for {row['example_id']}")


def merge(
    *,
    manifest_path: Path,
    run_manifest_path: Path,
    shard_dir: Path,
    expected_shards: int,
    out: Path,
) -> dict[str, Any]:
    run_manifest = json.loads(run_manifest_path.read_text())
    if run_manifest["shard_count"] != expected_shards:
        raise RuntimeError("run manifest shard count mismatch")
    manifest_sha = sha256(manifest_path)
    if manifest_sha != run_manifest["input_manifest_sha256"]:
        raise RuntimeError("input manifest SHA-256 mismatch")
    shard_entries = []
    shard_tables = []
    shard_summaries = []
    reference_schema = None
    for index in range(expected_shards):
        parquet_path = shard_dir / f"{index:03d}.parquet"
        summary_path = shard_dir / f"{index:03d}.json"
        if not parquet_path.is_file() or not summary_path.is_file():
            raise RuntimeError(f"missing shard artifacts for index {index}")
        summary = json.loads(summary_path.read_text())
        table = pq.read_table(parquet_path)
        if reference_schema is None:
            reference_schema = table.schema
        elif table.schema != reference_schema:
            raise RuntimeError(f"shard schema mismatch for index {index}")
        expected_metadata = {
            "implementation_version": run_manifest["implementation_version"],
            "checkpoint_sha256": run_manifest["checkpoint_sha256"],
            "detector_architecture": run_manifest["detector_architecture"],
            "confidence_threshold": run_manifest["confidence_threshold"],
            "shard_count": expected_shards,
            "shard_index": index,
        }
        for key, expected in expected_metadata.items():
            if summary.get(key) != expected:
                raise RuntimeError(f"shard {index} metadata mismatch for {key}")
        if summary.get("prompts") != [run_manifest["prompt"]]:
            raise RuntimeError(f"shard {index} prompt mismatch")
        if summary["output_rows"] != table.num_rows or summary["planned_images"] != table.num_rows:
            raise RuntimeError(f"shard {index} row-count mismatch")
        if summary["image_failures"] != pc.sum(pc.equal(table["status"], "error")).as_py():
            raise RuntimeError(f"shard {index} failure-count mismatch")
        if any(assigned_shard(identifier.as_py(), expected_shards) != index for identifier in table["example_id"]):
            raise RuntimeError(f"shard {index} contains incorrectly assigned IDs")
        shard_entries.append(
            {
                "shard_index": index,
                "parquet_sha256": sha256(parquet_path),
                "summary_sha256": sha256(summary_path),
                "rows": table.num_rows,
            }
        )
        shard_tables.append(table)
        shard_summaries.append(summary)
    input_fingerprint = canonical_json_sha256(
        {
            "merge_version": VERSION,
            "run_manifest_sha256": sha256(run_manifest_path),
            "manifest_sha256": manifest_sha,
            "shards": shard_entries,
        }
    )
    if out.exists():
        success_path = out / "success.json"
        if success_path.is_file() and json.loads(success_path.read_text()).get("input_fingerprint") == input_fingerprint:
            return {"status": "no_op", "input_fingerprint": input_fingerprint}
        raise RuntimeError("output exists but does not match this completed merge; use a new namespace")

    manifest = pq.read_table(manifest_path)
    if manifest.num_rows != run_manifest["manifest_rows"]:
        raise RuntimeError("manifest row-count mismatch")
    manifest_order = pc.sort_indices(manifest, sort_keys=[("example_id", "ascending")])
    manifest = pc.take(manifest, manifest_order)
    if len(set(manifest["example_id"].to_pylist())) != manifest.num_rows:
        raise RuntimeError("duplicate manifest example IDs")
    raw = pa.concat_tables(shard_tables)
    raw_order = pc.sort_indices(raw, sort_keys=[("example_id", "ascending"), ("prompt", "ascending")])
    raw = pc.take(raw, raw_order)
    manifest_ids = manifest["example_id"].to_pylist()
    raw_ids = raw["example_id"].to_pylist()
    if raw_ids != manifest_ids:
        raise RuntimeError("shards do not exactly cover the manifest once each")
    if raw["file_location_id"].to_pylist() != manifest["file_location_id"].to_pylist():
        raise RuntimeError("prediction/manifest file-location IDs differ")
    if set(raw["prompt"].to_pylist()) != {run_manifest["prompt"]}:
        raise RuntimeError("unexpected prompt in predictions")
    raw_rows = raw.to_pylist()
    for row in raw_rows:
        validate_prediction(row, top_n=run_manifest["top_n"])

    prediction_columns = [
        name for name in raw.column_names if name not in {"example_id", "file_location_id", "benchmark_class", "target_label"}
    ]
    merged = manifest
    for name in prediction_columns:
        merged = merged.append_column(name, raw[name])
    metadata = dict(merged.schema.metadata or {})
    metadata[b"schema_version"] = SCHEMA_VERSION.encode()
    metadata[b"implementation_version"] = VERSION.encode()
    metadata[b"input_fingerprint"] = input_fingerprint.encode()
    merged = merged.replace_schema_metadata(metadata)

    status_counts = Counter(raw["status"].to_pylist())
    ok_rows = [row for row in raw_rows if row["status"] == "ok"]
    max_scores = [float(row["max_score"]) for row in ok_rows]
    instance_counts = [int(row["instance_count"]) for row in ok_rows]
    proposal_rows = [row for row in ok_rows if row["instance_count"] > 0]
    thresholds = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5)
    summary = {
        "implementation_version": VERSION,
        "schema_version": SCHEMA_VERSION,
        "status": "experimental_unpromoted",
        "input_fingerprint": input_fingerprint,
        "rows": merged.num_rows,
        "status_counts": dict(sorted(status_counts.items())),
        "no_proposal_rows": sum(count == 0 for count in instance_counts),
        "rows_with_proposals": len(proposal_rows),
        "total_instances_above_inference_threshold": sum(instance_counts),
        "top_proposals_persisted": sum(len(row["scores"]) for row in ok_rows),
        "max_score_quantiles": quantiles(max_scores, (0, 0.1, 0.5, 0.9, 0.99, 1)),
        "instance_count_quantiles": quantiles([float(value) for value in instance_counts], (0, 0.5, 0.9, 0.99, 1)),
        "rows_at_score_threshold": {
            str(threshold): sum(score >= threshold for score in max_scores) for threshold in thresholds
        },
        "source_dataset_counts": dict(sorted(Counter(manifest["source_dataset"].to_pylist()).items())),
        "source_format_counts": dict(sorted(Counter(manifest["source_format"].to_pylist()).items())),
        "execution": {
            "shards": expected_shards,
            "aggregate_elapsed_seconds": sum(row["elapsed_seconds"] for row in shard_summaries),
            "aggregate_model_load_seconds": sum(row["model_load_seconds"] for row in shard_summaries),
            "gpu_shard_counts": dict(sorted(Counter(row["gpu_name"] for row in shard_summaries).items())),
        },
        "model": {
            key: run_manifest[key]
            for key in (
                "implementation_version",
                "detector_architecture",
                "upstream_commit",
                "checkpoint_repository",
                "checkpoint_revision",
                "checkpoint_sha256",
                "prompt",
                "confidence_threshold",
                "max_image_edge",
                "top_n",
            )
        },
        "safety": {
            "source_roots_enumerated_by_merge": False,
            "source_images_read_by_merge": False,
            "source_images_copied": False,
            "source_images_modified": False,
            "source_content_hashed_by_merge": False,
        },
    }

    temporary = out.with_name(out.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    output_path = temporary / "sam3_photo_observations.parquet"
    pq.write_table(merged, output_path, compression="zstd", row_group_size=8192)
    (temporary / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    artifact_manifest = {
        "schema_version": "ecad-sam3.1-full-merge-artifacts/v1",
        "input_fingerprint": input_fingerprint,
        "inputs": {
            "manifest": {"sha256": manifest_sha, "rows": manifest.num_rows},
            "run_manifest_sha256": sha256(run_manifest_path),
            "shards": shard_entries,
        },
        "outputs": {
            "sam3_photo_observations.parquet": {
                "sha256": sha256(output_path),
                "rows": merged.num_rows,
                "schema_version": SCHEMA_VERSION,
            },
            "summary.json": {"sha256": sha256(temporary / "summary.json")},
        },
    }
    artifact_path = temporary / "artifact_manifest.json"
    artifact_path.write_text(json.dumps(artifact_manifest, indent=2, sort_keys=True) + "\n")
    success = {
        "status": "experimental_unpromoted",
        "implementation_version": VERSION,
        "input_fingerprint": input_fingerprint,
        "rows": merged.num_rows,
        "artifact_manifest_sha256": sha256(artifact_path),
    }
    (temporary / "success.json").write_text(json.dumps(success, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, out)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--expected-shards", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = merge(
        manifest_path=args.manifest,
        run_manifest_path=args.run_manifest,
        shard_dir=args.shards,
        expected_shards=args.expected_shards,
        out=args.out,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
