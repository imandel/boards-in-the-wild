from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from photo_ranking.merge_sam3_full import assigned_shard, merge, sha256


def prediction(example_id: str, location_id: str, score: float) -> dict:
    has_proposal = score > 0
    return {
        "example_id": example_id,
        "file_location_id": location_id,
        "benchmark_class": "",
        "target_label": "",
        "prompt": "electronics board",
        "status": "ok",
        "error": "",
        "original_width": 100,
        "original_height": 80,
        "inference_width": 100,
        "inference_height": 80,
        "backbone_seconds": 0.1,
        "prompt_seconds": 0.2,
        "instance_count": int(has_proposal),
        "max_score": score,
        "score_sum": score,
        "scores": [score] if has_proposal else [],
        "boxes_xyxy_normalized": [[0.1, 0.2, 0.8, 0.9]] if has_proposal else [],
        "mask_area_fractions": [0.25] if has_proposal else [],
        "mask_union_area_fraction": 0.25 if has_proposal else 0.0,
    }


def test_full_merge_and_identical_no_op(tmp_path: Path) -> None:
    manifest_path = tmp_path / "input.parquet"
    identifiers = [f"example-{index}" for index in range(4)]
    manifest_rows = [
        {
            "example_id": identifier,
            "file_location_id": f"location-{index}",
            "source_dataset": "fixture",
            "source_format": "fixture",
        }
        for index, identifier in enumerate(identifiers)
    ]
    pq.write_table(pa.Table.from_pylist(manifest_rows), manifest_path)
    run_manifest = {
        "shard_count": 2,
        "input_manifest_sha256": sha256(manifest_path),
        "manifest_rows": 4,
        "implementation_version": "probe/v2",
        "checkpoint_sha256": "checkpoint",
        "detector_architecture": "sam3.1-multiplex-tri-neck",
        "confidence_threshold": 0.01,
        "prompt": "electronics board",
        "top_n": 10,
        "max_image_edge": 1600,
        "upstream_commit": "commit",
        "checkpoint_repository": "repository",
        "checkpoint_revision": "revision",
    }
    run_manifest_path = tmp_path / "manifest.json"
    run_manifest_path.write_text(json.dumps(run_manifest))
    shards = tmp_path / "shards"
    shards.mkdir()
    prediction_schema = pa.Table.from_pylist(
        [prediction("schema-example", "schema-location", 0.2)]
    ).schema
    for shard_index in range(2):
        rows = [
            prediction(row["example_id"], row["file_location_id"], 0.2 if index % 2 else 0.0)
            for index, row in enumerate(manifest_rows)
            if assigned_shard(row["example_id"], 2) == shard_index
        ]
        parquet_path = shards / f"{shard_index:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=prediction_schema), parquet_path)
        summary = {
            "implementation_version": "probe/v2",
            "checkpoint_sha256": "checkpoint",
            "detector_architecture": "sam3.1-multiplex-tri-neck",
            "confidence_threshold": 0.01,
            "shard_count": 2,
            "shard_index": shard_index,
            "prompts": ["electronics board"],
            "output_rows": len(rows),
            "planned_images": len(rows),
            "image_failures": 0,
            "elapsed_seconds": 1.0,
            "model_load_seconds": 0.1,
            "gpu_name": "fixture GPU",
        }
        (shards / f"{shard_index:03d}.json").write_text(json.dumps(summary))
    out = tmp_path / "merged"
    result = merge(
        manifest_path=manifest_path,
        run_manifest_path=run_manifest_path,
        shard_dir=shards,
        expected_shards=2,
        out=out,
    )
    assert result["rows"] == 4
    assert result["status_counts"] == {"ok": 4}
    merged = pq.read_table(out / "sam3_photo_observations.parquet")
    assert merged["example_id"].to_pylist() == sorted(identifiers)
    assert merged.schema.metadata[b"schema_version"] == b"ecad-corpus.photo-assessment.sam3.1/v1"
    no_op = merge(
        manifest_path=manifest_path,
        run_manifest_path=run_manifest_path,
        shard_dir=shards,
        expected_shards=2,
        out=out,
    )
    assert no_op["status"] == "no_op"
