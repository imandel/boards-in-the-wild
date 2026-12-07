"""Deterministically merge immutable real-registration experiment shards."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file


def merge(*, shard_dirs: list[Path], output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    summaries: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    hashes: dict[str, dict[str, Any]] = {}
    shard_evidence: list[dict[str, Any]] = []
    for shard in shard_dirs:
        success_path = shard / "success.json"
        success = json.loads(success_path.read_text(encoding="utf-8"))
        attempts_path = shard / "attempts.parquet"
        hashes_path = shard / "input_hashes.parquet"
        summary_path = shard / "summary.json"
        if sha256_file(attempts_path) != success["attempts_sha256"]:
            raise ValueError(f"attempt checksum mismatch: {shard}")
        if sha256_file(hashes_path) != success["input_hashes_sha256"]:
            raise ValueError(f"input-hash checksum mismatch: {shard}")
        if sha256_file(summary_path) != success["summary_sha256"]:
            raise ValueError(f"summary checksum mismatch: {shard}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summaries.append(summary)
        attempts.extend(pq.read_table(attempts_path).to_pylist())
        for row in pq.read_table(hashes_path).to_pylist():
            existing = hashes.get(row["file_location_id"])
            if existing is not None and existing != row:
                raise ValueError(f"inconsistent duplicate input hash: {row['file_location_id']}")
            hashes[row["file_location_id"]] = row
        shard_evidence.append(
            {
                "shard_index": summary["shard_index"],
                "shard_count": summary["shard_count"],
                "path": str(shard),
                "success_sha256": sha256_file(success_path),
            }
        )
    expected_count = {summary["shard_count"] for summary in summaries}
    indices = {summary["shard_index"] for summary in summaries}
    if len(expected_count) != 1 or indices != set(range(next(iter(expected_count)))):
        raise ValueError(
            f"incomplete or inconsistent shard set: counts={expected_count}, indices={indices}"
        )
    attempts.sort(
        key=lambda row: (
            row["benchmark_row_id"],
            row["experiment_render_variant"],
            row["render_representation"],
            row["photo_representation"],
            row["method_id"],
        )
    )
    keys = [
        (
            row["benchmark_row_id"],
            row["experiment_render_variant"],
            row["render_representation"],
            row["photo_representation"],
            row["method_id"],
        )
        for row in attempts
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate merged attempt keys")
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    hashes_path = stage / "input_hashes.parquet"
    pq.write_table(pa.Table.from_pylist(attempts), attempts_path, compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(sorted(hashes.values(), key=lambda row: row["file_location_id"])),
        hashes_path,
        compression="zstd",
    )
    summary = {
        "schema_version": "real-registration-render-matcher-merged/v1",
        "shards": sorted(shard_evidence, key=lambda row: row["shard_index"]),
        "attempt_rows": len(attempts),
        "input_files_hashed": len(hashes),
        "benchmark_subjects": len({row["benchmark_row_id"] for row in attempts}),
        "planned_render_pairs": sum(item["planned_render_pairs"] for item in summaries),
        "runtime_seconds_sum": sum(item["runtime_seconds"] for item in summaries),
        "cohort_sha256": next(iter({item["cohort_sha256"] for item in summaries})),
        "experiment_not_promoted": True,
        "labels_requested": False,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "real-registration-render-matcher-merged-success/v1",
        "attempts_sha256": sha256_file(attempts_path),
        "input_hashes_sha256": sha256_file(hashes_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            merge(shard_dirs=args.shard, output_dir=args.output_dir), indent=2, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
