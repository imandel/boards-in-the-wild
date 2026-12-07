"""Deterministically merge immutable RoMa shortlist-verification shards."""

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
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    attempts = []
    correspondence_tables: list[pa.Table] = []
    input_hashes = {}
    summaries = []
    evidence = []
    for shard in shard_dirs:
        success_path = shard / "success.json"
        success = json.loads(success_path.read_text(encoding="utf-8"))
        paths = {
            "attempts": shard / "attempts.parquet",
            "correspondences": shard / "correspondences.parquet",
            "input_hashes": shard / "input_hashes.parquet",
            "summary": shard / "summary.json",
        }
        for key, path in paths.items():
            if sha256_file(path) != success[f"{key}_sha256"]:
                raise ValueError(f"{key} checksum mismatch: {shard}")
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
        summaries.append(summary)
        attempts.extend(pq.read_table(paths["attempts"]).to_pylist())
        correspondence_tables.append(pq.read_table(paths["correspondences"]))
        for row in pq.read_table(paths["input_hashes"]).to_pylist():
            previous = input_hashes.get(row["file_location_id"])
            if previous is not None and previous != row:
                raise ValueError("inconsistent duplicate RoMa input hash")
            input_hashes[row["file_location_id"]] = row
        evidence.append(
            {
                "shard_index": summary["shard_index"],
                "shard_count": summary["shard_count"],
                "success_sha256": sha256_file(success_path),
            }
        )
    shard_counts = {row["shard_count"] for row in summaries}
    shard_indices = {row["shard_index"] for row in summaries}
    if len(shard_counts) != 1 or shard_indices != set(range(next(iter(shard_counts)))):
        raise ValueError("incomplete or inconsistent RoMa shard set")
    shortlist_hashes = {row["shortlist_sha256"] for row in summaries}
    weight_hashes = {row["romav2_weights_sha256"] for row in summaries}
    if len(shortlist_hashes) != 1 or len(weight_hashes) != 1:
        raise ValueError("RoMa shards do not share identical frozen inputs")
    attempts.sort(key=lambda row: row["pair_id"])
    correspondence_tables = [
        table for table in correspondence_tables if "pair_id" in table.schema.names
    ]
    if not correspondence_tables:
        raise ValueError("RoMa shards contain no correspondence rows")
    correspondences = pa.concat_tables(correspondence_tables).sort_by(
        [("pair_id", "ascending")]
    )
    attempt_ids = [row["pair_id"] for row in attempts]
    correspondence_ids = correspondences.column("pair_id").to_pylist()
    if len(attempt_ids) != len(set(attempt_ids)) or attempt_ids != correspondence_ids:
        raise ValueError("RoMa merged pair IDs are duplicate or misaligned")
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    correspondences_path = stage / "correspondences.parquet"
    hashes_path = stage / "input_hashes.parquet"
    pq.write_table(pa.Table.from_pylist(attempts), attempts_path, compression="zstd")
    pq.write_table(correspondences, correspondences_path, compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(
            sorted(input_hashes.values(), key=lambda row: row["file_location_id"])
        ),
        hashes_path,
        compression="zstd",
    )
    summary = {
        "schema_version": "roma-shortlist-match-merged/v1",
        "attempts": len(attempts),
        "input_files": len(input_hashes),
        "runtime_seconds_sum": sum(row["runtime_seconds"] for row in summaries),
        "shortlist_sha256": next(iter(shortlist_hashes)),
        "romav2_weights_sha256": next(iter(weight_hashes)),
        "shards": sorted(evidence, key=lambda row: row["shard_index"]),
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "roma-shortlist-match-merged-success/v1",
        "attempts_sha256": sha256_file(attempts_path),
        "correspondences_sha256": sha256_file(correspondences_path),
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
