"""Deterministically merge immutable cached-LoMa match shards."""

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
    rows = []
    summaries = []
    shard_evidence = []
    for shard in shard_dirs:
        success_path = shard / "success.json"
        success = json.loads(success_path.read_text(encoding="utf-8"))
        attempts_path = shard / "attempts.parquet"
        summary_path = shard / "summary.json"
        if sha256_file(attempts_path) != success["attempts_sha256"]:
            raise ValueError(f"attempt checksum mismatch: {shard}")
        if sha256_file(summary_path) != success["summary_sha256"]:
            raise ValueError(f"summary checksum mismatch: {shard}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summaries.append(summary)
        rows.extend(pq.read_table(attempts_path).to_pylist())
        shard_evidence.append(
            {
                "shard_index": summary["shard_index"],
                "shard_count": summary["shard_count"],
                "success_sha256": sha256_file(success_path),
            }
        )
    shard_counts = {row["shard_count"] for row in summaries}
    shard_indices = {row["shard_index"] for row in summaries}
    if len(shard_counts) != 1 or shard_indices != set(range(next(iter(shard_counts)))):
        raise ValueError("incomplete or inconsistent LoMa shard set")
    pair_hashes = {row["pairs_sha256"] for row in summaries}
    feature_hashes = {tuple(row["feature_records_sha256"]) for row in summaries}
    if len(pair_hashes) != 1 or len(feature_hashes) != 1:
        raise ValueError("LoMa shards do not share identical frozen inputs")
    rows.sort(key=lambda row: row["pair_id"])
    pair_ids = [row["pair_id"] for row in rows]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("duplicate pair IDs in merged LoMa shards")
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    pq.write_table(pa.Table.from_pylist(rows), attempts_path, compression="zstd")
    summary = {
        "schema_version": "cached-loma-set-level-match-merged/v1",
        "attempts": len(rows),
        "succeeded": sum(row["status"] == "succeeded" for row in rows),
        "failed": sum(row["status"] != "succeeded" for row in rows),
        "runtime_seconds_sum": sum(row["runtime_seconds"] for row in summaries),
        "pairs_sha256": next(iter(pair_hashes)),
        "feature_records_sha256": list(next(iter(feature_hashes))),
        "shards": sorted(shard_evidence, key=lambda row: row["shard_index"]),
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "cached-loma-set-level-match-merged-success/v1",
        "attempts_sha256": sha256_file(attempts_path),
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
