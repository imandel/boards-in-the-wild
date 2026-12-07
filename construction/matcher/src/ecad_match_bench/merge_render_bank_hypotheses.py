"""Merge an alternate render bank into frozen cascade hypotheses."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.analyze_set_level_cascade import _projective_distortion, _score
from ecad_match_bench.benchmark_snapshot import sha256_file


def run(
    *,
    baseline_pairs_path: Path,
    baseline_rankings_path: Path,
    alternate_pairs_path: Path,
    alternate_attempts_path: Path,
    output_dir: Path,
    alternate_role: str = "alternate_clean_eagle_back",
) -> dict[str, Any]:
    if output_dir.exists():
        success_path = output_dir / "success.json"
        if success_path.is_file():
            return json.loads(success_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    baseline_pairs = pq.read_table(baseline_pairs_path).to_pylist()
    alternate_pairs = pq.read_table(alternate_pairs_path).to_pylist()
    pairs = {row["pair_id"]: row for row in baseline_pairs + alternate_pairs}
    baseline_rankings = pq.read_table(baseline_rankings_path).to_pylist()
    alternate_rows = []
    for row in pq.read_table(alternate_attempts_path).to_pylist():
        score, evidence = _score(row)
        alternate_rows.append(
            {
                **row,
                "cascade_score": score,
                "projective_distortion": _projective_distortion(row),
                **evidence,
                "render_bank_role": alternate_role,
            }
        )
    combined = [
        {**row, "render_bank_role": row.get("render_bank_role", "primary")}
        for row in baseline_rankings
    ] + alternate_rows
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in combined:
        groups[row["board_side_group_id"]].append(row)
    rankings = []
    for _, rows in sorted(groups.items()):
        ordered = sorted(rows, key=lambda row: (-row["cascade_score"], row["pair_id"]))
        for rank, row in enumerate(ordered, 1):
            rankings.append(
                {
                    **row,
                    "cascade_rank": rank,
                    "shortlist_size": len(ordered),
                }
            )
    rankings.sort(key=lambda row: (row["board_side_group_id"], row["cascade_rank"]))
    output_pairs = sorted(pairs.values(), key=lambda row: row["pair_id"])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    pairs_output = stage / "pairs.parquet"
    rankings_output = stage / "rankings.parquet"
    pq.write_table(pa.Table.from_pylist(output_pairs), pairs_output, compression="zstd")
    pq.write_table(pa.Table.from_pylist(rankings), rankings_output, compression="zstd")
    summary = {
        "schema_version": "render-bank-hypothesis-merge/v1",
        "baseline_pairs": len(baseline_pairs),
        "alternate_pairs": len(alternate_pairs),
        "combined_pairs": len(output_pairs),
        "baseline_rankings": len(baseline_rankings),
        "alternate_attempts": len(alternate_rows),
        "combined_rankings": len(rankings),
        "alternate_status_counts": dict(
            sorted(Counter(row["q75_status"] for row in alternate_rows).items())
        ),
        "alternate_consensus_pairs": sum(
            row["consensus_within_2pct"] and row["geometry_gate"] for row in alternate_rows
        ),
        "alternate_consensus_sides": len(
            {
                row["board_side_group_id"]
                for row in alternate_rows
                if row["consensus_within_2pct"] and row["geometry_gate"]
            }
        ),
        "alternate_role": alternate_role,
        "inputs": {
            "baseline_pairs_sha256": sha256_file(baseline_pairs_path),
            "baseline_rankings_sha256": sha256_file(baseline_rankings_path),
            "alternate_pairs_sha256": sha256_file(alternate_pairs_path),
            "alternate_attempts_sha256": sha256_file(alternate_attempts_path),
        },
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "render-bank-hypothesis-merge-success/v1",
        "pairs_sha256": sha256_file(pairs_output),
        "rankings_sha256": sha256_file(rankings_output),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-pairs", type=Path, required=True)
    parser.add_argument("--baseline-rankings", type=Path, required=True)
    parser.add_argument("--alternate-pairs", type=Path, required=True)
    parser.add_argument("--alternate-attempts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alternate-role", default="alternate_clean_eagle_back")
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                baseline_pairs_path=args.baseline_pairs,
                baseline_rankings_path=args.baseline_rankings,
                alternate_pairs_path=args.alternate_pairs,
                alternate_attempts_path=args.alternate_attempts,
                output_dir=args.output_dir,
                alternate_role=args.alternate_role,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
