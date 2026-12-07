"""Measure independent matcher homography consensus through common geometry."""

from __future__ import annotations

import argparse
import itertools
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.geometry import normalized_corner_delta


def _gate(row: dict[str, Any]) -> bool:
    return bool(
        row["status"] == "succeeded"
        and row["inlier_count"] >= 8
        and row["inlier_ratio"] >= 0.1
        and min(row["source_grid_coverage"], row["target_grid_coverage"]) >= 0.125
        and row["symmetric_error_median"] <= 8
        and 0.001 <= row["projected_area_ratio"] <= 2
        and row["projected_in_frame_fraction"] >= 0.3
        and row["orientation_preserved"]
    )


def analyze(
    *,
    roma_path: Path,
    loma_path: Path,
    hashes_path: Path,
    output_dir: Path,
    minima_path: Path | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    roma = {
        row["benchmark_row_id"]: row
        for row in pq.read_table(roma_path).to_pylist()
        if row["method_id"] == "romav2_certainty_q75"
    }
    loma = {row["benchmark_row_id"]: row for row in pq.read_table(loma_path).to_pylist()}
    methods = {"romav2_q75": roma, "loma_r": loma}
    if minima_path is not None:
        methods["minima_roma"] = {
            row["benchmark_row_id"]: row for row in pq.read_table(minima_path).to_pylist()
        }
    dimensions = {
        row["file_location_id"]: (row["decode_width"], row["decode_height"])
        for row in pq.read_table(hashes_path).to_pylist()
    }
    subject_ids = set.intersection(*(set(values) for values in methods.values()))
    records: list[dict[str, Any]] = []
    for subject_id in sorted(subject_ids):
        values = {name: rows[subject_id] for name, rows in methods.items()}
        first = next(iter(values.values()))
        gated = {name: _gate(row) for name, row in values.items()}
        distances: list[float] = []
        if all(gated.values()):
            homographies = {
                name: np.asarray(json.loads(row["homography_json"]), dtype=np.float64)
                for name, row in values.items()
            }
            target_size = dimensions[first["photo_file_location_id"]]
            for left, right in itertools.combinations(homographies, 2):
                distances.append(
                    normalized_corner_delta(
                        homographies[left],
                        homographies[right],
                        source_size=(1200, 1200),
                        target_size=target_size,
                    )
                )
        records.append(
            {
                "benchmark_row_id": subject_id,
                "derived_task": first["derived_task"],
                "evidence_tier": first["evidence_tier"],
                "all_geometry_pass": all(gated.values()),
                "pairwise_corner_delta_max": max(distances) if distances else None,
                "pairwise_corner_delta_median": float(np.median(distances)) if distances else None,
                "method_count": len(methods),
                "method_gate_json": json.dumps(gated, sort_keys=True),
            }
        )
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    records_path = stage / "records.parquet"
    pq.write_table(pa.Table.from_pylist(records), records_path, compression="zstd")
    by_task: dict[str, Any] = {}
    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[row["derived_task"]].append(row)
    for task, rows in sorted(groups.items()):
        by_task[task] = {
            "rows": len(rows),
            "all_geometry_pass_rate": sum(row["all_geometry_pass"] for row in rows) / len(rows),
            "consensus_1pct_rate": sum(
                row["pairwise_corner_delta_max"] is not None
                and row["pairwise_corner_delta_max"] <= 0.01
                for row in rows
            )
            / len(rows),
            "consensus_2pct_rate": sum(
                row["pairwise_corner_delta_max"] is not None
                and row["pairwise_corner_delta_max"] <= 0.02
                for row in rows
            )
            / len(rows),
        }
    summary = {
        "schema_version": "matcher-homography-consensus/v1",
        "methods": list(methods),
        "subjects": len(records),
        "by_task": by_task,
        "inputs": {
            "roma_sha256": sha256_file(roma_path),
            "loma_sha256": sha256_file(loma_path),
            "minima_sha256": sha256_file(minima_path) if minima_path else None,
            "hashes_sha256": sha256_file(hashes_path),
        },
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "matcher-homography-consensus-success/v1",
        "records_sha256": sha256_file(records_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roma", type=Path, required=True)
    parser.add_argument("--loma", type=Path, required=True)
    parser.add_argument("--minima", type=Path)
    parser.add_argument("--hashes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            analyze(
                roma_path=args.roma,
                loma_path=args.loma,
                minima_path=args.minima,
                hashes_path=args.hashes,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
