"""Apply human-calibrated experimental gates to weak high-score regression anchors."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file


def _accept(row: dict[str, Any], gate: dict[str, Any]) -> bool:
    return bool(
        row["status"] == "succeeded"
        and row["inlier_count"] >= gate["min_inliers"]
        and row["inlier_ratio"] >= gate["min_inlier_ratio"]
        and min(row["source_grid_coverage"], row["target_grid_coverage"])
        >= gate["min_grid_coverage"]
        and row["symmetric_error_median"] <= gate["max_symmetric_error_median"]
        and 0.001 <= row["projected_area_ratio"] <= 2
        and row["projected_in_frame_fraction"] >= 0.3
        and row["orientation_preserved"]
        and row["normalized_corner_delta_to_reviewed_legacy"]
        <= gate.get("max_corner_delta_to_legacy", 1.0)
    )


def analyze(
    *,
    anchors_path: Path,
    cached_attempts: Path,
    guided_attempts: Path,
    cached_metrics: Path,
    guided_metrics: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch output: {output_dir}")
    anchors = {row["attempt_id"]: row for row in pq.read_table(anchors_path).to_pylist()}
    cached_metric_rows = {
        row["method_id"]: row for row in pq.read_table(cached_metrics).to_pylist()
    }
    guided_metric_rows = {
        row["method_id"]: row for row in pq.read_table(guided_metrics).to_pylist()
    }
    selected = {
        "lighterglue_balanced_q0": (
            cached_attempts,
            json.loads(cached_metric_rows["lighterglue_balanced_q0"]["gate_json"]),
        ),
        "guided_mnn_radius_48": (
            guided_attempts,
            json.loads(guided_metric_rows["guided_mnn_radius_48"]["gate_json"]),
        ),
        "guided_mnn_radius_96": (
            guided_attempts,
            json.loads(guided_metric_rows["guided_mnn_radius_96"]["gate_json"]),
        ),
    }
    rows: list[dict[str, Any]] = []
    for method_id, (attempt_path, gate) in selected.items():
        groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in pq.read_table(attempt_path).to_pylist():
            if row["config_id"] == method_id:
                groups[anchors[row["attempt_id"]]["anchor_score_band"]].append(row)
        for band, group in sorted(groups.items()):
            accepted = [row for row in group if _accept(row, gate)]
            deltas = [row["normalized_corner_delta_to_reviewed_legacy"] for row in accepted]
            rows.append(
                {
                    "method_id": method_id,
                    "anchor_score_band": band,
                    "gate_json": json.dumps(gate, sort_keys=True),
                    "rows": len(group),
                    "accepted": len(accepted),
                    "accept_rate": len(accepted) / len(group),
                    "corner_delta_median": float(np.median(deltas)) if deltas else None,
                    "corner_delta_p90": float(np.quantile(deltas, 0.9)) if deltas else None,
                }
            )
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    metrics_path = stage / "metrics.parquet"
    pq.write_table(pa.Table.from_pylist(rows), metrics_path, compression="zstd")
    summary = {
        "schema_version": "stage4a-high-score-anchor-analysis/v1",
        "rows": rows,
        "interpretation": "weak XFeat-selected anchors; acceptance means safe reproduction/refinement candidate, not new gold",
        "inputs": {
            "anchors_sha256": sha256_file(anchors_path),
            "cached_attempts_sha256": sha256_file(cached_attempts),
            "guided_attempts_sha256": sha256_file(guided_attempts),
            "cached_metrics_sha256": sha256_file(cached_metrics),
            "guided_metrics_sha256": sha256_file(guided_metrics),
        },
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "stage4a-high-score-anchor-analysis-success/v1",
        "metrics_sha256": sha256_file(metrics_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--cached-attempts", type=Path, required=True)
    parser.add_argument("--guided-attempts", type=Path, required=True)
    parser.add_argument("--cached-metrics", type=Path, required=True)
    parser.add_argument("--guided-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            analyze(
                anchors_path=args.anchors,
                cached_attempts=args.cached_attempts,
                guided_attempts=args.guided_attempts,
                cached_metrics=args.cached_metrics,
                guided_metrics=args.guided_metrics,
                output_dir=args.output_dir,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
