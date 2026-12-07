"""Analyze real-photo registration sweep configurations on frozen evidence tiers."""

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


def _config_id(row: dict[str, Any]) -> str:
    return "/".join(
        [
            row["experiment_render_variant"],
            row["render_representation"],
            row["photo_representation"],
            row["method_id"],
        ]
    )


def _geometry_gate(row: dict[str, Any]) -> bool:
    return bool(
        row["status"] == "succeeded"
        and row["inlier_count"] >= 8
        and row["inlier_ratio"] >= 0.10
        and min(row["source_grid_coverage"], row["target_grid_coverage"]) >= 0.125
        and row["symmetric_error_median"] <= 8.0
        and 0.001 <= row["projected_area_ratio"] <= 2.0
        and row["projected_in_frame_fraction"] >= 0.30
        and row["orientation_preserved"]
    )


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _quantile(values: list[float], quantile: float) -> float | None:
    return float(np.quantile(values, quantile)) if values else None


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gated = [row for row in rows if _geometry_gate(row)]
    deltas = [
        float(row["normalized_corner_delta_to_legacy"])
        for row in gated
        if row["normalized_corner_delta_to_legacy"] is not None
    ]
    edge_gain = [
        float(row["legacy_edge_distance_median"]) - float(row["edge_distance_median"])
        for row in gated
        if row["legacy_edge_distance_median"] is not None
        and row["edge_distance_median"] is not None
    ]
    support_gain = [
        float(row["edge_support_3px"]) - float(row["legacy_edge_support_3px"])
        for row in gated
        if row["legacy_edge_support_3px"] is not None and row["edge_support_3px"] is not None
    ]
    gradient_gain = [
        float(row["gradient_support_mean"]) - float(row["legacy_gradient_support_mean"])
        for row in gated
        if row["legacy_gradient_support_mean"] is not None
        and row["gradient_support_mean"] is not None
    ]
    return {
        "rows": len(rows),
        "geometry_pass": len(gated),
        "geometry_pass_rate": len(gated) / len(rows) if rows else None,
        "close_to_legacy_1pct_rate": sum(value <= 0.01 for value in deltas) / len(rows)
        if rows
        else None,
        "close_to_legacy_2pct_rate": sum(value <= 0.02 for value in deltas) / len(rows)
        if rows
        else None,
        "close_to_legacy_5pct_rate": sum(value <= 0.05 for value in deltas) / len(rows)
        if rows
        else None,
        "corner_delta_median": _median(deltas),
        "corner_delta_p90": _quantile(deltas, 0.9),
        "edge_distance_gain_median": _median(edge_gain),
        "edge_support_3px_gain_median": _median(support_gain),
        "gradient_support_gain_median": _median(gradient_gain),
        "fraction_edge_distance_improved": sum(value > 0 for value in edge_gain) / len(edge_gain)
        if edge_gain
        else None,
    }


def analyze(*, attempts_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    attempts = pq.read_table(attempts_path).to_pylist()
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in attempts:
        grouped[_config_id(row)].append(row)
    rows: list[dict[str, Any]] = []
    for config_id, group in sorted(grouped.items()):
        base = {
            "config_id": config_id,
            "experiment_render_variant": group[0]["experiment_render_variant"],
            "render_representation": group[0]["render_representation"],
            "photo_representation": group[0]["photo_representation"],
            "method_id": group[0]["method_id"],
        }
        all_metrics = _metrics(group)
        anchor_strong = [
            row for row in group if row["evidence_tier"] in {"accepted_75_150", "accepted_150_plus"}
        ]
        anchor_medium = [
            row for row in group if row["evidence_tier"] in {"accepted_25_75", "accepted_below_25"}
        ]
        reviewed_good = [row for row in group if row["derived_task"] == "accepted_registration"]
        recovery = [row for row in group if row["derived_task"] == "transform_recovery"]
        rows.append(
            {
                **base,
                **{f"all_{key}": value for key, value in all_metrics.items()},
                **{f"strong_anchor_{key}": value for key, value in _metrics(anchor_strong).items()},
                **{f"medium_anchor_{key}": value for key, value in _metrics(anchor_medium).items()},
                **{f"reviewed_good_{key}": value for key, value in _metrics(reviewed_good).items()},
                **{f"recovery_{key}": value for key, value in _metrics(recovery).items()},
            }
        )
    eligible = [row for row in rows if row["strong_anchor_rows"] >= 20]
    eligible.sort(
        key=lambda row: (
            -(row["strong_anchor_close_to_legacy_2pct_rate"] or 0),
            row["strong_anchor_corner_delta_median"] or 99,
            -(row["reviewed_good_close_to_legacy_5pct_rate"] or 0),
            row["config_id"],
        )
    )
    rank = {row["config_id"]: index + 1 for index, row in enumerate(eligible)}
    for row in rows:
        row["anchor_regression_rank"] = rank.get(row["config_id"])
    rows.sort(key=lambda row: (row["anchor_regression_rank"] or 999999, row["config_id"]))
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    metrics_path = stage / "config_metrics.parquet"
    pq.write_table(pa.Table.from_pylist(rows), metrics_path, compression="zstd")
    top = [
        {
            key: row[key]
            for key in [
                "anchor_regression_rank",
                "config_id",
                "strong_anchor_rows",
                "strong_anchor_geometry_pass_rate",
                "strong_anchor_close_to_legacy_1pct_rate",
                "strong_anchor_close_to_legacy_2pct_rate",
                "strong_anchor_corner_delta_median",
                "strong_anchor_corner_delta_p90",
                "strong_anchor_edge_distance_gain_median",
                "reviewed_good_rows",
                "reviewed_good_close_to_legacy_5pct_rate",
                "recovery_rows",
                "recovery_geometry_pass_rate",
            ]
        }
        for row in rows
        if row["anchor_regression_rank"] is not None
    ][:20]
    summary = {
        "schema_version": "real-registration-sweep-analysis/v1",
        "attempt_rows": len(attempts),
        "configurations": len(rows),
        "ranked_configurations": len(eligible),
        "top_configurations": top,
        "ranking_policy": "maximize <=2% agreement on strong XFeat-selected anchors, then median delta, then reviewed-good <=5%; direct edge metrics are diagnostic only",
        "limitations": [
            "legacy homographies are regression evidence, not independent corner truth",
            "direct edge alignment can reward unrelated component or background edges",
            "calibration-only ranking must be frozen before held-out evaluation",
        ],
        "attempts_sha256": sha256_file(attempts_path),
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "real-registration-sweep-analysis-success/v1",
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
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            analyze(attempts_path=args.attempts, output_dir=args.output_dir),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
