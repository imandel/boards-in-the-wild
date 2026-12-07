"""Calibrate on grouped calibration rows and evaluate cached-feature experiments held out."""

from __future__ import annotations

import argparse
import itertools
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

ANALYSIS_VERSION = "stage4a-cached-xfeat-analysis/v3"
_GOOD = "accepted_registration"
_HARD = "reject_exact_side_or_revision"
_REPAIR = "transform_recovery"


def _rates(rows: list[dict[str, Any]], accept: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    by_task: dict[str, list[bool]] = {}
    for row in rows:
        by_task.setdefault(str(row["derived_task"]), []).append(bool(accept(row)))
    result: dict[str, Any] = {}
    for task, values in sorted(by_task.items()):
        result[f"{task}_count"] = len(values)
        result[f"{task}_accepted"] = sum(values)
        result[f"{task}_accept_rate"] = sum(values) / len(values) if values else None
    return result


def _new_gate(
    params: tuple[int, float, float, float, float],
) -> Callable[[dict[str, Any]], bool]:
    min_inliers, min_coverage, max_error, min_inlier_ratio, max_corner_delta = params

    def accept(row: dict[str, Any]) -> bool:
        if row["status"] != "succeeded":
            return False
        area = row["projected_area_ratio"]
        in_frame = row["projected_in_frame_fraction"]
        return bool(
            int(row["inlier_count"]) >= min_inliers
            and float(row["inlier_ratio"]) >= min_inlier_ratio
            and min(float(row["source_grid_coverage"]), float(row["target_grid_coverage"]))
            >= min_coverage
            and float(row["symmetric_error_median"]) <= max_error
            and area is not None
            and 0.001 <= float(area) <= 2.0
            and in_frame is not None
            and float(in_frame) >= 0.3
            and bool(row["orientation_preserved"])
            and row.get("normalized_corner_delta_to_reviewed_legacy") is not None
            and float(row["normalized_corner_delta_to_reviewed_legacy"]) <= max_corner_delta
        )

    return accept


def _legacy_gate(params: tuple[float, int, float]) -> Callable[[dict[str, Any]], bool]:
    min_score, min_inliers, min_spread = params
    return lambda row: bool(
        float(row["legacy_score"]) >= min_score
        and int(row["legacy_inliers"]) >= min_inliers
        and float(row["legacy_spread"]) >= min_spread
    )


def _pick_gate(
    calibration: list[dict[str, Any]],
    grid: list[tuple[Any, ...]],
    factory: Callable[[tuple[Any, ...]], Callable[[dict[str, Any]], bool]],
    *,
    false_accept_limit: float = 0.05,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    candidates: list[tuple[tuple[float, float, float], tuple[Any, ...], dict[str, Any]]] = []
    for params in grid:
        metrics = _rates(calibration, factory(params))
        false_rate = float(metrics.get(f"{_HARD}_accept_rate", 1.0) or 0.0)
        good_rate = float(metrics.get(f"{_GOOD}_accept_rate", 0.0) or 0.0)
        repair_rate = float(metrics.get(f"{_REPAIR}_accept_rate", 0.0) or 0.0)
        if false_rate <= false_accept_limit:
            candidates.append(((good_rate, repair_rate, -false_rate), params, metrics))
    if not candidates:
        # Keep the least unsafe calibration point visible instead of silently relaxing the gate.
        for params in grid:
            metrics = _rates(calibration, factory(params))
            false_rate = float(metrics.get(f"{_HARD}_accept_rate", 1.0) or 0.0)
            good_rate = float(metrics.get(f"{_GOOD}_accept_rate", 0.0) or 0.0)
            candidates.append(((-false_rate, good_rate, 0.0), params, metrics))
    _, params, metrics = max(candidates, key=lambda item: (item[0], tuple(map(str, item[1]))))
    return params, metrics


def analyze(
    *,
    attempts_path: Path,
    snapshot_path: Path,
    output_dir: Path,
    false_accept_limit: float = 0.05,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch output: {output_dir}")
    attempts = pq.read_table(attempts_path).to_pylist()
    snapshot = pq.read_table(snapshot_path).to_pylist()
    metrics_rows: list[dict[str, Any]] = []

    new_grid = list(
        itertools.product(
            [8, 12, 16, 24, 32],
            [0.125, 0.25, 0.375, 0.5],
            [2.0, 4.0, 8.0],
            [0.1, 0.2, 0.3, 0.5],
            [0.02, 0.05, 0.1, 0.2],
        )
    )
    configs = sorted({str(row["config_id"]) for row in attempts})
    for config_id in configs:
        config_rows = [row for row in attempts if row["config_id"] == config_id]
        calibration = [row for row in config_rows if row["split"] == "calibration"]
        test = [row for row in config_rows if row["split"] == "test"]
        params, calibration_metrics = _pick_gate(
            calibration,
            new_grid,
            _new_gate,
            false_accept_limit=false_accept_limit,
        )
        test_metrics = _rates(test, _new_gate(params))
        good_deltas = [
            float(row["normalized_corner_delta_to_reviewed_legacy"])
            for row in test
            if row["derived_task"] == _GOOD
            and row["normalized_corner_delta_to_reviewed_legacy"] is not None
            and _new_gate(params)(row)
        ]
        metrics_rows.append(
            {
                "method_id": config_id,
                "method_family": "cached_feature_rematch",
                "gate_json": json.dumps(
                    {
                        "min_inliers": params[0],
                        "min_grid_coverage": params[1],
                        "max_symmetric_error_median": params[2],
                        "min_inlier_ratio": params[3],
                        "max_corner_delta_to_legacy": params[4],
                    },
                    sort_keys=True,
                ),
                **{f"calibration_{key}": value for key, value in calibration_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
                "test_accepted_good_corner_delta_median": float(np.median(good_deltas))
                if good_deltas
                else None,
                "test_accepted_good_corner_delta_p90": float(np.quantile(good_deltas, 0.9))
                if good_deltas
                else None,
            }
        )

    legacy_grid = list(
        itertools.product(
            [10.0, 12.5, 15.0, 17.5, 20.0, 22.5, 24.0, 25.0],
            [8, 12, 16, 24, 32, 48],
            [0.0, 0.05, 0.1, 0.15, 0.25],
        )
    )
    calibration = [row for row in snapshot if row["split"] == "calibration"]
    test = [row for row in snapshot if row["split"] == "test"]
    params, calibration_metrics = _pick_gate(
        calibration,
        legacy_grid,
        _legacy_gate,
        false_accept_limit=false_accept_limit,
    )
    test_metrics = _rates(test, _legacy_gate(params))
    metrics_rows.append(
        {
            "method_id": "legacy_score_inlier_spread_gate",
            "method_family": "legacy_xfeat",
            "gate_json": json.dumps(
                {"min_score": params[0], "min_inliers": params[1], "min_spread": params[2]},
                sort_keys=True,
            ),
            **{f"calibration_{key}": value for key, value in calibration_metrics.items()},
            **{f"test_{key}": value for key, value in test_metrics.items()},
            "test_accepted_good_corner_delta_median": 0.0,
            "test_accepted_good_corner_delta_p90": 0.0,
        }
    )
    metrics_rows.sort(key=lambda row: row["method_id"])

    def rank(row: dict[str, Any]) -> tuple[float, float, float]:
        false_rate = float(row.get(f"test_{_HARD}_accept_rate", 1.0) or 0.0)
        good_rate = float(row.get(f"test_{_GOOD}_accept_rate", 0.0) or 0.0)
        repair_rate = float(row.get(f"test_{_REPAIR}_accept_rate", 0.0) or 0.0)
        return (-false_rate, good_rate, repair_rate)

    recommendation = max(metrics_rows, key=rank)
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    metrics_path = stage / "metrics.parquet"
    pq.write_table(pa.Table.from_pylist(metrics_rows), metrics_path, compression="zstd")
    summary = {
        "schema_version": ANALYSIS_VERSION,
        "false_accept_calibration_limit": false_accept_limit,
        "methods": len(metrics_rows),
        "recommended_experimental_method": recommendation,
        "interpretation_limits": [
            "legacy reviewed homographies are regression references, not independent corner gold",
            "transform-recovery acceptance is automatic candidate evidence, not human promotion",
            "bare/non-photo outcomes are excluded from matcher false-accept calibration",
            "no result is promoted to the production pipeline",
        ],
        "attempts_sha256": sha256_file(attempts_path),
        "snapshot_sha256": sha256_file(snapshot_path),
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "stage4a-cached-xfeat-analysis-success/v3",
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
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--false-accept-limit", type=float, default=0.05)
    args = parser.parse_args()
    print(
        json.dumps(
            analyze(
                attempts_path=args.attempts,
                snapshot_path=args.snapshot,
                output_dir=args.output_dir,
                false_accept_limit=args.false_accept_limit,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
