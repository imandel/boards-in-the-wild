"""Refine reviewed legacy homographies using nearby cached XFeat correspondences."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.cached_xfeat_experiment import load_features, mutual_nearest_matches
from ecad_match_bench.geometry import estimate_homography, normalized_corner_delta

EXPERIMENT_VERSION = "guided-xfeat-homography-refinement/v1"
_RADII = (12.0, 24.0, 48.0, 96.0)


def _project(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float32)[None], homography)[0]


def run(*, snapshot_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch output: {output_dir}")
    snapshot = [
        row for row in pq.read_table(snapshot_path).to_pylist() if row["cached_features_available"]
    ]
    snapshot.sort(key=lambda row: row["attempt_id"])
    rows: list[dict[str, Any]] = []
    started = time.monotonic()
    for index, row in enumerate(snapshot, 1):
        source = load_features(Path(row["render_feature_path"]))
        target = load_features(Path(row["photo_feature_path"]))
        source_points, target_points, confidence = mutual_nearest_matches(source, target)
        legacy_h = np.asarray(json.loads(row["legacy_h_raw_json"]), dtype=np.float64)
        legacy_residual = np.linalg.norm(_project(source_points, legacy_h) - target_points, axis=1)
        for radius in _RADII:
            selected = legacy_residual <= radius
            before = time.monotonic()
            evidence = estimate_homography(
                source_points[selected],
                target_points[selected],
                confidence[selected],
                source_size=source.original_size,
                target_size=target.original_size,
                reprojection_threshold=min(4.0, radius / 3.0),
                spatial_balance=True,
                confidence_quantile=0.0,
            )
            candidate_h = (
                np.asarray(evidence.homography) if evidence.homography is not None else None
            )
            refined_residual = None
            delta = None
            if candidate_h is not None:
                refined_residual = np.linalg.norm(
                    _project(source_points[selected], candidate_h) - target_points[selected], axis=1
                )
                delta = normalized_corner_delta(
                    candidate_h,
                    legacy_h,
                    source_size=source.original_size,
                    target_size=target.original_size,
                )
            result = evidence.to_dict()
            result.update(
                {
                    "attempt_id": row["attempt_id"],
                    "pair_id": row["pair_id"],
                    "design_id": row["design_id"],
                    "review_label": row["review_label"],
                    "derived_task": row["derived_task"],
                    "split": row["split"],
                    "config_id": f"guided_mnn_radius_{int(radius)}",
                    "matcher_id": "guided_mnn",
                    "confidence_quantile": 0.0,
                    "spatial_balance": True,
                    "raw_match_count": len(source_points),
                    "guided_match_count": int(selected.sum()),
                    "guide_radius_px": radius,
                    "legacy_guided_residual_median": float(np.median(legacy_residual[selected]))
                    if selected.any()
                    else None,
                    "refined_guided_residual_median": float(np.median(refined_residual))
                    if refined_residual is not None and len(refined_residual)
                    else None,
                    "legacy_score": row["legacy_score"],
                    "legacy_inliers": row["legacy_inliers"],
                    "legacy_spread": row["legacy_spread"],
                    "legacy_h_raw_json": row["legacy_h_raw_json"],
                    "normalized_corner_delta_to_reviewed_legacy": delta,
                    "source_width": source.original_size[0],
                    "source_height": source.original_size[1],
                    "target_width": target.original_size[0],
                    "target_height": target.original_size[1],
                    "render_path": row["render_path"],
                    "reviewed_media_path": row["reviewed_media_path"],
                    "runtime_seconds": time.monotonic() - before,
                }
            )
            result["homography_json"] = (
                json.dumps(result.pop("homography"), separators=(",", ":"))
                if evidence.homography is not None
                else ""
            )
            rows.append(result)
        if index % 50 == 0 or index == len(snapshot):
            print(
                f"[{index}/{len(snapshot)}] elapsed={time.monotonic() - started:.1f}s", flush=True
            )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    pq.write_table(pa.Table.from_pylist(rows), attempts_path, compression="zstd")
    summary = {
        "schema_version": EXPERIMENT_VERSION,
        "input_rows": len(snapshot),
        "attempt_rows": len(rows),
        "radii_px": list(_RADII),
        "runtime_seconds": time.monotonic() - started,
        "snapshot_sha256": sha256_file(snapshot_path),
        "safety": {
            "legacy_roots_read": False,
            "cached_features_only": True,
            "experiment_not_promoted": True,
        },
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "guided-xfeat-homography-refinement-success/v1",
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
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(snapshot_path=args.snapshot, output_dir=args.output_dir),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
