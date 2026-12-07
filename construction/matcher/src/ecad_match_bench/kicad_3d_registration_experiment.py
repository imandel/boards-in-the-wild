"""Bridge orthographic KiCad 3D renders into canonical 2D/photo registration coordinates."""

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
from ecad_match_bench.geometry import estimate_homography
from ecad_match_bench.real_registration_experiment import (
    _alignment,
    _edge_context,
    _estimate_row,
    _load_romav2,
    _photo_representations,
    _preflight_photo,
    _sha256_stream,
    _tensor,
)


def _roma_correspondences(model, source: np.ndarray, target: np.ndarray, device: str):
    import torch

    source_tensor = _tensor(source, device)
    target_tensor = _tensor(target, device)
    with torch.inference_mode():
        predictions = model.match(source_tensor, target_tensor)
        matches, confidence, _, _ = model.sample(predictions, 4096)
        source_points, target_points = model.to_pixel_coordinates(
            matches,
            source.shape[0],
            source.shape[1],
            target.shape[0],
            target.shape[1],
        )
    return (
        source_points.detach().float().cpu().numpy(),
        target_points.detach().float().cpu().numpy(),
        confidence.detach().float().cpu().numpy(),
    )


def run(
    *,
    records_path: Path,
    benchmark_path: Path,
    romav2_weights: Path,
    output_dir: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    benchmark = {row["benchmark_row_id"]: row for row in pq.read_table(benchmark_path).to_pylist()}
    records = [
        row for row in pq.read_table(records_path).to_pylist() if row["status"] == "succeeded"
    ]
    os.environ.setdefault("TORCH_HOME", str(romav2_weights.parent.parent))
    roma = _load_romav2(device)
    attempts: list[dict[str, Any]] = []
    bridges: list[dict[str, Any]] = []
    started = time.monotonic()
    for index, record in enumerate(records, 1):
        plan = dict(benchmark[record["benchmark_row_id"]])
        plan["experiment_render_variant"] = "kicad_3d_orthographic_bridge"
        plan["experiment_render_sha256"] = record["output_sha256"]
        _preflight_photo(plan)
        photo = cv2.imread(plan["photo_path"], cv2.IMREAD_COLOR)
        legacy = cv2.imread(record["legacy_render_path"], cv2.IMREAD_COLOR)
        render_3d = cv2.imread(record["output_path"], cv2.IMREAD_COLOR)
        if photo is None or legacy is None or render_3d is None:
            raise ValueError(f"image decode failed for {record['benchmark_row_id']}")
        bridge_source, bridge_target, bridge_confidence = _roma_correspondences(
            roma, legacy, render_3d, device
        )
        bridge = estimate_homography(
            bridge_source,
            bridge_target,
            bridge_confidence,
            source_size=(legacy.shape[1], legacy.shape[0]),
            target_size=(render_3d.shape[1], render_3d.shape[0]),
            confidence_quantile=0.5,
            spatial_balance=True,
        )
        bridges.append(
            {
                "benchmark_row_id": record["benchmark_row_id"],
                **bridge.to_dict(),
                "homography_json": json.dumps(bridge.homography, separators=(",", ":"))
                if bridge.homography is not None
                else "",
            }
        )
        if bridge.homography is None:
            continue
        inverse_bridge = np.linalg.inv(np.asarray(bridge.homography, dtype=np.float64))
        edge_context = _edge_context(legacy, photo)
        legacy_h = np.asarray(json.loads(plan["legacy_h_raw_json"]), dtype=np.float64)
        legacy_alignment = _alignment(legacy_h, *edge_context)
        photo_reps = _photo_representations(photo)
        for photo_name in ("photo_rgb", "photo_gray"):
            before = time.monotonic()
            points_3d, target_points, confidence = _roma_correspondences(
                roma, render_3d, photo_reps[photo_name], device
            )
            runtime = time.monotonic() - before
            points_2d = cv2.perspectiveTransform(points_3d[None], inverse_bridge)[0]
            for quantile in (0.5, 0.75):
                result = _estimate_row(
                    plan=plan,
                    method_id=f"romav2_3d_bridge_q{int(quantile * 100)}",
                    render_representation="kicad_3d_orthographic",
                    photo_representation=photo_name,
                    source_points=points_2d,
                    target_points=target_points,
                    confidence=confidence,
                    confidence_quantile=quantile,
                    source_size=(legacy.shape[1], legacy.shape[0]),
                    target_size=(photo.shape[1], photo.shape[0]),
                    legacy_h=legacy_h,
                    edge_context=edge_context,
                    runtime_seconds=runtime,
                )
                result.update(
                    {
                        "matcher_error_type": "",
                        "matcher_error_message": "",
                        "bridge_inliers": bridge.inlier_count,
                        "bridge_source_coverage": bridge.source_grid_coverage,
                        "bridge_target_coverage": bridge.target_grid_coverage,
                        **{f"legacy_{key}": value for key, value in legacy_alignment.items()},
                    }
                )
                attempts.append(result)
        print(f"[{index}/{len(records)}] attempts={len(attempts)}", flush=True)
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    bridges_path = stage / "bridges.parquet"
    pq.write_table(pa.Table.from_pylist(attempts), attempts_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(bridges), bridges_path, compression="zstd")
    summary = {
        "schema_version": "kicad-3d-bridge-registration/v1",
        "subjects": len(records),
        "bridges_succeeded": sum(row["status"] == "succeeded" for row in bridges),
        "attempt_rows": len(attempts),
        "runtime_seconds": time.monotonic() - started,
        "records_sha256": sha256_file(records_path),
        "benchmark_sha256": sha256_file(benchmark_path),
        "romav2_weights_sha256": sha256_file(romav2_weights),
        "selected_photo_hashes": {
            row["photo_file_location_id"]: _sha256_stream(Path(row["photo_path"]))
            for row in (benchmark[record["benchmark_row_id"]] for record in records)
        },
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "kicad-3d-bridge-registration-success/v1",
        "attempts_sha256": sha256_file(attempts_path),
        "bridges_sha256": sha256_file(bridges_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--romav2-weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                records_path=args.records,
                benchmark_path=args.benchmark,
                romav2_weights=args.romav2_weights,
                output_dir=args.output_dir,
                device=args.device,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
