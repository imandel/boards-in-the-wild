"""Evaluate frozen MINIMA-RoMa on catalog-bound real ECAD registration pairs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.real_registration_experiment import (
    _alignment,
    _edge_context,
    _estimate_row,
    _photo_representations,
    _preflight_photo,
    _sha256_stream,
    _tensor,
)


def run(
    *,
    cohort_path: Path,
    vismatch_repo: Path,
    output_dir: Path,
    device: str = "cuda",
    limit: int | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    sys.path.insert(0, str(vismatch_repo))
    from vismatch.im_models.minima import MINIMARomaMatcher

    plans = [
        row
        for row in pq.read_table(cohort_path).to_pylist()
        if row["experiment_render_variant"] == "v3_base"
    ]
    plans.sort(key=lambda row: row["benchmark_row_id"])
    if limit is not None:
        plans = plans[:limit]
    matcher = MINIMARomaMatcher(device, model_size="large")
    attempts: list[dict[str, Any]] = []
    hashes: dict[str, dict[str, Any]] = {}
    started = time.monotonic()
    for index, plan in enumerate(plans, 1):
        _preflight_photo(plan)
        photo = cv2.imread(plan["photo_path"], cv2.IMREAD_COLOR)
        render = cv2.imread(plan["experiment_render_path"], cv2.IMREAD_COLOR)
        if photo is None or render is None:
            raise ValueError(f"decode failure: {plan['benchmark_row_id']}")
        hashes.setdefault(
            plan["photo_file_location_id"],
            {
                "file_location_id": plan["photo_file_location_id"],
                "content_sha256": _sha256_stream(Path(plan["photo_path"])),
                "size_bytes": plan["catalog_size_bytes"],
                "mtime_ns": plan["catalog_mtime_ns"],
                "decode_width": photo.shape[1],
                "decode_height": photo.shape[0],
                "status": "succeeded",
            },
        )
        target = _photo_representations(photo)["photo_gray"]
        before = time.monotonic()
        error_type = ""
        error_message = ""
        try:
            output = matcher(_tensor(render, device)[0], _tensor(target, device)[0])
            source_points = output["matched_kpts0"]
            target_points = output["matched_kpts1"]
            confidence = output["matched_confidences"]
            if confidence is None:
                confidence = np.ones(len(source_points), dtype=np.float32)
        except Exception as exc:
            source_points = np.empty((0, 2), dtype=np.float32)
            target_points = np.empty((0, 2), dtype=np.float32)
            confidence = np.empty((0,), dtype=np.float32)
            error_type = exc.__class__.__name__
            error_message = str(exc)[:1000]
        edge_context = _edge_context(render, photo)
        legacy_h = np.asarray(json.loads(plan["legacy_h_raw_json"]), dtype=np.float64)
        result = _estimate_row(
            plan=plan,
            method_id="minima_roma_common_geometry",
            render_representation="render_native",
            photo_representation="photo_gray",
            source_points=np.asarray(source_points),
            target_points=np.asarray(target_points),
            confidence=np.asarray(confidence),
            confidence_quantile=0.0,
            source_size=(render.shape[1], render.shape[0]),
            target_size=(photo.shape[1], photo.shape[0]),
            legacy_h=legacy_h,
            edge_context=edge_context,
            runtime_seconds=time.monotonic() - before,
        )
        result.update(
            {
                "matcher_error_type": error_type,
                "matcher_error_message": error_message,
                **{
                    f"legacy_{key}": value
                    for key, value in _alignment(legacy_h, *edge_context).items()
                },
            }
        )
        attempts.append(result)
        if index % 5 == 0 or index == len(plans):
            print(f"[{index}/{len(plans)}] elapsed={time.monotonic() - started:.1f}s", flush=True)
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    hashes_path = stage / "input_hashes.parquet"
    pq.write_table(pa.Table.from_pylist(attempts), attempts_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(list(hashes.values())), hashes_path, compression="zstd")
    summary = {
        "schema_version": "minima-roma-real-registration/v1",
        "subjects": len(plans),
        "attempt_rows": len(attempts),
        "runtime_seconds": time.monotonic() - started,
        "cohort_sha256": sha256_file(cohort_path),
        "vismatch_commit": "4a743b75749a3770af59d275483ed341dea51ff0",
        "minima_commit": "3bdd8735694896aed0d959db22c0ea1faf3a444c",
        "minima_roma_commit": "64f20c7ee67e7ea5bd1448c3e9468a8c5f2f06b9",
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "minima-roma-real-registration-success/v1",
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
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--vismatch-repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                cohort_path=args.cohort,
                vismatch_repo=args.vismatch_repo,
                output_dir=args.output_dir,
                device=args.device,
                limit=args.limit,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
