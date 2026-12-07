"""Match set-level candidate pairs from cached LoMa-R image features."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import load_file

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.geometry import estimate_homography
from ecad_match_bench.loma_feature_cache import MODEL_COMMIT
from ecad_match_bench.loma_registration_experiment import _load_model


def _render_asset_id(row: dict[str, Any]) -> str:
    identity = row["render_sha256"] or hashlib.sha256(row["render_path"].encode()).hexdigest()
    return f"render:{identity}"


def _load_feature(index: dict[str, dict[str, Any]], asset_id: str, device: str):
    import torch

    row = index[asset_id]
    if row["status"] != "succeeded":
        raise ValueError(f"feature unavailable: {asset_id}")
    tensors = load_file(row["feature_path"], device=device)
    return {
        "keypoints": tensors["keypoints"],
        "descriptors": tensors["descriptors"],
        "shape": tensors["shape"].to(torch.int64),
    }


def _match(model, torch_module, source, target):
    from loma.loma import filter_matches, to_pixel_coords

    with torch_module.inference_mode():
        scores = model(
            source["keypoints"][None],
            target["keypoints"][None],
            source["descriptors"][None],
            target["descriptors"][None],
        )["scores"]
        matches, _, confidence, _ = filter_matches(scores, model.cfg.filter_threshold)
        valid = matches[0] > -1
        source_points = to_pixel_coords(
            source["keypoints"][torch_module.where(valid)[0]],
            int(source["shape"][2]),
            int(source["shape"][3]),
        )
        target_points = to_pixel_coords(
            target["keypoints"][matches[0][valid]],
            int(target["shape"][2]),
            int(target["shape"][3]),
        )
        source_points[:, 0] *= int(source["shape"][1]) / int(source["shape"][3])
        source_points[:, 1] *= int(source["shape"][0]) / int(source["shape"][2])
        target_points[:, 0] *= int(target["shape"][1]) / int(target["shape"][3])
        target_points[:, 1] *= int(target["shape"][0]) / int(target["shape"][2])
    return (
        source_points.detach().float().cpu().numpy() - 0.5,
        target_points.detach().float().cpu().numpy() - 0.5,
        confidence[0][valid].detach().float().cpu().numpy(),
    )


def run(
    *,
    pairs_path: Path,
    feature_record_paths: list[Path],
    output_dir: Path,
    device: str = "cuda",
    shard_index: int = 0,
    shard_count: int = 1,
    limit: int | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    feature_index: dict[str, dict[str, Any]] = {}
    for path in feature_record_paths:
        for row in pq.read_table(path).to_pylist():
            feature_index[row["asset_id"]] = row
    pairs = [
        row
        for row in pq.read_table(pairs_path).to_pylist()
        if int(hashlib.sha256(row["pair_id"].encode()).hexdigest()[:8], 16) % shard_count
        == shard_index
    ]
    pairs.sort(key=lambda row: (row["board_side_group_id"], row["photo_file_location_id"]))
    if limit is not None:
        pairs = pairs[:limit]
    model, torch_module = _load_model(device)
    attempts: list[dict[str, Any]] = []
    current_render_id = ""
    render_feature = None
    started = time.monotonic()
    for index, pair in enumerate(pairs, 1):
        before = time.monotonic()
        error_type = ""
        error_message = ""
        render_id = _render_asset_id(pair)
        try:
            if render_id != current_render_id:
                render_feature = _load_feature(feature_index, render_id, device)
                current_render_id = render_id
            photo_feature = _load_feature(
                feature_index, f"photo:{pair['photo_file_location_id']}", device
            )
            assert render_feature is not None
            source_points, target_points, confidence = _match(
                model, torch_module, render_feature, photo_feature
            )
            evidence = estimate_homography(
                source_points,
                target_points,
                confidence,
                source_size=(int(render_feature["shape"][1]), int(render_feature["shape"][0])),
                target_size=(int(photo_feature["shape"][1]), int(photo_feature["shape"][0])),
                reprojection_threshold=4.0,
                spatial_balance=True,
                confidence_quantile=0.0,
            )
        except Exception as exc:
            from ecad_match_bench.geometry import _failure

            evidence = _failure("matcher_failure", 0)
            source_points = target_points = np.empty((0, 2), dtype=np.float32)
            error_type = exc.__class__.__name__
            error_message = str(exc)[:1000]
        row = evidence.to_dict()
        row.update(
            {
                "pair_id": pair["pair_id"],
                "board_group_id": pair["board_group_id"],
                "board_side_group_id": pair["board_side_group_id"],
                "normalized_board_id": pair["normalized_board_id"],
                "side": pair["side"],
                "photo_file_location_id": pair["photo_file_location_id"],
                "legacy_accepted_target": pair["legacy_accepted_target"],
                "legacy_score": pair["legacy_score"],
                "legacy_score_tier": pair["legacy_score_tier"],
                "reviewed_task": pair["reviewed_task"],
                "review_label": pair["review_label"],
                "raw_match_count": len(source_points),
                "runtime_seconds": time.monotonic() - before,
                "matcher_error_type": error_type,
                "matcher_error_message": error_message,
                "homography_json": json.dumps(evidence.homography, separators=(",", ":"))
                if evidence.homography is not None
                else "",
            }
        )
        row.pop("homography")
        attempts.append(row)
        if index % 25 == 0 or index == len(pairs):
            print(f"[{index}/{len(pairs)}] elapsed={time.monotonic() - started:.1f}s", flush=True)
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    pq.write_table(pa.Table.from_pylist(attempts), attempts_path, compression="zstd")
    summary = {
        "schema_version": "cached-loma-set-level-match-shard/v1",
        "model_commit": MODEL_COMMIT,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "planned": len(pairs),
        "succeeded": sum(row["status"] == "succeeded" for row in attempts),
        "failed": sum(row["status"] != "succeeded" for row in attempts),
        "runtime_seconds": time.monotonic() - started,
        "pairs_sha256": sha256_file(pairs_path),
        "feature_records_sha256": [sha256_file(path) for path in feature_record_paths],
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "cached-loma-set-level-match-shard-success/v1",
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
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--feature-records", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                pairs_path=args.pairs,
                feature_record_paths=args.feature_records,
                output_dir=args.output_dir,
                device=args.device,
                shard_index=args.shard_index,
                shard_count=args.shard_count,
                limit=args.limit,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
