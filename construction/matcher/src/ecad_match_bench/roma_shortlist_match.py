"""RoMa verification and correspondence cache for a LoMa set-level shortlist."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.geometry import estimate_homography, normalized_corner_delta
from ecad_match_bench.real_registration_experiment import (
    _load_romav2,
    _preflight_photo,
    _sha256_stream,
    _tensor,
)

MODEL_COMMIT = "95c9968145c8906b7b59383258e9f73b02853d89"
CONFIG_ID = "romav2-native-render-gray-photo-sample4096-q0-q50-q75/v1"


def _flatten_evidence(prefix: str, evidence) -> dict[str, Any]:
    values = evidence.to_dict()
    homography = values.pop("homography")
    return {
        **{f"{prefix}_{key}": value for key, value in values.items()},
        f"{prefix}_homography_json": json.dumps(homography, separators=(",", ":"))
        if homography is not None
        else "",
    }


def run(
    *,
    shortlist_path: Path,
    romav2_weights: Path,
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
    import torch

    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("shard index must be in [0, shard_count)")
    rows = [
        row
        for row in pq.read_table(shortlist_path).to_pylist()
        if int(hashlib.sha256(row["pair_id"].encode()).hexdigest()[:8], 16) % shard_count
        == shard_index
    ]
    rows.sort(key=lambda row: (row["photo_file_location_id"], row["board_side_group_id"]))
    if limit is not None:
        rows = rows[:limit]
    os.environ.setdefault("TORCH_HOME", str(romav2_weights.parent.parent))
    roma = _load_romav2(device)
    attempts: list[dict[str, Any]] = []
    correspondence_rows: list[dict[str, Any]] = []
    input_hashes: dict[str, dict[str, Any]] = {}
    current_photo_id = ""
    photo_tensor = None
    photo_size = (1, 1)
    render_hashes: dict[str, str] = {}
    started = time.monotonic()
    for index, row in enumerate(rows, 1):
        before = time.monotonic()
        error_type = ""
        error_message = ""
        predictions = matches = confidence = source = target = None
        source_np = np.empty((0, 2), dtype=np.float32)
        target_np = np.empty((0, 2), dtype=np.float32)
        confidence_np = np.empty((0,), dtype=np.float32)
        render_size = (1, 1)
        seed = int(hashlib.sha256(f"{CONFIG_ID}:{row['pair_id']}".encode()).hexdigest()[:8], 16)
        try:
            if row["photo_file_location_id"] != current_photo_id:
                _preflight_photo(row)
                photo_path = Path(row["photo_path"])
                digest = _sha256_stream(photo_path)
                expected = row["catalog_content_sha256"] or ""
                if expected and digest != expected:
                    raise ValueError("photo content hash mismatch")
                photo = cv2.imread(str(photo_path), cv2.IMREAD_COLOR)
                if photo is None:
                    raise ValueError("photo decode failed")
                gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
                gray_photo = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                photo_tensor = _tensor(gray_photo, device)
                photo_size = (photo.shape[1], photo.shape[0])
                current_photo_id = row["photo_file_location_id"]
                input_hashes[current_photo_id] = {
                    "file_location_id": current_photo_id,
                    "content_sha256": digest,
                    "size_bytes": row["catalog_size_bytes"],
                    "mtime_ns": row["catalog_mtime_ns"],
                    "decode_width": photo.shape[1],
                    "decode_height": photo.shape[0],
                    "status": "succeeded",
                }
            render_path = Path(row["render_path"])
            render_digest = render_hashes.get(str(render_path)) or _sha256_stream(render_path)
            render_hashes[str(render_path)] = render_digest
            if row["render_sha256"] and render_digest != row["render_sha256"]:
                raise ValueError("render content hash mismatch")
            render = cv2.imread(str(render_path), cv2.IMREAD_COLOR)
            if render is None:
                raise ValueError("render decode failed")
            render_size = (render.shape[1], render.shape[0])
            render_tensor = _tensor(render, device)
            torch.manual_seed(seed)
            assert photo_tensor is not None
            with torch.inference_mode():
                predictions = roma.match(render_tensor, photo_tensor)
                matches, confidence, _, _ = roma.sample(predictions, 4096)
                source, target = roma.to_pixel_coordinates(
                    matches,
                    render_size[1],
                    render_size[0],
                    photo_size[1],
                    photo_size[0],
                )
            source_np = source.detach().float().cpu().numpy()
            target_np = target.detach().float().cpu().numpy()
            confidence_np = confidence.detach().float().cpu().numpy()
        except Exception as exc:
            error_type = exc.__class__.__name__
            error_message = str(exc)[:1000]
        evidence = {
            quantile: estimate_homography(
                source_np,
                target_np,
                confidence_np,
                source_size=render_size,
                target_size=photo_size,
                reprojection_threshold=4.0,
                spatial_balance=True,
                confidence_quantile=quantile,
            )
            for quantile in (0.0, 0.5, 0.75)
        }
        selected = evidence[0.75]
        roma_h = np.asarray(selected.homography) if selected.homography is not None else None
        loma_h = (
            np.asarray(json.loads(row["loma_homography_json"]), dtype=np.float64)
            if row["loma_homography_json"]
            else None
        )
        agreement = (
            normalized_corner_delta(
                roma_h,
                loma_h,
                source_size=render_size,
                target_size=photo_size,
            )
            if roma_h is not None and loma_h is not None
            else None
        )
        attempt = {
            "pair_id": row["pair_id"],
            "board_group_id": row["board_group_id"],
            "board_side_group_id": row["board_side_group_id"],
            "normalized_board_id": row["normalized_board_id"],
            "side": row["side"],
            "photo_file_location_id": row["photo_file_location_id"],
            "photo_path": row["photo_path"],
            "render_path": row["render_path"],
            "legacy_accepted_target": row["legacy_accepted_target"],
            "legacy_score": row["legacy_score"],
            "legacy_score_tier": row["legacy_score_tier"],
            "reviewed_task": row["reviewed_task"],
            "review_label": row["review_label"],
            "shortlist_reason": row["shortlist_reason"],
            "loma_identity_rank": row["loma_identity_rank"],
            "loma_identity_score": row["loma_identity_score"],
            "loma_inlier_count": row["loma_inlier_count"],
            "loma_source_grid_coverage": row["loma_source_grid_coverage"],
            "loma_target_grid_coverage": row["loma_target_grid_coverage"],
            "media_quality_score": row["media_quality_score"],
            "sample_seed": seed if not error_type else None,
            "sample_count": len(source_np),
            "loma_roma_corner_delta": agreement,
            "runtime_seconds": time.monotonic() - before,
            "matcher_error_type": error_type,
            "matcher_error_message": error_message,
            **_flatten_evidence("q0", evidence[0.0]),
            **_flatten_evidence("q50", evidence[0.5]),
            **_flatten_evidence("q75", evidence[0.75]),
        }
        attempts.append(attempt)
        correspondence_rows.append(
            {
                "pair_id": row["pair_id"],
                "sample_seed": seed if not error_type else None,
                "source_xy": source_np.reshape(-1).tolist(),
                "target_xy": target_np.reshape(-1).tolist(),
                "certainty": confidence_np.tolist(),
            }
        )
        del predictions, matches, confidence, source, target
        if index % 10 == 0 or index == len(rows):
            print(f"[{index}/{len(rows)}] elapsed={time.monotonic() - started:.1f}s", flush=True)
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    correspondences_path = stage / "correspondences.parquet"
    hashes_path = stage / "input_hashes.parquet"
    pq.write_table(pa.Table.from_pylist(attempts), attempts_path, compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(correspondence_rows), correspondences_path, compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(
            sorted(input_hashes.values(), key=lambda item: item["file_location_id"])
        ),
        hashes_path,
        compression="zstd",
    )
    summary = {
        "schema_version": "roma-shortlist-match-shard/v1",
        "config_id": CONFIG_ID,
        "model_commit": MODEL_COMMIT,
        "planned_pairs": len(rows),
        "shard_index": shard_index,
        "shard_count": shard_count,
        "status_counts_q75": dict(sorted(Counter(row["q75_status"] for row in attempts).items())),
        "runtime_seconds": time.monotonic() - started,
        "shortlist_sha256": sha256_file(shortlist_path),
        "romav2_weights_sha256": sha256_file(romav2_weights),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "full_dense_maps_retained": False,
        "sampled_correspondences_retained": True,
        "labels_requested": False,
        "experiment_not_promoted": True,
        "source_writes": False,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "roma-shortlist-match-shard-success/v1",
        "attempts_sha256": sha256_file(attempts_path),
        "correspondences_sha256": sha256_file(correspondences_path),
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
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument("--romav2-weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                shortlist_path=args.shortlist,
                romav2_weights=args.romav2_weights,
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
