"""Re-match immutable cached XFeat features through common Stage 4A geometry."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.geometry import estimate_homography, normalized_corner_delta

EXPERIMENT_VERSION = "cached-xfeat-common-geometry/v1"


@dataclass(frozen=True, slots=True)
class FeatureSet:
    keypoints_processed: np.ndarray
    keypoints_raw: np.ndarray
    descriptors: np.ndarray
    transform: np.ndarray
    original_size: tuple[int, int]


def load_features(path: Path) -> FeatureSet:
    with np.load(path, allow_pickle=False) as values:
        processed = values["keypoints"].astype(np.float32)
        transform = values["transform_matrix"].astype(np.float64)
        homogeneous = np.column_stack((processed, np.ones(len(processed))))
        raw_h = homogeneous @ np.linalg.inv(transform).T
        raw = (raw_h[:, :2] / raw_h[:, 2:]).astype(np.float32)
        original = tuple(int(value) for value in values["orig_size"].tolist())
        return FeatureSet(
            keypoints_processed=processed,
            keypoints_raw=raw,
            descriptors=values["descriptors"].astype(np.float32),
            transform=transform,
            original_size=(original[0], original[1]),
        )


def mutual_nearest_matches(
    source: FeatureSet, target: FeatureSet
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.match(source.descriptors, target.descriptors)
    reverse = matcher.match(target.descriptors, source.descriptors)
    reverse_best = {match.queryIdx: match.trainIdx for match in reverse}
    matches = [match for match in forward if reverse_best.get(match.trainIdx) == match.queryIdx]
    matches.sort(key=lambda match: (match.queryIdx, match.trainIdx))
    source_points = np.asarray(
        [source.keypoints_raw[match.queryIdx] for match in matches], dtype=np.float32
    )
    target_points = np.asarray(
        [target.keypoints_raw[match.trainIdx] for match in matches], dtype=np.float32
    )
    confidence = np.asarray(
        [max(0.0, 1.0 - float(match.distance) / 2.0) for match in matches], dtype=np.float32
    )
    return source_points, target_points, confidence


def load_lighterglue(weights: Path, device: str):
    import torch
    from kornia.feature.lightglue import LightGlue

    config = {
        "name": "xfeat",
        "input_dim": 64,
        "descriptor_dim": 96,
        "add_scale_ori": False,
        "add_laf": False,
        "scale_coef": 1.0,
        "n_layers": 6,
        "num_heads": 1,
        "flash": True,
        "mp": False,
        "depth_confidence": -1,
        "width_confidence": 0.95,
        "filter_threshold": 0.0,
        "weights": None,
    }
    model = LightGlue(None, **config)
    state = torch.load(weights, map_location="cpu")
    matcher_state = {
        key.removeprefix("matcher."): value
        for key, value in state.items()
        if key.startswith("matcher.")
    }
    incompatible = model.load_state_dict(matcher_state, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing = [key for key in incompatible.missing_keys if key != "confidence_thresholds"]
    if unexpected or missing:
        raise RuntimeError(
            f"unexpected LighterGlue state mismatch: missing={missing}, unexpected={unexpected}"
        )
    return model.to(device).eval()


def lighterglue_matches(model, source: FeatureSet, target: FeatureSet, device: str):
    import torch

    def image(features: FeatureSet) -> dict[str, Any]:
        return {
            "keypoints": torch.from_numpy(features.keypoints_processed)[None].to(device),
            "descriptors": torch.from_numpy(features.descriptors)[None].to(device),
            "image_size": torch.tensor([[1200, 1200]], dtype=torch.int64, device=device),
        }

    with torch.inference_mode():
        output = model({"image0": image(source), "image1": image(target)})
    indexes = output["matches"][0].detach().cpu().numpy()
    confidence = output["scores"][0].detach().float().cpu().numpy().astype(np.float32)
    if len(indexes) == 0:
        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            confidence,
        )
    return (
        source.keypoints_raw[indexes[:, 0]],
        target.keypoints_raw[indexes[:, 1]],
        confidence,
    )


_CONFIGS = (
    ("mnn_balanced_q0", "mnn", True, 0.0),
    ("mnn_balanced_q75", "mnn", True, 0.75),
    ("lighterglue_balanced_q0", "lighterglue", True, 0.0),
    ("lighterglue_balanced_q50", "lighterglue", True, 0.5),
    ("lighterglue_balanced_q75", "lighterglue", True, 0.75),
    ("lighterglue_unbalanced_q50", "lighterglue", False, 0.5),
)


def run_experiment(
    *,
    snapshot_path: Path,
    weights_path: Path,
    output_dir: Path,
    device: str = "cuda",
    limit: int | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch output: {output_dir}")
    rows = [
        row for row in pq.read_table(snapshot_path).to_pylist() if row["cached_features_available"]
    ]
    rows.sort(key=lambda row: row["attempt_id"])
    if limit is not None:
        rows = rows[:limit]
    model = load_lighterglue(weights_path, device)
    attempts: list[dict[str, Any]] = []
    started = time.monotonic()
    for row_index, row in enumerate(rows, 1):
        source = load_features(Path(row["render_feature_path"]))
        target = load_features(Path(row["photo_feature_path"]))
        correspondences = {
            "mnn": mutual_nearest_matches(source, target),
            "lighterglue": lighterglue_matches(model, source, target, device),
        }
        legacy_h = np.asarray(json.loads(row["legacy_h_raw_json"]), dtype=np.float64)
        for config_id, matcher_id, balance, quantile in _CONFIGS:
            source_points, target_points, confidence = correspondences[matcher_id]
            before = time.monotonic()
            evidence = estimate_homography(
                source_points,
                target_points,
                confidence,
                source_size=source.original_size,
                target_size=target.original_size,
                reprojection_threshold=4.0,
                spatial_balance=balance,
                confidence_quantile=quantile,
            )
            result = evidence.to_dict()
            corner_delta = None
            if evidence.homography is not None:
                corner_delta = normalized_corner_delta(
                    np.asarray(evidence.homography),
                    legacy_h,
                    source_size=source.original_size,
                    target_size=target.original_size,
                )
            result.update(
                {
                    "attempt_id": row["attempt_id"],
                    "pair_id": row["pair_id"],
                    "design_id": row["design_id"],
                    "review_label": row["review_label"],
                    "derived_task": row["derived_task"],
                    "split": row["split"],
                    "config_id": config_id,
                    "matcher_id": matcher_id,
                    "confidence_quantile": quantile,
                    "spatial_balance": balance,
                    "raw_match_count": len(source_points),
                    "legacy_score": row["legacy_score"],
                    "legacy_inliers": row["legacy_inliers"],
                    "legacy_spread": row["legacy_spread"],
                    "legacy_h_raw_json": row["legacy_h_raw_json"],
                    "normalized_corner_delta_to_reviewed_legacy": corner_delta,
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
            attempts.append(result)
        if row_index % 25 == 0 or row_index == len(rows):
            elapsed = time.monotonic() - started
            print(
                f"[{row_index}/{len(rows)}] {row_index / max(elapsed, 1e-6):.2f} pairs/s "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    pq.write_table(pa.Table.from_pylist(attempts), attempts_path, compression="zstd")
    summary = {
        "schema_version": EXPERIMENT_VERSION,
        "input_rows": len(rows),
        "attempt_rows": len(attempts),
        "configs": [config[0] for config in _CONFIGS],
        "runtime_seconds": time.monotonic() - started,
        "device": device,
        "snapshot_sha256": sha256_file(snapshot_path),
        "weights_sha256": sha256_file(weights_path),
        "torch_versions": _torch_versions(),
        "safety": {
            "legacy_roots_read": False,
            "cached_features_only": True,
            "raw_image_paths_not_opened": True,
            "experiment_not_promoted": True,
        },
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "cached-xfeat-common-geometry-success/v1",
        "attempt_rows": len(attempts),
        "attempts_sha256": sha256_file(attempts_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def _torch_versions() -> dict[str, object]:
    import torch

    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = run_experiment(
        snapshot_path=args.snapshot,
        weights_path=args.weights,
        output_dir=args.output_dir,
        device=args.device,
        limit=args.limit,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
