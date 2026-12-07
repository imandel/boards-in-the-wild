"""Compare XFeat and RoMa v2 on exact synthetic ECAD homographies and occlusions."""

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
from ecad_match_bench.geometry import estimate_homography, normalized_corner_delta

EXPERIMENT_VERSION = "stage4a-synthetic-xfeat-romav2/v1"


def _load_xfeat(repo: Path, weights: Path, device: str):
    import torch

    sys.path.insert(0, str(repo))
    from modules.xfeat import XFeat

    model = XFeat(weights=str(weights), top_k=4096)
    model.dev = torch.device(device)
    model.net = model.net.to(device).eval()
    return model


def _load_romav2(device: str):
    import torch
    from romav2 import RoMaV2

    if device != "cuda":
        raise ValueError("RoMa v2 experiment requires CUDA")
    torch.set_float32_matmul_precision("highest")
    model = RoMaV2()
    model = model.to(device).eval()
    return model


def _image_tensor(path: Path, device: str):
    import torch

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to decode synthetic image: {path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(device)
    return image, tensor


def _record(
    *,
    pair: dict[str, Any],
    method_id: str,
    source_points: np.ndarray,
    target_points: np.ndarray,
    confidence: np.ndarray,
    quantile: float,
    ground_truth: np.ndarray,
    runtime: float,
) -> dict[str, Any]:
    source_size = (int(pair["source_width"]), int(pair["source_height"]))
    target_size = (int(pair["target_width"]), int(pair["target_height"]))
    evidence = estimate_homography(
        source_points,
        target_points,
        confidence,
        source_size=source_size,
        target_size=target_size,
        reprojection_threshold=4.0,
        spatial_balance=True,
        confidence_quantile=quantile,
    )
    corner_error = None
    if evidence.homography is not None:
        corner_error = normalized_corner_delta(
            np.asarray(evidence.homography),
            ground_truth,
            source_size=source_size,
            target_size=target_size,
        )
    row = evidence.to_dict()
    row.update(
        {
            "pair_id": pair["pair_id"],
            "variant": pair["variant"],
            "occlusion_level": pair["occlusion_level"],
            "source_format": pair["source_format"],
            "method_id": method_id,
            "confidence_quantile": quantile,
            "raw_match_count": len(source_points),
            "normalized_corner_error": corner_error,
            "runtime_seconds": runtime,
        }
    )
    row["homography_json"] = (
        json.dumps(row.pop("homography"), separators=(",", ":"))
        if evidence.homography is not None
        else ""
    )
    return row


def _certainty_occlusion_stats(
    preds: dict[str, Any], mask: np.ndarray, target_size: tuple[int, int]
) -> dict[str, float | int | None]:
    import torch

    warp = preds["warp_AB"][0].detach().float().cpu()
    certainty = preds["overlap_AB"][0].detach().float().cpu().reshape(-1)
    points = warp.reshape(-1, 2)
    width, height = target_size
    x = torch.clamp(((points[:, 0] + 1) * width / 2).round().long(), 0, width - 1)
    y = torch.clamp(((points[:, 1] + 1) * height / 2).round().long(), 0, height - 1)
    occluded = torch.from_numpy(mask[y.numpy(), x.numpy()] > 0)
    visible = ~occluded
    return {
        "dense_certainty_count": int(len(certainty)),
        "dense_occluded_count": int(occluded.sum()),
        "dense_visible_count": int(visible.sum()),
        "dense_certainty_occluded_mean": float(certainty[occluded].mean())
        if occluded.any()
        else None,
        "dense_certainty_visible_mean": float(certainty[visible].mean()) if visible.any() else None,
        "dense_certainty_occluded_median": float(certainty[occluded].median())
        if occluded.any()
        else None,
        "dense_certainty_visible_median": float(certainty[visible].median())
        if visible.any()
        else None,
    }


def run(
    *,
    pairs_path: Path,
    xfeat_repo: Path,
    xfeat_weights: Path,
    romav2_weights: Path,
    output_dir: Path,
    device: str = "cuda",
    limit: int | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch output: {output_dir}")
    import torch

    pairs = pq.read_table(pairs_path).to_pylist()
    pairs.sort(key=lambda row: row["pair_id"])
    if limit is not None:
        pairs = pairs[:limit]
    os.environ.setdefault("TORCH_HOME", str(romav2_weights.parent.parent))
    xfeat = _load_xfeat(xfeat_repo, xfeat_weights, device)
    roma = _load_romav2(device)
    rows: list[dict[str, Any]] = []
    certainty_rows: list[dict[str, Any]] = []
    started = time.monotonic()
    for index, pair in enumerate(pairs, 1):
        source_image, source_tensor = _image_tensor(Path(pair["source_path"]), device)
        target_image, target_tensor = _image_tensor(Path(pair["target_path"]), device)
        ground_truth = np.asarray(json.loads(pair["ground_truth_h_json"]), dtype=np.float64)

        before = time.monotonic()
        with torch.inference_mode():
            source_xfeat, target_xfeat = xfeat.match_xfeat(
                source_image, target_image, top_k=4096, min_cossim=-1
            )
        xfeat_runtime = time.monotonic() - before
        xfeat_confidence = np.ones(len(source_xfeat), dtype=np.float32)
        rows.append(
            _record(
                pair=pair,
                method_id="xfeat_mnn_common_geometry",
                source_points=np.asarray(source_xfeat),
                target_points=np.asarray(target_xfeat),
                confidence=xfeat_confidence,
                quantile=0.0,
                ground_truth=ground_truth,
                runtime=xfeat_runtime,
            )
        )

        torch.manual_seed(int(pair["seed"]) % (2**31))
        before = time.monotonic()
        with torch.inference_mode():
            preds = roma.match(source_tensor, target_tensor)
            matches, confidence, _, _ = roma.sample(preds, 4096)
            source_roma, target_roma = roma.to_pixel_coordinates(
                matches,
                int(pair["source_height"]),
                int(pair["source_width"]),
                int(pair["target_height"]),
                int(pair["target_width"]),
            )
        roma_runtime = time.monotonic() - before
        source_np = source_roma.detach().float().cpu().numpy()
        target_np = target_roma.detach().float().cpu().numpy()
        confidence_np = confidence.detach().float().cpu().numpy()
        for quantile in (0.0, 0.5, 0.75):
            rows.append(
                _record(
                    pair=pair,
                    method_id=f"romav2_certainty_q{int(quantile * 100)}",
                    source_points=source_np,
                    target_points=target_np,
                    confidence=confidence_np,
                    quantile=quantile,
                    ground_truth=ground_truth,
                    runtime=roma_runtime,
                )
            )
        mask = cv2.imread(str(pair["occlusion_mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(
                f"failed to read synthetic occlusion mask: {pair['occlusion_mask_path']}"
            )
        certainty_rows.append(
            {
                "pair_id": pair["pair_id"],
                "variant": pair["variant"],
                "occlusion_level": pair["occlusion_level"],
                **_certainty_occlusion_stats(
                    preds, mask, (int(pair["target_width"]), int(pair["target_height"]))
                ),
            }
        )
        if index % 5 == 0 or index == len(pairs):
            print(
                f"[{index}/{len(pairs)}] elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    certainty_path = stage / "certainty.parquet"
    pq.write_table(pa.Table.from_pylist(rows), attempts_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(certainty_rows), certainty_path, compression="zstd")
    summary = _summarize(rows, certainty_rows)
    summary.update(
        {
            "schema_version": EXPERIMENT_VERSION,
            "pairs": len(pairs),
            "attempt_rows": len(rows),
            "runtime_seconds": time.monotonic() - started,
            "pairs_sha256": sha256_file(pairs_path),
            "xfeat_repo_commit": _git_commit(xfeat_repo),
            "xfeat_weights_sha256": sha256_file(xfeat_weights),
            "romav2_code_commit": "95c9968145c8906b7b59383258e9f73b02853d89",
            "romav2_weights_sha256": sha256_file(romav2_weights),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "safety": {
                "legacy_roots_read": False,
                "derived_render_and_synthetic_inputs_only": True,
                "experiment_not_promoted": True,
            },
        }
    )
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "stage4a-synthetic-xfeat-romav2-success/v1",
        "attempts_sha256": sha256_file(attempts_path),
        "certainty_sha256": sha256_file(certainty_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def _summarize(rows: list[dict[str, Any]], certainty_rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for method in sorted({str(row["method_id"]) for row in rows}):
        selected = [row for row in rows if row["method_id"] == method]
        successful = [
            float(row["normalized_corner_error"])
            for row in selected
            if row["normalized_corner_error"] is not None
        ]
        metrics[method] = {
            "pairs": len(selected),
            "estimated": len(successful),
            "success_at_1pct": sum(value <= 0.01 for value in successful) / len(selected),
            "success_at_2pct": sum(value <= 0.02 for value in successful) / len(selected),
            "success_at_5pct": sum(value <= 0.05 for value in successful) / len(selected),
            "corner_error_median": float(np.median(successful)) if successful else None,
            "runtime_median_seconds": float(
                np.median([float(row["runtime_seconds"]) for row in selected])
            ),
            "by_variant": {
                variant: {
                    "pairs": len(group),
                    "success_at_2pct": sum(
                        row["normalized_corner_error"] is not None
                        and float(row["normalized_corner_error"]) <= 0.02
                        for row in group
                    )
                    / len(group),
                }
                for variant in sorted({str(row["variant"]) for row in selected})
                if (group := [row for row in selected if row["variant"] == variant])
            },
        }
    occluded = [
        row
        for row in certainty_rows
        if row["dense_certainty_occluded_mean"] is not None
        and row["dense_certainty_visible_mean"] is not None
    ]
    certainty_summary = {
        "occluded_pairs": len(occluded),
        "visible_mean": float(
            np.mean([float(row["dense_certainty_visible_mean"]) for row in occluded])
        )
        if occluded
        else None,
        "occluded_mean": float(
            np.mean([float(row["dense_certainty_occluded_mean"]) for row in occluded])
        )
        if occluded
        else None,
        "fraction_with_lower_occluded_certainty": sum(
            float(row["dense_certainty_occluded_mean"]) < float(row["dense_certainty_visible_mean"])
            for row in occluded
        )
        / len(occluded)
        if occluded
        else None,
    }
    return {"metrics": metrics, "certainty_occlusion": certainty_summary}


def _git_commit(repo: Path) -> str:
    import subprocess

    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--xfeat-repo", type=Path, required=True)
    parser.add_argument("--xfeat-weights", type=Path, required=True)
    parser.add_argument("--romav2-weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                pairs_path=args.pairs,
                xfeat_repo=args.xfeat_repo,
                xfeat_weights=args.xfeat_weights,
                romav2_weights=args.romav2_weights,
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
