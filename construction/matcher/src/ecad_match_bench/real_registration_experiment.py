"""Quality-first real-photo render-representation and matcher registration sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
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

VERSION = "real-registration-render-matcher-sweep/v1"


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
        raise ValueError("RoMa v2 sweep requires CUDA")
    torch.set_float32_matmul_precision("highest")
    return RoMaV2().to(device).eval()


def _sha256_stream(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _preflight_photo(row: dict[str, Any]) -> None:
    observed = os.lstat(row["photo_path"])
    if not stat.S_ISREG(observed.st_mode):
        raise ValueError(f"not a regular file: {row['photo_file_location_id']}")
    if observed.st_size != row["catalog_size_bytes"]:
        raise ValueError(f"size drift: {row['photo_file_location_id']}")
    if observed.st_mtime_ns != row["catalog_mtime_ns"]:
        raise ValueError(f"mtime drift: {row['photo_file_location_id']}")


def _render_representations(image: np.ndarray) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    mask = normalized > max(12, int(np.quantile(normalized, 0.75)))
    line = mask.astype(np.uint8) * 255
    distance = cv2.distanceTransform(255 - line, cv2.DIST_L2, 3)
    distance_field = np.exp(-distance / 10.0) * 255
    green = np.empty_like(image)
    green[:] = (28, 78, 34)
    alpha = (normalized.astype(np.float32) / 255.0)[..., None]
    line_color = np.empty_like(image)
    line_color[:] = (215, 225, 205)
    green = np.clip(green * (1 - alpha) + line_color * alpha, 0, 255).astype(np.uint8)
    return {
        "render_native": image,
        "render_inverted": cv2.cvtColor(255 - normalized, cv2.COLOR_GRAY2BGR),
        "render_green": green,
        "render_distance": cv2.cvtColor(distance_field.astype(np.uint8), cv2.COLOR_GRAY2BGR),
    }


def _photo_representations(image: np.ndarray) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return {
        "photo_rgb": image,
        "photo_gray": cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        "photo_clahe": cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR),
    }


def _tensor(image: np.ndarray, device: str):
    import torch

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(device)


def _edge_context(
    render: np.ndarray, photo: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_gray = cv2.cvtColor(render, cv2.COLOR_BGR2GRAY)
    threshold = max(12, int(np.quantile(source_gray, 0.75)))
    ys, xs = np.nonzero(source_gray > threshold)
    if len(xs) > 20000:
        indices = np.linspace(0, len(xs) - 1, 20000).astype(np.int64)
        xs, ys = xs[indices], ys[indices]
    source_points = np.column_stack((xs, ys)).astype(np.float32)
    target_gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    median = float(np.median(target_gray))
    lower = int(max(0, 0.66 * median))
    upper = int(min(255, max(lower + 1, 1.33 * median)))
    target_edges = cv2.Canny(target_gray, lower, upper)
    distance = cv2.distanceTransform(255 - target_edges, cv2.DIST_L2, 3)
    gradient_x = cv2.Sobel(target_gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(target_gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gradient_x, gradient_y)
    return source_points, distance, gradient


def _alignment(
    homography: np.ndarray | None,
    source_points: np.ndarray,
    target_distance: np.ndarray,
    target_gradient: np.ndarray,
) -> dict[str, float | int | None]:
    if homography is None or len(source_points) == 0:
        return {
            "projected_line_points": 0,
            "edge_distance_median": None,
            "edge_support_3px": None,
            "edge_support_8px": None,
            "gradient_support_mean": None,
        }
    projected = cv2.perspectiveTransform(source_points[None], homography.astype(np.float64))[0]
    height, width = target_distance.shape
    finite = np.isfinite(projected).all(axis=1)
    x = np.round(projected[:, 0]).astype(np.int64, casting="unsafe")
    y = np.round(projected[:, 1]).astype(np.int64, casting="unsafe")
    valid = finite & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y = x[valid], y[valid]
    if len(x) == 0:
        return {
            "projected_line_points": 0,
            "edge_distance_median": None,
            "edge_support_3px": None,
            "edge_support_8px": None,
            "gradient_support_mean": None,
        }
    distances = target_distance[y, x]
    gradient_scale = max(float(np.quantile(target_gradient, 0.95)), 1.0)
    return {
        "projected_line_points": int(len(x)),
        "edge_distance_median": float(np.median(distances)),
        "edge_support_3px": float(np.mean(distances <= 3.0)),
        "edge_support_8px": float(np.mean(distances <= 8.0)),
        "gradient_support_mean": float(
            np.mean(np.clip(target_gradient[y, x] / gradient_scale, 0, 1))
        ),
    }


def _estimate_row(
    *,
    plan: dict[str, Any],
    method_id: str,
    render_representation: str,
    photo_representation: str,
    source_points: np.ndarray,
    target_points: np.ndarray,
    confidence: np.ndarray,
    confidence_quantile: float,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
    legacy_h: np.ndarray,
    edge_context: tuple[np.ndarray, np.ndarray, np.ndarray],
    runtime_seconds: float,
) -> dict[str, Any]:
    evidence = estimate_homography(
        source_points,
        target_points,
        confidence,
        source_size=source_size,
        target_size=target_size,
        reprojection_threshold=4.0,
        spatial_balance=True,
        confidence_quantile=confidence_quantile,
    )
    homography = np.asarray(evidence.homography) if evidence.homography is not None else None
    delta = (
        normalized_corner_delta(
            homography,
            legacy_h,
            source_size=source_size,
            target_size=target_size,
        )
        if homography is not None
        else None
    )
    alignment = _alignment(homography, *edge_context)
    row = evidence.to_dict()
    row.update(
        {
            "benchmark_row_id": plan["benchmark_row_id"],
            "row_kind": plan["row_kind"],
            "evidence_tier": plan["evidence_tier"],
            "derived_task": plan["derived_task"],
            "review_label": plan["review_label"],
            "split": plan["split"],
            "leakage_group_id": plan["leakage_group_id"],
            "photo_file_location_id": plan["photo_file_location_id"],
            "normalized_board_id": plan["normalized_board_id"],
            "side": plan["side"],
            "source_format": plan["source_format"],
            "experiment_render_variant": plan["experiment_render_variant"],
            "experiment_render_sha256": plan["experiment_render_sha256"],
            "render_representation": render_representation,
            "photo_representation": photo_representation,
            "method_id": method_id,
            "confidence_quantile": confidence_quantile,
            "raw_match_count": len(source_points),
            "normalized_corner_delta_to_legacy": delta,
            "runtime_seconds": runtime_seconds,
            **alignment,
        }
    )
    row["homography_json"] = (
        json.dumps(row.pop("homography"), separators=(",", ":")) if homography is not None else ""
    )
    return row


def run(
    *,
    cohort_path: Path,
    xfeat_repo: Path,
    xfeat_weights: Path,
    romav2_weights: Path,
    output_dir: Path,
    device: str = "cuda",
    limit: int | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    render_representation_names: tuple[str, ...] = (
        "render_native",
        "render_inverted",
        "render_green",
        "render_distance",
    ),
    photo_representation_names: tuple[str, ...] = (
        "photo_rgb",
        "photo_gray",
        "photo_clahe",
    ),
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    import torch

    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("shard index must be in [0, shard_count)")
    plans = pq.read_table(cohort_path).to_pylist()
    plans.sort(key=lambda row: (row["benchmark_row_id"], row["experiment_render_variant"]))
    plans = [
        row
        for row in plans
        if int(hashlib.sha256(row["benchmark_row_id"].encode()).hexdigest()[:8], 16) % shard_count
        == shard_index
    ]
    if limit is not None:
        subjects = sorted({row["benchmark_row_id"] for row in plans})[:limit]
        plans = [row for row in plans if row["benchmark_row_id"] in set(subjects)]
    os.environ.setdefault("TORCH_HOME", str(romav2_weights.parent.parent))
    xfeat = _load_xfeat(xfeat_repo, xfeat_weights, device)
    roma = _load_romav2(device)
    attempts: list[dict[str, Any]] = []
    input_hashes: dict[str, dict[str, Any]] = {}
    current_photo_id = ""
    photo: np.ndarray | None = None
    photo_reps: dict[str, np.ndarray] = {}
    started = time.monotonic()
    for index, plan in enumerate(plans, 1):
        if plan["photo_file_location_id"] != current_photo_id:
            _preflight_photo(plan)
            path = Path(plan["photo_path"])
            digest = _sha256_stream(path)
            if (
                plan["photo_content_sha256_evidence"]
                and digest != plan["photo_content_sha256_evidence"]
            ):
                raise ValueError(f"photo hash evidence mismatch: {plan['photo_file_location_id']}")
            photo = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if photo is None:
                raise ValueError(f"photo decode failed: {plan['photo_file_location_id']}")
            current_photo_id = plan["photo_file_location_id"]
            photo_reps = _photo_representations(photo)
            input_hashes[current_photo_id] = {
                "file_location_id": current_photo_id,
                "content_sha256": digest,
                "size_bytes": plan["catalog_size_bytes"],
                "mtime_ns": plan["catalog_mtime_ns"],
                "decode_width": photo.shape[1],
                "decode_height": photo.shape[0],
                "status": "succeeded",
            }
        assert photo is not None
        render_path = Path(plan["experiment_render_path"])
        render = cv2.imread(str(render_path), cv2.IMREAD_COLOR)
        if render is None:
            raise ValueError(f"render decode failed: {render_path}")
        if plan["experiment_render_sha256"]:
            observed_render_sha = _sha256_stream(render_path)
            if observed_render_sha != plan["experiment_render_sha256"]:
                raise ValueError(f"render hash mismatch: {render_path}")
        available_render_reps = _render_representations(render)
        render_reps = {name: available_render_reps[name] for name in render_representation_names}
        selected_photo_reps = {name: photo_reps[name] for name in photo_representation_names}
        source_size = (render.shape[1], render.shape[0])
        target_size = (photo.shape[1], photo.shape[0])
        legacy_h = np.asarray(json.loads(plan["legacy_h_raw_json"]), dtype=np.float64)
        edge_context = _edge_context(render, photo)
        legacy_alignment = _alignment(legacy_h, *edge_context)
        for render_name, render_image in render_reps.items():
            render_tensor = _tensor(render_image, device)
            for photo_name, photo_image in selected_photo_reps.items():
                before = time.monotonic()
                xfeat_error_type = ""
                xfeat_error_message = ""
                try:
                    with torch.inference_mode():
                        xfeat_source, xfeat_target = xfeat.match_xfeat(
                            render_image, photo_image, top_k=4096, min_cossim=-1
                        )
                    xfeat_source = np.asarray(xfeat_source)
                    xfeat_target = np.asarray(xfeat_target)
                except Exception as exc:  # third-party matchers must preserve failure rows
                    xfeat_source = np.empty((0, 2), dtype=np.float32)
                    xfeat_target = np.empty((0, 2), dtype=np.float32)
                    xfeat_error_type = exc.__class__.__name__
                    xfeat_error_message = str(exc)[:1000]
                xfeat_runtime = time.monotonic() - before
                xfeat_result = _estimate_row(
                    plan=plan,
                    method_id="xfeat_mnn_common_geometry",
                    render_representation=render_name,
                    photo_representation=photo_name,
                    source_points=xfeat_source,
                    target_points=xfeat_target,
                    confidence=np.ones(len(xfeat_source), dtype=np.float32),
                    confidence_quantile=0.0,
                    source_size=source_size,
                    target_size=target_size,
                    legacy_h=legacy_h,
                    edge_context=edge_context,
                    runtime_seconds=xfeat_runtime,
                )
                xfeat_result.update(
                    {
                        "matcher_error_type": xfeat_error_type,
                        "matcher_error_message": xfeat_error_message,
                        **{f"legacy_{key}": value for key, value in legacy_alignment.items()},
                    }
                )
                attempts.append(xfeat_result)

                photo_tensor = _tensor(photo_image, device)
                seed = int(
                    hashlib.sha256(
                        f"{plan['benchmark_row_id']}:{plan['experiment_render_variant']}:{render_name}:{photo_name}".encode()
                    ).hexdigest()[:8],
                    16,
                )
                torch.manual_seed(seed)
                before = time.monotonic()
                roma_error_type = ""
                roma_error_message = ""
                predictions = matches = confidence = roma_source = roma_target = None
                try:
                    with torch.inference_mode():
                        predictions = roma.match(render_tensor, photo_tensor)
                        matches, confidence, _, _ = roma.sample(predictions, 4096)
                        roma_source, roma_target = roma.to_pixel_coordinates(
                            matches,
                            source_size[1],
                            source_size[0],
                            target_size[1],
                            target_size[0],
                        )
                    roma_source_np = roma_source.detach().float().cpu().numpy()
                    roma_target_np = roma_target.detach().float().cpu().numpy()
                    confidence_np = confidence.detach().float().cpu().numpy()
                except Exception as exc:  # third-party matchers must preserve failure rows
                    roma_source_np = np.empty((0, 2), dtype=np.float32)
                    roma_target_np = np.empty((0, 2), dtype=np.float32)
                    confidence_np = np.empty((0,), dtype=np.float32)
                    roma_error_type = exc.__class__.__name__
                    roma_error_message = str(exc)[:1000]
                roma_runtime = time.monotonic() - before
                for quantile in (0.0, 0.5, 0.75):
                    roma_result = _estimate_row(
                        plan=plan,
                        method_id=f"romav2_certainty_q{int(quantile * 100)}",
                        render_representation=render_name,
                        photo_representation=photo_name,
                        source_points=roma_source_np,
                        target_points=roma_target_np,
                        confidence=confidence_np,
                        confidence_quantile=quantile,
                        source_size=source_size,
                        target_size=target_size,
                        legacy_h=legacy_h,
                        edge_context=edge_context,
                        runtime_seconds=roma_runtime,
                    )
                    roma_result.update(
                        {
                            "matcher_error_type": roma_error_type,
                            "matcher_error_message": roma_error_message,
                            **{f"legacy_{key}": value for key, value in legacy_alignment.items()},
                        }
                    )
                    attempts.append(roma_result)
                del photo_tensor, predictions, matches, confidence, roma_source, roma_target
            del render_tensor
        if index % 5 == 0 or index == len(plans):
            print(
                f"[{index}/{len(plans)}] attempts={len(attempts)} elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    stage.mkdir(parents=True)
    attempts_path = stage / "attempts.parquet"
    hashes_path = stage / "input_hashes.parquet"
    pq.write_table(pa.Table.from_pylist(attempts), attempts_path, compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(
            sorted(input_hashes.values(), key=lambda row: row["file_location_id"])
        ),
        hashes_path,
        compression="zstd",
    )
    summary = {
        "schema_version": VERSION,
        "planned_render_pairs": len(plans),
        "shard_index": shard_index,
        "shard_count": shard_count,
        "benchmark_subjects": len({row["benchmark_row_id"] for row in plans}),
        "attempt_rows": len(attempts),
        "hashed_photos": len(input_hashes),
        "status_counts": dict(sorted(Counter(row["status"] for row in attempts).items())),
        "runtime_seconds": time.monotonic() - started,
        "cohort_sha256": sha256_file(cohort_path),
        "xfeat_repo_commit": _git_commit(xfeat_repo),
        "xfeat_weights_sha256": sha256_file(xfeat_weights),
        "romav2_code_commit": "95c9968145c8906b7b59383258e9f73b02853d89",
        "romav2_weights_sha256": sha256_file(romav2_weights),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "representations": {
            "render": list(render_representation_names),
            "photo": list(photo_representation_names),
        },
        "safety": {
            "manifest_bound_exact_reads": True,
            "exact_stat_preflight": True,
            "selected_content_hashes": True,
            "directory_enumeration": False,
            "source_writes": False,
            "experiment_not_promoted": True,
        },
        "labels_requested": False,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "real-registration-render-matcher-sweep-success/v1",
        "attempts_sha256": sha256_file(attempts_path),
        "input_hashes_sha256": sha256_file(hashes_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def _git_commit(repo: Path) -> str:
    import subprocess

    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--xfeat-repo", type=Path, required=True)
    parser.add_argument("--xfeat-weights", type=Path, required=True)
    parser.add_argument("--romav2-weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--render-representation", action="append")
    parser.add_argument("--photo-representation", action="append")
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                cohort_path=args.cohort,
                xfeat_repo=args.xfeat_repo,
                xfeat_weights=args.xfeat_weights,
                romav2_weights=args.romav2_weights,
                output_dir=args.output_dir,
                device=args.device,
                limit=args.limit,
                shard_index=args.shard_index,
                shard_count=args.shard_count,
                render_representation_names=tuple(args.render_representation)
                if args.render_representation
                else ("render_native", "render_inverted", "render_green", "render_distance"),
                photo_representation_names=tuple(args.photo_representation)
                if args.photo_representation
                else ("photo_rgb", "photo_gray", "photo_clahe"),
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
