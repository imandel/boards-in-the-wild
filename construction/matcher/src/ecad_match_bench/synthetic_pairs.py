"""Generate deterministic CAD-render pseudo-photo pairs with exact homographies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file

GENERATOR_VERSION = "ecad-render-pseudophoto/v2"
_VARIANTS = ("clean", "photometric", "occlusion_minor", "occlusion_moderate", "distractor")


def _selected_renders(snapshot_path: Path, count: int) -> list[dict[str, Any]]:
    rows = [
        row
        for row in pq.read_table(snapshot_path).to_pylist()
        if row["cached_features_available"] and row["render_path"]
    ]
    rows.sort(
        key=lambda row: (
            hashlib.sha256(str(row["design_id"]).encode()).hexdigest(),
            row["attempt_id"],
        )
    )
    selected: list[dict[str, Any]] = []
    seen_designs: set[str] = set()
    seen_formats: set[str] = set()
    # First maximize format diversity, then fill by stable design order.
    for row in rows:
        if row["source_format"] in seen_formats or row["design_id"] in seen_designs:
            continue
        selected.append(row)
        seen_formats.add(row["source_format"])
        seen_designs.add(row["design_id"])
        if len(selected) == count:
            return selected
    for row in rows:
        if row["design_id"] in seen_designs:
            continue
        selected.append(row)
        seen_designs.add(row["design_id"])
        if len(selected) == count:
            break
    return selected


def _quad(rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    margin_x, margin_y = width * 0.12, height * 0.1
    base = np.float32(
        [
            [margin_x, margin_y],
            [width - margin_x, margin_y],
            [width - margin_x, height - margin_y],
            [margin_x, height - margin_y],
        ]
    )
    jitter = rng.normal(0, [width * 0.045, height * 0.045], size=(4, 2)).astype(np.float32)
    return base + jitter


def _make_pair(
    source: np.ndarray, variant: str, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_width, target_height = 960, 720
    source_height, source_width = source.shape[:2]
    source_corners = np.float32(
        [[0, 0], [source_width, 0], [source_width, source_height], [0, source_height]]
    )
    target_corners = _quad(rng, target_width, target_height)
    homography = cv2.getPerspectiveTransform(source_corners, target_corners)

    yy, xx = np.mgrid[:target_height, :target_width]
    base = 178 + 12 * np.sin(xx / 47.0) + 10 * np.cos(yy / 61.0)
    noise = rng.normal(0, 7, size=(target_height, target_width))
    background = np.clip(base + noise, 0, 255).astype(np.uint8)
    target = cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)

    board_mask_source = (cv2.cvtColor(source, cv2.COLOR_BGR2GRAY) > 2).astype(np.uint8) * 255
    # Fill the projected board quadrilateral even where a clipped render has black background.
    board_mask = np.zeros((target_height, target_width), dtype=np.uint8)
    cv2.fillConvexPoly(board_mask, np.round(target_corners).astype(np.int32), 255)
    board_color = np.array(
        [rng.integers(35, 75), rng.integers(75, 130), rng.integers(25, 65)], dtype=np.uint8
    )
    target[board_mask > 0] = board_color

    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    features = cv2.warpPerspective(gray, homography, (target_width, target_height))
    feature_alpha = np.clip(features.astype(np.float32) / 180.0, 0, 1)[..., None]
    feature_color = np.array([205, 215, 220], dtype=np.float32)
    target = np.clip(
        target.astype(np.float32) * (1 - 0.8 * feature_alpha)
        + feature_color * (0.8 * feature_alpha),
        0,
        255,
    ).astype(np.uint8)

    occlusion = np.zeros((target_height, target_width), dtype=np.uint8)
    if variant in {"photometric", "occlusion_minor", "occlusion_moderate", "distractor"}:
        target = cv2.GaussianBlur(target, (3, 3), 0.8)
        gain = float(rng.uniform(0.82, 1.18))
        target = np.clip(
            target.astype(np.float32) * gain + rng.normal(0, 4, target.shape), 0, 255
        ).astype(np.uint8)
    if variant in {"occlusion_minor", "occlusion_moderate"}:
        fraction = 0.18 if variant == "occlusion_minor" else 0.38
        center = target_corners.mean(axis=0)
        radius_x = int(target_width * fraction / 2)
        radius_y = int(target_height * fraction / 1.8)
        center_i = (int(center[0] + rng.normal(0, 35)), int(center[1] + rng.normal(0, 25)))
        cv2.ellipse(occlusion, center_i, (radius_x, radius_y), 25, 0, 360, 255, -1)
        target[occlusion > 0] = np.array([95, 125, 175], dtype=np.uint8)
    if variant == "distractor":
        small = cv2.resize(source, (260, 260), interpolation=cv2.INTER_AREA)
        small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        patch = np.zeros((260, 260, 3), dtype=np.uint8)
        patch[:] = (45, 95, 40)
        patch[small_gray > 20] = (200, 210, 215)
        x0, y0 = 20, target_height - 280
        target[y0 : y0 + 260, x0 : x0 + 260] = patch

    # Keep a source-mask warp for future visibility accounting; the board mask itself is not gold photo segmentation.
    visible_features = cv2.warpPerspective(
        board_mask_source, homography, (target_width, target_height)
    )
    visible_features[occlusion > 0] = 0
    return target, homography, occlusion


def generate(*, snapshot_path: Path, output_dir: Path, render_count: int = 8) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch output: {output_dir}")
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media = stage / "media"
    media.mkdir(parents=True)
    rows: list[dict[str, Any]] = []
    selected = _selected_renders(snapshot_path, render_count)
    for render_index, row in enumerate(selected):
        source_path = Path(row["render_path"])
        source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if source is None:
            raise ValueError(f"failed to decode safe render artifact: {source_path}")
        source_name = f"render_{render_index:02d}.png"
        cv2.imwrite(str(media / source_name), source)
        for variant_index, variant in enumerate(_VARIANTS):
            seed = int(
                hashlib.sha256(f"{row['attempt_id']}:{variant}".encode()).hexdigest()[:16], 16
            ) % (2**63)
            target, homography, occlusion = _make_pair(source, variant, np.random.default_rng(seed))
            pair_id = f"synthetic_{render_index:02d}_{variant_index:02d}_{variant}"
            target_name = f"{pair_id}.png"
            mask_name = f"{pair_id}.occlusion.png"
            cv2.imwrite(str(media / target_name), target)
            cv2.imwrite(str(media / mask_name), occlusion)
            rows.append(
                {
                    "pair_id": pair_id,
                    "source_path": str(output_dir / "media" / source_name),
                    "target_path": str(output_dir / "media" / target_name),
                    "occlusion_mask_path": str(output_dir / "media" / mask_name),
                    "source_artifact_path": str(source_path),
                    "source_artifact_sha256": sha256_file(source_path),
                    "source_format": row["source_format"],
                    "design_id": row["design_id"],
                    "variant": variant,
                    "occlusion_level": "minor"
                    if variant == "occlusion_minor"
                    else "moderate"
                    if variant == "occlusion_moderate"
                    else "none",
                    "ground_truth_h_json": json.dumps(homography.tolist(), separators=(",", ":")),
                    "source_width": source.shape[1],
                    "source_height": source.shape[0],
                    "target_width": target.shape[1],
                    "target_height": target.shape[0],
                    "seed": seed,
                }
            )
    rows.sort(key=lambda row: row["pair_id"])
    table_path = stage / "pairs.parquet"
    pq.write_table(pa.Table.from_pylist(rows), table_path, compression="zstd")
    summary = {
        "schema_version": GENERATOR_VERSION,
        "render_count": len(selected),
        "pair_count": len(rows),
        "variants": list(_VARIANTS),
        "snapshot_sha256": sha256_file(snapshot_path),
        "safety": {
            "source_inputs": "derived render artifacts only",
            "legacy_roots_read": False,
            "experiment_not_promoted": True,
        },
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "ecad-render-pseudophoto-success/v2",
        "pairs_sha256": sha256_file(table_path),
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
    parser.add_argument("--render-count", type=int, default=8)
    args = parser.parse_args()
    print(
        json.dumps(
            generate(
                snapshot_path=args.snapshot,
                output_dir=args.output_dir,
                render_count=args.render_count,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
