"""Render experimental proposed-vs-legacy overlay sheets without reading raw photos."""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file


def _gate(row: dict[str, Any], gate: dict[str, Any]) -> bool:
    return bool(
        row["status"] == "succeeded"
        and row["inlier_count"] >= gate["min_inliers"]
        and row["inlier_ratio"] >= gate["min_inlier_ratio"]
        and min(row["source_grid_coverage"], row["target_grid_coverage"])
        >= gate["min_grid_coverage"]
        and row["symmetric_error_median"] <= gate["max_symmetric_error_median"]
        and 0.001 <= row["projected_area_ratio"] <= 2
        and row["projected_in_frame_fraction"] >= 0.3
        and row["orientation_preserved"]
        and row["normalized_corner_delta_to_reviewed_legacy"]
        <= gate.get("max_corner_delta_to_legacy", 0.1)
    )


def _canvas_transform(raw_size: tuple[int, int], canvas_size: tuple[int, int]) -> np.ndarray:
    raw_width, raw_height = raw_size
    canvas_width, canvas_height = canvas_size
    scale = min(canvas_width / raw_width, canvas_height / raw_height)
    return np.asarray(
        [
            [scale, 0, (canvas_width - raw_width * scale) / 2],
            [0, scale, (canvas_height - raw_height * scale) / 2],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )


def _suppress_magenta(image: np.ndarray) -> np.ndarray:
    blue, green, red = cv2.split(image)
    magenta = (red > 110) & (blue > 90) & (red > green * 1.25) & (blue > green * 1.15)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    result = image.copy()
    result[magenta] = np.column_stack((gray[magenta], gray[magenta], gray[magenta]))
    return result


def _render_sheet(row: dict[str, Any], destination: Path) -> None:
    legacy = cv2.imread(str(row["reviewed_media_path"]), cv2.IMREAD_COLOR)
    render = cv2.imread(str(row["render_path"]), cv2.IMREAD_GRAYSCALE)
    if legacy is None or render is None:
        raise ValueError(f"failed derived-media decode for {row['attempt_id']}")
    canvas_height, canvas_width = legacy.shape[:2]
    raw_size = (int(row["target_width"]), int(row["target_height"]))
    source_size = (int(row["source_width"]), int(row["source_height"]))
    proposed_h = np.asarray(json.loads(row["homography_json"]), dtype=np.float64)
    transform = _canvas_transform(raw_size, (canvas_width, canvas_height))
    canvas_h = transform @ proposed_h
    warped = cv2.warpPerspective(render, canvas_h, (canvas_width, canvas_height))
    alpha = np.clip(warped.astype(np.float32) / 170.0, 0, 0.75)[..., None]
    proposed = _suppress_magenta(legacy)
    cyan = np.zeros_like(proposed, dtype=np.float32)
    cyan[:] = (230, 210, 20)
    proposed = np.clip(proposed * (1 - alpha) + cyan * alpha, 0, 255).astype(np.uint8)
    corners = np.float32(
        [[[0, 0], [source_size[0], 0], [source_size[0], source_size[1]], [0, source_size[1]]]]
    )
    quad = cv2.perspectiveTransform(corners, canvas_h)[0]
    cv2.polylines(proposed, [np.round(quad).astype(np.int32)], True, (255, 255, 0), 2)

    header_height = 70
    sheet = np.full((canvas_height + header_height, canvas_width * 2, 3), 255, dtype=np.uint8)
    sheet[header_height:, :canvas_width] = legacy
    sheet[header_height:, canvas_width:] = proposed
    cv2.putText(sheet, "legacy overlay", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
    cv2.putText(
        sheet,
        f"proposed {row['config_id']} (cyan)",
        (canvas_width + 12, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (20, 20, 20),
        2,
    )
    cv2.putText(
        sheet,
        f"label={row['review_label']}  inliers={row['inlier_count']}  corner-delta={row['normalized_corner_delta_to_reviewed_legacy']:.3f}",
        (12, 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (30, 30, 30),
        1,
    )
    cv2.imwrite(str(destination), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])


def build(
    *,
    cached_attempts: Path,
    guided_attempts: Path,
    cached_metrics: Path,
    guided_metrics: Path,
    output_dir: Path,
    max_per_method: int = 16,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch output: {output_dir}")
    cached_gate = json.loads(
        next(
            row["gate_json"]
            for row in pq.read_table(cached_metrics).to_pylist()
            if row["method_id"] == "lighterglue_balanced_q0"
        )
    )
    guided_gate = json.loads(
        next(
            row["gate_json"]
            for row in pq.read_table(guided_metrics).to_pylist()
            if row["method_id"] == "guided_mnn_radius_48"
        )
    )
    guided_gate["max_corner_delta_to_legacy"] = 0.1
    specifications = [
        (cached_attempts, "lighterglue_balanced_q0", cached_gate),
        (guided_attempts, "guided_mnn_radius_48", guided_gate),
    ]
    selected: list[dict[str, Any]] = []
    for path, method, gate in specifications:
        candidates = [
            row
            for row in pq.read_table(path).to_pylist()
            if row["config_id"] == method
            and row["derived_task"] in {"accepted_registration", "transform_recovery"}
            and _gate(row, gate)
            and row["reviewed_media_path"]
        ]
        candidates.sort(
            key=lambda row: (
                row["derived_task"] != "transform_recovery",
                -(
                    float(row.get("legacy_guided_residual_median") or 0)
                    - float(row.get("refined_guided_residual_median") or 0)
                ),
                row["attempt_id"],
            )
        )
        selected.extend(candidates[:max_per_method])

    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media = stage / "media"
    media.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    for index, row in enumerate(selected):
        name = f"{index:03d}_{row['config_id']}_{row['attempt_id']}.jpg"
        _render_sheet(row, media / name)
        records.append(
            {
                "attempt_id": row["attempt_id"],
                "config_id": row["config_id"],
                "review_label": row["review_label"],
                "derived_task": row["derived_task"],
                "image": str(output_dir / "media" / name),
                "normalized_corner_delta": row["normalized_corner_delta_to_reviewed_legacy"],
                "inlier_count": row["inlier_count"],
                "source_grid_coverage": row["source_grid_coverage"],
                "target_grid_coverage": row["target_grid_coverage"],
            }
        )
    records_path = stage / "records.parquet"
    pq.write_table(pa.Table.from_pylist(records), records_path, compression="zstd")
    cards = "\n".join(
        f'<article><h3>{html.escape(row["config_id"])} — {html.escape(row["review_label"])}</h3><p>{html.escape(row["attempt_id"])}; corner delta {row["normalized_corner_delta"]:.4f}</p><img loading="lazy" src="media/{Path(row["image"]).name}"></article>'
        for row in records
    )
    (stage / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Stage 4A experimental overlay deltas</title><style>body{font-family:sans-serif;max-width:1500px;margin:auto}article{margin:2rem 0}img{max-width:100%;border:1px solid #aaa}</style><h1>Stage 4A experimental overlay deltas — not promoted</h1><p>Left: existing human-reviewed legacy overlay. Right: proposed transform in cyan over a desaturated copy of the generated legacy overlay. Canvas placement is reconstructed from cached raw dimensions; inspect visually before any promotion.</p>"
        + cards,
        encoding="utf-8",
    )
    summary = {
        "schema_version": "stage4a-overlay-delta-gallery/v1",
        "rows": len(records),
        "by_method": {
            method: sum(row["config_id"] == method for row in records)
            for method in sorted({row["config_id"] for row in records})
        },
        "limitations": [
            "raw photos were not read",
            "legacy magenta overlays are desaturated rather than removed from source pixels",
            "raw-photo-to-review-canvas placement is reconstructed from dimensions",
            "gallery is experimental and not pipeline output",
        ],
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "stage4a-overlay-delta-gallery-success/v1",
        "records_sha256": sha256_file(records_path),
        "summary_sha256": sha256_file(summary_path),
    }
    (stage / "success.json").write_text(
        json.dumps(success, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(stage, output_dir)
    return success


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached-attempts", type=Path, required=True)
    parser.add_argument("--guided-attempts", type=Path, required=True)
    parser.add_argument("--cached-metrics", type=Path, required=True)
    parser.add_argument("--guided-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-per-method", type=int, default=16)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                cached_attempts=args.cached_attempts,
                guided_attempts=args.guided_attempts,
                cached_metrics=args.cached_metrics,
                guided_metrics=args.guided_metrics,
                output_dir=args.output_dir,
                max_per_method=args.max_per_method,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
