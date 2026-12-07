"""Render held-out XFeat failure versus dense-matcher consensus overlays."""

from __future__ import annotations

import argparse
import html
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ecad_match_bench.benchmark_snapshot import sha256_file
from ecad_match_bench.real_registration_experiment import _preflight_photo


def _gate(row: dict[str, Any]) -> bool:
    return bool(
        row["status"] == "succeeded"
        and row["inlier_count"] >= 8
        and row["inlier_ratio"] >= 0.1
        and min(row["source_grid_coverage"], row["target_grid_coverage"]) >= 0.125
        and row["symmetric_error_median"] <= 8
        and 0.001 <= row["projected_area_ratio"] <= 2
        and row["projected_in_frame_fraction"] >= 0.3
        and row["orientation_preserved"]
    )


def _gate_failures(row: dict[str, Any]) -> list[str]:
    if row["status"] != "succeeded":
        return [row["reason_code"]]
    failures: list[str] = []
    if row["inlier_count"] < 8:
        failures.append(f"inliers={row['inlier_count']}")
    if row["inlier_ratio"] < 0.1:
        failures.append(f"ratio={row['inlier_ratio']:.2f}")
    coverage = min(row["source_grid_coverage"], row["target_grid_coverage"])
    if coverage < 0.125:
        failures.append(f"coverage={coverage:.2f}")
    if row["symmetric_error_median"] is None or row["symmetric_error_median"] > 8:
        failures.append(f"error={row['symmetric_error_median']}")
    if row["projected_area_ratio"] is None or not 0.001 <= row["projected_area_ratio"] <= 2:
        failures.append(f"area={row['projected_area_ratio']}")
    if row["projected_in_frame_fraction"] is None or row["projected_in_frame_fraction"] < 0.3:
        failures.append(f"in-frame={row['projected_in_frame_fraction']}")
    if not row["orientation_preserved"]:
        failures.append("orientation")
    return failures


def _overlay(photo: np.ndarray, render: np.ndarray, homography_json: str) -> np.ndarray:
    result = photo.copy()
    if not homography_json:
        return result
    homography = np.asarray(json.loads(homography_json), dtype=np.float64)
    gray = cv2.cvtColor(render, cv2.COLOR_BGR2GRAY)
    mask = cv2.warpPerspective(gray, homography, (photo.shape[1], photo.shape[0]))
    alpha = np.clip(mask.astype(np.float32) / 170.0, 0, 0.72)[..., None]
    magenta = np.zeros_like(result, dtype=np.float32)
    magenta[:] = (230, 20, 235)
    result = np.clip(result * (1 - alpha) + magenta * alpha, 0, 255).astype(np.uint8)
    return result


def _fit(image: np.ndarray, maximum_width: int = 900, maximum_height: int = 760) -> np.ndarray:
    scale = min(maximum_width / image.shape[1], maximum_height / image.shape[0], 1.0)
    if scale == 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _sheet(
    *,
    photo: np.ndarray,
    render: np.ndarray,
    xfeat: dict[str, Any],
    dense: dict[str, Any],
    record: dict[str, Any],
) -> np.ndarray:
    left = _fit(_overlay(photo, render, xfeat["homography_json"]))
    right = _fit(_overlay(photo, render, dense["homography_json"]))
    height = max(left.shape[0], right.shape[0])
    header = 92
    sheet = np.full((height + header, left.shape[1] + right.shape[1], 3), 255, dtype=np.uint8)
    sheet[header : header + left.shape[0], : left.shape[1]] = left
    sheet[header : header + right.shape[0], left.shape[1] :] = right
    xfeat_state = (
        "geometry pass"
        if _gate(xfeat)
        else "failed quality gate: " + ", ".join(_gate_failures(xfeat)[:2])
    )
    cv2.putText(
        sheet, f"XFeat — {xfeat_state}", (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (25, 25, 25), 2
    )
    cv2.putText(
        sheet,
        "RoMa q75 + LoMa-R consensus",
        (left.shape[1] + 12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (25, 25, 25),
        2,
    )
    line = (
        f"task={record['derived_task']}  dense/legacy delta={record['dense_legacy_delta']:.3f}  "
        f"RoMa/LoMa delta={record['consensus_delta']:.3f}"
    )
    cv2.putText(sheet, line, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 35, 35), 1)
    cv2.putText(
        sheet,
        "CAD overlay is magenta; both panels use the same raw photo and v3_base render",
        (12, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (50, 50, 50),
        1,
    )
    return sheet


def build(
    *,
    attempts_path: Path,
    consensus_path: Path,
    cohort_path: Path,
    benchmark_path: Path,
    output_dir: Path,
    per_task: int = 12,
) -> dict[str, Any]:
    if output_dir.exists():
        success = output_dir / "success.json"
        if success.is_file():
            return json.loads(success.read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing to patch incomplete output: {output_dir}")
    attempts = pq.read_table(attempts_path).to_pylist()
    xfeat = {
        row["benchmark_row_id"]: row
        for row in attempts
        if row["method_id"] == "xfeat_mnn_common_geometry"
    }
    dense = {
        row["benchmark_row_id"]: row
        for row in attempts
        if row["method_id"] == "romav2_certainty_q75"
    }
    consensus = {row["benchmark_row_id"]: row for row in pq.read_table(consensus_path).to_pylist()}
    cohort = {row["benchmark_row_id"]: row for row in pq.read_table(cohort_path).to_pylist()}
    benchmark = {row["benchmark_row_id"]: row for row in pq.read_table(benchmark_path).to_pylist()}
    candidates: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for subject_id in sorted(set(xfeat) & set(dense) & set(consensus) & set(cohort)):
        xfeat_row = xfeat[subject_id]
        dense_row = dense[subject_id]
        consensus_row = consensus[subject_id]
        task = dense_row["derived_task"]
        if task not in {"anchor_regression", "accepted_registration", "transform_recovery"}:
            continue
        consensus_delta = consensus_row["pairwise_corner_delta_max"]
        dense_delta = dense_row["normalized_corner_delta_to_legacy"]
        if not _gate(dense_row) or consensus_delta is None or consensus_delta > 0.02:
            continue
        if task == "anchor_regression" and (dense_delta is None or dense_delta > 0.02):
            continue
        if task == "accepted_registration" and (dense_delta is None or dense_delta > 0.05):
            continue
        xfeat_poor = not _gate(xfeat_row) or (
            xfeat_row["normalized_corner_delta_to_legacy"] is None
            or xfeat_row["normalized_corner_delta_to_legacy"] > 0.05
        )
        if not xfeat_poor:
            continue
        candidates[task].append(
            {
                "benchmark_row_id": subject_id,
                "derived_task": task,
                "review_label": dense_row["review_label"],
                "evidence_tier": dense_row["evidence_tier"],
                "dense_legacy_delta": float(dense_delta or 0),
                "consensus_delta": float(consensus_delta),
                "xfeat_geometry_pass": _gate(xfeat_row),
                "xfeat_reason_code": xfeat_row["reason_code"],
                "xfeat_gate_failures": ",".join(_gate_failures(xfeat_row)),
                "xfeat_corner_delta": xfeat_row["normalized_corner_delta_to_legacy"],
                "dense_inliers": dense_row["inlier_count"],
            }
        )
    selected: list[dict[str, Any]] = []
    for task in ("transform_recovery", "accepted_registration", "anchor_regression"):
        rows = candidates[task]
        rows.sort(
            key=lambda row: (
                row["xfeat_geometry_pass"],
                row["consensus_delta"],
                row["benchmark_row_id"],
            )
        )
        selected.extend(rows[:per_task])
    stage = output_dir.with_name(f"{output_dir.name}.tmp.{os.getpid()}")
    media = stage / "media"
    media.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    for index, record in enumerate(selected):
        subject_id = record["benchmark_row_id"]
        plan = benchmark[subject_id]
        _preflight_photo(plan)
        photo = cv2.imread(plan["photo_path"], cv2.IMREAD_COLOR)
        render = cv2.imread(cohort[subject_id]["experiment_render_path"], cv2.IMREAD_COLOR)
        if photo is None or render is None:
            raise ValueError(f"decode failure: {subject_id}")
        filename = f"{index:03d}_{record['derived_task']}_{subject_id.replace(':', '_')}.jpg"
        image = _sheet(
            photo=photo,
            render=render,
            xfeat=xfeat[subject_id],
            dense=dense[subject_id],
            record=record,
        )
        cv2.imwrite(str(media / filename), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        records.append({**record, "image": str(output_dir / "media" / filename)})
    records_path = stage / "records.parquet"
    pq.write_table(pa.Table.from_pylist(records), records_path, compression="zstd")
    cards = "\n".join(
        f'<article><h2>{html.escape(row["derived_task"])}</h2><p>{html.escape(row["benchmark_row_id"])} — RoMa/LoMa delta {row["consensus_delta"]:.3f}</p><img loading="lazy" src="media/{Path(row["image"]).name}"></article>'
        for row in records
    )
    (stage / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>XFeat failures versus dense consensus</title><style>body{font-family:system-ui;max-width:1900px;margin:auto;padding:1rem}article{margin:2rem 0}img{max-width:100%;border:1px solid #aaa}</style><h1>XFeat failures/poor registrations versus dense-matcher consensus</h1><p>Held-out automatic selection only; no new labels. Both panels show the same v3_base CAD render warped in magenta. Right-hand transforms passed common geometry and RoMa/LoMa agreed within 2% of the photo diagonal. These remain experimental.</p>"
        + cards,
        encoding="utf-8",
    )
    summary = {
        "schema_version": "xfeat-vs-dense-magenta-gallery/v2",
        "rows": len(records),
        "counts_by_task": dict(sorted(Counter(row["derived_task"] for row in records).items())),
        "eligible_by_task": {key: len(value) for key, value in sorted(candidates.items())},
        "selection": {
            "xfeat": "common geometry failed or corner delta to legacy exceeded 5%",
            "dense": "RoMa q75 geometry passed and RoMa/LoMa maximum corner delta <=2%",
            "anchors": "RoMa within 2% of legacy H",
            "difficult_good": "RoMa within 5% of legacy H",
            "recovery": "no legacy-H proximity requirement",
        },
        "labels_requested": False,
        "experiment_not_promoted": True,
    }
    summary_path = stage / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    success = {
        "schema_version": "xfeat-vs-dense-magenta-gallery-success/v2",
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
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=12)
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                attempts_path=args.attempts,
                consensus_path=args.consensus,
                cohort_path=args.cohort,
                benchmark_path=args.benchmark,
                output_dir=args.output_dir,
                per_task=args.per_task,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
